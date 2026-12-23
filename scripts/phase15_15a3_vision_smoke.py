#!/usr/bin/env python3
"""Track 15A-3: Vision mmproj-F16.gguf + stock UD-IQ2_XXS smoke test & VRAM audit."""
import base64, json, os, struct, subprocess, sys, time, urllib.request, zlib
from pathlib import Path

REPO_ROOT = Path("/home/<user>/Projects/mistral5-nano-r9700-opt")
STOCK = "/home/<user>/Models/mistral5-nano/ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf"
MMPROJ = "/home/<user>/Models/mistral5-nano/mmproj/mmproj-F16.gguf"
MTP_MX = "/home/<user>/Models/mistral5-nano/mxfp4/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"
DVM3 = str(REPO_ROOT / "profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin")
BIN = str(REPO_ROOT / "builds/mistral5-nano-opt13-rc1/bin/llama-server")
OUT = REPO_ROOT / "runs/phase15/track15a/15a3_vision_mmproj_audit.json"

def make_png_b64(w=128, h=128):
    # Left half solid red (255,0,0), right half solid blue (0,0,255)
    raw = bytearray()
    for y in range(h):
        raw.append(0)
        for x in range(w):
            if x < w // 2:
                raw += bytes([255, 0, 0])
            else:
                raw += bytes([0, 0, 255])
    def chunk(ctype, data):
        c = ctype + data
        return struct.pack(">I", len(data)) + c + struct.pack(">I", zlib.crc32(c) & 0xFFFFFFFF)
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(raw), 6)) + chunk(b"IEND", b"")
    return base64.b64encode(png).decode("ascii")

def wait_idle():
    for _ in range(60):
        if int(Path("/sys/class/drm/card1/device/mem_info_vram_used").read_text().strip()) < 524288000:
            return
        time.sleep(0.5)
    raise AssertionError("GPU busy")

def vram_mib():
    return round(int(Path("/sys/class/drm/card1/device/mem_info_vram_used").read_text().strip()) / 1048576.0, 1)

def swap_used_mib():
    tot = free = 0
    for ln in Path("/proc/meminfo").read_text().splitlines():
        if ln.startswith("SwapTotal:"): tot = int(ln.split()[1])
        elif ln.startswith("SwapFree:"): free = int(ln.split()[1])
    return round((tot - free) / 1024.0, 1)

def run_cfg(tag, with_mtp, ctx=65536):
    wait_idle()
    sw0 = swap_used_mib()
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = str(Path(BIN).parent) + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    if with_mtp:
        env["LLAMA_MTP_DRAFT_VOCAB_MAP"] = DVM3
    args = [BIN, "-m", STOCK, "--mmproj", MMPROJ, "--device", "Vulkan1", "-ngl", "999",
            "-c", str(ctx), "-np", "1", "-ctk", "q8_0", "-ctv", "q8_0",
            "--load-mode", "none", "--jinja", "-fa", "on", "-b", "1024", "-ub", "1024",
            "--backend-sampling", "--host", "127.0.0.1", "--port", "18080"]
    if with_mtp:
        args += ["-md", MTP_MX, "-ngld", "999", "--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "--spec-draft-p-min", "0.0"]
    lp = Path("/tmp/p15_15a3_%s.log" % tag); lp.unlink(missing_ok=True)
    fh = open(lp, "w")
    proc = subprocess.Popen(args, env=env, stdout=fh, stderr=subprocess.STDOUT)
    peak = 0.0
    res = {"tag": tag, "with_mtp": with_mtp, "ctx": ctx}
    try:
        t0 = time.time()
        ok = False
        while time.time() - t0 < 240:
            peak = max(peak, vram_mib())
            if proc.poll() is not None:
                res["load_ok"] = False
                res["error"] = lp.read_text(errors="replace")[-600:]
                return res
            try:
                with urllib.request.urlopen("http://127.0.0.1:18080/health", timeout=2) as r:
                    if r.status == 200:
                        ok = True; break
            except Exception:
                time.sleep(0.5)
        res["load_ok"] = ok
        if not ok:
            res["error"] = "health timeout"
            return res
        img_b64 = make_png_b64()
        body = json.dumps({
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "What two colors appear on the left and right halves of this image? Reply briefly."},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64," + img_b64}}
                ]
            }],
            "max_tokens": 128,
            "temperature": 0.0,
            "seed": 42,
            "chat_template_kwargs": {"enable_thinking": False}
        }).encode()
        req = urllib.request.Request("http://127.0.0.1:18080/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=180) as resp:
            out = json.loads(resp.read().decode())
        peak = max(peak, vram_mib())
        msg = out["choices"][0]["message"]
        content = msg.get("content") or ""
        t = out.get("timings", {}) or {}
        res["content"] = content
        res["colors_correct"] = ("red" in content.lower() and "blue" in content.lower())
        res["prompt_ms"] = round(t.get("prompt_ms", 0.0), 1)
        res["predicted_per_second"] = round(t.get("predicted_per_second", 0.0), 2)
        res["finish_reason"] = out["choices"][0].get("finish_reason")
    except Exception as e:
        res["error"] = str(e)
    finally:
        proc.terminate()
        try: proc.wait(timeout=15)
        except Exception: proc.kill(); proc.wait(timeout=5)
        fh.close(); lp.unlink(missing_ok=True)
        res["peak_vram_mib"] = peak
        res["swap_delta_mib"] = round(max(0.0, swap_used_mib() - sw0), 1)
        res["vram_ok"] = peak < 32300.0
    print(json.dumps(res, indent=2), flush=True)
    return res

def main():
    out = {
        "mmproj_path": MMPROJ,
        "mmproj_size": Path(MMPROJ).stat().st_size,
        "stock_1x64k_no_mtp": run_cfg("1x64k_nomtp", False, 65536),
        "stock_1x64k_with_mtp": run_cfg("1x64k_mtp", True, 65536),
    }
    OUT.write_text(json.dumps(out, indent=2))
    print("Wrote", OUT, flush=True)

if __name__ == "__main__":
    main()
