#!/usr/bin/env python3
"""Phase 19 deterministic c=2 dual-stream (+ optional c=1 canon5 d0) warm ABBA harness."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REPO_ROOT = Path("/home/<user>/Projects/mistral5-nano-r9700-opt")
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from phase0_common import read_swap_used_mib, read_vram_used_mib, wait_idle_vram  # noqa: E402
from phase0_gate3_mtp import PROMPTS  # noqa: E402

MODEL = "/home/<user>/Models/mistral5-nano/gsq-rco/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S-TrimR1-WabQ8.gguf"

# 3 deterministic pairs spanning coding, JSON, explanation, and reasoning (both streams generate ~512 tok).
C2_PAIRS: List[Tuple[str, str]] = [
    ("pair0_qs_ce", "Write a detailed Python module implementing merge sort, quick sort, and heap sort with type hints, docstrings, complexity notes, and unit test assertions."),
    ("pair1_cpp_math", "Write a detailed C++20 guide comparing std::move, std::forward, RVO, and copy elision with complete compilable examples and explanation of value categories."),
]
# 3 deterministic exact-equal-length pairs so both slots finish prefill in the SAME batch
# and stay locked in pure n=2 concurrent decode for all max_tokens (zero ITL tail jitter).
C2_PAIR_LIST: List[Tuple[str, List[Dict], List[Dict]]] = [
    (
        "p0_sort_eq",
        PROMPTS[0][1],
        PROMPTS[0][1],
    ),
    (
        "p1_math_eq",
        PROMPTS[4][1],
        PROMPTS[4][1],
    ),
    (
        "p2_code_eq",
        [{"role": "user", "content": "Write a detailed Python LRU cache with TTL expiration, thread safety, type hints, docstrings, and comprehensive pytest tests."}],
        [{"role": "user", "content": "Write a detailed Python LRU cache with TTL expiration, thread safety, type hints, docstrings, and comprehensive pytest tests."}],
    ),
]


def read_proc_vmswap_mib(pid: int) -> float:
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmSwap:"):
                return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return 0.0


def read_rss_gib(pid: int) -> float:
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / (1024 * 1024)
    except OSError:
        pass
    return 0.0


def parse_env(items: List[str]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for s in items:
        if "=" in s:
            k, v = s.split("=", 1)
            out[k] = v
        elif s:
            out[s] = "1"
    return out


class TrackedServer:
    def __init__(self, bin_dir: Path, args: List[str], log_path: Path, port: int, extra_env: Dict[str, str]):
        wait_idle_vram(500.0, 60)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self.bin_dir = bin_dir
        self.log_path = log_path
        self.port = port
        self.base_url = f"http://127.0.0.1:{port}"
        env = os.environ.copy()
        env["LD_LIBRARY_PATH"] = str(bin_dir)
        env.update(extra_env)
        self._log_f = open(log_path, "w")
        self.proc = subprocess.Popen(
            [str(bin_dir / "llama-server"), "--host", "127.0.0.1", "--port", str(port)] + args,
            env=env,
            stdout=self._log_f,
            stderr=subprocess.STDOUT,
            text=True,
        )
        self.swap_start_mib = read_swap_used_mib()
        self.peak_vram_mib = read_vram_used_mib()
        self.peak_rss_gib = 0.0
        self.max_proc_vmswap_mib = 0.0
        self.peak_swap_delta_mib = 0.0
        self._stop = threading.Event()
        self._mon = threading.Thread(target=self._monitor, daemon=True)
        self._mon.start()
        try:
            self._wait_ready(300)
        except Exception:
            self.stop()
            raise

    def _monitor(self) -> None:
        while not self._stop.is_set():
            v = read_vram_used_mib()
            if v > self.peak_vram_mib:
                self.peak_vram_mib = v
            r = read_rss_gib(self.proc.pid)
            if r > self.peak_rss_gib:
                self.peak_rss_gib = r
            ps = read_proc_vmswap_mib(self.proc.pid)
            if ps > self.max_proc_vmswap_mib:
                self.max_proc_vmswap_mib = ps
            sd = read_swap_used_mib() - self.swap_start_mib
            if sd > self.peak_swap_delta_mib:
                self.peak_swap_delta_mib = sd
            time.sleep(0.25)

    def _wait_ready(self, timeout_s: int) -> None:
        t0 = time.time()
        while time.time() - t0 < timeout_s:
            if self.proc.poll() is not None:
                tail = self.log_path.read_text(errors="replace")[-3000:]
                raise RuntimeError(f"llama-server exited early rc={self.proc.returncode}:\n{tail}")
            try:
                with urllib.request.urlopen(f"{self.base_url}/health", timeout=3) as r:
                    if r.status == 200:
                        return
            except Exception:
                pass
            time.sleep(0.5)
        raise RuntimeError(f"llama-server not healthy after {timeout_s}s")

    def chat(self, messages: List[Dict], max_tokens: int, temperature: float, seed: int,
             extra: Optional[Dict] = None, timeout_s: int = 300) -> Dict:
        payload: Dict = {
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "seed": seed,
            "stream": False,
        }
        if extra:
            payload.update(extra)
        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.monotonic()
        with urllib.request.urlopen(req, timeout=timeout_s) as r:
            res = json.loads(r.read().decode("utf-8"))
        res["_wall_s"] = round(time.monotonic() - t0, 4)
        return res

    def stop(self) -> None:
        self._stop.set()
        if self.proc.poll() is None:
            self.proc.send_signal(signal.SIGTERM)
            try:
                self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=10)
        self._mon.join(timeout=2)
        try:
            self._log_f.close()
        except Exception:
            pass
        time.sleep(1.5)


def run_leg(label: str, bin_dir: Path, env_extra: Dict[str, str], port: int,
            max_tokens: int, do_sampled: bool, do_c1: bool, enable_thinking: bool) -> Dict:
    args = [
        "-m", MODEL, "--device", "Vulkan1", "--split-mode", "none", "-ngl", "999", "--fit", "off",
        "-c", "131072", "-np", "2", "-ctk", "q8_0", "-ctv", "q8_0", "--no-kv-unified",
        "--load-mode", "none", "--cache-ram", "0", "--jinja", "-fa", "on",
        "-b", "1024", "-ub", "1024", "--no-context-shift", "--cache-reuse", "0",
        "--slot-prompt-similarity", "0.50", "--prefill-itl-target-ms", "80", "--prefill-itl-min-chunk", "32",
        "--backend-sampling", "--reasoning-budget", "16384",
        "--reasoning-budget-message", "Thinking budget reached. Provide the final answer now.",
    ]
    lp = Path(f"/tmp/p19_c2_{label}.log")
    srv = TrackedServer(bin_dir, args, lp, port, env_extra)
    out: Dict = {"label": label, "bin_dir": str(bin_dir), "env": env_extra}
    try:
        # Warmup both slots
        extra_base = {} if enable_thinking else {"chat_template_kwargs": {"enable_thinking": False}}
        with ThreadPoolExecutor(max_workers=2) as ex:
            f0 = ex.submit(srv.chat, [{"role": "user", "content": "Say ready."}], 16, 0.0, 42, extra_base, 120)
            f1 = ex.submit(srv.chat, [{"role": "user", "content": "Say ready."}], 16, 0.0, 43, extra_base, 120)
            f0.result()
            f1.result()

        def run_c2_mode(mode_name: str, temp: float, extra_samp: Optional[Dict]) -> Dict:
            ext = dict(extra_base)
            if extra_samp:
                ext.update(extra_samp)
            pair_recs = []
            all_stream_tps = []
            shas = []
            sum_pred_n = 0
            sum_max_ms = 0.0
            for pname, m0, m1 in C2_PAIR_LIST:
                with ThreadPoolExecutor(max_workers=2) as ex:
                    t0 = time.monotonic()
                    f0 = ex.submit(srv.chat, m0, max_tokens, temp, 42, ext, 240)
                    f1 = ex.submit(srv.chat, m1, max_tokens, temp, 43, ext, 240)
                    r0, r1 = f0.result(), f1.result()
                    wall_s = time.monotonic() - t0
                tgs = []
                ns = []
                mss = []
                for idx, r in enumerate((r0, r1)):
                    tim = r.get("timings", {}) or {}
                    tg = float(tim.get("predicted_per_second", 0.0) or 0.0)
                    pn = int(tim.get("predicted_n", 0) or 0)
                    pm = float(tim.get("predicted_ms", 0.0) or 0.0)
                    tgs.append(tg)
                    ns.append(pn)
                    mss.append(pm)
                    all_stream_tps.append(tg)
                    if mode_name == "greedy":
                        msg = r["choices"][0]["message"]
                        full_txt = (msg.get("reasoning_content") or "") + "\n---\n" + (msg.get("content") or "")
                        shas.append(hashlib.sha256(full_txt.encode("utf-8")).hexdigest())
                agg = (sum(ns) / (max(mss) / 1000.0)) if max(mss) > 0 else 0.0
                sum_pred_n += sum(ns)
                sum_max_ms += max(mss)
                pair_recs.append({
                    "pair": pname,
                    "wall_s": round(wall_s, 3),
                    "s0_tg": round(tgs[0], 2),
                    "s1_tg": round(tgs[1], 2),
                    "s0_n": ns[0],
                    "s1_n": ns[1],
                    "agg_tg": round(agg, 2),
                })
            # Effective aggregate c=2 throughput across all pairs (sum_pred_n / sum_max_ms) and mean per-stream t/s
            return {
                "mean_stream_tps": round(sum(all_stream_tps) / len(all_stream_tps), 2),
                "agg_c2_tps": round(1000.0 * sum_pred_n / sum_max_ms, 2) if sum_max_ms > 0 else 0.0,
                "pairs": pair_recs,
                "shas": shas if mode_name == "greedy" else [],
            }

        out["c2_greedy"] = run_c2_mode("greedy", 0.0, None)
        if do_sampled:
            out["c2_sampled"] = run_c2_mode("sampled", 0.7, {"top_p": 0.95, "top_k": 40})
        if do_c1:
            tgs = []
            c1_shas = []
            for _, msgs in PROMPTS:
                r = srv.chat(msgs, max_tokens, 0.0, 42, extra_base, 240)
                tim = r.get("timings", {}) or {}
                tgs.append(float(tim.get("predicted_per_second", 0.0) or 0.0))
                msg = r["choices"][0]["message"]
                full_txt = (msg.get("reasoning_content") or "") + "\n---\n" + (msg.get("content") or "")
                c1_shas.append(hashlib.sha256(full_txt.encode("utf-8")).hexdigest())
            out["c1_canon5_greedy"] = {
                "mean_tg_tps": round(sum(tgs) / len(tgs), 2),
                "per_prompt_tps": [round(x, 2) for x in tgs],
                "shas": c1_shas,
            }
    finally:
        srv.stop()
        lp.unlink(missing_ok=True)
    out["peak_vram_mib"] = round(srv.peak_vram_mib, 1)
    out["peak_rss_gib"] = round(srv.peak_rss_gib, 2)
    out["proc_vmswap_mib"] = round(srv.max_proc_vmswap_mib, 1)
    out["peak_swap_delta_mib"] = round(srv.peak_swap_delta_mib, 1)
    out["idle_after_mib"] = round(read_vram_used_mib(), 1)
    print(
        f"  [{label}] c2_g_stream={out['c2_greedy']['mean_stream_tps']:.2f} "
        f"c2_g_agg={out['c2_greedy']['agg_c2_tps']:.2f}"
        + (f" | c2_s_stream={out['c2_sampled']['mean_stream_tps']:.2f} c2_s_agg={out['c2_sampled']['agg_c2_tps']:.2f}" if do_sampled else "")
        + (f" | c1_g={out['c1_canon5_greedy']['mean_tg_tps']:.2f}" if do_c1 else "")
        + f" | vram={out['peak_vram_mib']} MiB swap={out['proc_vmswap_mib']} idle={out['idle_after_mib']}",
        flush=True,
    )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin-a", type=Path, default=REPO_ROOT / "build-vk/bin")
    ap.add_argument("--bin-b", type=Path, default=REPO_ROOT / "build-vk/bin")
    ap.add_argument("--env-a", action="append", default=[])
    ap.add_argument("--env-b", action="append", default=[])
    ap.add_argument("--name-a", default="A_base")
    ap.add_argument("--name-b", default="B_opt")
    ap.add_argument("--port", type=int, default=18080)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--skip-sampled", action="store_true")
    ap.add_argument("--skip-c1", action="store_true")
    ap.add_argument("--no-thinking", action="store_true")
    ap.add_argument("--order", choices=["abba", "ab"], default="abba")
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    ea = parse_env(args.env_a)
    eb = parse_env(args.env_b)
    legs_spec = (
        [(f"A1_{args.name_a}", "A", args.bin_a, ea),
         (f"B1_{args.name_b}", "B", args.bin_b, eb),
         (f"B2_{args.name_b}", "B", args.bin_b, eb),
         (f"A2_{args.name_a}", "A", args.bin_a, ea)]
        if args.order == "abba"
        else [(f"A1_{args.name_a}", "A", args.bin_a, ea),
              (f"B1_{args.name_b}", "B", args.bin_b, eb)]
    )
    print(f"=== c=2 ABBA ({args.name_a} vs {args.name_b}, order={args.order}, max_tok={args.max_tokens}) ===", flush=True)
    legs = []
    for lbl, side, bd, ev in legs_spec:
        r = run_leg(lbl, bd, ev, args.port, args.max_tokens, not args.skip_sampled, not args.skip_c1, not args.no_thinking)
        r["side"] = side
        legs.append(r)

    def mean_key(side: str, k1: str, k2: str) -> float:
        vals = [lg[k1][k2] for lg in legs if lg["side"] == side]
        return round(sum(vals) / len(vals), 2)

    a_g_s = mean_key("A", "c2_greedy", "mean_stream_tps")
    b_g_s = mean_key("B", "c2_greedy", "mean_stream_tps")
    a_g_a = mean_key("A", "c2_greedy", "agg_c2_tps")
    b_g_a = mean_key("B", "c2_greedy", "agg_c2_tps")

    # SHA parity between first A and first B
    leg_a = next(lg for lg in legs if lg["side"] == "A")
    leg_b = next(lg for lg in legs if lg["side"] == "B")
    c2_sha_eq = sum(1 for x, y in zip(leg_a["c2_greedy"]["shas"], leg_b["c2_greedy"]["shas"]) if x == y)
    c2_sha_tot = len(leg_a["c2_greedy"]["shas"])

    summary: Dict = {
        "name_a": args.name_a,
        "name_b": args.name_b,
        "order": args.order,
        "c2_greedy_stream_a": a_g_s,
        "c2_greedy_stream_b": b_g_s,
        "c2_greedy_stream_delta_pct": round((b_g_s / a_g_s - 1.0) * 100.0, 2) if a_g_s else 0.0,
        "c2_greedy_agg_a": a_g_a,
        "c2_greedy_agg_b": b_g_a,
        "c2_greedy_agg_delta_pct": round((b_g_a / a_g_a - 1.0) * 100.0, 2) if a_g_a else 0.0,
        "c2_greedy_sha_match": f"{c2_sha_eq}/{c2_sha_tot}",
        "max_peak_vram_mib": max(lg["peak_vram_mib"] for lg in legs),
        "max_proc_vmswap_mib": max(lg["proc_vmswap_mib"] for lg in legs),
    }
    if not args.skip_sampled:
        a_s_s = mean_key("A", "c2_sampled", "mean_stream_tps")
        b_s_s = mean_key("B", "c2_sampled", "mean_stream_tps")
        a_s_a = mean_key("A", "c2_sampled", "agg_c2_tps")
        b_s_a = mean_key("B", "c2_sampled", "agg_c2_tps")
        summary.update({
            "c2_sampled_stream_a": a_s_s,
            "c2_sampled_stream_b": b_s_s,
            "c2_sampled_stream_delta_pct": round((b_s_s / a_s_s - 1.0) * 100.0, 2) if a_s_s else 0.0,
            "c2_sampled_agg_a": a_s_a,
            "c2_sampled_agg_b": b_s_a,
            "c2_sampled_agg_delta_pct": round((b_s_a / a_s_a - 1.0) * 100.0, 2) if a_s_a else 0.0,
        })
    if not args.skip_c1:
        a_c1 = mean_key("A", "c1_canon5_greedy", "mean_tg_tps")
        b_c1 = mean_key("B", "c1_canon5_greedy", "mean_tg_tps")
        c1_eq = sum(1 for x, y in zip(leg_a["c1_canon5_greedy"]["shas"], leg_b["c1_canon5_greedy"]["shas"]) if x == y)
        summary.update({
            "c1_greedy_a": a_c1,
            "c1_greedy_b": b_c1,
            "c1_greedy_delta_pct": round((b_c1 / a_c1 - 1.0) * 100.0, 2) if a_c1 else 0.0,
            "c1_greedy_sha_match": f"{c1_eq}/{len(leg_a['c1_canon5_greedy']['shas'])}",
        })

    out = {"summary": summary, "legs": legs}
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2) + "\n")
    print("SUMMARY:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
