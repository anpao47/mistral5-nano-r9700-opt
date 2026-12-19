#!/usr/bin/env python3
"""Phase 0 Gate 1: Reproduce & isolate ROCm R9700 Flash Attention bug (#35129)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase0_common import REPO_ROOT, start_server

MODEL_MXFP4 = "/home/<user>/Models/mistral5-nano/mxfp4/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"

PROMPTS = [
    (
        "short_hi",
        [
            {"role": "system", "content": "You are a concise, accurate software engineering assistant. You have tools available but do not call them for simple greetings."},
            {"role": "user", "content": "hi"},
        ],
    ),
    (
        "medium_code_review",
        [
            {"role": "system", "content": "You are a systems programmer reviewing C++ code. Be concise and exact."},
            {
                "role": "user",
                "content": (
                    "Review the following ring buffer implementation for subtle concurrency bugs, memory ordering issues, "
                    "and integer overflow edge cases. List each bug clearly with a short fix.\n\n```cpp\n"
                    + "\n".join(
                        f"// module shard {i}\n"
                        f"struct Slot{i} {{ int seq; char payload[64]; }};\n"
                        f"inline int slot_next_{i}(int idx, int cap) {{ return (idx + 1) % cap; }}\n"
                        for i in range(28)
                    )
                    + """
template <typename T>
class SpscRing {
    T* buf_;
    size_t cap_;
    std::atomic<size_t> head_{0};
    std::atomic<size_t> tail_{0};
public:
    explicit SpscRing(size_t cap) : buf_(new T[cap]), cap_(cap) {}
    ~SpscRing() { delete[] buf_; }
    bool push(const T& v) {
        size_t h = head_.load(std::memory_order_relaxed);
        size_t next = (h + 1) % cap_;
        if (next == tail_.load(std::memory_order_relaxed)) return false;
        buf_[h] = v;
        head_.store(next, std::memory_order_relaxed);
        return true;
    }
    bool pop(T& out) {
        size_t t = tail_.load(std::memory_order_relaxed);
        if (t == head_.load(std::memory_order_relaxed)) return false;
        out = buf_[t];
        tail_.store((t + 1) % cap_, std::memory_order_relaxed);
        return true;
    }
};
```
Give the top 3 concrete bugs and one-line fixes."""
                ),
            },
        ],
    ),
    (
        "json_reasoning",
        [
            {"role": "system", "content": "Reply ONLY with valid JSON matching {\"answer\": int, \"factors\": [int], \"is_prime\": bool}."},
            {"role": "user", "content": "Compute 17 * 19, list its prime factors, and state whether the product is prime."},
        ],
    ),
]


def run_cfg(name, backend, extra_args, log_dir):
    print(f"\n=== Running {name} ({backend}) ===", flush=True)
    base_args = [
        "-m", MODEL_MXFP4,
        "-c", "16384",
        "-ctk", "f16", "-ctv", "f16",
        "--load-mode", "none",
        "--jinja",
        "-t", "16",
    ] + extra_args
    srv = start_server(backend, base_args, log_dir / f"{name}.log", port=18080, wait_timeout=360)
    out = {
        "name": name,
        "backend": backend,
        "args": extra_args,
        "prompts": {},
    }
    try:
        for pname, msgs in PROMPTS:
            print(f"  -> prompt {pname} ...", flush=True)
            res = srv.chat(msgs, max_tokens=256, temperature=0.0, seed=42, timeout_s=360)
            msg = res["choices"][0]["message"]
            tim = res.get("timings", {})
            out["prompts"][pname] = {
                "content": msg.get("content", ""),
                "reasoning_content": msg.get("reasoning_content", ""),
                "prompt_n": tim.get("prompt_n"),
                "prompt_per_second": round(tim.get("prompt_per_second", 0.0), 2),
                "predicted_n": tim.get("predicted_n"),
                "predicted_per_second": round(tim.get("predicted_per_second", 0.0), 2),
                "wall_s": res.get("_wall_s"),
            }
            print(
                f"     pp={out["prompts"][pname]["prompt_n"]}tok@{out["prompts"][pname]["prompt_per_second"]}t/s  "
                f"tg={out["prompts"][pname]["predicted_n"]}tok@{out["prompts"][pname]["predicted_per_second"]}t/s",
                flush=True,
            )
    finally:
        srv.stop()
    out["peak_vram_mib"] = round(srv.peak_vram_mib, 1)
    out["peak_rss_gib"] = round(srv.peak_rss_gib, 2)
    out["peak_swap_delta_mib"] = round(srv.peak_swap_delta_mib, 1)
    print(f"  peak_vram={out["peak_vram_mib"]} MiB, peak_rss={out["peak_rss_gib"]} GiB, swap_d={out["peak_swap_delta_mib"]} MiB", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vk-device", default="Vulkan1")
    ap.add_argument("--out-json", type=Path, default=REPO_ROOT / "runs/phase0/gate1_rocm_fa_repro.json")
    ap.add_argument("--vk-moe-mode", choices=["cache", "cpu"], default="cpu")
    args = ap.parse_args()

    log_dir = REPO_ROOT / "runs/phase0/logs_gate1"
    vk_moe_args = ["-ngl", "999", "-ncmoe", "999"]
    if args.vk_moe_mode == "cache":
        vk_moe_args += ["--moe-cache-mib", "20480", "--moe-cache-cpu-share", "0.95"]

    configs = [
        ("vk_fa_on_ub512", "vk", ["--device", args.vk_device] + vk_moe_args + ["-fa", "on", "-b", "512", "-ub", "512"]),
        ("hip_fa_off_ub512", "hip", ["-ngl", "999", "-ncmoe", "999", "--moe-cache-mib", "20480", "--moe-cache-cpu-share", "0.95", "-fa", "off", "-b", "512", "-ub", "512"]),
        ("hip_fa_on_ub64", "hip", ["-ngl", "999", "-ncmoe", "999", "--moe-cache-mib", "20480", "--moe-cache-cpu-share", "0.95", "-fa", "on", "-b", "512", "-ub", "64"]),
        ("hip_fa_on_ub128", "hip", ["-ngl", "999", "-ncmoe", "999", "--moe-cache-mib", "20480", "--moe-cache-cpu-share", "0.95", "-fa", "on", "-b", "512", "-ub", "128"]),
        ("hip_fa_on_ub512", "hip", ["-ngl", "999", "-ncmoe", "999", "--moe-cache-mib", "20480", "--moe-cache-cpu-share", "0.95", "-fa", "on", "-b", "512", "-ub", "512"]),
    ]

    results = {}
    for name, backend, extra in configs:
        try:
            results[name] = run_cfg(name, backend, extra, log_dir)
        except Exception as e:
            print(f"ERROR in {name}: {e}", flush=True)
            results[name] = {"name": name, "error": str(e)}

    # Compute exact match summary vs vk_fa_on_ub512 and hip_fa_off_ub512
    refs = ["vk_fa_on_ub512", "hip_fa_off_ub512"]
    comparisons = {}
    for ref in refs:
        if ref not in results or "prompts" not in results[ref]:
            continue
        comparisons[ref] = {}
        for name, res in results.items():
            if "prompts" not in res:
                continue
            matches = {}
            for pname, _ in PROMPTS:
                a = results[ref]["prompts"][pname]
                b = res["prompts"][pname]
                matches[pname] = {
                    "content_exact": a["content"] == b["content"],
                    "reasoning_exact": a["reasoning_content"] == b["reasoning_content"],
                }
            comparisons[ref][name] = matches

    payload = {"results": results, "comparisons": comparisons}
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2))
    print(f"\nWrote {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
