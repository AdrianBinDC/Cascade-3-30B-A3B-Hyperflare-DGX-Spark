#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Engine-agnostic OpenAI-compatible benchmark with correctness, memory, and C=1..8 concurrency gates.

Pure Python 3 standard library. Works against llama.cpp, SGLang, or vLLM.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import statistics
import sys
import time
import urllib.error
import urllib.request
from typing import Any


CONCURRENCY_PROMPTS = [
    "Implement an LRU cache in Python with get and put in O(1) time using collections.OrderedDict. Include type hints.",
    "Write a Python async worker pool with a bounded queue, graceful shutdown, and per-task timeout handling.",
    "Write a Rust function that parses key=value lines in [section] blocks into nested HashMaps without external crates.",
    "Write a SQL query using window functions to compute a 7-day rolling average and rank top 3 items per category.",
    "Implement binary search for first and last occurrence of a target in a sorted list in Python, with edge-case tests.",
    "Write a Bash script that rotates log files older than 7 days, compresses them with gzip, and keeps the 5 newest archives.",
    "Write a TypeScript generic retry helper with exponential backoff, jitter, and AbortSignal cancellation.",
    "Write a C function that reverses a singly linked list in-place and checks for a cycle using Floyd's algorithm.",
]


def log_stage(msg: str) -> None:
    print(f"[bench] {msg}", flush=True)


def read_mem_avail_gib() -> float:
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    kb = int(line.split()[1])
                    return kb / (1024.0 * 1024.0)
    except OSError:
        pass
    return -1.0


def fetch_json(url: str, timeout: int = 30) -> dict[str, Any]:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def post_json(url: str, payload: dict[str, Any], timeout: int = 180) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def scrape_metrics(base_url: str, timeout: int = 10) -> dict[str, float]:
    out: dict[str, float] = {}
    try:
        with urllib.request.urlopen(f"{base_url}/metrics", timeout=timeout) as resp:
            text = resp.read().decode("utf-8", errors="replace")
    except Exception:
        return out
    patterns = (
        "llamacpp:prompt_tokens_total",
        "llamacpp:tokens_predicted_total",
        "llamacpp:spec_draft_tokens_total",
        "llamacpp:spec_accepted_tokens_total",
        "llamacpp:draft_n_total",
        "llamacpp:draft_n_accepted_total",
        "sglang:num_generation_tokens",
    )
    for line in text.splitlines():
        if line.startswith("#") or " " not in line:
            continue
        k, v = line.rsplit(" ", 1)
        base_k = k.split("{", 1)[0]
        if any(base_k.startswith(p) for p in patterns):
            try:
                out[k] = float(v)
            except ValueError:
                pass
    return out


def stream_chat(
    base_url: str,
    payload: dict[str, Any],
    timeout: int = 180,
) -> dict[str, Any]:
    body = dict(payload)
    body["stream"] = True
    body["stream_options"] = {"include_usage": True}
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
    )

    t0 = time.monotonic()
    ttft: float | None = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    usage: dict[str, Any] = {}
    timings: dict[str, Any] = {}
    chunks = 0

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            datum = line[5:].strip()
            if datum == "[DONE]":
                break
            try:
                obj = json.loads(datum)
            except json.JSONDecodeError:
                continue

            if obj.get("usage"):
                usage = obj["usage"]
            if obj.get("timings"):
                timings = obj["timings"]

            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                c = delta.get("content") or ""
                r = delta.get("reasoning_content") or delta.get("reasoning") or ""
                if (c or r) and ttft is None:
                    ttft = time.monotonic() - t0
                if c:
                    content_parts.append(c)
                    chunks += 1
                if r:
                    reasoning_parts.append(r)
                    chunks += 1

    elapsed = time.monotonic() - t0
    if ttft is None:
        ttft = elapsed

    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    completion_tokens = int(usage.get("completion_tokens") or chunks)
    decode_elapsed = max(elapsed - ttft, 1e-6)
    client_decode_tps = (
        max(completion_tokens - 1, 1) / decode_elapsed if completion_tokens > 0 else 0.0
    )
    server_decode_tps = float(timings.get("predicted_per_second") or 0.0)
    server_prefill_tps = float(timings.get("prompt_per_second") or 0.0)
    client_prefill_tps = prompt_tokens / max(ttft, 1e-6) if prompt_tokens > 0 else 0.0

    return {
        "ttft_ms": ttft * 1000.0,
        "elapsed_s": elapsed,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "client_decode_tps": client_decode_tps,
        "server_decode_tps": server_decode_tps,
        "decode_tps": server_decode_tps if server_decode_tps > 0 else client_decode_tps,
        "client_prefill_tps": client_prefill_tps,
        "server_prefill_tps": server_prefill_tps,
        "prefill_tps": server_prefill_tps if server_prefill_tps > 0 else client_prefill_tps,
        "content": "".join(content_parts),
        "reasoning_len": sum(len(x) for x in reasoning_parts),
        "timings": timings,
    }


def is_repetitive_garbage(text: str) -> bool:
    if len(text) < 80:
        return False
    return bool(re.search(r"(.{4,24})\1{6,}", text))


def run_correctness_gate(base_url: str, model: str, timeout: int) -> dict[str, Any]:
    checks: dict[str, Any] = {}

    # 1) Exact logic check
    r1 = post_json(
        f"{base_url}/v1/chat/completions",
        {
            "model": model,
            "max_tokens": 512,
            "temperature": 0.0,
            "reasoning_effort": "low",
            "messages": [
                {
                    "role": "user",
                    "content": "What is the 10th prime number? Reply with exactly `ANSWER: <number>` on the final line.",
                }
            ],
        },
        timeout=timeout,
    )
    msg1 = r1["choices"][0]["message"]
    content1 = (msg1.get("content") or "").strip()
    checks["logic_prime"] = {
        "passed": bool(content1) and ("29" in content1) and not is_repetitive_garbage(content1),
        "snippet": content1[:200],
    }

    # 2) Tool call check
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the current weather for a city.",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }
    ]
    r2 = post_json(
        f"{base_url}/v1/chat/completions",
        {
            "model": model,
            "max_tokens": 512,
            "temperature": 0.0,
            "reasoning_effort": "low",
            "tools": tools,
            "tool_choice": "auto",
            "messages": [
                {"role": "user", "content": "What is the weather in Atlanta right now?"}
            ],
        },
        timeout=timeout,
    )
    msg2 = r2["choices"][0]["message"]
    tcs = msg2.get("tool_calls") or []
    tc_ok = False
    for tc in tcs:
        fn = tc.get("function") or {}
        if fn.get("name") == "get_weather" and "atlanta" in str(fn.get("arguments", "")).lower():
            tc_ok = True
            break
    checks["tool_call"] = {
        "passed": tc_ok,
        "tool_calls": tcs,
    }

    checks["all_passed"] = all(
        v["passed"] for k, v in checks.items() if isinstance(v, dict)
    )
    return checks


def build_prefill_prompt(approx_tokens: int, needle: str) -> str:
    line = (
        "INFO worker=gb10 status=ok latency_ms=12.4 queue_depth=1 "
        "kv_cache_util=0.23 region=us-east service=inference\n"
    )
    # ~24 tokens per line
    n_lines = max(20, approx_tokens // 24)
    mid = int(n_lines * 0.62)
    lines = [line] * n_lines
    lines[mid] = f"CRITICAL AUDIT_CODE={needle} status=verified owner=bench\n"
    return (
        "Read the following service logs and return only the exact AUDIT_CODE value.\n\n"
        + "".join(lines)
        + "\nWhat is the exact AUDIT_CODE value? Respond with just the code."
    )


def draft_stats(runs: list[dict[str, Any]]) -> dict[str, Any]:
    draft_n = 0
    draft_acc = 0
    for r in runs:
        t = r.get("timings") or {}
        dn = t.get("draft_n")
        da = t.get("draft_n_accepted")
        if isinstance(dn, (int, float)) and isinstance(da, (int, float)):
            draft_n += int(dn)
            draft_acc += int(da)
    pct = round(100.0 * draft_acc / draft_n, 1) if draft_n > 0 else None
    return {
        "draft_n": draft_n,
        "draft_n_accepted": draft_acc,
        "draft_accept_pct": pct,
    }


def run_concurrency_level(
    base_url: str,
    model: str,
    c: int,
    max_tokens: int,
    timeout: int,
) -> dict[str, Any]:
    prompts = [CONCURRENCY_PROMPTS[i % len(CONCURRENCY_PROMPTS)] for i in range(c)]
    results: list[dict[str, Any]] = []
    errors: list[str] = []

    def worker(prompt: str) -> dict[str, Any]:
        return stream_chat(
            base_url,
            {
                "model": model,
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "reasoning_effort": "low",
                "messages": [{"role": "user", "content": prompt}],
            },
            timeout=timeout,
        )

    t0 = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=c) as ex:
        futures = [ex.submit(worker, p) for p in prompts]
        for fut in concurrent.futures.as_completed(futures):
            try:
                results.append(fut.result())
            except Exception as e:
                errors.append(f"{type(e).__name__}: {e}")
    wall_s = time.monotonic() - t0

    total_output_tokens = sum(r["completion_tokens"] for r in results)
    total_output_tps = total_output_tokens / max(wall_s, 1e-6)
    per_req_tps = statistics.median(r["decode_tps"] for r in results) if results else 0.0
    ttft_med = statistics.median(r["ttft_ms"] for r in results) if results else 0.0
    dstats = draft_stats(results)

    return {
        "concurrency": c,
        "wall_s": round(wall_s, 2),
        "ok": len(results),
        "errors": len(errors),
        "error_samples": errors[:3],
        "total_output_tokens": total_output_tokens,
        "total_output_tps": round(total_output_tps, 2),
        "per_req_output_tps_median": round(per_req_tps, 2),
        "ttft_ms_median": round(ttft_med, 1),
        "draft_n": dstats["draft_n"],
        "draft_n_accepted": dstats["draft_n_accepted"],
        "draft_accept_pct": dstats["draft_accept_pct"],
    }


def parse_concurrency_levels(raw: str) -> list[int]:
    levels = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        val = int(part)
        if val < 1:
            raise ValueError(f"Invalid concurrency level: {val}")
        levels.append(val)
    return levels


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark an OpenAI-compatible LLM endpoint.")
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="Server base URL")
    parser.add_argument("--model", default="", help="Model id (defaults to /v1/models first entry)")
    parser.add_argument("--mode", choices=["quick", "full"], default="quick")
    parser.add_argument("--prefill-tokens", type=int, default=0, help="Override synthetic prefill length")
    parser.add_argument(
        "--concurrency-levels",
        default="1,2,4,8",
        help="Comma-separated parallel request levels to sweep (default: 1,2,4,8)",
    )
    parser.add_argument("--timeout", type=int, default=180, help="Per-request timeout in seconds")
    parser.add_argument("--out", default="", help="Write full JSON results to this path")
    args = parser.parse_args()

    try:
        conc_levels = parse_concurrency_levels(args.concurrency_levels)
    except ValueError as e:
        print(f"[error] {e}", file=sys.stderr)
        return 1

    base_url = args.url.rstrip("/")
    model = args.model
    if not model:
        try:
            models = fetch_json(f"{base_url}/v1/models", timeout=15)
            model = models["data"][0]["id"]
        except Exception as e:
            print(f"[error] Failed to query {base_url}/v1/models: {e}", file=sys.stderr)
            return 1

    prefill_tokens = args.prefill_tokens or (4096 if args.mode == "quick" else 16384)
    c1_max_tokens = 384 if args.mode == "quick" else 512
    conc_max_tokens = 256 if args.mode == "quick" else 512

    mem_before = read_mem_avail_gib()
    mem_samples = [mem_before] if mem_before >= 0 else []

    # Step A: warmup
    try:
        post_json(
            f"{base_url}/v1/chat/completions",
            {
                "model": model,
                "max_tokens": 32,
                "temperature": 0.0,
                "reasoning_effort": "low",
                "messages": [{"role": "user", "content": "Say ok."}],
            },
            timeout=args.timeout,
        )
    except Exception as e:
        print(f"[error] Warmup request failed: {e}", file=sys.stderr)
        return 1
    log_stage("warmup ok")

    # Step B: correctness gate
    try:
        gate_checks = run_correctness_gate(base_url, model, args.timeout)
    except Exception as e:
        gate_checks = {"all_passed": False, "error": str(e)}
    mem_samples.append(read_mem_avail_gib())
    logic_ok = bool((gate_checks.get("logic_prime") or {}).get("passed", False))
    tool_ok = bool((gate_checks.get("tool_call") or {}).get("passed", False))
    log_stage(
        f"gate={'PASS' if gate_checks.get('all_passed') else 'FAIL'} "
        f"(logic={'PASS' if logic_ok else 'FAIL'} tool_call={'PASS' if tool_ok else 'FAIL'})"
    )

    # Step C: C1 code & prose decode baseline
    code_prompts = [
        "Implement an LRU cache in Python with get and put in O(1) time using collections.OrderedDict. Include type hints and brief docstrings.",
    ]
    if args.mode == "full":
        code_prompts.extend([
            "Write a clean Python async worker pool with bounded queue, graceful shutdown, and per-task timeout handling.",
            "Write a Rust function that parses a simplified INI file into nested HashMaps without external crates.",
        ])

    prose_prompts = [
        "Compare roofline memory-bandwidth-bound vs compute-bound LLM decoding on unified-memory architectures. Explain how speculative decoding shifts the operating point."
    ]
    if args.mode == "full":
        prose_prompts.append(
            "Explain the trade-offs between FP8, INT4, and BF16 KV cache quantization for long-context attention with a sliding-window hybrid architecture."
        )

    code_runs = []
    for p in code_prompts:
        res = stream_chat(
            base_url,
            {
                "model": model,
                "max_tokens": c1_max_tokens,
                "temperature": 0.0,
                "reasoning_effort": "low",
                "messages": [{"role": "user", "content": p}],
            },
            timeout=args.timeout,
        )
        code_runs.append(res)
        mem_samples.append(read_mem_avail_gib())

    prose_runs = []
    for p in prose_prompts:
        res = stream_chat(
            base_url,
            {
                "model": model,
                "max_tokens": c1_max_tokens,
                "temperature": 0.0,
                "reasoning_effort": "medium",
                "messages": [{"role": "user", "content": p}],
            },
            timeout=args.timeout,
        )
        prose_runs.append(res)
        mem_samples.append(read_mem_avail_gib())

    c1_code_preview = statistics.mean(r["decode_tps"] for r in code_runs)
    c1_prose_preview = statistics.mean(r["decode_tps"] for r in prose_runs)
    code_ds = draft_stats(code_runs)
    prose_ds = draft_stats(prose_runs)
    acc_note = ""
    if code_ds["draft_accept_pct"] is not None or prose_ds["draft_accept_pct"] is not None:
        ca = f"{code_ds['draft_accept_pct']:.1f}%" if code_ds["draft_accept_pct"] is not None else "—"
        pa = f"{prose_ds['draft_accept_pct']:.1f}%" if prose_ds["draft_accept_pct"] is not None else "—"
        acc_note = f" (draft_acc code={ca} prose={pa})"
    log_stage(f"c1 code={c1_code_preview:.1f} t/s prose={c1_prose_preview:.1f} t/s{acc_note}")

    # Step D: Concurrency sweep (C=1, 2, 4, 8)
    concurrency_sweep: list[dict[str, Any]] = []
    for c in conc_levels:
        level_res = run_concurrency_level(base_url, model, c, conc_max_tokens, args.timeout)
        concurrency_sweep.append(level_res)
        mem_now = read_mem_avail_gib()
        mem_samples.append(mem_now)
        c_acc = (
            f" acc={level_res['draft_accept_pct']:.1f}%"
            if level_res.get("draft_accept_pct") is not None
            else ""
        )
        log_stage(
            f"C{c} out={level_res['total_output_tps']:.1f} t/s "
            f"(per_req={level_res['per_req_output_tps_median']:.1f}){c_acc} "
            f"ttft={level_res['ttft_ms_median']:.0f}ms "
            f"wall={level_res['wall_s']:.1f}s err={level_res['errors']} mem={mem_now:.1f}GiB"
        )

    total_conc_errors = sum(r["errors"] for r in concurrency_sweep)
    by_c = {r["concurrency"]: r for r in concurrency_sweep}

    ok_levels = [r for r in concurrency_sweep if r["errors"] == 0 and r["ok"] == r["concurrency"]]
    if ok_levels:
        peak_row = max(ok_levels, key=lambda r: r["total_output_tps"])
        peak_output_tps = peak_row["total_output_tps"]
        peak_output_c = peak_row["concurrency"]
    else:
        peak_output_tps = 0.0
        peak_output_c = 0

    # Step E: Synthetic prefill + needle retrieval
    needle = "GLIMMER-SPARK-7491"
    prefill_res = stream_chat(
        base_url,
        {
            "model": model,
            "max_tokens": 128,
            "temperature": 0.0,
            "reasoning_effort": "low",
            "messages": [{"role": "user", "content": build_prefill_prompt(prefill_tokens, needle)}],
        },
        timeout=args.timeout,
    )
    needle_passed = needle in prefill_res["content"]
    mem_samples.append(read_mem_avail_gib())
    log_stage(
        f"prefill={prefill_res['prefill_tps']:.1f} t/s (~{prefill_tokens}t) "
        f"needle={'PASS' if needle_passed else 'FAIL'}"
    )

    metrics = scrape_metrics(base_url)

    valid_mem = [m for m in mem_samples if m >= 0]
    mem_min = min(valid_mem) if valid_mem else -1.0

    c1_code_tps = statistics.mean(r["decode_tps"] for r in code_runs)
    c1_prose_tps = statistics.mean(r["decode_tps"] for r in prose_runs)
    c1_decode_tps = (c1_code_tps + c1_prose_tps) / 2.0
    ttft_values = [r["ttft_ms"] for r in (code_runs + prose_runs)]
    ttft_ms_median = statistics.median(ttft_values)
    prefill_tps = prefill_res["prefill_tps"]
    gate_passed = bool(gate_checks.get("all_passed", False)) and total_conc_errors == 0

    # Compact draft-acceptance summary (llama.cpp speculative decoding)
    total_dn = sum(r.get("draft_n", 0) for r in concurrency_sweep)
    total_da = sum(r.get("draft_n_accepted", 0) for r in concurrency_sweep)
    overall_draft_acc_pct = round(100.0 * total_da / total_dn, 1) if total_dn > 0 else code_ds["draft_accept_pct"]

    # Compact timings summary (llama.cpp specific if returned)
    llama_timings: dict[str, Any] = {}
    last_t = code_runs[-1].get("timings") or {}
    for k in ("draft_n", "draft_n_accepted", "predicted_per_second", "prompt_per_second"):
        if k in last_t:
            llama_timings[k] = last_t[k]

    summary = {
        "model": model,
        "url": base_url,
        "mode": args.mode,
        "prefill_tokens_target": prefill_tokens,
        "concurrency_levels": conc_levels,
        "gate_passed": gate_passed,
        "concurrency_errors": total_conc_errors,
        "needle_passed": needle_passed,
        "c1_output_tps": by_c[1]["total_output_tps"] if 1 in by_c else None,
        "c2_output_tps": by_c[2]["total_output_tps"] if 2 in by_c else None,
        "c4_output_tps": by_c[4]["total_output_tps"] if 4 in by_c else None,
        "c8_output_tps": by_c[8]["total_output_tps"] if 8 in by_c else None,
        "c1_per_req_tps": by_c[1]["per_req_output_tps_median"] if 1 in by_c else None,
        "c8_per_req_tps": by_c[8]["per_req_output_tps_median"] if 8 in by_c else None,
        "code_draft_accept_pct": code_ds["draft_accept_pct"],
        "prose_draft_accept_pct": prose_ds["draft_accept_pct"],
        "c1_draft_accept_pct": by_c[1]["draft_accept_pct"] if 1 in by_c else None,
        "c8_draft_accept_pct": by_c[8]["draft_accept_pct"] if 8 in by_c else None,
        "draft_accept_pct": overall_draft_acc_pct,
        "peak_output_tps": round(peak_output_tps, 2),
        "peak_output_concurrency": peak_output_c,
        "c1_code_tps": round(c1_code_tps, 2),
        "c1_prose_tps": round(c1_prose_tps, 2),
        "c1_decode_tps": round(c1_decode_tps, 2),
        "prefill_tps": round(prefill_tps, 2),
        "ttft_ms_median": round(ttft_ms_median, 1),
        "mem_avail_before_gib": round(mem_before, 2),
        "mem_avail_min_gib": round(mem_min, 2),
        "llama_timings": llama_timings,
    }

    report = {
        "summary": summary,
        "gate_checks": gate_checks,
        "concurrency_sweep": concurrency_sweep,
        "code_runs": [
            {k: v for k, v in r.items() if k != "content"} for r in code_runs
        ],
        "prose_runs": [
            {k: v for k, v in r.items() if k != "content"} for r in prose_runs
        ],
        "prefill_run": {k: v for k, v in prefill_res.items() if k != "content"},
        "prefill_needle_passed": needle_passed,
        "metrics_snapshot": metrics,
    }

    print("── Benchmark Summary ──")
    print(f"  mode:          {args.mode}  (model: {model})")
    print(f"  gate_passed:   {summary['gate_passed']}  (conc_errors: {total_conc_errors}, needle: {needle_passed})")
    print(f"  peak_output:   {summary['peak_output_tps']:.2f} tok/s  (at C={peak_output_c})")
    print(f"  c1_code_tps:   {summary['c1_code_tps']:.2f} tok/s")
    print(f"  c1_prose_tps:  {summary['c1_prose_tps']:.2f} tok/s")
    print(f"  prefill_tps:   {summary['prefill_tps']:.2f} tok/s  (target ~{prefill_tokens} tok)")
    print(f"  ttft_median:   {summary['ttft_ms_median']:.1f} ms")
    print(f"  mem_avail_min: {summary['mem_avail_min_gib']:.2f} GiB")
    if llama_timings:
        print(f"  llama_timings: {llama_timings}")
    print("── Concurrency Sweep (coding output tok/s) ──")
    print("  C   | Total Out (t/s) | Per-Req Med (t/s) | Draft Acc% | TTFT Med (ms) | Wall (s) | Err")
    for r in concurrency_sweep:
        da = f"{r['draft_accept_pct']:>9.1f}%" if r.get("draft_accept_pct") is not None else "         —"
        print(
            f"  {r['concurrency']:<3d} | {r['total_output_tps']:>15.2f} | "
            f"{r['per_req_output_tps_median']:>17.2f} | {da} | {r['ttft_ms_median']:>13.1f} | "
            f"{r['wall_s']:>8.2f} | {r['errors']}"
        )

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"  saved report:  {args.out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
