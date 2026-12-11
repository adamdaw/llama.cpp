#!/usr/bin/env python3
"""Matched HTTP benchmark against a separately started ephemeral A/B server."""

import argparse
import concurrent.futures
import json
import time
import urllib.request

URL = "http://127.0.0.1:8795/v1/chat/completions"

PARA = (
    "In modern mixture-of-experts transformer architectures, routing sparsity decouples total "
    "parameter capacity from per-token floating-point operations, shifting inference bottlenecks "
    "from compute-bound dense matrix multiplications toward memory-bandwidth-bound irregular expert "
    "weight fetches and GPU kernel launch overheads. On unified-memory integrated GPUs with wide "
    "LPDDR5X buses and large last-level caches, batching multiple speculative verification tokens "
    "alongside concurrent request slots changes arithmetic intensity dramatically across layers. "
)


def make_prompt(tag: str, approx_tokens: int) -> str:
    # ~72 tokens per PARA; repeat to hit target token count with unique prefix to prevent KV cache reuse
    reps = max(1, approx_tokens // 72)
    body = "\n".join(f"[{tag}-{i}] {PARA}" for i in range(reps))
    return (
        f"Benchmark run {tag}. Read the technical notes below and write a concise 3-bullet summary "
        f"of the hardware bottlenecks mentioned.\n\n{body}"
    )


def send_req(
    tag: str, approx_prompt_toks: int, max_tokens: int, thinking: bool = False
):
    payload = {
        "model": "qwen38-flash-next",
        "messages": [{"role": "user", "content": make_prompt(tag, approx_prompt_toks)}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "cache_prompt": False,
        "chat_template_kwargs": {"enable_thinking": thinking},
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        URL, data=data, headers={"Content-Type": "application/json"}
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as resp:
        res = json.loads(resp.read().decode("utf-8"))
    wall = time.perf_counter() - t0
    timings = res.get("timings", {})
    msg = res["choices"][0]["message"].get("content", "") or ""
    return {
        "wall": wall,
        "prompt_n": timings.get("prompt_n", 0),
        "prompt_ms": timings.get("prompt_ms", 0.0),
        "prompt_tps": timings.get("prompt_per_second", 0.0),
        "pred_n": timings.get("predicted_n", 0),
        "pred_ms": timings.get("predicted_ms", 0.0),
        "pred_tps": timings.get("predicted_per_second", 0.0),
        "draft_n": timings.get("draft_n", 0),
        "draft_acc": timings.get("draft_n_accepted", 0),
        "sample": msg.replace("\n", " ")[:110],
    }


def main():
    global URL
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label", nargs="?", default="RUN")
    parser.add_argument(
        "--url",
        default="http://127.0.0.1:8795",
        help="Ephemeral server base URL (default: %(default)s)",
    )
    args = parser.parse_args()
    URL = args.url.rstrip("/") + "/v1/chat/completions"
    label = args.label
    print(f"Target: {URL}", flush=True)
    nonce = str(int(time.time()))[-5:]
    print(
        f"=== Ephemeral Qwen3.8-Flash-Next Benchmark: {label} (nonce={nonce}) ===",
        flush=True,
    )

    # Warmup (small)
    w = send_req(f"{nonce}-warm", 128, 24)
    print(
        f"[warmup] pp={w['prompt_n']}t @ {w['prompt_tps']:.1f} t/s | tg={w['pred_n']}t @ {w['pred_tps']:.1f} t/s",
        flush=True,
    )

    # Test A: Cold ~2048-tok prefill + 160-tok single-stream decode (3 runs)
    print(
        "\n--- Test A: Single-stream cold ~2048-tok prefill + ~160-tok MTP decode (3 runs) ---",
        flush=True,
    )
    a_pp, a_tg, a_acc = [], [], []
    for i in range(3):
        r = send_req(f"{nonce}-A{i}", 2048, 160)
        acc = (100.0 * r["draft_acc"] / r["draft_n"]) if r["draft_n"] else 0.0
        a_pp.append(r["prompt_tps"])
        a_tg.append(r["pred_tps"])
        a_acc.append(acc)
        print(
            f"  run {i + 1}: pp={r['prompt_n']:4d}t ({r['prompt_ms']:7.1f} ms, {r['prompt_tps']:6.1f} t/s) | "
            f"tg={r['pred_n']:3d}t ({r['pred_ms']:7.1f} ms, {r['pred_tps']:5.1f} t/s, MTP acc={acc:.0f}%)",
            flush=True,
        )
        if i == 0:
            print(f"  sample: {r['sample']}", flush=True)
    print(
        f"  => AVG: pp2048 = {sum(a_pp) / len(a_pp):.1f} t/s | tg160 = {sum(a_tg) / len(a_tg):.1f} t/s (MTP acc {sum(a_acc) / len(a_acc):.0f}%)",
        flush=True,
    )

    # Test B: Cold ~4096-tok prefill (2 runs, 2 full -ub 2048 chunks)
    print("\n--- Test B: Single-stream cold ~4096-tok prefill (2 runs) ---", flush=True)
    b_pp = []
    for i in range(2):
        r = send_req(f"{nonce}-B{i}", 4096, 32)
        b_pp.append(r["prompt_tps"])
        print(
            f"  run {i + 1}: pp={r['prompt_n']:4d}t ({r['prompt_ms']:7.1f} ms, {r['prompt_tps']:6.1f} t/s) | "
            f"tg={r['pred_n']:2d}t ({r['pred_tps']:5.1f} t/s)",
            flush=True,
        )
    print(f"  => AVG: pp4096 = {sum(b_pp) / len(b_pp):.1f} t/s", flush=True)

    # Test C: 4-way concurrent requests (--parallel 4, ~512-tok cold prefill + 128-tok decode each)
    print(
        "\n--- Test C: 4-way Parallel (--parallel 4) cold ~512-tok pp + 128-tok MTP decode (2 rounds) ---",
        flush=True,
    )
    c_agg_pp, c_agg_tg, c_wall = [], [], []
    for rd in range(2):
        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            futs = [
                ex.submit(send_req, f"{nonce}-C{rd}-{k}", 512, 128) for k in range(4)
            ]
            outs = [f.result() for f in futs]
        wall = time.perf_counter() - t0
        tot_pp = sum(x["prompt_n"] for x in outs)
        tot_tg = sum(x["pred_n"] for x in outs)
        avg_pp_tps = sum(x["prompt_tps"] for x in outs) / 4
        avg_tg_tps = sum(x["pred_tps"] for x in outs) / 4
        agg_tg_wall = tot_tg / wall
        c_agg_pp.append(avg_pp_tps)
        c_agg_tg.append(avg_tg_tps * 4)
        c_wall.append(wall)
        print(
            f"  round {rd + 1}: wall={wall:.2f}s | tot_pp={tot_pp}t (per-slot avg {avg_pp_tps:.1f} t/s) | "
            f"tot_tg={tot_tg}t (per-slot avg {avg_tg_tps:.1f} t/s, sum {avg_tg_tps * 4:.1f} t/s, end-to-end {agg_tg_wall:.1f} tg/s)",
            flush=True,
        )
    print(
        f"  => AVG: wall={sum(c_wall) / len(c_wall):.2f}s | per-slot pp={sum(c_agg_pp) / len(c_agg_pp):.1f} t/s | 4-slot sum tg={sum(c_agg_tg) / len(c_agg_tg):.1f} t/s",
        flush=True,
    )


if __name__ == "__main__":
    main()
