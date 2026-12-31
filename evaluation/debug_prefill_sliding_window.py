"""
Debug: is MedGemma's long-prompt prefill slow because of Gemma 3's sliding-window attention under SDPA?

In transformers' SDPA path, a sliding-window layer gets an explicit attention mask once the prompt is
>= sliding_window (1024) tokens (masking_utils._ignore_causal_mask_sdpa), and PyTorch's flash kernel cannot
take an explicit mask. Test: the same model, the same prompts, prefill timed twice in a paired, random order:
    as_configured : sliding_window = 1024 (as in the latency run)
    no_window_mask: sliding_window set above any prompt length, so the mask is skipped (is_causal, flash
                    kernel). The sliding layers then attend to the whole prompt: outputs can change, the
                    attention work does not shrink, so any speed-up is from the kernel, not from less work.
Qwen2.5-3B / 7B prefill on their own full prompts (same queries) is timed as a same-GPU reference.
A torch profiler summary of the CUDA kernels of one long prefill is saved per variant.

Prompts: the BioASQ queries of the latency run (same sample: n=200, seed 42), full and MedCPT-FT top-3.
Prefill timed as in measure_latency.py (CUDA events around one forward pass with logits_to_keep=1 + argmax).

    python debug_prefill_sliding_window.py --out result/latency/debug_sliding_window
"""
import sys
import json
import random
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.profiler import profile, ProfilerActivity

EVAL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EVAL_DIR))
from measure_latency import (main_run_prompts, sample_ids, environment, gpu_state, load_genLM,   # noqa: E402
                             SHORT_TO_NAME, GENERATORS, load_sources)

DATASET = "BioASQ-training14b"
BIG_WINDOW = 1 << 20


def set_window(model, window):
    """Sliding window of every Gemma 3 config and sliding attention module (read at each forward)."""
    n_cfg, n_mod = 0, 0
    for m in model.modules():
        cfg = getattr(m, "config", None)
        if cfg is not None and getattr(cfg, "sliding_window", None) is not None and hasattr(cfg, "layer_types"):
            cfg.sliding_window = window
            n_cfg += 1
        if getattr(m, "is_sliding", False) and hasattr(m, "sliding_window"):
            m.sliding_window = window
            n_mod += 1
    tc = model.config.get_text_config()
    tc.sliding_window = window
    return n_cfg, n_mod


@torch.no_grad()
def prefill(model, ids):
    torch.cuda.synchronize()
    start, first = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    out = model(input_ids=ids, use_cache=True, logits_to_keep=1)
    nxt = out.logits[:, -1].argmax(-1)
    first.record()
    torch.cuda.synchronize()
    return start.elapsed_time(first), int(nxt.item())


def kernel_summary(model, ids, top=15):
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        prefill(model, ids)
    rows = []
    for e in prof.key_averages():
        t = getattr(e, "self_device_time_total", None)
        if t is None:
            t = getattr(e, "self_cuda_time_total", 0)
        if t > 0:
            rows.append({"kernel": e.key, "self_cuda_ms": t / 1000, "calls": e.count})
    rows.sort(key=lambda r: -r["self_cuda_ms"])
    total = sum(r["self_cuda_ms"] for r in rows)

    def share(*words):
        return sum(r["self_cuda_ms"] for r in rows if any(w in r["kernel"].lower() for w in words))
    return {"prompt_tokens": ids.shape[1], "total_cuda_ms": total,
            "flash_ms": share("flash"), "mem_efficient_ms": share("fmha", "efficient", "cutlassf", "attention_kernel"),
            "softmax_ms": share("softmax"), "top": rows[:top]}


def tokenize(tok, prompt, device):
    return tok(prompt, return_tensors="pt", add_special_tokens=False).input_ids.to(device)


def run_generator(generator, ids_list, src, reps, rng, variants):
    name = SHORT_TO_NAME[generator]
    model, tok = load_genLM(name, torch_dtype=getattr(torch, GENERATORS[name]["dtype"]))
    attn = getattr(model.config, "_attn_implementation", None)
    prompts = main_run_prompts(src, DATASET, generator)
    items = [(q, cond, k, tokenize(tok, prompts[(cond, k)][q][0], model.device))
             for q in ids_list for cond, k in [("full", 0), ("MedCPT-FT", 3)]]
    print(f"[{generator}] attn={attn}, {len(items)} prompts", flush=True)

    orig = getattr(model.config.get_text_config(), "sliding_window", None)
    if variants != ["as_configured"]:
        print(f"[{generator}] sliding_window={orig}; set_window touches (configs, modules) = "
              f"{set_window(model, orig)}", flush=True)

    def use(variant):
        if variant == "no_window_mask":
            set_window(model, BIG_WINDOW)
        elif len(variants) > 1:
            set_window(model, orig)

    # warm-up: short and long prompts, every variant
    by_len = sorted(items, key=lambda it: it[3].shape[1])
    for v in variants:
        use(v)
        for it in by_len[:3] + by_len[-3:]:
            prefill(model, it[3])

    profiles = {}
    long_items = [it for it in by_len if it[2] == 0 and 2500 <= it[3].shape[1] <= 4000] or by_len[-1:]
    for v in variants:
        use(v)
        profiles[v] = kernel_summary(model, long_items[0][3])
        print(f"[{generator}] {v}: kernels of one {profiles[v]['prompt_tokens']}-token prefill: "
              f"total {profiles[v]['total_cuda_ms']:.1f} ms, flash {profiles[v]['flash_ms']:.1f}, "
              f"mem-efficient {profiles[v]['mem_efficient_ms']:.1f}, softmax {profiles[v]['softmax_ms']:.1f}", flush=True)
        for r in profiles[v]["top"][:6]:
            print(f"      {r['self_cuda_ms']:8.2f} ms  x{r['calls']:<4d} {r['kernel'][:110]}", flush=True)

    rows = []
    for rep in range(reps):
        order = items[:]
        rng.shuffle(order)
        for q, cond, k, ids in order:
            vs = variants[:]
            rng.shuffle(vs)
            for v in vs:
                use(v)
                ms, first = prefill(model, ids)
                rows.append({"generator": generator, "query_id": q, "condition": cond, "k": k, "variant": v,
                             "rep": rep, "prompt_tokens": ids.shape[1], "prefill_ms": ms, "first_token": first})
        print(f"[{generator}] rep {rep} done", flush=True)
    use(variants[0])
    meta = {"attn_implementation": attn, "sliding_window": orig, "profiles": profiles}
    del model
    torch.cuda.empty_cache()
    return rows, meta


def summary(rows):
    import pandas as pd
    d = pd.DataFrame(rows).groupby(["generator", "variant", "condition", "query_id"]).agg(
        prefill_ms=("prefill_ms", "median"), prompt_tokens=("prompt_tokens", "first")).reset_index()
    d["bin"] = pd.cut(d["prompt_tokens"], [0, 400, 1024, 2000, 3000, 4000, 6000, 9000])
    print(d.groupby(["generator", "variant", "bin"], observed=True)["prefill_ms"].agg(["count", "mean"]).round(1).to_string())
    print(d.groupby(["generator", "variant", "condition"])["prefill_ms"].mean().round(1).to_string(), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="result/latency/debug_sliding_window")
    p.add_argument("--n-queries", type=int, default=200)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--references", nargs="*", default=["Qwen2.5-3B", "Qwen2.5-7B"])
    args = p.parse_args()

    out = (EVAL_DIR / args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    np.random.seed(args.seed)
    ids, _ = sample_ids(DATASET, args.n_queries, args.seed)
    src = load_sources()
    meta = {**environment(), "gpu_before": gpu_state(), "dataset": DATASET, "n_queries": len(ids),
            "reps": args.reps, "seed": args.seed, "big_window": BIG_WINDOW, "generators": {}}
    rows = []
    for g, variants in [("MedGemma-4B", ["as_configured", "no_window_mask"])] + \
                       [(r, ["as_configured"]) for r in args.references]:
        r, m = run_generator(g, ids, src, args.reps, rng, variants)
        rows += r
        meta["generators"][g] = m
        with open(out / "prefill.json", "w", encoding="utf-8") as f:
            json.dump({"metadata": {**meta, "gpu_after": gpu_state()}, "rows": rows}, f, indent=1)
        print(f"-> {out / 'prefill.json'} ({len(rows)} rows)", flush=True)
    summary(rows)


if __name__ == "__main__":
    main()
