"""
Latency measurement of the RAG pipeline: compression (reranker) cost vs generation cost.

Design (see the thesis methods; agreed Dec 10 2026):
  - one GPU type for everything (A100), batch size 1 (latency of a single request)
  - a fixed random sample of N queries per dataset (same sample for every generator / reranker)
  - generation: the EXACT prompts of the main runs (read from their result files), for the
    conditions none, full and MedCPT-FT (B1) top-k, k = 1, 2, 3, 5. B0 and the other rerankers
    give prompts of the same length (same k, sentences of similar length), random / gold too.
  - per query, the conditions run in a random order (paired design; drift over time - clocks,
    temperature, other jobs on the node - hits every condition alike), repeated R times
  - warm-up passes (short and long prompts) before measuring, per model
  - timing: torch.cuda.synchronize() + CUDA events (GPU timeline) for prefill and decode,
    time.perf_counter() for the end-to-end wall time; peak GPU memory per request
  - a small manual greedy loop instead of model.generate(), to split:
        prefill  (time to first token, TTFT): one forward pass over the whole prompt
        decode   : the remaining tokens, one forward pass each (TPOT = decode / steps)
    Same algorithm as the main runs (greedy, repetition penalty 1.0, stop on end-of-turn);
    each output is compared with the main run's answer (same_as_main).
  - compression: every reranker scores all candidate sentences of the query (inference.rerank,
    batch 16 pairs as in the pipeline), timed per query, R repetitions, after warm-up

Output: result/latency/<run name>/
    generation_<generator>_<dataset>.json   rows: one per (query, condition, repetition)
    reranker_<reranker>_<dataset>.json      rows: one per (query, repetition)
    each with metadata: node, GPU, clocks / temperature / power before and after, library versions
Files already written are skipped, so a job that hits the time limit can simply be resubmitted.

Run from evaluation/ on a GPU node:
    python measure_latency.py --run-name a100_n200
    python measure_latency.py --run-name debug --n-queries 5 --reps 1 --check-generate 3
"""
import sys
import json
import time
import socket
import random
import argparse
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import transformers

EVAL_DIR = Path(__file__).resolve().parent
REPO_DIR = EVAL_DIR.parent
RESULT_DIR = EVAL_DIR / "result"
sys.path.insert(0, str(REPO_DIR))
sys.path.insert(0, str(RESULT_DIR / "analysis"))

from models.load_reranker import load_genLM, load_reranker   # noqa: E402
from models.generators import SHORT_TO_NAME, GENERATORS       # noqa: E402
from inference.rerank import rerank                           # noqa: E402
from load_results import load_sources, RERANKER_SHORT         # noqa: E402

DATASETS = {
    "BioASQ-training14b": "test_pool.json",
    "PubMedQA_Oracle": "pubmedqa_oracle_pool_fixed.json",
    "PubMedQA_RAG": "../data/PubMedQA/pubmedqa_rag_pool_fixed.json",
}
GEN_CONDITIONS = [("none", 0), ("full", 0), ("MedCPT-FT", 1), ("MedCPT-FT", 2), ("MedCPT-FT", 3), ("MedCPT-FT", 5)]
RERANKERS = {short: name for name, short in RERANKER_SHORT.items()}   # short -> model path / HF id
DEFAULT_GENERATORS = ["MedGemma-4B", "Qwen2.5-3B", "Qwen2.5-7B"]


# ----------------------------------------------------------------------------- environment

def gpu_state():
    """Name, SM clock (current / max), temperature, power of the job's GPU."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,clocks.sm,clocks.max.sm,temperature.gpu,power.draw",
             "--format=csv,noheader"], capture_output=True, text=True, timeout=30).stdout.strip()
        return out.splitlines()[0] if out else None
    except Exception as e:  # never fail a measurement because of nvidia-smi
        return f"nvidia-smi failed: {e}"


def environment():
    return {
        "node": socket.gethostname(),
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__, "transformers": transformers.__version__,
        "cuda": torch.version.cuda,
    }


def write(path, rows, meta):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"metadata": meta, "rows": rows}, f, indent=1)
    print(f"-> {path.relative_to(RESULT_DIR)}  ({len(rows)} rows)", flush=True)


# ----------------------------------------------------------------------------- inputs

def sample_ids(dataset, n, seed):
    """Fixed random sample of query ids (sorted pool ids, numpy Generator with the given seed)."""
    with open(EVAL_DIR / DATASETS[dataset], encoding="utf-8") as f:
        pool = json.load(f)
    ids = sorted(e["id"] for e in pool)
    rng = np.random.default_rng(seed)
    chosen = set(rng.choice(len(ids), size=min(n, len(ids)), replace=False).tolist())
    keep = [ids[i] for i in sorted(chosen)]
    by_id = {e["id"]: e for e in pool}
    return keep, by_id


def main_run_prompts(src, dataset, generator):
    """{(condition, k): {query id: (prompt, generated answer)}} from the main generation runs."""
    out = {}
    for cond, k in GEN_CONDITIONS:
        row = src[(src["kind"] == "generation") & (src["status"] == "loaded") & (src["dataset"] == dataset)
                  & (src["generator"] == generator) & (src["condition"] == cond) & (src["k"] == k)]
        if len(row) != 1:
            raise ValueError(f"expected 1 main run for {dataset} {generator} {cond} k={k}, found {len(row)}")
        with open(RESULT_DIR / row["path"].iloc[0], encoding="utf-8") as f:
            run = json.load(f)
        out[(cond, k)] = {q["id"]: (q["prompt"], q["generated"]) for q in run["per_query_results"]}
    return out


# ----------------------------------------------------------------------------- generation

def end_token_ids(model, tokenizer):
    eos = model.generation_config.eos_token_id
    eos = eos if isinstance(eos, (list, tuple)) else [eos]
    return {i for i in [tokenizer.pad_token_id, tokenizer.eos_token_id, *eos] if i is not None}


@torch.no_grad()
def timed_generate(model, tokenizer, prompt, end_ids, max_new_tokens):
    """
    Greedy generation of one prompt with timings. Returns a dict:
      prompt_tokens, generated_tokens, prefill_ms (TTFT), decode_ms, tpot_ms, total_ms (wall,
      tokenization and decoding of the text included), peak_mem_mb, text
    """
    device = model.device
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
    torch.cuda.reset_peak_memory_stats()
    ev_start, ev_first, ev_end = (torch.cuda.Event(enable_timing=True) for _ in range(3))

    ev_start.record()
    out = model(input_ids=ids, use_cache=True, logits_to_keep=1)
    nxt = out.logits[:, -1].argmax(-1, keepdim=True)
    ev_first.record()
    tokens = [nxt.item()]                       # .item() waits for the GPU
    past = out.past_key_values
    while len(tokens) < max_new_tokens and tokens[-1] not in end_ids:
        out = model(input_ids=nxt, past_key_values=past, use_cache=True)
        past = out.past_key_values
        nxt = out.logits[:, -1].argmax(-1, keepdim=True)
        tokens.append(nxt.item())
    ev_end.record()
    torch.cuda.synchronize()

    answer = [t for t in tokens if t not in end_ids]
    text = tokenizer.decode(answer, skip_special_tokens=True).strip()
    total_ms = (time.perf_counter() - t0) * 1000
    decode_steps = len(tokens) - 1             # forward passes after the prefill
    decode_ms = ev_first.elapsed_time(ev_end)
    return {
        "prompt_tokens": ids.shape[1],
        "generated_tokens": len(answer),
        "prefill_ms": ev_start.elapsed_time(ev_first),
        "decode_ms": decode_ms,
        "decode_steps": decode_steps,
        "tpot_ms": decode_ms / decode_steps if decode_steps else None,
        "total_ms": total_ms,
        "peak_mem_mb": torch.cuda.max_memory_allocated() / 2**20,
        "text": text,
    }


def check_against_generate(model, tokenizer, prompts, end_ids, max_new_tokens):
    """The manual loop must produce exactly what model.generate() produces (greedy)."""
    ok = 0
    for p in prompts:
        mine = timed_generate(model, tokenizer, p, end_ids, max_new_tokens)["text"]
        ids = tokenizer(p, return_tensors="pt", add_special_tokens=False).to(model.device)
        kwargs = dict(max_new_tokens=max_new_tokens, do_sample=False, repetition_penalty=1.0,
                      pad_token_id=tokenizer.pad_token_id)
        if getattr(model.generation_config, "do_sample", False):
            kwargs.update(temperature=None, top_p=None, top_k=None)
        g = model.generate(**ids, **kwargs)[0, ids["input_ids"].shape[1]:]
        ref = tokenizer.decode([t for t in g.tolist() if t not in end_ids], skip_special_tokens=True).strip()
        ok += mine == ref
        if mine != ref:
            print(f"  [check] DIFF\n    loop    : {mine[:200]!r}\n    generate: {ref[:200]!r}")
    print(f"  [check] manual loop == model.generate(): {ok}/{len(prompts)}", flush=True)
    return ok


def measure_generator(generator, args, samples, src, out_dir, rng):
    todo = [ds for ds in args.datasets if not (out_dir / f"generation_{generator}_{ds}.json").exists()]
    if not todo:
        print(f"[{generator}] all datasets done, skipping")
        return
    name = SHORT_TO_NAME[generator]
    model, tok = load_genLM(name, torch_dtype=getattr(torch, GENERATORS[name]["dtype"]))
    end_ids = end_token_ids(model, tok)
    attn = getattr(model.config, "_attn_implementation", None)

    prompts = {ds: main_run_prompts(src, ds, generator) for ds in todo}

    # warm-up: short and long prompts (allocator growth, kernel selection, CUDA init)
    warm = []
    for ds in todo:
        ids = samples[ds][0]
        warm += [prompts[ds][("none", 0)][ids[0]][0], prompts[ds][("MedCPT-FT", 3)][ids[0]][0]]
        longest = max(ids, key=lambda q: len(prompts[ds][("full", 0)][q][0]))
        warm.append(prompts[ds][("full", 0)][longest][0])
    for _ in range(args.warmup):
        for p in warm:
            timed_generate(model, tok, p, end_ids, args.max_new_tokens)
    print(f"[{generator}] warm-up done ({args.warmup} x {len(warm)} prompts)", flush=True)

    if args.check_generate:
        ds = todo[0]
        check_against_generate(model, tok, [prompts[ds][c][samples[ds][0][0]][0] for c in GEN_CONDITIONS][:args.check_generate],
                               end_ids, args.max_new_tokens)

    for ds in todo:
        gpu_before = gpu_state()
        started = datetime.now().strftime("%Y%m%d_%H%M%S")
        rows = []
        for qi, qid in enumerate(samples[ds][0]):
            for rep in range(args.reps):
                order = list(GEN_CONDITIONS)
                rng.shuffle(order)
                for pos, (cond, k) in enumerate(order):
                    prompt, main_answer = prompts[ds][(cond, k)][qid]
                    r = timed_generate(model, tok, prompt, end_ids, args.max_new_tokens)
                    text = r.pop("text")
                    rows.append({"dataset": ds, "generator": generator, "condition": cond, "k": k,
                                 "query_id": qid, "rep": rep, "order_position": pos, **r,
                                 "same_as_main": text == main_answer.strip()})
            if (qi + 1) % 20 == 0:
                print(f"[{generator}] {ds}: {qi + 1}/{len(samples[ds][0])} queries", flush=True)
        meta = {**environment(), "generator": generator, "model": name, "dtype": GENERATORS[name]["dtype"],
                "attn_implementation": attn, "dataset": ds, "n_queries": len(samples[ds][0]),
                "reps": args.reps, "seed": args.seed, "warmup_rounds": args.warmup,
                "max_new_tokens": args.max_new_tokens, "conditions": GEN_CONDITIONS,
                "gpu_before": gpu_before, "gpu_after": gpu_state(),
                "started": started, "finished": datetime.now().strftime("%Y%m%d_%H%M%S")}
        write(out_dir / f"generation_{generator}_{ds}.json", rows, meta)
    del model
    torch.cuda.empty_cache()


# ----------------------------------------------------------------------------- compression

def measure_reranker(short, args, samples, out_dir):
    todo = [ds for ds in args.datasets if not (out_dir / f"reranker_{short}_{ds}.json").exists()]
    if not todo:
        print(f"[{short}] all datasets done, skipping")
        return
    path = RERANKERS[short]
    model, tok = load_reranker(path)
    for _ in range(args.warmup):
        for ds in todo:
            ids, by_id = samples[ds]
            for q in ids[:3]:
                rerank(by_id[q]["query"], by_id[q]["candidates"], model, tok)
    for ds in todo:
        ids, by_id = samples[ds]
        gpu_before = gpu_state()
        rows = []
        for qid in ids:
            e = by_id[qid]
            for rep in range(args.reps):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                _, meta = rerank(e["query"], e["candidates"], model, tok)   # ends with .cpu(): synchronised
                ms = (time.perf_counter() - t0) * 1000
                rows.append({"dataset": ds, "reranker": short, "query_id": qid, "rep": rep,
                             "rerank_ms": ms, "n_candidates": len(e["candidates"]),
                             "reranker_input_tokens": meta["reranker_input_tokens"]})
        meta = {**environment(), "reranker": short, "model": path, "dataset": ds,
                "n_queries": len(ids), "reps": args.reps, "seed": args.seed, "warmup_rounds": args.warmup,
                "batch_size_pairs": 16, "gpu_before": gpu_before, "gpu_after": gpu_state()}
        write(out_dir / f"reranker_{short}_{ds}.json", rows, meta)
    del model
    torch.cuda.empty_cache()


# ----------------------------------------------------------------------------- main

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-name", required=True, help="output folder result/latency/<run-name>/")
    parser.add_argument("--generators", nargs="+", default=DEFAULT_GENERATORS)
    parser.add_argument("--rerankers", nargs="*", default=list(RERANKERS),
                        help="rerankers to time; give the flag with no value to skip them")
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS))
    parser.add_argument("--n-queries", type=int, default=200)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=2, help="warm-up rounds per model")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--check-generate", type=int, default=0,
                        help="compare the manual loop with model.generate() on N prompts first")
    args = parser.parse_args()

    out_dir = RESULT_DIR / "latency" / args.run_name
    print(environment(), gpu_state(), flush=True)
    samples = {ds: sample_ids(ds, args.n_queries, args.seed) for ds in args.datasets}
    src = load_sources()
    rng = random.Random(args.seed)

    for short in args.rerankers:
        measure_reranker(short, args, samples, out_dir)
    for g in args.generators:
        measure_generator(g, args, samples, src, out_dir, rng)
    print("done", flush=True)


if __name__ == "__main__":
    main()
