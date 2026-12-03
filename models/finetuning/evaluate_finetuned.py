"""
Final, one-time evaluation on the TEST pool: pretrained MedCPT vs. the chosen
finetuned checkpoint(s), with paired per-query significance tests.

Run this only once the search is over and the config is chosen on validation
(stage C), otherwise the test set leaks into model selection.
Run from models/finetuning/ on a GPU node:

    python evaluate_finetuned.py --checkpoints finetuningResult/hp_search/C/<run_s0>/best_model \
                                               finetuningResult/hp_search/C/<run_s1>/best_model ...

With several checkpoints (the seeds of the chosen config), each one is tested
against the pretrained model, and so is their per-query average (the "seed-averaged"
row), which is the number to report as "finetuned".

Tests, on the per-query difference d = finetuned - pretrained:
    - paired bootstrap 95% CI of mean(d)
    - two-sided paired permutation (sign-flip) test of mean(d) = 0
"""
import sys
sys.path.append('../../')

import os
import json
import argparse
from pprint import pp

import numpy as np
from tqdm import tqdm

from inference.rerank import rerank, evaluate_reranker
from models.load_reranker import load_reranker
from models.finetuning.hp_search_config import MODEL_NAME, TEST_POOL_PATH, RESULTS_ROOT, EVAL


def per_query_metrics(model_path, pool, batch_size):
    """Per-query metric dicts, keyed by position in the pool (queries with < 2 candidates skipped,
    as in evaluate_reranker_dataset)."""
    model, tokenizer = load_reranker(model_path_or_name=model_path)
    out = {}
    for i, entry in enumerate(tqdm(pool, desc=f"Scoring {model_path}")):
        if len(entry['candidates']) < 2:
            continue
        ranked, _ = rerank(entry['query'], entry['candidates'], model, tokenizer, batch_size=batch_size)
        out[i] = evaluate_reranker(ranked, threshold=EVAL["val_threshold"], k_values=EVAL["k_values"])
    del model
    return out


def paired_bootstrap_ci(deltas, n_resamples, seed, alpha=0.05):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(deltas), size=(n_resamples, len(deltas)))
    means = deltas[idx].mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_permutation_pvalue(deltas, n_resamples, seed):
    """Two-sided sign-flip test: under H0, each per-query difference is symmetric around 0."""
    rng = np.random.default_rng(seed)
    observed = abs(deltas.mean())
    signs = rng.choice([-1.0, 1.0], size=(n_resamples, len(deltas)))
    null = np.abs((signs * deltas).mean(axis=1))
    return float((np.sum(null >= observed) + 1) / (n_resamples + 1))


def compare(base, finetuned, metrics, n_resamples, seed):
    ids = sorted(base)
    result = {}
    for m in metrics:
        b = np.array([base[i][m] for i in ids])
        f = np.array([finetuned[i][m] for i in ids])
        d = f - b
        lo, hi = paired_bootstrap_ci(d, n_resamples, seed)
        result[m] = {
            "pretrained": float(b.mean()),
            "finetuned": float(f.mean()),
            "delta": float(d.mean()),
            "ci95": [lo, hi],
            "p_value": paired_permutation_pvalue(d, n_resamples, seed),
            "wins": int((d > 0).sum()), "ties": int((d == 0).sum()), "losses": int((d < 0).sum()),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoints", nargs="+", required=True, help="finetuned best_model directories")
    parser.add_argument("--pool", default=TEST_POOL_PATH)
    parser.add_argument("--metrics", nargs="+", default=["NDCG@10", "NDCG@5", "MAP", "MRR"])
    parser.add_argument("--n-resamples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=EVAL["val_batch_size"])
    parser.add_argument("--out", default=os.path.join(RESULTS_ROOT, "test_evaluation.json"))
    args = parser.parse_args()

    with open(args.pool, "r", encoding="utf-8") as f:
        pool = json.load(f)

    base = per_query_metrics(MODEL_NAME, pool, args.batch_size)
    finetuned = {ckpt: per_query_metrics(ckpt, pool, args.batch_size) for ckpt in args.checkpoints}

    report = {"pool": args.pool, "n_queries": len(base), "pretrained": MODEL_NAME, "comparisons": {}}
    for ckpt, scores in finetuned.items():
        report["comparisons"][ckpt] = compare(base, scores, args.metrics, args.n_resamples, args.seed)

    if len(finetuned) > 1:
        # per-query average over seeds: the finetuned recipe, not one lucky seed
        averaged = {
            qid: {m: float(np.mean([finetuned[c][qid][m] for c in finetuned])) for m in args.metrics}
            for qid in base
        }
        report["comparisons"]["seed-averaged"] = compare(base, averaged, args.metrics, args.n_resamples, args.seed)
        report["seed_spread"] = {
            m: {
                "mean": float(np.mean([report["comparisons"][c][m]["finetuned"] for c in finetuned])),
                "std": float(np.std([report["comparisons"][c][m]["finetuned"] for c in finetuned], ddof=1)),
            }
            for m in args.metrics
        }

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    for name, comp in report["comparisons"].items():
        print(f"\n=== {name} ===")
        for m, r in comp.items():
            print(f"{m:>8}: {r['pretrained']:.4f} -> {r['finetuned']:.4f}  "
                  f"Δ={r['delta']:+.4f}  95% CI [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}]  "
                  f"p={r['p_value']:.4f}  W/T/L={r['wins']}/{r['ties']}/{r['losses']}")
    if "seed_spread" in report:
        print("\nAcross seeds:")
        pp(report["seed_spread"])
    print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
