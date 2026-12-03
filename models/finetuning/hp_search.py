"""
Staged hyperparameter search for the reranker finetuning (see hp_search_config.py).

Run from models/finetuning/ (paths are relative, like do_finetuning.py).

Prerequisite: scored_train_pool.json, produced once by build_training_pairs.py.

Usage:
    python hp_search.py --baseline                 # val metrics of the pretrained model (reference)
    python hp_search.py --diagnose                 # pretrained score-gap stats -> choose loss margins
    python hp_search.py --stage A --list           # show the trials of a stage
    python hp_search.py --stage A --trial 3        # run one trial (default: $SLURM_ARRAY_TASK_ID)
    python hp_search.py --stage A --trial 0 --debug   # tiny smoke test, written to *_debug/

Each trial writes finetuningResult/hp_search/<stage>/<run_name>/training_history.json.
Finished trials are skipped when resubmitted (use --force to rerun).
Stages B and C read the results of earlier stages; they refuse to start if
those stages are incomplete, unless --allow-incomplete is given.
"""
import sys
sys.path.append('../../')

import os
import json
import random
import argparse
from pprint import pp

from models.finetuning.hp_search_config import (
    BASE, EVAL, STAGES, SEARCHABLE_KEYS, SEEDS, MARGIN_GRID,
    MODEL_NAME, SCORED_TRAIN_POOL_PATH, VAL_POOL_PATH, RESULTS_ROOT,
    expand_grid, count_trials,
)

DEBUG_N = 20
DEBUG_BUDGET = {"max_steps": 20, "eval_every_steps": 10}


# --------------------------------------------------------------------------- helpers

def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def dump_json(obj, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def results_root(debug: bool) -> str:
    return RESULTS_ROOT + "_debug" if debug else RESULTS_ROOT


def config_key(cfg: dict) -> tuple:
    return tuple(cfg[k] for k in SEARCHABLE_KEYS)


def run_name(trial: dict) -> str:
    name = (
        f"lr{trial['learning_rate']}_m{trial['margin']}_bs{trial['batch_size']}"
        f"_wu{trial['warmup_ratio']}_h{trial['n_hard_negatives']}"
        f"_r{trial['n_random_negatives']}_p{trial['max_positives_per_query']}"
        f"_{trial['budget']['name']}_s{trial['seed']}"
    )
    return name.replace(".", "-")  # same convention as do_finetuning.py


def select_queries(scored_pool: list[dict], fraction: float, subset_seed: int) -> list[dict]:
    """Fixed random subset of training queries (same subset for every proxy run)."""
    if fraction >= 1.0:
        return scored_pool
    rng = random.Random(subset_seed)
    n = max(1, round(len(scored_pool) * fraction))
    idx = sorted(rng.sample(range(len(scored_pool)), n))
    return [scored_pool[i] for i in idx]


def load_stage_results(stage: str, debug: bool = False) -> list[dict]:
    """Finished runs of a stage: list of {'run_name', 'config', 'best_score', ...}."""
    stage_dir = os.path.join(results_root(debug), stage)
    results = []
    if not os.path.isdir(stage_dir):
        return results
    for name in sorted(os.listdir(stage_dir)):
        path = os.path.join(stage_dir, name, "training_history.json")
        if not os.path.exists(path):
            continue
        hist = load_json(path)
        if hist.get("status") != "done":
            continue
        results.append({
            "run_name": name,
            "config": hist["metadata"]["trial_config"],
            "best_score": hist["best_score"],
        })
    return results


def collect_results(stages: list[str], allow_incomplete: bool, debug: bool) -> list[dict]:
    collected = []
    for stage in stages:
        results = load_stage_results(stage, debug)
        expected = count_trials(stage)
        if len(results) < expected and not allow_incomplete:
            raise RuntimeError(
                f"Stage {stage} has {len(results)}/{expected} finished runs. "
                f"Wait for it to finish, or pass --allow-incomplete."
            )
        if not results:
            raise RuntimeError(f"Stage {stage} has no finished runs.")
        collected.extend(results)
    return collected


def resolve_trials(stage: str, allow_incomplete: bool = False, debug: bool = False) -> list[dict]:
    """Full list of trial configs of a stage (configs outer loop, seeds inner loop)."""
    spec = STAGES[stage]
    base = dict(BASE)
    provenance = {}

    if "inherit_best_from" in spec:
        results = collect_results(spec["inherit_best_from"], allow_incomplete, debug)
        best = max(results, key=lambda r: r["best_score"])
        for k in spec["inherit_keys"]:
            base[k] = best["config"][k]
        provenance["inherited_from"] = best["run_name"]
        provenance["inherited_score"] = best["best_score"]

    if "top_k_from" in spec:
        results = collect_results(spec["top_k_from"], allow_incomplete, debug)
        groups = {}
        for r in results:
            groups.setdefault(config_key(r["config"]), []).append(r)
        ranked = sorted(
            groups.values(),
            key=lambda rs: sum(r["best_score"] for r in rs) / len(rs),
            reverse=True
        )[:spec["top_k"]]
        configs = []
        for rank, rs in enumerate(ranked, start=1):
            cfg = {**base, **{k: rs[0]["config"][k] for k in SEARCHABLE_KEYS}}
            cfg["_provenance"] = {
                "rank": rank,
                "proxy_runs": [r["run_name"] for r in rs],
                "proxy_mean_score": sum(r["best_score"] for r in rs) / len(rs),
            }
            configs.append(cfg)
    else:
        configs = [{**base, **overrides} for overrides in expand_grid(spec["grid"])]

    trials = []
    for cfg in configs:
        for seed in spec["seeds"]:
            trial = {**cfg, **EVAL, "seed": seed, "stage": stage, "budget": dict(spec["budget"])}
            trial["provenance"] = {**provenance, **trial.pop("_provenance", {})}
            trials.append(trial)
    return trials


# --------------------------------------------------------------------------- modes

def run_trial(trial: dict, force: bool, debug: bool):
    # heavy imports only when actually training
    from models.load_reranker import load_reranker
    from models.finetuning.finetune_utils import (
        set_seed, build_pairs_from_scored_pool, RerankerDataset, finetune_reranker
    )

    name = run_name(trial)
    output_dir = os.path.join(results_root(debug), trial["stage"], name)
    history_path = os.path.join(output_dir, "training_history.json")

    if os.path.exists(history_path) and not force:
        if load_json(history_path).get("status") == "done":
            print(f"Run {name} already finished, skipping (use --force to rerun).")
            return

    budget = dict(trial["budget"])
    if debug:
        budget.update(DEBUG_BUDGET)

    print(f"=== Stage {trial['stage']} | {name} ===")
    pp(trial)

    set_seed(trial["seed"])

    scored_pool = load_json(SCORED_TRAIN_POOL_PATH)
    scored_pool = select_queries(scored_pool, budget["proxy_fraction"], trial["subset_seed"])
    val_pool = load_json(VAL_POOL_PATH)
    if debug:
        scored_pool, val_pool = scored_pool[:DEBUG_N], val_pool[:DEBUG_N]

    pairs, pair_stats = build_pairs_from_scored_pool(
        scored_pool,
        seed=trial["seed"],
        threshold=trial["pair_threshold"],
        upper_margin=trial["upper_margin"],
        lower_margin=trial["lower_margin"],
        max_positives_per_query=trial["max_positives_per_query"],
        n_hard_negatives=trial["n_hard_negatives"],
        n_random_negatives=trial["n_random_negatives"],
    )
    print("Pair stats:")
    pp(pair_stats)

    model, tokenizer = load_reranker(model_path_or_name=MODEL_NAME)

    metadata = {
        "run_name": name,
        "trial_config": trial,
        "effective_budget": budget,
        "pair_stats": pair_stats,
        "model": MODEL_NAME,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_array_job_id": os.environ.get("SLURM_ARRAY_JOB_ID"),
        "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
    }

    result = finetune_reranker(
        model=model,
        tokenizer=tokenizer,
        dataset=RerankerDataset(pairs),
        val_pool=val_pool,
        output_dir=output_dir,
        batch_size=trial["batch_size"],
        learning_rate=trial["learning_rate"],
        warmup_ratio=trial["warmup_ratio"],
        margin=trial["margin"],
        max_grad_norm=trial["max_grad_norm"],
        val_threshold=trial["val_threshold"],
        k_values=trial["k_values"],
        val_batch_size=trial["val_batch_size"],
        early_stopping_patience=budget["early_stopping_patience"],
        max_steps=budget["max_steps"],
        eval_every_steps=budget["eval_every_steps"],
        selection_metric=trial["selection_metric"],
        seed=trial["seed"],
        save_checkpoint=budget["save_checkpoint"],
        metadata=metadata,
    )
    print(
        f"Done: best {result['selection_metric']} = {result['best_score']:.4f} "
        f"at step {result['best_step']} (epoch {result['best_epoch']:.2f})"
    )


def run_baseline(debug: bool):
    """Validation metrics of the pretrained model: the reference for every run."""
    from models.load_reranker import load_reranker
    from models.finetuning.finetune_utils import validate

    val_pool = load_json(VAL_POOL_PATH)
    if debug:
        val_pool = val_pool[:DEBUG_N]
    model, tokenizer = load_reranker(model_path_or_name=MODEL_NAME)
    metrics = validate(
        model, tokenizer, val_pool,
        threshold=EVAL["val_threshold"],
        k_values=EVAL["k_values"],
        batch_size=EVAL["val_batch_size"],
    )
    out = {"model": MODEL_NAME, "eval": EVAL, "val_metrics": metrics}
    path = os.path.join(results_root(debug), "baseline_val.json")
    dump_json(out, path)
    pp(metrics)
    print(f"Saved to {path}")


def run_diagnose(debug: bool):
    """
    Pretrained score-gap distribution of the base recipe (to choose loss margins),
    plus the number of pairs each stage-B data recipe produces. No GPU needed.
    """
    from models.finetuning.finetune_utils import build_pairs_from_scored_pool, margin_diagnostic

    scored_pool = load_json(SCORED_TRAIN_POOL_PATH)
    if debug:
        scored_pool = scored_pool[:DEBUG_N]

    def build(overrides):
        cfg = {**BASE, **overrides}
        return build_pairs_from_scored_pool(
            scored_pool, seed=0,
            threshold=cfg["pair_threshold"],
            upper_margin=cfg["upper_margin"],
            lower_margin=cfg["lower_margin"],
            max_positives_per_query=cfg["max_positives_per_query"],
            n_hard_negatives=cfg["n_hard_negatives"],
            n_random_negatives=cfg["n_random_negatives"],
        )

    pairs, stats = build({})
    margins = sorted(set([0.25, 0.5, 1.0, 2.0, 4.0, 8.0] + list(MARGIN_GRID)))
    diag = margin_diagnostic(pairs, margins)

    recipes = []
    for overrides in expand_grid(STAGES["B"]["grid"]):
        _, s = build(overrides)
        recipes.append({**overrides, **s})

    out = {"base_pair_stats": stats, "margin_diagnostic": diag, "stage_B_recipes": recipes}
    path = os.path.join(results_root(debug), "margin_diagnostic.json")
    dump_json(out, path)

    pp(out["base_pair_stats"])
    pp(diag)
    print("\nPairs per stage-B recipe (full training set):")
    for r in recipes:
        print(
            f"  hard={r['n_hard_negatives']} random={r['n_random_negatives']} "
            f"maxPos={r['max_positives_per_query']}: {r['n_pairs']} pairs"
        )
    print(f"\nSaved to {path}")
    print(
        "Pick MARGIN_GRID in hp_search_config.py so that it spans the gap distribution: "
        "margins far below the median gap leave most pairs with zero gradient."
    )


# --------------------------------------------------------------------------- main

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=list(STAGES))
    parser.add_argument("--trial", type=int, default=None,
                        help="trial index (default: $SLURM_ARRAY_TASK_ID)")
    parser.add_argument("--list", action="store_true", help="print the trials of --stage")
    parser.add_argument("--baseline", action="store_true", help="evaluate the pretrained model on val")
    parser.add_argument("--diagnose", action="store_true", help="margin / pair-count diagnostic")
    parser.add_argument("--force", action="store_true", help="rerun finished trials")
    parser.add_argument("--allow-incomplete", action="store_true",
                        help="let B/C start from partially finished earlier stages")
    parser.add_argument("--debug", action="store_true",
                        help=f"{DEBUG_N} queries, {DEBUG_BUDGET['max_steps']} steps, results in *_debug/")
    args = parser.parse_args()

    if args.baseline:
        return run_baseline(args.debug)
    if args.diagnose:
        return run_diagnose(args.debug)
    if args.stage is None:
        parser.error("--stage is required (or use --baseline / --diagnose)")

    trials = resolve_trials(args.stage, args.allow_incomplete, args.debug)

    if args.list:
        for i, t in enumerate(trials):
            print(f"[{i:3d}] {run_name(t)}")
        if trials and trials[0]["provenance"]:
            print("provenance:")
            for i, t in enumerate(trials):
                if t["provenance"]:
                    print(f"  [{i}] {t['provenance']}")
        print(f"{len(trials)} trials")
        return

    index = args.trial
    if index is None:
        task_id = os.environ.get("SLURM_ARRAY_TASK_ID")
        if task_id is None:
            parser.error("--trial is required outside a Slurm job array")
        index = int(task_id)
    if not 0 <= index < len(trials):
        parser.error(f"trial index {index} out of range (stage {args.stage} has {len(trials)} trials)")

    run_trial(trials[index], force=args.force, debug=args.debug)


if __name__ == "__main__":
    main()
