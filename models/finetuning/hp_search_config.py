"""
Configuration of the staged hyperparameter search for reranker finetuning.

Pure python (no torch import), so it can be queried cheaply from a login node:
    python3 hp_search_config.py A      -> prints the number of trials of stage A

Stages (run in order, each one is a Slurm job array, see scripts/submit_hp_search.sh):
    noise : current recipe, 3 seeds, proxy budget.
            -> seed-to-seed std of val NDCG@10. Differences smaller than ~2 std
               between configs in A/B are not meaningful.
    A     : optimisation search (learning_rate x loss margin), proxy budget.
    B     : data-recipe search (hard / random negatives, max positives), proxy
            budget, using the best (learning_rate, margin) of stage A.
    C     : confirmation, top-3 distinct configs of A + B, full training set,
            3 seeds, checkpoints saved.

Margins in stage A are in logit units of MedCPT: run `python hp_search.py --diagnose`
first and adjust MARGIN_GRID to the pretrained score-gap distribution it reports.
"""
import sys
import itertools

# --------------------------------------------------------------------------- paths
# Relative to models/finetuning/ (scripts are run from there, like do_finetuning.py)
MODEL_NAME = "ncbi/MedCPT-Cross-Encoder"
SCORED_TRAIN_POOL_PATH = "scored_train_pool.json"        # output of build_training_pairs.py
VAL_POOL_PATH = "../../evaluation/val_pool.json"
TEST_POOL_PATH = "../../evaluation/test_pool.json"
RESULTS_ROOT = "finetuningResult/hp_search"

# --------------------------------------------------------------------------- base config
# Current recipe (= the first finetuning run). Every trial starts from this and
# overrides only what its stage searches.
BASE = {
    # pair construction
    "pair_threshold": 0.5,
    "upper_margin": 0.2,     # positives: relevance >= 0.7
    "lower_margin": 0.1,     # negatives: relevance <= 0.4  (dead zone ~2% of candidates -> fixed)
    "max_positives_per_query": 10,
    "n_hard_negatives": 2,
    "n_random_negatives": 3,
    # optimisation
    "learning_rate": 1e-5,
    "margin": 1.0,
    "batch_size": 16,
    "warmup_ratio": 0.1,
    "max_grad_norm": 1.0,
    # proxy subset of training queries (fixed subset across all proxy runs)
    "subset_seed": 0,
}

# Never searched: these define the evaluation, changing them changes the metric.
EVAL = {
    "val_threshold": 0.5,
    "selection_metric": "NDCG@10",
    "k_values": [5, 10, 15, 20],
    "val_batch_size": 64,
}

# Keys that identify a configuration (everything except seed / budget).
SEARCHABLE_KEYS = [
    "pair_threshold", "upper_margin", "lower_margin",
    "max_positives_per_query", "n_hard_negatives", "n_random_negatives",
    "learning_rate", "margin", "batch_size", "warmup_ratio", "max_grad_norm",
]

# --------------------------------------------------------------------------- budgets
# Proxy: 25% of training queries (~47k pairs with the base recipe), 4000 steps
# at bs 16 (~1.3 proxy epochs). Every config gets the same number of optimizer
# steps, so recipes producing more pairs do not simply get more training.
PROXY = {
    "name": "proxy",
    "proxy_fraction": 0.25,
    "max_steps": 4000,
    "eval_every_steps": 500,
    "early_stopping_patience": 4,
    "save_checkpoint": False,
}

# Full: all training queries (~190k pairs, ~12k steps/epoch at bs 16).
FULL = {
    "name": "full",
    "proxy_fraction": 1.0,
    "max_steps": 20000,
    "eval_every_steps": 1000,
    "early_stopping_patience": 5,
    "save_checkpoint": True,
}

SEEDS = [0, 1, 2]

LR_GRID = [5e-6, 1e-5, 2e-5, 3e-5, 5e-5]
MARGIN_GRID = [1.0, 2.0, 4.0, 8.0, 16.0]          
# adjusted after --diagnose 
# was [0.5, 1.0, 2.0, 4.0], but fropm 0.25 to 1 there's barely a change 
# │ margin │ 0.25 │ 0.5 │  1  │  2  │  4  │  8  │
# ├────────┼──────┼─────┼─────┼─────┼─────┼─────┤
# │ all    │ 44%  │ 46% │ 48% │ 51% │ 56% │ 64% │
# ├────────┼──────┼─────┼─────┼─────┼─────┼─────┤
# │ hard   │ 83%  │ 85% │ 88% │ 91% │ 94% │ 96% │
# ├────────┼──────┼─────┼─────┼─────┼─────┼─────┤
# │ random │ 18%  │ 19% │ 20% │ 24% │ 30% │ 42%


# --------------------------------------------------------------------------- stages
STAGES = {
    "noise": {
        "budget": PROXY,
        "grid": {},
        "seeds": SEEDS,
    },
    "A": {
        "budget": PROXY,
        "grid": {
            "learning_rate": LR_GRID,
            "margin": MARGIN_GRID,
        },
        "seeds": [0],
    },
    "B": {
        "budget": PROXY,
        # take these keys from the best run of the listed stages
        "inherit_best_from": ["A"],
        "inherit_keys": ["learning_rate", "margin"],
        "grid": {
            "n_hard_negatives": [0, 1, 2, 4],
            "n_random_negatives": [1, 3, 5],
            "max_positives_per_query": [5, 10, 20],
        },
        "seeds": [0],
    },
    "C": {
        "budget": FULL,
        # top-k distinct configs (by mean best val score) of the listed stages
        "top_k_from": ["A", "B"],
        "top_k": 3,
        "seeds": SEEDS,
    },
}


def expand_grid(grid: dict) -> list[dict]:
    """Cartesian product of a {key: [values]} grid. Empty grid -> [{}]."""
    if not grid:
        return [{}]
    keys = list(grid.keys())
    return [dict(zip(keys, values)) for values in itertools.product(*(grid[k] for k in keys))]


def count_trials(stage: str) -> int:
    """Number of trials of a stage, computable before earlier stages have finished."""
    spec = STAGES[stage]
    n_configs = spec["top_k"] if "top_k_from" in spec else len(expand_grid(spec["grid"]))
    return n_configs * len(spec["seeds"])


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in STAGES:
        print(f"usage: python3 hp_search_config.py <{'|'.join(STAGES)}>", file=sys.stderr)
        sys.exit(1)
    print(count_trials(sys.argv[1]))
