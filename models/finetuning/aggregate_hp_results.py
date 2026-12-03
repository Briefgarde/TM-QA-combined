"""
Collects every hyperparameter-search run into one table and draws the plots
used to justify the final choice. CPU only, run from models/finetuning/:

    python aggregate_hp_results.py [--debug]

Outputs (in finetuningResult/hp_search/):
    hp_results.csv            one row per run (config, best val score, step, pairs, ...)
    summary.json              per-stage rankings, seed noise, stage-C mean +- std
    plots/stageA_heatmap.png  best val score, learning rate x loss margin
    plots/stageB_heatmaps.png best val score, hard x random negatives, one panel per max positives
    plots/curves_<stage>.png  val score over training steps, every run of the stage
    plots/stageC_seeds.png    confirmation runs: each seed + mean +- std per config
"""
import sys
sys.path.append('../../')

import os
import csv
import json
import argparse
import statistics

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from models.finetuning.hp_search_config import RESULTS_ROOT, STAGES, SEARCHABLE_KEYS, EVAL

# ------------------------------------------------------------------ plot style
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
HIGHLIGHT = "#2a78d6"     # categorical slot 1 (blue)
SECOND = "#eb6834"        # categorical slot 2 (orange): pretrained reference
CONTEXT = "#c3c2b7"       # de-emphasised runs
SEQ_BLUE = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
SEQ_CMAP = LinearSegmentedColormap.from_list("seq_blue", SEQ_BLUE)

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK_2, "axes.titlecolor": INK,
    "xtick.color": INK_2, "ytick.color": INK_2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": False, "grid.color": GRID, "grid.linewidth": 0.8,
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
    "legend.frameon": False,
})


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def collect_runs(root):
    runs = []
    for stage in STAGES:
        stage_dir = os.path.join(root, stage)
        if not os.path.isdir(stage_dir):
            continue
        for name in sorted(os.listdir(stage_dir)):
            path = os.path.join(stage_dir, name, "training_history.json")
            if not os.path.exists(path):
                continue
            hist = load_json(path)
            meta = hist.get("metadata", {})
            cfg = meta.get("trial_config", {})
            last = hist["history"][-1] if hist["history"] else {}
            runs.append({
                "stage": stage,
                "run_name": name,
                "status": hist.get("status"),
                "seed": cfg.get("seed"),
                **{k: cfg.get(k) for k in SEARCHABLE_KEYS},
                "best_score": hist.get("best_score"),
                "best_step": hist.get("best_step"),
                "best_epoch": hist.get("best_epoch"),
                "steps_run": hist.get("steps_run"),
                "stopped_early": hist.get("stopped_early"),
                "n_train_pairs": hist.get("n_train_pairs"),
                "last_active_pair_fraction": last.get("active_pair_fraction"),
                "first_active_pair_fraction": hist["history"][0].get("active_pair_fraction") if hist["history"] else None,
                "_history": hist["history"],
            })
    return runs


def config_key(run):
    return tuple(run[k] for k in SEARCHABLE_KEYS)


def write_csv(runs, path):
    fields = [k for k in runs[0] if not k.startswith("_")]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in runs:
            writer.writerow({k: r[k] for k in fields})


def fmt(x, nd=4):
    return "-" if x is None else f"{x:.{nd}f}"


# ------------------------------------------------------------------ plots

def annotate_heatmap(ax, values):
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return
    mid = (finite.min() + finite.max()) / 2
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            v = values[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.4f}", ha="center", va="center", fontsize=9,
                        color="#ffffff" if v > mid else INK)
            else:
                ax.text(j, i, "n/a", ha="center", va="center", fontsize=9, color=INK_2)


def heatmap(ax, runs, row_key, col_key, vmin, vmax, metric_label):
    rows = sorted({r[row_key] for r in runs})
    cols = sorted({r[col_key] for r in runs})
    values = np.full((len(rows), len(cols)), np.nan)
    for r in runs:
        values[rows.index(r[row_key]), cols.index(r[col_key])] = r["best_score"]
    im = ax.imshow(np.ma.masked_invalid(values), cmap=SEQ_CMAP, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(cols)), [str(c) for c in cols])
    ax.set_yticks(range(len(rows)), [str(r) for r in rows])
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    annotate_heatmap(ax, values)
    return im


def plot_stage_a(runs, baseline, out_path, metric):
    runs = [r for r in runs if r["stage"] == "A" and r["status"] == "done"]
    if not runs:
        return
    scores = [r["best_score"] for r in runs]
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    im = heatmap(ax, runs, "learning_rate", "margin", min(scores), max(scores), metric)
    ax.set_xlabel("Loss margin (logits)")
    ax.set_ylabel("Learning rate")
    title = f"Stage A: best val {metric}"
    if baseline is not None:
        title += f"  (pretrained: {baseline:.4f})"
    ax.set_title(title, loc="left")
    cbar = fig.colorbar(im, ax=ax, shrink=0.85)
    cbar.outline.set_visible(False)
    cbar.set_label(f"val {metric}", color=INK_2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_stage_b(runs, baseline, out_path, metric):
    runs = [r for r in runs if r["stage"] == "B" and r["status"] == "done"]
    if not runs:
        return
    scores = [r["best_score"] for r in runs]
    max_pos_values = sorted({r["max_positives_per_query"] for r in runs})
    fig, axes = plt.subplots(1, len(max_pos_values), figsize=(4.2 * len(max_pos_values), 4.0),
                             squeeze=False, sharey=True)
    im = None
    for ax, mp in zip(axes[0], max_pos_values):
        subset = [r for r in runs if r["max_positives_per_query"] == mp]
        im = heatmap(ax, subset, "n_hard_negatives", "n_random_negatives", min(scores), max(scores), metric)
        ax.set_title(f"max positives / query = {mp}", loc="left", fontweight="normal", fontsize=10)
        ax.set_xlabel("Random negatives per positive")
    axes[0][0].set_ylabel("Hard negatives per positive")
    title = f"Stage B: best val {metric}"
    if baseline is not None:
        title += f"  (pretrained: {baseline:.4f})"
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold", fontsize=11)
    cbar = fig.colorbar(im, ax=axes[0].tolist(), shrink=0.85)
    cbar.outline.set_visible(False)
    cbar.set_label(f"val {metric}", color=INK_2)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_curves(runs, stage, baseline, out_path, metric):
    runs = [r for r in runs if r["stage"] == stage and r["_history"]]
    if not runs:
        return
    best = max(runs, key=lambda r: r["best_score"] if r["best_score"] is not None else -1)
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.grid(True, axis="y")
    for r in runs:
        if r is best:
            continue
        steps = [h["step"] for h in r["_history"]]
        vals = [h["val_metrics"][metric] for h in r["_history"]]
        ax.plot(steps, vals, color=CONTEXT, linewidth=1.2, alpha=0.9)
    steps = [h["step"] for h in best["_history"]]
    vals = [h["val_metrics"][metric] for h in best["_history"]]
    ax.plot(steps, vals, color=HIGHLIGHT, linewidth=2, marker="o", markersize=4,
            label=f"best: {best['run_name']}")
    if baseline is not None:
        ax.axhline(baseline, color=SECOND, linewidth=1.5, linestyle="--", label="pretrained MedCPT")
    ax.plot([], [], color=CONTEXT, linewidth=1.2, label="other runs")
    ax.set_xlabel("Optimizer step")
    ax.set_ylabel(f"val {metric}")
    ax.set_title(f"Stage {stage}: validation {metric} during training ({len(runs)} runs)", loc="left")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_stage_c(groups, baseline, out_path, metric):
    if not groups:
        return
    fig, ax = plt.subplots(figsize=(7.5, 0.9 * len(groups) + 1.6))
    ax.grid(True, axis="x")
    labels = []
    for i, g in enumerate(groups):
        y = len(groups) - 1 - i
        ax.scatter(g["scores"], [y] * len(g["scores"]), s=36, color=CONTEXT, zorder=2,
                   edgecolors=SURFACE, linewidths=1.5, label="single seed" if i == 0 else None)
        ax.errorbar(g["mean"], y, xerr=g["std"], fmt="o", color=HIGHLIGHT, markersize=8,
                    elinewidth=2, capsize=4, zorder=3, label="mean ± std" if i == 0 else None)
        ax.annotate(f"{g['mean']:.4f}", (g["mean"], y), textcoords="offset points",
                    xytext=(0, 9), ha="center", fontsize=8, color=INK_2)
        labels.append(g["label"])
    if baseline is not None:
        ax.axvline(baseline, color=SECOND, linewidth=1.5, linestyle="--", label="pretrained MedCPT")
    ax.set_yticks(range(len(groups)), labels[::-1], fontsize=8)
    ax.set_ylim(-0.7, len(groups) - 0.3)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel(f"best val {metric}")
    ax.set_title(f"Stage C: full-data confirmation, {len(groups[0]['scores'])} seeds per config", loc="left")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


# ------------------------------------------------------------------ main

def short_label(run):
    return (f"lr={run['learning_rate']} m={run['margin']} "
            f"h={run['n_hard_negatives']} r={run['n_random_negatives']} p={run['max_positives_per_query']}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--debug", action="store_true", help="aggregate the *_debug results")
    args = parser.parse_args()

    root = RESULTS_ROOT + "_debug" if args.debug else RESULTS_ROOT
    metric = EVAL["selection_metric"]
    plots_dir = os.path.join(root, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    runs = collect_runs(root)
    if not runs:
        print(f"No runs found under {root}")
        return

    baseline_path = os.path.join(root, "baseline_val.json")
    baseline = load_json(baseline_path)["val_metrics"][metric] if os.path.exists(baseline_path) else None

    write_csv(runs, os.path.join(root, "hp_results.csv"))

    summary = {"metric": metric, "pretrained_val_score": baseline, "stages": {}}

    # seed noise from the noise stage
    noise_scores = [r["best_score"] for r in runs if r["stage"] == "noise" and r["status"] == "done"]
    noise_std = statistics.stdev(noise_scores) if len(noise_scores) >= 2 else None
    summary["noise"] = {"scores": noise_scores, "std": noise_std,
                        "mean": statistics.mean(noise_scores) if noise_scores else None}

    print(f"Pretrained val {metric}: {fmt(baseline)}")
    print(f"Seed noise (proxy, current recipe): n={len(noise_scores)} "
          f"mean={fmt(summary['noise']['mean'])} std={fmt(noise_std)}")

    for stage in STAGES:
        stage_runs = [r for r in runs if r["stage"] == stage]
        if not stage_runs:
            continue
        done = [r for r in stage_runs if r["status"] == "done"]
        ranked = sorted(done, key=lambda r: r["best_score"], reverse=True)
        best_score = ranked[0]["best_score"] if ranked else None

        print(f"\n=== Stage {stage}: {len(done)} done, {len(stage_runs) - len(done)} unfinished ===")
        print(f"{'score':>7} {'Δpre':>7} {'step':>6} {'pairs':>7} {'act0':>5} {'actN':>5}  run")
        rows = []
        for r in ranked:
            delta = r["best_score"] - baseline if baseline is not None else None
            # within 2 std of the best -> not distinguishable from it given seed noise
            tied = noise_std is not None and (best_score - r["best_score"]) < 2 * noise_std
            print(f"{fmt(r['best_score']):>7} {fmt(delta):>7} {r['best_step']:>6} "
                  f"{r['n_train_pairs']:>7} {fmt(r['first_active_pair_fraction'], 2):>5} "
                  f"{fmt(r['last_active_pair_fraction'], 2):>5}  {r['run_name']}{'  ≈best' if tied else ''}")
            rows.append({"run_name": r["run_name"], "best_score": r["best_score"],
                         "delta_vs_pretrained": delta, "best_step": r["best_step"],
                         "within_2std_of_best": tied})
        summary["stages"][stage] = {"ranking": rows}

    # stage C: mean +- std per config across seeds
    c_runs = [r for r in runs if r["stage"] == "C" and r["status"] == "done"]
    groups = {}
    for r in c_runs:
        groups.setdefault(config_key(r), []).append(r)
    c_groups = []
    for rs in groups.values():
        scores = [r["best_score"] for r in rs]
        c_groups.append({
            "label": short_label(rs[0]),
            "runs": [r["run_name"] for r in rs],
            "scores": scores,
            "mean": statistics.mean(scores),
            "std": statistics.stdev(scores) if len(scores) >= 2 else 0.0,
            "best_steps": [r["best_step"] for r in rs],
        })
    c_groups.sort(key=lambda g: g["mean"], reverse=True)
    if c_groups:
        summary["stages"]["C"]["per_config"] = c_groups
        print("\n=== Stage C per config (mean ± std over seeds) ===")
        for g in c_groups:
            print(f"{g['mean']:.4f} ± {g['std']:.4f}  {g['label']}  (best steps {g['best_steps']})")
        print(f"\nChosen config: {c_groups[0]['label']}")
        print("Its checkpoints (pass them to evaluate_finetuned.py):")
        for name in c_groups[0]["runs"]:
            print(f"  {os.path.join(root, 'C', name, 'best_model')}")

    with open(os.path.join(root, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    plot_stage_a(runs, baseline, os.path.join(plots_dir, "stageA_heatmap.png"), metric)
    plot_stage_b(runs, baseline, os.path.join(plots_dir, "stageB_heatmaps.png"), metric)
    for stage in STAGES:
        plot_curves(runs, stage, baseline, os.path.join(plots_dir, f"curves_{stage}.png"), metric)
    plot_stage_c(c_groups, baseline, os.path.join(plots_dir, "stageC_seeds.png"), metric)

    print(f"\nTable: {os.path.join(root, 'hp_results.csv')}")
    print(f"Plots: {plots_dir}")


if __name__ == "__main__":
    main()
