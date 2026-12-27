"""
Definitions shared by the analysis notebooks, copied from 01_performance.ipynb (chapter 2) so that
02_compression_cost.ipynb uses exactly the same tables, labels, summaries and tests.
01_performance.ipynb keeps its own copy and does not import this module.

    answers, rr = load_answers()     # generation + yes/no decision rows of the three generators
    summarize(answers, "F1")         # value and 95% bootstrap CI per generator x dataset x condition x k
    compare_conditions_mean(...)     # paired tests averaged over the generators
    relative_loss(...)               # % of the reference's score lost by a condition, with CI

Every function takes the metric as an argument: per-query metrics are any numeric column of `answers`
(F1, ROUGE-L, ...), decision metrics are the keys of DECISION_METRICS.
"""
import numpy as np
import pandas as pd

from evaluation.result.analysis.load_results import GEN_KEYS, load_decision, load_generation, load_reranker
from evaluation.result.analysis.stat_tests import (CLASSIFICATION_METRICS, N_RESAMPLES, SEED, _bootstrap_weights,
                                                   _indicators, bootstrap_ci, classification_ci, fmt_ci, fmt_p, holm,
                                                   paired_classification_test, paired_classification_test_mean,
                                                   paired_test)

# Categorical palette (01, section 1), used in a fixed order; markers add a second visual cue
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600",
           "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]

DATASET_LABELS = {"BioASQ-training14b": "BioASQ", "PubMedQA_Oracle": "PubMedQA Oracle",
                  "PubMedQA_RAG": "PubMedQA RAG"}
GENERATORS = ["MedGemma-4B", "Qwen2.5-3B", "Qwen2.5-7B"]
GENERATOR_COLORS = dict(zip(GENERATORS, PALETTE[4:7]))   # distinct from the reranker colours
REFERENCE_CONDITIONS = ["none", "full", "random", "gold"]
B0, B1 = "MedCPT", "MedCPT-FT"
CONDITION_LABELS = {B0: "MedCPT (B0)", B1: "MedCPT-FT (B1)"}
MAIN_K = 3
MEAN_LABEL = "Mean of generators"

METRIC = "F1"                                # default free-text metric
DECISION_METRIC = "decision_balanced_acc"    # default yes/no metric

# name -> (metric in stat_tests, prediction column). "_cal": after contextual calibration.
DECISION_METRICS = {
    "decision_balanced_acc":     ("balanced_accuracy", "pred_raw"),
    "decision_macroF1":          ("macro_f1", "pred_raw"),
    "decision_balanced_acc_cal": ("balanced_accuracy", "pred_cal"),
    "decision_macroF1_cal":      ("macro_f1", "pred_cal"),
}

METRIC_LABELS = {          # axis labels; any metric not listed is shown by its column name
    "F1": "token F1", "ROUGE-L": "ROUGE-L", "BertScore_biomedical_F1": "BERTScore (biomedical) F1",
    "correct_raw": "yes/no accuracy", "correct_cal": "yes/no accuracy (calibrated)",
    "decision_macroF1": "yes/no macro-F1", "decision_macroF1_cal": "yes/no macro-F1 (calibrated)",
    "decision_balanced_acc": "yes/no balanced accuracy",
    "decision_balanced_acc_cal": "yes/no balanced accuracy (calibrated)",
    "prompt_tokens": "prompt tokens", "generated_tokens": "generated tokens",
    "context_tokens": "context tokens",
}

# Filled in by load_answers() (they depend on the data)
DECISION_CLASSES = {}
RERANKER_STYLE = {}
CONDITION_ORDER = []


def load_answers():
    """
    One table for the analysis: every generation row of the three generators, with its yes/no decision
    when the question has a yes/no(/maybe) label (NaN otherwise), as in 01 (chapter 2). Also returns
    the reranker table, and sets DECISION_CLASSES, RERANKER_STYLE and CONDITION_ORDER.
    """
    gen = load_generation(generator=None)
    dec = load_decision(generator=None)
    rr = load_reranker()
    answers = (gen[gen["generator"].isin(GENERATORS)]
               .merge(dec.drop(columns=["mode", "reranker"]), on=GEN_KEYS, how="left"))
    assert not answers.duplicated(["generator", "dataset", "condition", "k", "query_id"]).any()
    # The classes of each dataset are its gold labels: on PubMedQA RAG (no "maybe" label) answering
    # "maybe" is simply wrong.
    DECISION_CLASSES.clear()
    DECISION_CLASSES.update({ds: sorted(g.unique())
                             for ds, g in answers.dropna(subset=["label"]).groupby("dataset")["label"]})
    # Same color / marker per reranker as in 01 (assigned from the sorted reranker names)
    RERANKER_STYLE.clear()
    RERANKER_STYLE.update({name: (PALETTE[i], MARKERS[i])
                           for i, name in enumerate(sorted(rr["reranker"].dropna().unique()))})
    for name in sorted(gen.loc[~gen["condition"].isin(REFERENCE_CONDITIONS), "condition"].unique()):
        if name not in RERANKER_STYLE:
            i = len(RERANKER_STYLE)
            RERANKER_STYLE[name] = (PALETTE[i], MARKERS[i])
    CONDITION_ORDER[:] = ["none", "random", *RERANKER_STYLE, "gold", "full"]
    _SUMMARY_CACHE.clear()
    return answers, rr


def metric_label(metric):
    return METRIC_LABELS.get(metric, metric)


def condition_label(condition, k=0):
    return CONDITION_LABELS.get(condition, condition) + (f"@{k}" if k else "")


def decision_codes(rows, metric, dataset):
    """Gold labels and predictions of `rows` as class codes of `dataset` (unknown prediction -> -1)."""
    _, pred_col = DECISION_METRICS[metric]
    code = {c: i for i, c in enumerate(DECISION_CLASSES[dataset])}
    return (rows["label"].map(code).to_numpy().astype(int),
            rows[pred_col].map(code).fillna(-1).to_numpy().astype(int))


_SUMMARY_CACHE = {}


def summarize(table, metric=None, by=("generator", "dataset", "condition", "k")):
    """
    Value, 95% bootstrap CI (lo, hi) and number of questions of `metric` per group of `by`.
      - per-query metric: mean over the questions (stat_tests.bootstrap_ci)
      - decision metric : the metric over all labelled questions (stat_tests.classification_ci)
    Cached per (table, metric, by).
    """
    metric = metric or METRIC
    by = list(by)
    key = (id(table), metric, tuple(by))
    if key in _SUMMARY_CACHE and _SUMMARY_CACHE[key][0] is table:
        return _SUMMARY_CACHE[key][1].copy()
    rows = []
    if metric in DECISION_METRICS:
        if "dataset" not in by:
            raise ValueError("decision metrics need 'dataset' in `by` (the classes depend on it)")
        kind, pred_col = DECISION_METRICS[metric]
        for keys, g in table.dropna(subset=["label", pred_col]).groupby(by, sort=False):
            group = dict(zip(by, keys))
            y, p = decision_codes(g, metric, group["dataset"])
            r = classification_ci(y, p, len(DECISION_CLASSES[group["dataset"]]), metric=kind)
            rows.append({**group, "value": r["mean"], "lo": r["ci_low"], "hi": r["ci_high"], "n_queries": r["n"]})
    elif metric in table.columns:
        for keys, g in table.dropna(subset=[metric]).groupby(by, sort=False):
            r = bootstrap_ci(g[metric].to_numpy())
            rows.append({**dict(zip(by, keys)), "value": r["mean"], "lo": r["ci_low"], "hi": r["ci_high"], "n_queries": r["n"]})
    else:
        raise KeyError(f"Unknown metric {metric!r}: not a column of the table nor in DECISION_METRICS "
                       f"{list(DECISION_METRICS)}")
    out = pd.DataFrame(rows)
    _SUMMARY_CACHE[key] = (table, out)
    return out.copy()


# ---------------------------------------------------------------------------------------------
# Paired tests between conditions. A comparison is (label, (condition_a, k_a), (condition_b, k_b));
# "k" stands for the k of the call. Positive difference = a better than b.
# ---------------------------------------------------------------------------------------------
COMPARISONS = [
    ("B1 − none",   (B1, "k"),   ("none", 0)),
    ("B1 − random", (B1, "k"),   ("random", "k")),
    ("B1 − B0",     (B1, "k"),   (B0, "k")),
    ("full − B1",   ("full", 0), (B1, "k")),
]
COST = [c for c in COMPARISONS if c[0] == "full − B1"]


def _rows(sub, condition, k):
    return sub[(sub["condition"] == condition) & (sub["k"] == k)]


def compare_conditions(table, metric=None, k=MAIN_K, comparisons=COMPARISONS, generators=None,
                       datasets=None, holm_family=True):
    """
    Paired test of each comparison, for each generator x dataset, on the questions present in both
    conditions. Per-query metrics: stat_tests.paired_test (sign-flip permutation); decision
    metrics: stat_tests.paired_classification_test (approximate randomisation).
    Holm correction over all the tests of the call (holm_family=False: p_holm = p_value).
    """
    metric = metric or METRIC
    generators = generators or GENERATORS
    datasets = datasets or list(DATASET_LABELS)
    rows = []
    for gname in generators:
        for ds in datasets:
            sub = table[(table["generator"] == gname) & (table["dataset"] == ds)]
            for label, (ca, ka), (cb, kb) in comparisons:
                a, b = _rows(sub, ca, k if ka == "k" else ka), _rows(sub, cb, k if kb == "k" else kb)
                if a.empty or b.empty:
                    continue
                if metric in DECISION_METRICS:
                    kind, pred = DECISION_METRICS[metric]
                    m = (a.dropna(subset=["label", pred])[["query_id", "label", pred]]
                         .merge(b.dropna(subset=[pred])[["query_id", pred]], on="query_id", suffixes=("", "_b")))
                    y, pa = decision_codes(m, metric, ds)
                    _, pb = decision_codes(m.assign(**{pred: m[f"{pred}_b"]}), metric, ds)
                    res = paired_classification_test(y, pa, pb, len(DECISION_CLASSES[ds]), metric=kind)
                else:
                    m = a[["query_id", metric]].merge(b[["query_id", metric]], on="query_id",
                                                      suffixes=("_a", "_b")).dropna()
                    res = paired_test(m[f"{metric}_a"].to_numpy(), m[f"{metric}_b"].to_numpy())
                rows.append({"comparison": label, "k": k, "dataset": ds, "generator": gname,
                             "metric": metric, **res})
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out["p_value"]) if holm_family else out["p_value"]
    return out


def compare_conditions_mean(table, metric=None, k=MAIN_K, comparisons=COMPARISONS, generators=None,
                            datasets=None, holm_family=True):
    """compare_conditions averaged over the generators: one row per (comparison, dataset)."""
    metric = metric or METRIC
    generators = generators or GENERATORS
    datasets = datasets or list(DATASET_LABELS)
    rows = []
    for ds in datasets:
        sub = table[(table["dataset"] == ds) & table["generator"].isin(generators)]
        for label, (ca, ka), (cb, kb) in comparisons:
            a, b = _rows(sub, ca, k if ka == "k" else ka), _rows(sub, cb, k if kb == "k" else kb)
            if a.empty or b.empty:
                continue
            if metric in DECISION_METRICS:
                kind, pred = DECISION_METRICS[metric]
                a = a.dropna(subset=["label", pred])
                pa = a.pivot(index="query_id", columns="generator", values=pred)
                pb = b.dropna(subset=[pred]).pivot(index="query_id", columns="generator", values=pred)
                gens = [g for g in generators if g in pa.columns and g in pb.columns]
                q = pa[gens].dropna().index.intersection(pb[gens].dropna().index)
                code = {c: i for i, c in enumerate(DECISION_CLASSES[ds])}
                y = a.drop_duplicates("query_id").set_index("query_id").loc[q, "label"].map(code).to_numpy().astype(int)
                as_codes = lambda p: np.stack([p.loc[q, g].map(code).fillna(-1).to_numpy().astype(int) for g in gens])
                res = paired_classification_test_mean(y, as_codes(pa), as_codes(pb), len(code), metric=kind)
            else:
                va = a.pivot(index="query_id", columns="generator", values=metric)
                vb = b.pivot(index="query_id", columns="generator", values=metric)
                gens = [g for g in generators if g in va.columns and g in vb.columns]
                both = va[gens].join(vb[gens], lsuffix=" a", rsuffix=" b", how="inner").dropna()
                res = paired_test(both[[f"{g} a" for g in gens]].mean(axis=1).to_numpy(),
                                  both[[f"{g} b" for g in gens]].mean(axis=1).to_numpy())
                res = {key: v for key, v in res.items() if key not in ("wins", "ties", "losses")}
            rows.append({"comparison": label, "k": k, "dataset": ds, "n_generators": len(gens),
                         "metric": metric, **res})
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out["p_value"]) if holm_family else out["p_value"]
    return out


def relative_loss(table, metric=None, k=MAIN_K, reference=("full", 0), system=B1):
    """
    % of the reference's score lost by `system`@k: 100 * (reference - system) / reference, with its
    paired bootstrap 95% CI (questions resampled, both conditions together), per dataset, for each
    generator and for the mean score of the generators (01, section 2.4).
    """
    metric = metric or METRIC
    rows = []
    for ds in DATASET_LABELS:
        sub = table[table["dataset"] == ds]
        a, b = _rows(sub, *reference), _rows(sub, system, k)
        if a.empty or b.empty:
            continue
        decision = metric in DECISION_METRICS
        col = DECISION_METRICS[metric][1] if decision else metric
        pa, pb = (t.dropna(subset=["label", col] if decision else [col])
                  .pivot(index="query_id", columns="generator", values=col)[GENERATORS].dropna() for t in (a, b))
        q = pa.index.intersection(pb.index)
        pa, pb = pa.loc[q], pb.loc[q]
        n, rng = len(q), np.random.default_rng(SEED)
        if decision:
            code = {c: i for i, c in enumerate(DECISION_CLASSES[ds])}
            y = a.drop_duplicates("query_id").set_index("query_id").loc[q, "label"].map(code).to_numpy().astype(int)
            f = CLASSIFICATION_METRICS[DECISION_METRICS[metric][0]]
            per_query = [[_indicators(y, p[g].map(code).fillna(-1).to_numpy().astype(int), len(code)) for g in GENERATORS]
                         for p in (pa, pb)]
            score = lambda w, x: f(w @ x, len(code))
        else:
            per_query = [[p[g].to_numpy(dtype=np.float64) for g in GENERATORS] for p in (pa, pb)]
            score = lambda w, x: w @ x / n
        score_all = lambda w: np.array([[score(w, x) for x in side] for side in per_query])
        size = max(1, min(N_RESAMPLES, 20_000_000 // n))
        values = [score_all(np.ones((1, n), dtype=np.float32))]  # the observed sample, then the resamples
        for s in range(0, N_RESAMPLES, size):
            values.append(score_all(_bootstrap_weights(rng, n, min(size, N_RESAMPLES - s))))
        v = np.concatenate(values, axis=2)                       # (reference / system, generator, 1 + resamples)
        v = np.concatenate([v, v.mean(axis=1, keepdims=True)], axis=1)
        loss = 100 * (v[0] - v[1]) / v[0]
        for i, g in enumerate([*GENERATORS, MEAN_LABEL]):
            lo, hi = np.quantile(loss[i, 1:], [0.025, 0.975])
            rows.append({"dataset": ds, "generator": g, "condition": system, "k": k, "metric": metric,
                         "reference": v[0, i, 0], "system": v[1, i, 0], "loss": loss[i, 0],
                         "ci_low": lo, "ci_high": hi, "n": n})
    return pd.DataFrame(rows)
