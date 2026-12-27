"""
Statistical tests shared by the analysis notebooks.

All tests work on PER-QUERY values, so every analysis step can report its own uncertainty:

  bootstrap_ci(x)              mean of x with a percentile bootstrap 95% CI (resampling queries)
  paired_test(a, b)            a vs b on the same queries: mean difference, paired bootstrap 95% CI,
                               two-sided paired permutation (sign-flip) p-value, wins / ties / losses
  holm(pvalues)                Holm-Bonferroni adjusted p-values (family-wise error control)
  compare_pairs(df, ...)       paired_test for every pair of systems, from a long table
                               (one row per system and query), with Holm correction over the family

Metrics computed over all queries at once (balanced accuracy, macro-F1 of the yes/no decision) are
not means of per-query values, so they have their own versions:

  classification_ci(y, p, ...)               metric value with a percentile bootstrap 95% CI
  paired_classification_test(y, pa, pb, ...) a vs b on the same queries: difference, paired bootstrap
                               95% CI, two-sided approximate randomisation p-value (each query's two
                               predictions are swapped at random under H0), wins / ties / losses
                               (a right and b wrong / both right or both wrong / a wrong and b right)
  paired_classification_test_mean(y, PA, PB, ...)  the same for the MEAN difference over several
                               systems scored on the same queries (e.g. several generators): queries are
                               resampled jointly for all systems

Conventions: 10,000 bootstrap resamples for intervals, 100,000 sign-flip permutations for p-values,
fixed seed (results are reproducible), percentile intervals, p-values with the +1 correction
((count + 1) / (n_permutations + 1)). The smallest possible p-value is therefore ~1e-5, so that after a
Holm correction over a few dozen tests it stays below 0.001 (with 10,000 permutations the floor, 1e-4,
times 24 tests would show as "0.002" whatever the true p-value).
"""
import itertools

import numpy as np
import pandas as pd

N_RESAMPLES = 10_000          # bootstrap resamples (confidence intervals)
N_PERMUTATIONS = 100_000      # sign-flips (p-values)
_CHUNK = 10_000
SEED = 0
ALPHA = 0.05


def bootstrap_ci(x, n_resamples=N_RESAMPLES, seed=SEED, alpha=ALPHA):
    """Mean of x and its percentile bootstrap (1 - alpha) CI, resampling the queries with replacement."""
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(n_resamples, len(x)))].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return {"mean": x.mean(), "ci_low": lo, "ci_high": hi, "n": len(x)}


def paired_test(a, b, n_resamples=N_RESAMPLES, n_permutations=N_PERMUTATIONS, seed=SEED, alpha=ALPHA,
                tie_tol=1e-12):
    """
    Paired comparison of two systems on the same queries (a[i] and b[i] belong to query i).
    d = a - b per query.
      delta        : mean(d)
      ci_low/high  : percentile bootstrap CI of mean(d), resampling queries
      p_value      : two-sided sign-flip permutation test of mean(d) = 0 (under H0 the sign of each
                     query's difference is exchangeable)
      wins/ties/losses : queries where a > b / a == b / a < b
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError("a and b must have one value per query, in the same order")
    d = a - b
    n = len(d)
    rng = np.random.default_rng(seed)
    boot = d[rng.integers(0, n, size=(n_resamples, n))].mean(axis=1)
    lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    observed = abs(d.mean()) - 1e-15
    exceed = 0
    for start in range(0, n_permutations, _CHUNK):          # in chunks: bounded memory
        signs = rng.choice([-1.0, 1.0], size=(min(_CHUNK, n_permutations - start), n))
        exceed += int(np.sum(np.abs((signs * d).mean(axis=1)) >= observed))
    p = (exceed + 1) / (n_permutations + 1)
    return {"mean_a": a.mean(), "mean_b": b.mean(), "delta": d.mean(), "ci_low": lo, "ci_high": hi,
            "p_value": p, "wins": int((d > tie_tol).sum()), "ties": int((np.abs(d) <= tie_tol).sum()),
            "losses": int((d < -tie_tol).sum()), "n": n}


def holm(pvalues):
    """Holm-Bonferroni adjusted p-values, in the input order."""
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adjusted = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adjusted[i] = min(running, 1.0)
    return adjusted


def compare_pairs(df, system_col, metrics, pairs=None, query_col="query_id", holm_family=True, **kw):
    """
    Paired tests between systems, for each metric.
      df         : long table, one row per (system, query) (filter it to one dataset / threshold first)
      system_col : column naming the system (e.g. "reranker", "condition")
      metrics    : list of metric columns
      pairs      : list of (system_a, system_b); default every pair, in sorted order
    Only queries present for both systems (and non-NaN) are used.
    Holm correction is applied over all (pair, metric) tests of the call (the "family").
    Returns one row per (pair, metric).
    """
    systems = sorted(df[system_col].dropna().unique())
    pairs = pairs or list(itertools.combinations(systems, 2))
    rows = []
    for metric in metrics:
        wide = df.pivot_table(index=query_col, columns=system_col, values=metric, aggfunc="first")
        for sa, sb in pairs:
            both = wide[[sa, sb]].dropna()
            res = paired_test(both[sa].to_numpy(), both[sb].to_numpy(), **kw)
            rows.append({"system_a": sa, "system_b": sb, "metric": metric, **res})
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out["p_value"]) if holm_family else out["p_value"]
    return out


# ---------------------------------------------------------------------------------------------
# Classification metrics (yes/no(/maybe) decision): computed from the confusion counts of all
# queries. Both resampling schemes only re-weight queries, so they act on per-query 0/1 indicators
# (tp, fp, fn per class) through one matrix product per chunk of resamples.
# ---------------------------------------------------------------------------------------------
def _indicators(y, p, n_classes):
    """Per-query 0/1 indicators, shape (n, 3 * n_classes): tp per class, then fp, then fn.
    y, p: integer class codes 0..n_classes-1; a prediction outside them (e.g. -1) is simply wrong."""
    y, p = np.asarray(y), np.asarray(p)
    cols = ([(y == c) & (p == c) for c in range(n_classes)]
            + [(y != c) & (p == c) for c in range(n_classes)]
            + [(y == c) & (p != c) for c in range(n_classes)])
    return np.stack(cols, axis=1).astype(np.float32)


def _macro_f1(counts, n_classes):
    """Mean F1 over the classes (F1 = 0 for a class neither present nor predicted)."""
    tp, fp, fn = (counts[..., i * n_classes:(i + 1) * n_classes] for i in range(3))
    denom = 2 * tp + fp + fn
    return np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0).mean(-1)


def _balanced_accuracy(counts, n_classes):
    """Mean recall over the classes."""
    tp, fn = counts[..., :n_classes], counts[..., 2 * n_classes:]
    return (tp / np.maximum(tp + fn, 1)).mean(-1)


CLASSIFICATION_METRICS = {"balanced_accuracy": _balanced_accuracy, "macro_f1": _macro_f1}


def classification_score(y, p, n_classes, metric="balanced_accuracy"):
    """Value of a classification metric on all queries."""
    return float(CLASSIFICATION_METRICS[metric](_indicators(y, p, n_classes).sum(0), n_classes))


def _bootstrap_weights(rng, n, size):
    """(size, n) matrix: how many times each query is drawn in each bootstrap resample."""
    idx = rng.integers(0, n, size=(size, n)) + np.arange(size)[:, None] * n
    return np.bincount(idx.ravel(), minlength=size * n).reshape(size, n).astype(np.float32)


def classification_ci(y, p, n_classes, metric="balanced_accuracy", n_resamples=N_RESAMPLES,
                      seed=SEED, alpha=ALPHA):
    """
    Classification metric on all queries and its percentile bootstrap (1 - alpha) CI (resampling
    queries). The value is returned under "mean" (as in bootstrap_ci) so both can be used alike.
    """
    f = CLASSIFICATION_METRICS[metric]
    ind = _indicators(y, p, n_classes)
    n = len(ind)
    rng = np.random.default_rng(seed)
    chunk = max(1, min(_CHUNK, 20_000_000 // max(n, 1)))
    boot = np.concatenate([f(_bootstrap_weights(rng, n, min(chunk, n_resamples - s)) @ ind, n_classes)
                           for s in range(0, n_resamples, chunk)])
    lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    return {"mean": float(f(ind.sum(0), n_classes)), "ci_low": lo, "ci_high": hi, "n": n}


def paired_classification_test(y, pred_a, pred_b, n_classes, metric="balanced_accuracy",
                               n_resamples=N_RESAMPLES, n_permutations=N_PERMUTATIONS, seed=SEED,
                               alpha=ALPHA):
    """
    Paired comparison of two systems' predictions on the same queries, for a classification metric.
      delta        : metric(a) - metric(b)
      ci_low/high  : paired percentile bootstrap CI of delta (queries resampled with both predictions)
      p_value      : two-sided approximate randomisation test: under H0 the two systems are
                     interchangeable, so each query's pair of predictions is swapped with probability
                     1/2 and delta recomputed; p = (count(|delta_perm| >= |delta|) + 1) / (n_perm + 1)
      wins/ties/losses : queries where only a is right / both or neither are right / only b is right
    Same output keys as paired_test.
    """
    f = CLASSIFICATION_METRICS[metric]
    y = np.asarray(y)
    pred_a, pred_b = np.asarray(pred_a), np.asarray(pred_b)
    ia, ib = _indicators(y, pred_a, n_classes), _indicators(y, pred_b, n_classes)
    n = len(y)
    score_a, score_b = f(ia.sum(0), n_classes), f(ib.sum(0), n_classes)
    delta = score_a - score_b
    rng = np.random.default_rng(seed)
    chunk = max(1, min(_CHUNK, 20_000_000 // max(n, 1)))

    boot = []
    for s in range(0, n_resamples, chunk):
        w = _bootstrap_weights(rng, n, min(chunk, n_resamples - s))
        boot.append(f(w @ ia, n_classes) - f(w @ ib, n_classes))
    lo, hi = np.quantile(np.concatenate(boot), [alpha / 2, 1 - alpha / 2])

    base_a, base_b, swap_gain = ia.sum(0), ib.sum(0), ib - ia
    exceed = 0
    for s in range(0, n_permutations, chunk):
        size = min(chunk, n_permutations - s)
        swapped = np.unpackbits(rng.integers(0, 256, size=(size, (n + 7) // 8), dtype=np.uint8),
                                axis=1)[:, :n].astype(np.float32)
        moved = swapped @ swap_gain                   # change in a's counts (b's change is the opposite)
        perm = f(base_a + moved, n_classes) - f(base_b - moved, n_classes)
        exceed += int(np.sum(np.abs(perm) >= abs(delta) - 1e-12))
    p = (exceed + 1) / (n_permutations + 1)

    right_a, right_b = pred_a == y, pred_b == y
    return {"mean_a": float(score_a), "mean_b": float(score_b), "delta": float(delta),
            "ci_low": lo, "ci_high": hi, "p_value": p,
            "wins": int((right_a & ~right_b).sum()), "ties": int((right_a == right_b).sum()),
            "losses": int((~right_a & right_b).sum()), "n": n}


def paired_classification_test_mean(y, preds_a, preds_b, n_classes, metric="balanced_accuracy",
                                    n_resamples=N_RESAMPLES, n_permutations=N_PERMUTATIONS, seed=SEED,
                                    alpha=ALPHA):
    """
    Mean over S systems (e.g. generators) of metric(a_s) - metric(b_s), all scored on the same queries.
      preds_a, preds_b : arrays (S, n): condition a / condition b predictions of each system
      delta        : mean over the systems of metric(a_s) - metric(b_s)
      ci_low/high  : percentile bootstrap CI; each resample draws queries once for ALL systems, so
                     the correlation between systems (same questions) is kept
      p_value      : two-sided approximate randomisation: under H0, a and b are interchangeable for
                     every system, so each (system, query) pair of predictions is swapped with
                     probability 1/2, independently
      mean_a/mean_b: mean over the systems of metric(a_s) / metric(b_s); n: number of queries
    """
    f = CLASSIFICATION_METRICS[metric]
    y = np.asarray(y)
    preds_a, preds_b = np.atleast_2d(preds_a), np.atleast_2d(preds_b)
    ia = [_indicators(y, pa, n_classes) for pa in preds_a]
    ib = [_indicators(y, pb, n_classes) for pb in preds_b]
    n, n_sys = len(y), len(ia)
    scores_a = np.array([f(x.sum(0), n_classes) for x in ia])
    scores_b = np.array([f(x.sum(0), n_classes) for x in ib])
    delta = float((scores_a - scores_b).mean())
    rng = np.random.default_rng(seed)
    chunk = max(1, min(_CHUNK, 20_000_000 // max(n * n_sys, 1)))

    boot = []
    for s in range(0, n_resamples, chunk):
        w = _bootstrap_weights(rng, n, min(chunk, n_resamples - s))
        boot.append(np.mean([f(w @ xa, n_classes) - f(w @ xb, n_classes) for xa, xb in zip(ia, ib)], axis=0))
    lo, hi = np.quantile(np.concatenate(boot), [alpha / 2, 1 - alpha / 2])

    exceed = 0
    for s in range(0, n_permutations, chunk):
        size = min(chunk, n_permutations - s)
        perm = np.zeros(size)
        for xa, xb in zip(ia, ib):
            swapped = np.unpackbits(rng.integers(0, 256, size=(size, (n + 7) // 8), dtype=np.uint8),
                                    axis=1)[:, :n].astype(np.float32)
            moved = swapped @ (xb - xa)
            perm += f(xa.sum(0) + moved, n_classes) - f(xb.sum(0) - moved, n_classes)
        exceed += int(np.sum(np.abs(perm / n_sys) >= abs(delta) - 1e-12))
    p = (exceed + 1) / (n_permutations + 1)
    return {"mean_a": float(scores_a.mean()), "mean_b": float(scores_b.mean()), "delta": delta,
            "ci_low": lo, "ci_high": hi, "p_value": p, "n": n}


def fmt_ci(mean, lo, hi, decimals=3):
    """'0.799 [0.776, 0.821]'"""
    return f"{mean:.{decimals}f} [{lo:.{decimals}f}, {hi:.{decimals}f}]"


def fmt_p(p):
    """p-values as reported: '< 0.001' below 1e-3, else 3 decimals."""
    return "< 0.001" if p < 1e-3 else f"{p:.3f}"
