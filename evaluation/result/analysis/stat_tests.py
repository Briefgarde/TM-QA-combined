"""
Statistical tests shared by the analysis notebooks.

All tests work on PER-QUERY values, so every analysis step can report its own uncertainty:

  bootstrap_ci(x)              mean of x with a percentile bootstrap 95% CI (resampling queries)
  paired_test(a, b)            a vs b on the same queries: mean difference, paired bootstrap 95% CI,
                               two-sided paired permutation (sign-flip) p-value, wins / ties / losses
  holm(pvalues)                Holm-Bonferroni adjusted p-values (family-wise error control)
  compare_pairs(df, ...)       paired_test for every pair of systems, from a long table
                               (one row per system and query), with Holm correction over the family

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


def fmt_ci(mean, lo, hi, decimals=3):
    """'0.799 [0.776, 0.821]'"""
    return f"{mean:.{decimals}f} [{lo:.{decimals}f}, {hi:.{decimals}f}]"


def fmt_p(p):
    """p-values as reported: '< 0.001' below 1e-3, else 3 decimals."""
    return "< 0.001" if p < 1e-3 else f"{p:.3f}"
