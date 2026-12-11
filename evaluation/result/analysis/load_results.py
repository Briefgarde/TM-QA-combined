"""
Loads every final result file under evaluation/result/ into three tidy per-query tables.

    generation : one row per (dataset, generator, condition, k, query)
                 metrics (EM, F1, ROUGE, BERTScore), prompt / generated tokens, generation time
    reranker   : one row per (dataset, reranker, threshold, query)
                 ranking metrics (MAP, MRR, NDCG/P/R/F1@k), reranker time / input tokens, n_candidates
    decision   : one row per (dataset, generator, condition, k, query) for the questions with a yes/no(/maybe)
                 label (evaluation/score_decisions.py): label, raw and calibrated prediction, correct or not,
                 probability of the correct label, option mass, probability of each option
    latency    : one row per (run, dataset, generator, condition, k, query, repetition) of the latency
                 measurement (evaluation/measure_latency.py, batch 1, one GPU type): prompt / generated
                 tokens, prefill (time to first token), decode, time per output token, end-to-end time,
                 peak GPU memory, node / GPU
    rerank_latency : one row per (run, dataset, reranker, query, repetition): time for the compressor to
                 score all candidate sentences of the query, number of candidates, input tokens

generation and reranker join on (dataset, reranker, query_id). decision has the same keys as generation
(GEN_KEYS): gen.merge(dec, on=GEN_KEYS, how="left") adds the decision columns to the generation rows
(NaN for the questions without a yes/no label, e.g. the BioASQ factoid / list / summary questions). `condition` names the context source:
none / full / random / gold, or the reranker's short name (MedCPT, MedCPT-FT, MiniLM-L6, bge-m3)
for reranked runs. `generator` is the generator's short name (BioMedLM, MedGemma-4B, Qwen2.5-3B,
Qwen2.5-7B, see GENERATOR_SHORT).

latency has the generation keys plus `run` and `rep`; load_latency(aggregate="median") gives one row per
query (median over the repetitions), which joins with the generation table on GEN_KEYS (random_seed is
NaN: the measured conditions none / full / MedCPT-FT have no seed). rerank_latency joins with the reranker
table on (dataset, reranker, query_id), and with latency on (dataset, query_id) with reranker = condition.

Usage (from a notebook in this folder):

    from load_results import (load_generation, load_reranker, load_decision, load_latency,
                              load_rerank_latency, load_sources, GEN_KEYS)
    gen = load_generation()        # BioMedLM only (default), cached after the first call
    gen = load_generation(generator=None)          # every generator
    gen = load_generation(generator="Qwen2.5-7B")  # one generator (or a list of them)
    rr  = load_reranker()
    dec = load_decision()          # same generator filter as load_generation
    both = gen.merge(dec, on=GEN_KEYS, how="left")
    lat = load_latency(aggregate="median")         # one row per (run, ..., query), median of the reps
    rlat = load_rerank_latency(aggregate="median")
    src = load_sources()           # which file each block of rows comes from + check results

Build / refresh the cache from the command line (reads ~2 GB of JSON, better on a compute node):

    python load_results.py            # rebuild only if a result file changed
    python load_results.py --force    # always rebuild

Which files are used, and which are skipped:
  - only files covering the whole pool (len == pool_size): shard files and DEBUG_N runs are skipped,
    and the merged file of a sharded run is used instead
  - folders debug/, TestBaseLine*/ (June pilot) and analysis/ are ignored
  - if two complete files describe the same run (e.g. B0 reranker metrics, saved by both the full
    and the reranked B0 jobs), the most recent one is kept and the other is listed in the sources
    table as a duplicate
  - text fields (query, generated answer, gold answer) are only kept with load_generation(text=True)
  - latency runs: every folder under result/latency/ except those whose name starts with "debug"
  - a decision file is only used if the generation file it was scored from is the one loaded (otherwise
    it is listed as stale: its run was regenerated since and needs rescoring)

Checks: for every file, the mean of the loaded per-query values must equal the averages stored
in the file itself (generation: `averaged_metrics`; reranker: `metrics`, recomputed per query with
inference.rerank.evaluate_reranker; decision: accuracy, mean probability of the correct label and mean
option mass under `metrics`; latency: the number of rows must equal queries x repetitions
(x conditions) given in the file's metadata, every query of the sample present in every condition).
The max absolute difference is stored in the sources table,
and loading fails if it exceeds 1e-6.
"""
import sys
import json
import glob
import hashlib
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ANALYSIS_DIR = Path(__file__).resolve().parent
RESULT_DIR = ANALYSIS_DIR.parent
REPO_DIR = RESULT_DIR.parent.parent
CACHE_DIR = ANALYSIS_DIR / "cache"
LATENCY_DIR = RESULT_DIR / "latency"

DATASETS = ["BioASQ-training14b", "PubMedQA_Oracle", "PubMedQA_RAG"]
IGNORED_DIRS = {"debug", "TestBaseLinePipeline", "TestBaseLineReranker", "analysis"}

# reranker model name (as stored in the result metadata) -> short name used everywhere in the analysis
RERANKER_SHORT = {
    "ncbi/MedCPT-Cross-Encoder": "MedCPT",
    "../models/B1_MedCPT-FT": "MedCPT-FT",
    "cross-encoder/ms-marco-MiniLM-L6-v2": "MiniLM-L6",
    "BAAI/bge-reranker-v2-m3": "bge-m3",
}

# generator model name (generationMetadata.modelGenName) -> short name (same as models/generators.py)
GENERATOR_SHORT = {
    "stanford-crfm/BioMedLM": "BioMedLM",
    "google/medgemma-4b-it": "MedGemma-4B",
    "Qwen/Qwen2.5-3B-Instruct": "Qwen2.5-3B",
    "Qwen/Qwen2.5-7B-Instruct": "Qwen2.5-7B",
}

TEXT_FIELDS = ["query", "generated", "answer"]
GEN_KEYS = ["dataset", "generator", "condition", "k", "random_seed", "query_id"]  # one generation row
LATENCY_KEYS = ["run", *GEN_KEYS, "rep"]                                          # one latency row
RERANK_LATENCY_KEYS = ["run", "dataset", "reranker", "query_id", "rep"]         # one rerank_latency row
NON_METRIC_FIELDS = {"id", "query", "prompt", "generated", "answer"}
CHECK_TOLERANCE = 1e-6


# ----------------------------------------------------------------------------- helpers

def _short_reranker(name):
    if name is None:
        return None
    if name not in RERANKER_SHORT:
        print(f"[load_results] unknown reranker '{name}', using its own name (add it to RERANKER_SHORT)")
    return RERANKER_SHORT.get(name, name)


def _short_generator(name):
    if name not in GENERATOR_SHORT:
        print(f"[load_results] unknown generator '{name}', using its own name (add it to GENERATOR_SHORT)")
    return GENERATOR_SHORT.get(name, name)


def _result_files(dataset, kind):
    """All JSON files of a dataset under <dataset>/<kind>/, ignoring the excluded folders."""
    root = RESULT_DIR / dataset / kind
    files = []
    for path in sorted(root.rglob("*.json")):
        if IGNORED_DIRS.intersection(path.relative_to(RESULT_DIR).parts):
            continue
        files.append(path)
    return files


def _fingerprint():
    """Hash of every candidate result file (path, size, mtime): the cache is rebuilt when it changes."""
    h = hashlib.sha256()
    for dataset in DATASETS:
        for kind in ("generation", "reranker", "decision"):
            for path in _result_files(dataset, kind):
                st = path.stat()
                h.update(f"{path}|{st.st_size}|{st.st_mtime_ns}\n".encode())
    for path in _latency_files():
        st = path.stat()
        h.update(f"{path}|{st.st_size}|{st.st_mtime_ns}\n".encode())
    h.update(json.dumps(RERANKER_SHORT, sort_keys=True).encode())
    h.update(json.dumps(GENERATOR_SHORT, sort_keys=True).encode())
    return h.hexdigest()


def _keep_latest(entries, key_fields):
    """Among entries sharing the same key, keep the one with the latest timestamp, mark the others."""
    kept, dropped = {}, []
    for e in sorted(entries, key=lambda e: e["timestamp"]):
        key = tuple(e[k] for k in key_fields)
        if key in kept:
            dropped.append(kept[key])
        kept[key] = e
    return list(kept.values()), dropped


def _timestamp(path):
    """YYYYMMDD_HHMMSS from the file name (every result file name contains one)."""
    parts = path.stem.split("_")
    for i in range(len(parts) - 1):
        if len(parts[i]) == 8 and parts[i].isdigit() and len(parts[i + 1]) == 6 and parts[i + 1].isdigit():
            return f"{parts[i]}_{parts[i + 1]}"
    return ""


# ----------------------------------------------------------------------------- generation

def _scan_generation():
    """Metadata of every complete generation file (the per-query lists are read later)."""
    entries, skipped = [], []
    for dataset in DATASETS:
        for path in _result_files(dataset, "generation"):
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            meta = data["metadata"]
            n = len(data["per_query_results"])
            gm = meta["generationMetadata"]
            mode = gm.get("modeContextAssembling")
            if meta.get("pool_size") is None or n != meta["pool_size"]:
                skipped.append({"path": str(path.relative_to(RESULT_DIR)), "reason": f"partial ({n} of {meta.get('pool_size')} queries)"})
                continue
            reranker = _short_reranker(meta["rerankingMetadata"].get("modelReranker")) if mode == "reranked" else None
            entries.append({
                "kind": "generation",
                "path": path,
                "dataset": dataset,
                "generator": _short_generator(gm.get("modelGenName")),
                "mode": mode,
                "reranker": reranker,
                "condition": reranker if mode == "reranked" else mode,
                "k": int(gm.get("topk") or 0),
                "random_seed": gm.get("random_seed"),
                "timestamp": _timestamp(path),
            })
    return entries, skipped


def _load_generation_file(entry, text):
    with open(entry["path"], encoding="utf-8") as f:
        data = json.load(f)
    df = pd.DataFrame(data["per_query_results"])
    keep = [c for c in df.columns if c not in NON_METRIC_FIELDS] + (TEXT_FIELDS if text else [])
    df = df[["id"] + keep].rename(columns={"id": "query_id"})

    # check: per-query means reproduce the averages stored in the file
    stored = data.get("averaged_metrics", {})
    diffs = [abs(df[m].mean() - v) for m, v in stored.items() if m in df.columns and isinstance(v, (int, float))]
    max_diff = max(diffs) if diffs else np.nan

    if text:
        for col in TEXT_FIELDS:  # gold answers can be lists: store everything as plain text
            df[col] = df[col].map(lambda v: v if isinstance(v, str) else json.dumps(v, ensure_ascii=False))

    for col in reversed(("dataset", "generator", "condition", "mode", "reranker", "k", "random_seed")):
        df.insert(0, col, entry[col])
    return df, max_diff


# ----------------------------------------------------------------------------- reranker

def _scan_reranker():
    entries, skipped = [], []
    for dataset in DATASETS:
        for path in _result_files(dataset, "reranker"):
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            meta = data["metadata"]
            n = len(data["ranked_output"])
            if meta.get("pool_size") is None or n != meta["pool_size"]:
                skipped.append({"path": str(path.relative_to(RESULT_DIR)), "reason": f"partial ({n} of {meta.get('pool_size')} queries)"})
                continue
            entries.append({
                "kind": "reranker",
                "path": path,
                "dataset": dataset,
                "reranker": _short_reranker(meta["model"]),
                "condition": _short_reranker(meta["model"]),
                "threshold": float(meta["threshold"]),
                "k_values": meta.get("k_values", [5, 10, 15, 20]),
                "timestamp": _timestamp(path),
            })
    return entries, skipped


def _load_reranker_file(entry):
    sys.path.insert(0, str(REPO_DIR))
    from inference.rerank import evaluate_reranker  # same metric code as the pipeline

    with open(entry["path"], encoding="utf-8") as f:
        data = json.load(f)
    rows = []
    for q in data["ranked_output"]:
        cands = q["candidates"]
        row = {
            "query_id": q["id"],
            "reranker_time_ms": q.get("reranker_time_ms"),
            "reranker_input_tokens": q.get("reranker_input_tokens"),
            "n_candidates": len(cands),
            "n_relevant": sum(c["relevance_score"] >= entry["threshold"] for c in cands),
        }
        # the pipeline drops queries with < 2 candidates from the averages: NaN here, so that
        # a plain mean over the column reproduces the stored metrics
        if len(cands) >= 2:
            row.update(evaluate_reranker(cands, entry["threshold"], entry["k_values"]))
        rows.append(row)
    df = pd.DataFrame(rows)

    stored = data.get("metrics", {})
    metric_cols = [m for m in stored if m in df.columns and not m.startswith("avg_")]
    diffs = [abs(df[m].mean() - stored[m]) for m in metric_cols]
    max_diff = max(diffs) if diffs else np.nan

    # PubMedQA pools have no sentence labels: the ranking metrics are meaningless there
    if not any(df["n_relevant"] > 0):
        df[metric_cols] = np.nan

    for col in ("threshold", "reranker", "dataset"):
        df.insert(0, col, entry[col])
    return df, max_diff


# ----------------------------------------------------------------------------- decision

def _scan_decision(loaded_generation_paths):
    """Decision files whose source generation file is loaded; the others are returned as stale."""
    entries, stale = [], []
    for dataset in DATASETS:
        for path in _result_files(dataset, "decision"):
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            meta = data["metadata"]
            dm = meta["decisionMetadata"]
            if dm.get("debug_n"):
                stale.append({"path": str(path.relative_to(RESULT_DIR)), "reason": "debug run"})
                continue
            if dm["source_generation_file"] not in loaded_generation_paths:
                stale.append({"path": str(path.relative_to(RESULT_DIR)),
                              "reason": f"source generation file not loaded: {dm['source_generation_file']}"})
                continue
            gm = meta["generationMetadata"]
            mode = gm.get("modeContextAssembling")
            reranker = _short_reranker(meta["rerankingMetadata"].get("modelReranker")) if mode == "reranked" else None
            entries.append({
                "kind": "decision",
                "path": path,
                "dataset": dataset,
                "generator": _short_generator(gm.get("modelGenName")),
                "mode": mode,
                "reranker": reranker,
                "condition": reranker if mode == "reranked" else mode,
                "k": int(gm.get("topk") or 0),
                "random_seed": gm.get("random_seed"),
                "timestamp": dm["timestamp"],
            })
    return entries, stale


def _load_decision_file(entry):
    with open(entry["path"], encoding="utf-8") as f:
        data = json.load(f)
    options = data["metadata"]["decisionMetadata"]["options"]
    rows = []
    for q in data["per_query_results"]:
        row = {
            "query_id": q["id"], "label": q["label"],
            "pred_raw": q["pred_raw"], "pred_cal": q["pred_cal"],
            "correct_raw": float(q["pred_raw"] == q["label"]), "correct_cal": float(q["pred_cal"] == q["label"]),
            "p_correct_raw": q["p_raw"][q["label"]], "p_correct_cal": q["p_cal"][q["label"]],
            "option_mass": q["option_mass"],
        }
        for o in options:
            row[f"p_raw_{o}"] = q["p_raw"][o]
            row[f"p_cal_{o}"] = q["p_cal"][o]
        rows.append(row)
    df = pd.DataFrame(rows)

    # check: per-query values reproduce the stored metrics
    m = data["metrics"]
    diffs = [
        abs(df["correct_raw"].mean() - m["raw"]["accuracy"]),
        abs(df["correct_cal"].mean() - m["calibrated"]["accuracy"]),
        abs(df["p_correct_raw"].mean() - m["raw"]["mean_p_correct"]),
        abs(df["p_correct_cal"].mean() - m["calibrated"]["mean_p_correct"]),
        abs(df["option_mass"].mean() - m["mean_option_mass"]),
    ]
    for col in reversed(("dataset", "generator", "condition", "mode", "reranker", "k", "random_seed")):
        df.insert(0, col, entry[col])
    return df, max(diffs)


# ----------------------------------------------------------------------------- latency

def _latency_files():
    """generation_*.json and reranker_*.json of every latency run (folders starting with 'debug' ignored)."""
    if not LATENCY_DIR.exists():
        return []
    return [p for run in sorted(LATENCY_DIR.iterdir()) if run.is_dir() and not run.name.startswith("debug")
            for p in sorted(run.glob("*.json")) if p.name.startswith(("generation_", "reranker_"))]


def _load_latency_file(path):
    """
    One latency file -> (DataFrame, source entry, check). Check = 0 if the rows are complete
    (queries x reps (x conditions) of the metadata, every query in every condition), else 1.
    """
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    meta, df = data["metadata"], pd.DataFrame(data["rows"])
    run = path.parent.name
    kind = "latency" if path.name.startswith("generation_") else "rerank_latency"
    df.insert(0, "run", run)
    df["node"], df["gpu"] = meta["node"], meta["gpu"]
    if kind == "latency":
        n_cond = len(meta["conditions"])
        complete = (len(df) == meta["n_queries"] * meta["reps"] * n_cond
                    and (df.groupby(["condition", "k"])["query_id"].nunique() == meta["n_queries"]).all()
                    and df.groupby(["condition", "k"]).ngroups == n_cond)
        df.insert(GEN_KEYS.index("random_seed") + 1, "random_seed", np.nan)   # same keys as generation
        entry = {"kind": kind, "path": path, "dataset": meta["dataset"], "generator": meta["generator"],
                 "condition": f"run {run}"}
    else:
        complete = (len(df) == meta["n_queries"] * meta["reps"]
                    and df["query_id"].nunique() == meta["n_queries"])
        entry = {"kind": kind, "path": path, "dataset": meta["dataset"], "generator": None,
                 "condition": f"run {run}: {meta['reranker']}"}
    return df, entry, 0.0 if complete else 1.0


# ----------------------------------------------------------------------------- build / cache

def build(force=False, text=True):
    """Reads every result file and writes the cache. Returns (generation, reranker, sources)."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    fp_path = CACHE_DIR / "fingerprint.txt"
    fingerprint = _fingerprint()
    if not force and fp_path.exists() and fp_path.read_text() == fingerprint:
        print("[load_results] cache is up to date")
        return None

    gen_entries, gen_skipped = _scan_generation()
    rr_entries, rr_skipped = _scan_reranker()
    gen_entries, gen_dups = _keep_latest(gen_entries, ["dataset", "generator", "condition", "k", "random_seed"])
    rr_entries, rr_dups = _keep_latest(rr_entries, ["dataset", "reranker", "threshold"])

    sources = []
    gen_parts = []
    for e in sorted(gen_entries, key=lambda e: (e["dataset"], e["generator"], str(e["condition"]), e["k"])):
        df, max_diff = _load_generation_file(e, text=True)
        gen_parts.append(df)
        sources.append({**_source_row(e), "n_rows": len(df), "check_max_abs_diff": max_diff})
    loaded_gen_paths = {str(e["path"].relative_to(RESULT_DIR)) for e in gen_entries}
    dec_entries, dec_stale = _scan_decision(loaded_gen_paths)
    dec_entries, dec_dups = _keep_latest(dec_entries, ["dataset", "generator", "condition", "k", "random_seed"])
    dec_parts = []
    for e in sorted(dec_entries, key=lambda e: (e["dataset"], e["generator"], str(e["condition"]), e["k"])):
        df, max_diff = _load_decision_file(e)
        dec_parts.append(df)
        sources.append({**_source_row(e), "n_rows": len(df), "check_max_abs_diff": max_diff})

    rr_parts = []
    for e in sorted(rr_entries, key=lambda e: (e["dataset"], e["reranker"], e["threshold"])):
        df, max_diff = _load_reranker_file(e)
        rr_parts.append(df)
        sources.append({**_source_row(e), "n_rows": len(df), "check_max_abs_diff": max_diff})
    lat_parts, rlat_parts = [], []
    for path in _latency_files():
        df, e, check = _load_latency_file(path)
        (lat_parts if e["kind"] == "latency" else rlat_parts).append(df)
        sources.append({**_source_row(e), "n_rows": len(df), "check_max_abs_diff": check})

    for e in gen_dups + rr_dups + dec_dups:
        sources.append({**_source_row(e), "status": "duplicate (older, not loaded)"})
    for s in gen_skipped:
        sources.append({"kind": "generation", **s, "status": "skipped"})
    for s in rr_skipped:
        sources.append({"kind": "reranker", **s, "status": "skipped"})
    for s in dec_stale:
        sources.append({"kind": "decision", **s, "status": "stale (not loaded)"})

    sources = pd.DataFrame(sources)
    sources["status"] = sources["status"].fillna("loaded") if "status" in sources else "loaded"
    bad = sources[(sources["status"] == "loaded") & (sources["check_max_abs_diff"] > CHECK_TOLERANCE)]
    if len(bad):
        raise ValueError(f"per-query values do not reproduce the stored averages:\n{bad[['path', 'check_max_abs_diff']]}")

    generation = pd.concat(gen_parts, ignore_index=True)
    reranker = pd.concat(rr_parts, ignore_index=True)
    decision = pd.concat(dec_parts, ignore_index=True) if dec_parts else pd.DataFrame(columns=GEN_KEYS)
    latency = pd.concat(lat_parts, ignore_index=True) if lat_parts else pd.DataFrame(columns=LATENCY_KEYS)
    rerank_latency = (pd.concat(rlat_parts, ignore_index=True) if rlat_parts
                      else pd.DataFrame(columns=RERANK_LATENCY_KEYS))
    for name, df, keys in (("latency", latency, LATENCY_KEYS), ("rerank_latency", rerank_latency, RERANK_LATENCY_KEYS)):
        dup = df.duplicated(keys).sum()
        if dup:
            raise ValueError(f"{name}: {dup} duplicated rows")
    for name, df in (("generation", generation), ("reranker", reranker), ("decision", decision)):
        dup = df.duplicated([c for c in ("dataset", "generator", "condition", "reranker", "k", "random_seed", "threshold", "query_id") if c in df.columns]).sum()
        if dup:
            raise ValueError(f"{name}: {dup} duplicated rows")

    generation.drop(columns=TEXT_FIELDS).to_parquet(CACHE_DIR / "generation.parquet", index=False)
    generation[GEN_KEYS + TEXT_FIELDS].to_parquet(
        CACHE_DIR / "generation_text.parquet", index=False)
    reranker.to_parquet(CACHE_DIR / "reranker.parquet", index=False)
    decision.to_parquet(CACHE_DIR / "decision.parquet", index=False)
    latency.to_parquet(CACHE_DIR / "latency.parquet", index=False)
    rerank_latency.to_parquet(CACHE_DIR / "rerank_latency.parquet", index=False)
    sources.to_csv(CACHE_DIR / "sources.csv", index=False)
    fp_path.write_text(fingerprint)

    print(f"[load_results] generation: {len(generation)} rows from {len(gen_parts)} files")
    print(f"[load_results] reranker:   {len(reranker)} rows from {len(rr_parts)} files")
    print(f"[load_results] decision:   {len(decision)} rows from {len(dec_parts)} files ({len(dec_stale)} stale)")
    print(f"[load_results] latency:    {len(latency)} rows from {len(lat_parts)} files, "
          f"rerank_latency: {len(rerank_latency)} rows from {len(rlat_parts)} files")
    print(f"[load_results] skipped {len(gen_skipped) + len(rr_skipped)} partial files, "
          f"{len(gen_dups) + len(rr_dups)} duplicates; all checks passed")
    return generation if text else generation.drop(columns=TEXT_FIELDS), reranker, sources


def _source_row(e):
    return {
        "kind": e["kind"], "path": str(e["path"].relative_to(RESULT_DIR)), "dataset": e["dataset"],
        "generator": e.get("generator"), "condition": e["condition"], "k": e.get("k"), "threshold": e.get("threshold"),
    }


def _ensure_cache():
    if not (CACHE_DIR / "fingerprint.txt").exists() or (CACHE_DIR / "fingerprint.txt").read_text() != _fingerprint():
        print("[load_results] result files changed since the last build, rebuilding the cache...")
        build(force=True)


def load_generation(text=False, generator="BioMedLM"):
    """
    Per-query generation table. text=True adds the query, generated and gold answer.
    generator: short name or list of short names to keep (default BioMedLM, so that analyses
    written for BioMedLM alone are not mixed with other generators); None = every generator.
    """
    _ensure_cache()
    df = _filter_generator(pd.read_parquet(CACHE_DIR / "generation.parquet"), generator)
    if text:
        txt = pd.read_parquet(CACHE_DIR / "generation_text.parquet")
        df = df.merge(txt, on=GEN_KEYS, how="left")
    return df


def _filter_generator(df, generator):
    if generator is None:
        return df
    keep = [generator] if isinstance(generator, str) else list(generator)
    return df[df["generator"].isin(keep)].reset_index(drop=True)


def load_decision(generator="BioMedLM"):
    """
    Per-query yes/no decision table (questions with a yes/no(/maybe) label only).
    Same keys as load_generation (GEN_KEYS) and the same generator filter: join with
    gen.merge(dec, on=GEN_KEYS, how="left").
    """
    _ensure_cache()
    return _filter_generator(pd.read_parquet(CACHE_DIR / "decision.parquet"), generator)


def _median_over_reps(df, keys):
    """One row per keys (without run-order columns): median of the numeric columns over the reps."""
    by = [c for c in keys if c != "rep"]
    num = [c for c in df.select_dtypes("number").columns if c not in by + ["rep", "order_position"]]
    first = [c for c in df.columns if c not in by + num + ["rep", "order_position"]]   # node, gpu, same_as_main
    agg = {**{c: "median" for c in num}, **{c: "first" for c in first}}
    out = df.groupby(by, dropna=False, sort=False).agg(agg).reset_index()
    out["n_reps"] = df.groupby(by, dropna=False, sort=False).size().to_numpy()
    return out


def load_latency(generator=None, aggregate=None):
    """
    Per-request latency of the generators (evaluation/measure_latency.py).
    aggregate=None : one row per repetition (keys LATENCY_KEYS)
    aggregate="median": one row per (run, GEN_KEYS) query, median over the repetitions
                        (joins with load_generation on GEN_KEYS, after choosing a run).
    generator: same filter as load_generation, but every generator by default (BioMedLM was not measured).
    Times in ms, memory in MB; tpot_ms = decode_ms / decode_steps.
    """
    _ensure_cache()
    df = _filter_generator(pd.read_parquet(CACHE_DIR / "latency.parquet"), generator)
    if aggregate == "median":
        df = _median_over_reps(df, LATENCY_KEYS)
    elif aggregate is not None:
        raise ValueError("aggregate must be None or 'median'")
    return df


def load_rerank_latency(aggregate=None):
    """
    Per-query compressor latency: time to score all candidate sentences of the query
    (inference.rerank, batches of 16 pairs, as in the pipeline). aggregate as in load_latency.
    """
    _ensure_cache()
    df = pd.read_parquet(CACHE_DIR / "rerank_latency.parquet")
    if aggregate == "median":
        df = _median_over_reps(df, RERANK_LATENCY_KEYS)
    elif aggregate is not None:
        raise ValueError("aggregate must be None or 'median'")
    return df


def load_reranker():
    """Per-query reranker table (ranking metrics are NaN on PubMedQA: no sentence labels)."""
    _ensure_cache()
    return pd.read_parquet(CACHE_DIR / "reranker.parquet")


def load_sources():
    """Which file each block of rows comes from, skipped / duplicate files, and check results."""
    _ensure_cache()
    return pd.read_csv(CACHE_DIR / "sources.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--force", action="store_true", help="rebuild even if no result file changed")
    args = parser.parse_args()
    build(force=args.force)
