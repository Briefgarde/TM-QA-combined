"""
Merges the result files of a run that was split into shards (START_IDX / END_IDX in
testingScript.py) back into a single result file, as if the run had been done in one job.

Averaged metrics are RECOMPUTED from the per-query results (with the same functions
testingScript.py uses), never averaged from the shard averages, so shards of different
sizes are weighted correctly.

Usage (run from evaluation/, in the tmqa env):
    # Merge every complete group of shards found in a folder (generation or reranker results):
    python mergeShards.py result/PubMedQA_RAG/generation/baseline_B0
    python mergeShards.py result/PubMedQA_RAG/reranker/baseline_B0/reranked

    # Or merge an explicit list of shard files (e.g. when a shard was re-run and the
    # folder holds two files for the same range):
    python mergeShards.py fileA.json fileB.json fileC.json [--out merged.json]

    # Check what would be merged without writing anything:
    python mergeShards.py result/PubMedQA_RAG/generation/baseline_B0 --dry-run

Each group must cover the whole pool exactly once (no gaps, no overlaps), otherwise
nothing is written for that group and the problem is reported.
The merged file is written next to the shards, with "_merged" in its name, in the same
format as a normal result file (plus a "merged_from" list in its metadata).
"""
import sys
sys.path.append('../')

from saveResult import _model_slug  # same file names as testingScript.py (no hidden '.._' names)
import argparse
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

# Metadata keys that legitimately differ between shards of the same run.
SHARD_KEYS = {"start_idx", "end_idx", "n_queries", "debug_n", "timestamp"}


def load(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def kind_of(payload: dict) -> str | None:
    if "per_query_results" in payload:
        return "generation"
    if "ranked_output" in payload:
        return "reranker"
    return None


def is_shard(payload: dict) -> bool:
    meta = payload.get("metadata", {})
    if "start_idx" not in meta or "merged_from" in meta:
        return False  # old file without range info, or an already merged file
    return (meta["start_idx"], meta["end_idx"]) != (0, meta["pool_size"])


def group_key(kind: str, payload: dict) -> str:
    """Everything in the metadata except the shard range: shards of one run share it."""
    meta = {k: v for k, v in payload["metadata"].items() if k not in SHARD_KEYS}
    return kind + "|" + json.dumps(meta, sort_keys=True)


def check_coverage(shards: list[tuple[Path, dict]]) -> list[str]:
    """Returns a list of problems (empty if the shards cover the pool exactly once)."""
    problems = []
    pool_size = shards[0][1]["metadata"]["pool_size"]
    expected_start = 0
    for path, payload in shards:
        meta = payload["metadata"]
        start, end = meta["start_idx"], meta["end_idx"]
        if start > expected_start:
            problems.append(f"gap: queries [{expected_start}:{start}] are missing")
        elif start < expected_start:
            problems.append(f"overlap: {path.name} starts at {start}, but queries up to {expected_start} are already covered")
        expected_start = max(expected_start, end)
    if expected_start < pool_size:
        problems.append(f"gap: queries [{expected_start}:{pool_size}] are missing")

    # ids must be unique across shards (ranked_output only has ids for files saved after this change)
    entries = [e for _, p in shards for e in (p.get("per_query_results") or p.get("ranked_output"))]
    ids = [e.get("id") for e in entries]
    if all(i is not None for i in ids) and len(set(ids)) != len(ids):
        problems.append("duplicate query ids across shards")
    if len(entries) != pool_size:
        problems.append(f"{len(entries)} queries in total, expected {pool_size}")
    return problems


def merge_generation(shards: list[tuple[Path, dict]]) -> dict:
    from inference.generate import average_generation_metrics
    per_query = [e for _, p in shards for e in p["per_query_results"]]
    meta = dict(shards[0][1]["metadata"])
    meta.update(start_idx=0, end_idx=meta["pool_size"], n_queries=len(per_query))
    meta["merged_from"] = [path.name for path, _ in shards]
    return {
        "metadata": meta,
        "averaged_metrics": average_generation_metrics(per_query),
        "per_query_results": per_query,
    }


def merge_reranker(shards: list[tuple[Path, dict]]) -> dict:
    from inference.rerank import evaluate_reranker_dataset
    ranked_output = [e for _, p in shards for e in p["ranked_output"]]
    meta = dict(shards[0][1]["metadata"])
    metrics = evaluate_reranker_dataset(
        [e["candidates"] for e in ranked_output],
        [{"reranker_time_ms": e["reranker_time_ms"],
          "reranker_input_tokens": e["reranker_input_tokens"]} for e in ranked_output],
        threshold=meta["threshold"],
        k_values=meta["k_values"],
    )
    meta.update(start_idx=0, end_idx=meta["pool_size"], n_queries=len(ranked_output),
                timestamp=datetime.now().strftime("%Y%m%d_%H%M%S"))
    meta["merged_from"] = [path.name for path, _ in shards]
    return {"metadata": meta, "metrics": metrics, "ranked_output": ranked_output}


def merged_filename(kind: str, payload: dict) -> str:
    """Same naming as saveResult.py, with "_merged" in place of the shard tag."""
    meta = payload["metadata"]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if kind == "generation":
        gen = meta["generationMetadata"]
        model_slug = _model_slug(gen["modelGenName"])
        return f"{model_slug}_top{gen['topk']}_{gen['modeContextAssembling']}_{meta['split']}_merged_{timestamp}.json"
    model_slug = _model_slug(meta["model"])
    return f"{model_slug}_merged_{timestamp}_thresh{meta['threshold']}.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+", help="one result folder, or a list of shard files")
    parser.add_argument("--out", help="output file (only when merging an explicit list of files)")
    parser.add_argument("--dry-run", action="store_true", help="report the groups, write nothing")
    args = parser.parse_args()

    paths = [Path(p) for p in args.paths]
    explicit_files = not (len(paths) == 1 and paths[0].is_dir())
    if explicit_files:
        files = paths
    else:
        files = sorted(paths[0].glob("*.json"))
    if args.out and not explicit_files:
        parser.error("--out can only be used with an explicit list of shard files")

    groups = defaultdict(list)
    for path in files:
        payload = load(path)
        kind = kind_of(payload)
        if kind is None or not is_shard(payload):
            if explicit_files:
                sys.exit(f"ERROR: {path} is not a shard result file (no query range, or not a shard)")
            continue  # in folder mode, silently skip full runs, merged files and other files
        groups[group_key(kind, payload)].append((path, payload))

    if not groups:
        sys.exit("No shard files found.")
    if explicit_files and len(groups) > 1:
        sys.exit("ERROR: the given files belong to different runs (their settings differ).")

    n_failed = 0
    for key, shards in groups.items():
        kind = key.split("|", 1)[0]
        shards.sort(key=lambda s: (s[1]["metadata"]["start_idx"], s[1]["metadata"]["end_idx"]))
        meta = shards[0][1]["metadata"]
        if kind == "generation":
            label = f"generation {meta['generationMetadata']['modeContextAssembling']} top{meta['generationMetadata']['topk']}"
        else:
            label = f"reranker thresh{meta['threshold']}"
        print(f"\n[{label}] {meta.get('dataset')}, pool of {meta['pool_size']} queries")
        for path, p in shards:
            print(f"   [{p['metadata']['start_idx']}:{p['metadata']['end_idx']}]  {path.name}")

        problems = check_coverage(shards)
        if problems:
            n_failed += 1
            print("   NOT MERGED:")
            for problem in problems:
                print(f"     - {problem}")
            continue
        if args.dry_run:
            print("   OK (dry run, nothing written)")
            continue

        merged = merge_generation(shards) if kind == "generation" else merge_reranker(shards)
        out_path = Path(args.out) if args.out else shards[0][0].parent / merged_filename(kind, merged)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(merged, f, indent=2, ensure_ascii=False)
        print(f"   -> {out_path}")

    if n_failed:
        sys.exit(f"\n{n_failed} group(s) could not be merged, see above.")


if __name__ == "__main__":
    main()
