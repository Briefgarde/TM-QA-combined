import json
from datetime import datetime
from pathlib import Path
import os


def _model_slug(model_path_or_name: str) -> str:
    """File-name-safe model name: "ncbi/MedCPT-Cross-Encoder" -> "ncbi_MedCPT-Cross-Encoder",
    "../models/B1_MedCPT-FT" -> "models_B1_MedCPT-FT" (no leading "." that would hide the file)."""
    parts = [p for p in model_path_or_name.split("/") if p not in ("", ".", "..")]
    return "_".join(parts)

def save_results_reranker(
    scored: list[list[dict]],
    metadata: list[dict],
    metrics: dict,
    model_path_or_name: str,
    threshold: float,
    k_values: list[int],
    output_dir: str = ".",
    query_ids: list | None = None,
    run_metadata: dict | None = None,
    filename_suffix: str = ""
) -> None:
    """
    Saves ranked output and evaluation metrics to JSON files.

    Args:
        scored             : Output of rerank() calls — list of ranked candidate lists.
        metadata           : List of per-query metadata dicts from rerank().
        metrics            : Output of evaluate_reranker_dataset().
        model_path_or_name : Model identifier, used in filename.
        threshold          : Threshold used for binary label computation.
        k_values           : k values used in evaluation.
        output_dir         : Directory to write output files.
        query_ids          : Optional pool ids, one per query, stored in each ranked_output entry
                             (lets mergeShards.py check that shards don't overlap).
        run_metadata       : Optional extra metadata (dataset, pool, query range...) added to
                             the file's "metadata" block.
        filename_suffix    : Optional tag inserted in the filename, e.g. "_q0-1083" for a shard.
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_slug = _model_slug(model_path_or_name)

    # Fuse scored and metadata by query index
    fused = [
        {
            "reranker_time_ms": meta["reranker_time_ms"],
            "reranker_input_tokens": meta["reranker_input_tokens"],
            "candidates": candidates
        }
        for candidates, meta in zip(scored, metadata)
    ]
    if query_ids is not None:
        if len(query_ids) != len(fused):
            raise ValueError(f"{len(query_ids)} query_ids for {len(fused)} queries")
        fused = [{"id": qid, **entry} for qid, entry in zip(query_ids, fused)]

    results_payload = {
        "metadata": {
            "model": model_path_or_name,
            "threshold": threshold,
            "k_values": k_values,
            "timestamp": timestamp,
            "n_queries": len(scored),
            **(run_metadata or {})
        },
        "metrics": metrics,
        "ranked_output": fused
    }

    output_path = Path(output_dir) / f"{model_slug}{filename_suffix}_{timestamp}_thresh{threshold}.json"

    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results_payload, f, indent=2)

    print(f"Results saved to {output_path}")


def save_result_generation(
    per_query_results: list[dict],
    averaged: dict,
    metadata: dict,
    model_path_or_name: str,
    output_dir: str,
    filename_suffix: str = ""
) -> None:
    """
    Saves generation evaluation results to a single JSON file.

    Args:
        per_query_results  : Output of evaluate_generation_dataset(), one dict per query.
        averaged           : Macro-averaged metrics across queries.
        metadata           : Pipeline metadata dict containing generation and
                             reranking configuration.
        model_path_or_name : GenLM identifier, used in filename.
        output_dir         : Directory to write output file. Created if it does not exist.
        filename_suffix    : Optional tag inserted in the filename, e.g. "_q0-1083" for a shard.
    """
    

    payload = {
        "metadata": metadata,
        "averaged_metrics": averaged,
        "per_query_results": per_query_results
    }

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_slug = _model_slug(model_path_or_name)
    mode = metadata.get("generationMetadata", {}).get("modeContextAssembling", "unknown")
    k = metadata.get("generationMetadata", {}).get("topk", {})
    split = metadata.get("split", {})
    filename = f"{model_slug}_top{k}_{mode}_{split}{filename_suffix}_{timestamp}.json"

    output_path = Path(output_dir) / filename
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print(f"Generation results saved to {output_path}")