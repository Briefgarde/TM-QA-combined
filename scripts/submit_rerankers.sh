#!/bin/bash
# Submits the reranked-mode runs for other (non-biomedical) rerankers, same settings as the
# baseline B0 so the results compare directly with MedCPT:
#   MiniLM-L6 : cross-encoder/ms-marco-MiniLM-L6-v2 (most downloaded reranker on HF, MS MARCO)
#   bge-m3    : BAAI/bge-reranker-v2-m3            (multilingual, widely cited)
# Only the reranked mode is needed: full / none / random / gold don't use the reranker and are
# already covered by B0 and submit_context_modes.sh.
#
# Output (relative to evaluation/):
#   generation : result/<dataset>/generation/reranked_<reranker>/
#   reranker   : result/<dataset>/reranker/<reranker>/      (NDCG/MAP/MRR, thresholds 0.3/0.5/0.7)
# Job names: Rerank_<reranker>_<dataset>[_q<start>-<end>]
#
# PubMedQA_RAG is split in 3 shards (same split as B0 reranked). Merge once done (from evaluation/):
#   python mergeShards.py result/PubMedQA_RAG/generation/reranked_<reranker>
#   python mergeShards.py result/PubMedQA_RAG/reranker/<reranker>
#
# Run from anywhere:   bash scripts/submit_rerankers.sh
# Dry run (print the sbatch commands, submit nothing):   DRY_RUN=1 bash scripts/submit_rerankers.sh

REPO_DIR="/home/users/v/vollert/TM-QA-combined"
cd "$REPO_DIR" || exit 1

# short name | HF model
RERANKERS=(
    # "MiniLM-L6|cross-encoder/ms-marco-MiniLM-L6-v2"   # done Dec 2026 (results merged)
    # "bge-m3|BAAI/bge-reranker-v2-m3"                  # done Dec 2026 (results merged)
    "MedCPT-FT|../models/B1_MedCPT-FT"                  # B1: official finetuned MedCPT (path relative to evaluation/)
)
# dataset label | pool path (relative to evaluation/) | shards
DATASETS=(
    "BioASQ-training14b|test_pool.json|1"
    "PubMedQA_Oracle|pubmedqa_oracle_pool_fixed.json|1"
    "PubMedQA_RAG|../data/PubMedQA/pubmedqa_rag_pool_fixed.json|3"
)

submit() {  # short model dataset pool start end n_shards
    local short=$1 model=$2 dataset=$3 pool=$4 start=$5 end=$6 n_shards=$7
    local name="Rerank_${short}_${dataset}" start_var="" end_var=""
    if [ "$n_shards" -gt 1 ]; then
        name="${name}_q${start}-${end}"
        start_var=$start end_var=$end
    fi
    # Variables are passed via --export so nothing leaks from the calling shell (e.g. a stray DEBUG_N).
    local cmd=(sbatch
        --job-name="$name"
        --gres=gpu:nvidia_geforce_rtx_3090:1
        --time=12:00:00
        --export="ALL,DEBUG_N=,START_IDX=${start_var},END_IDX=${end_var},\
MODEL_NAME_RERANKER=${model},\
MODEL_NAME_GEN=stanford-crfm/BioMedLM,\
TEST_RERANKER=true,\
DATASET=${dataset},\
POOL_PATH=${pool},\
MODE_CONTEXT_ASSEMBLING=reranked,\
MAX_NEW_TOKEN=256,\
REPETITION_PENALTY=1.2,\
OUTPUT_DIR_RERANKER_RESULT=result/${dataset}/reranker/${short},\
OUTPUT_DIR_GEN=result/${dataset}/generation/reranked_${short}"
        scripts/run_testing_pipeline.sh)
    if [ -n "$DRY_RUN" ]; then
        printf '%q ' "${cmd[@]}"; echo
    else
        "${cmd[@]}"
    fi
}

for rr in "${RERANKERS[@]}"; do
    IFS='|' read -r short model <<< "$rr"
    for ds in "${DATASETS[@]}"; do
        IFS='|' read -r dataset pool n_shards <<< "$ds"
        pool_size=$(python3 -c "import json,sys; print(len(json.load(open(sys.argv[1]))))" "evaluation/${pool}") || exit 1
        shard_size=$(( (pool_size + n_shards - 1) / n_shards ))   # ceil
        for (( start=0; start<pool_size; start+=shard_size )); do
            end=$(( start + shard_size < pool_size ? start + shard_size : pool_size ))
            submit "$short" "$model" "$dataset" "$pool" "$start" "$end" "$n_shards"
        done
    done
done
