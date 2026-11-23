#!/bin/bash
# Submits the baseline (B0) runs: 3 datasets x {full, reranked} context assembling.
# Baseline models: ncbi/MedCPT-Cross-Encoder (reranker) + stanford-crfm/BioMedLM (generator).
#
# Runs too long for the 12h limit of shared-gpu are split into shards (query ranges,
# START_IDX/END_IDX), submitted as separate jobs that can run in parallel. Once they are all
# done, merge them (from evaluation/, in the tmqa env):
#   python mergeShards.py result/PubMedQA_RAG/generation/baseline_B0
#   python mergeShards.py result/PubMedQA_RAG/reranker/baseline_B0/full
#   python mergeShards.py result/PubMedQA_RAG/reranker/baseline_B0/reranked
#
# Run from anywhere:   bash scripts/submit_baseline_B0.sh
# Dry run (print the sbatch commands, submit nothing):   DRY_RUN=1 bash scripts/submit_baseline_B0.sh

REPO_DIR="/home/users/v/vollert/TM-QA-combined"
cd "$REPO_DIR" || exit 1

# dataset label | pool path (relative to evaluation/) | shards in full mode | shards in reranked mode
# Shard counts from timing extrapolation (100-query reranked tests: ~41-58 min per 100 queries).
RUNS=(
    "BioASQ-training14b|test_pool.json|1|1"
    "PubMedQA_Oracle|pubmedqa_oracle_pool_fixed.json|1|1"
    "PubMedQA_RAG|../data/PubMedQA/pubmedqa_rag_pool_fixed.json|2|3"
)

submit() {  # dataset pool mode start end n_shards
    local dataset=$1 pool=$2 mode=$3 start=$4 end=$5 n_shards=$6
    local name="Baseline_B0_${dataset}_${mode}" start_var="" end_var=""
    if [ "$n_shards" -gt 1 ]; then
        name="${name}_q${start}-${end}"
        start_var=$start end_var=$end
    fi
    # Variables are passed via --export so nothing leaks from the calling shell
    # (e.g. a stray DEBUG_N) into the baseline runs.
    local cmd=(sbatch
        --job-name="$name"
        --gres=gpu:nvidia_geforce_rtx_3090:1
        --time=12:00:00
        --export="ALL,DEBUG_N=,START_IDX=${start_var},END_IDX=${end_var},\
MODEL_NAME_RERANKER=ncbi/MedCPT-Cross-Encoder,\
MODEL_NAME_GEN=stanford-crfm/BioMedLM,\
TEST_RERANKER=true,\
DATASET=${dataset},\
POOL_PATH=${pool},\
MODE_CONTEXT_ASSEMBLING=${mode},\
MAX_NEW_TOKEN=256,\
REPETITION_PENALTY=1.2,\
OUTPUT_DIR_RERANKER_RESULT=result/${dataset}/reranker/baseline_B0/${mode},\
OUTPUT_DIR_GEN=result/${dataset}/generation/baseline_B0"
        scripts/run_testing_pipeline.sh)
    if [ -n "$DRY_RUN" ]; then
        printf '%q ' "${cmd[@]}"; echo
    else
        "${cmd[@]}"
    fi
}

for entry in "${RUNS[@]}"; do
    IFS='|' read -r dataset pool shards_full shards_reranked <<< "$entry"
    pool_size=$(python3 -c "import json,sys; print(len(json.load(open(sys.argv[1]))))" "evaluation/${pool}") || exit 1
    for mode in full reranked; do   # full first, then reranked
        n_shards=$shards_full
        [ "$mode" = reranked ] && n_shards=$shards_reranked
        shard_size=$(( (pool_size + n_shards - 1) / n_shards ))   # ceil
        for (( start=0; start<pool_size; start+=shard_size )); do
            end=$(( start + shard_size < pool_size ? start + shard_size : pool_size ))
            submit "$dataset" "$pool" "$mode" "$start" "$end" "$n_shards"
        done
    done
done
