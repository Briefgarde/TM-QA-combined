#!/bin/bash
# Submits the reference context-mode runs (no reranker involved):
#   none   : no context (closed-book)                -> does context help at all?
#   random : k random candidate sentences (seed 42)  -> lower bound for a reranker
#   gold   : top-k sentences by gold relevance label -> upper bound for a reranker (BioASQ only:
#            PubMedQA pools have no sentence labels, testingScript.py refuses gold there)
# Same generator settings as the baseline B0 runs, so the results compare directly with them.
#
# Output: evaluation/result/<dataset>/generation/<mode>/   (e.g. result/PubMedQA_Oracle/generation/random)
# Job names: Ref_<dataset>_<mode>[_q<start>-<end>]
#
# Runs too long for the 12h limit of shared-gpu are split into shards (same split as B0:
# timings of the B0 jobs, random/gold ~ reranked, none ~ full). Once done, merge them
# (from evaluation/, in the tmqa env):
#   python mergeShards.py result/PubMedQA_RAG/generation/none
#   python mergeShards.py result/PubMedQA_RAG/generation/random
#
# Run from anywhere:   bash scripts/submit_context_modes.sh
# Dry run (print the sbatch commands, submit nothing):   DRY_RUN=1 bash scripts/submit_context_modes.sh

REPO_DIR="/home/users/v/vollert/TM-QA-combined"
cd "$REPO_DIR" || exit 1

# dataset label | pool path (relative to evaluation/) | mode:n_shards ...
RUNS=(
    "BioASQ-training14b|test_pool.json|none:1 random:1 gold:1"
    "PubMedQA_Oracle|pubmedqa_oracle_pool_fixed.json|none:1 random:1"
    "PubMedQA_RAG|../data/PubMedQA/pubmedqa_rag_pool_fixed.json|none:2 random:3"
)

submit() {  # dataset pool mode start end n_shards
    local dataset=$1 pool=$2 mode=$3 start=$4 end=$5 n_shards=$6
    local name="Ref_${dataset}_${mode}" start_var="" end_var=""
    if [ "$n_shards" -gt 1 ]; then
        name="${name}_q${start}-${end}"
        start_var=$start end_var=$end
    fi
    # Variables are passed via --export so nothing leaks from the calling shell (e.g. a stray DEBUG_N).
    # TEST_RERANKER=false: these modes don't use the reranker, so it is not even loaded.
    local cmd=(sbatch
        --job-name="$name"
        --gres=gpu:nvidia_geforce_rtx_3090:1
        --time=12:00:00
        --export="ALL,DEBUG_N=,START_IDX=${start_var},END_IDX=${end_var},\
MODEL_NAME_GEN=stanford-crfm/BioMedLM,\
TEST_RERANKER=false,\
DATASET=${dataset},\
POOL_PATH=${pool},\
MODE_CONTEXT_ASSEMBLING=${mode},\
RANDOM_SEED=42,\
MAX_NEW_TOKEN=256,\
REPETITION_PENALTY=1.2,\
OUTPUT_DIR_GEN=result/${dataset}/generation/${mode}"
        scripts/run_testing_pipeline.sh)
    if [ -n "$DRY_RUN" ]; then
        printf '%q ' "${cmd[@]}"; echo
    else
        "${cmd[@]}"
    fi
}

for entry in "${RUNS[@]}"; do
    IFS='|' read -r dataset pool modes <<< "$entry"
    pool_size=$(python3 -c "import json,sys; print(len(json.load(open(sys.argv[1]))))" "evaluation/${pool}") || exit 1
    for mode_shards in $modes; do
        mode="${mode_shards%%:*}"
        n_shards="${mode_shards#*:}"
        shard_size=$(( (pool_size + n_shards - 1) / n_shards ))   # ceil
        for (( start=0; start<pool_size; start+=shard_size )); do
            end=$(( start + shard_size < pool_size ? start + shard_size : pool_size ))
            submit "$dataset" "$pool" "$mode" "$start" "$end" "$n_shards"
        done
    done
done
