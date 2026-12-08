#!/bin/bash
# Submits the generation runs of the instruction-tuned generators (models/generators.py):
#   MedGemma-4B : google/medgemma-4b-it     biomedical, instruction-tuned (4.3B)
#   Qwen2.5-3B  : Qwen/Qwen2.5-3B-Instruct  general-purpose, instruction-tuned (3.1B)
#   Qwen2.5-7B  : Qwen/Qwen2.5-7B-Instruct  general-purpose, instruction-tuned (7.6B)
# on the same context conditions as BioMedLM (B0 + references + other rerankers + B1):
#   none, full, random (seed 42), gold (BioASQ only), reranked with each reranker in RERANKERS
#   (top-k modes run k = 1, 2, 3, 5 in the same job, as for BioMedLM).
#
# Generator settings (identical for the three models):
#   chat template, prompts from models/generators.py, bfloat16, greedy decoding,
#   MAX_CONTEXT_TOKEN=8192 (prompt budget 8192 - 256: every PubMedQA 'full' context fits, ~90% of
#   BioASQ ones; BioMedLM only had 1024 - 256), MAX_NEW_TOKEN=256, REPETITION_PENALTY=1.0
#   (the penalty also applies to the prompt tokens, i.e. it discourages copying from the context),
#   USE_NEWLINE_STOP=false (the models end their turn themselves), BATCH_SIZE_GEN=8 (4 in mode full:
#   prompts up to ~8k tokens, Qwen2.5-7B ran out of memory at 8 on a 24 GB GPU).
#
# Output (relative to evaluation/):  result/<dataset>/generation/<generator>/<condition>/
#   <condition> = none | full | random | gold | reranked_<reranker>
# Job names: Gen_<generator>_<dataset>_<condition>[_q<start>-<end>]
# Sharded runs: merge once done (from evaluation/, in the tmqa env), e.g.
#   python mergeShards.py result/PubMedQA_RAG/generation/Qwen2.5-7B/reranked_MedCPT
#
# The results land in the shared result tree: the analysis loader and score_decisions.py must know
# the generator column (this branch), otherwise they would mix the runs with BioMedLM's.
#
# Run from anywhere:   bash scripts/submit_generators.sh
# Dry run:             DRY_RUN=1 bash scripts/submit_generators.sh
# Subsets:             GENERATORS_SEL="Qwen2.5-3B" DATASETS_SEL="BioASQ-training14b" CONDITIONS_SEL="none full" bash ...
# GPU request (default: any >=24 GB GPU, Ampere / Ada / Hopper; never Blackwell, torch 2.6 fails there):
#   GPU_ARGS="--partition=private-kalousis-gpu --gres=gpu:1" bash scripts/submit_generators.sh

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR" || exit 1

GPU_ARGS="${GPU_ARGS:---partition=shared-gpu --gres=gpu:1,VramPerGpu:24G --constraint=COMPUTE_TYPE_AMPERE|COMPUTE_TYPE_ADA|COMPUTE_TYPE_HOPPER --exclude=gpu035}"
TIME_LIMIT="${TIME_LIMIT:-12:00:00}"

# short name | HF model
GENERATORS=(
    "MedGemma-4B|google/medgemma-4b-it"
    "Qwen2.5-3B|Qwen/Qwen2.5-3B-Instruct"
    "Qwen2.5-7B|Qwen/Qwen2.5-7B-Instruct"
)
# reranker short name | model (path relative to evaluation/)
RERANKERS=(
    "MedCPT|ncbi/MedCPT-Cross-Encoder"
    "MedCPT-FT|../models/B1_MedCPT-FT"
    "bge-m3|BAAI/bge-reranker-v2-m3"
    "MiniLM-L6|cross-encoder/ms-marco-MiniLM-L6-v2"
)
# dataset label | pool path (relative to evaluation/) | modes (gold needs sentence labels: BioASQ only)
DATASETS=(
    "BioASQ-training14b|test_pool.json|none full random gold"
    "PubMedQA_Oracle|pubmedqa_oracle_pool_fixed.json|none full random"
    "PubMedQA_RAG|../data/PubMedQA/pubmedqa_rag_pool_fixed.json|none full random"
)

# Number of shards per generator, dataset and kind of condition, so that each job stays well under
# the 12h limit. single = none / full (one generation pass), topk = random / gold / reranked
# (four passes, k = 1, 2, 3, 5). Default 1; set from the debug timings (see below).
shards() {  # generator dataset mode -> number of shards
    local gen=$1 dataset=$2 mode=$3 kind=topk
    case $mode in none|full) kind=single ;; esac
    case "$gen|$dataset|$kind" in
        *"|PubMedQA_RAG|topk")    echo "${SHARDS_RAG_TOPK:-1}" ;;
        *"|PubMedQA_RAG|single")  echo "${SHARDS_RAG_SINGLE:-1}" ;;
        *) echo 1 ;;
    esac
}

selected() {  # value "list" -> true if list is empty or contains value
    [ -z "$2" ] && return 0
    [[ " $2 " == *" $1 "* ]]
}

submit() {  # gen_short gen_model dataset pool mode condition reranker start end n_shards
    local gshort=$1 gmodel=$2 dataset=$3 pool=$4 mode=$5 cond=$6 reranker=$7 start=$8 end=$9 n_shards=${10}
    local name="Gen_${gshort}_${dataset}_${cond}" start_var="" end_var=""
    if [ "$n_shards" -gt 1 ]; then
        name="${name}_q${start}-${end}"
        start_var=$start end_var=$end
    fi
    # Variables are passed via --export so nothing leaks from the calling shell (e.g. a stray DEBUG_N).
    # TEST_RERANKER=false: the reranker metrics already exist (B0 / reranker runs / B1); in reranked
    # mode the reranker still runs, for the context.
    # shellcheck disable=SC2206
    local cmd=(sbatch
        --job-name="$name"
        $GPU_ARGS
        --time="$TIME_LIMIT"
        --export="ALL,REPO_DIR=${REPO_DIR},DEBUG_N=,START_IDX=${start_var},END_IDX=${end_var},\
MODEL_NAME_GEN=${gmodel},\
USE_CHAT_TEMPLATE=true,\
GEN_DTYPE=bfloat16,\
MODEL_NAME_RERANKER=${reranker},\
TEST_RERANKER=false,\
DATASET=${dataset},\
POOL_PATH=${pool},\
MODE_CONTEXT_ASSEMBLING=${mode},\
RANDOM_SEED=42,\
MAX_NEW_TOKEN=256,\
MAX_CONTEXT_TOKEN=8192,\
REPETITION_PENALTY=1.0,\
USE_NEWLINE_STOP=false,\
BATCH_SIZE_GEN=$( [ "$mode" = full ] && echo 4 || echo 8 ),\
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,\
OUTPUT_DIR_GEN=result/${dataset}/generation/${gshort}/${cond}"
        scripts/run_testing_pipeline.sh)
    if [ -n "$DRY_RUN" ]; then
        printf '%q ' "${cmd[@]}"; echo
    else
        "${cmd[@]}"
    fi
}

for g in "${GENERATORS[@]}"; do
    IFS='|' read -r gshort gmodel <<< "$g"
    selected "$gshort" "$GENERATORS_SEL" || continue
    for ds in "${DATASETS[@]}"; do
        IFS='|' read -r dataset pool modes <<< "$ds"
        selected "$dataset" "$DATASETS_SEL" || continue
        pool_size=$(python3 -c "import json,sys; print(len(json.load(open(sys.argv[1]))))" "evaluation/${pool}") || exit 1
        # condition list: "mode|condition folder|reranker model"
        conds=()
        for m in $modes; do conds+=("$m|$m|"); done
        for rr in "${RERANKERS[@]}"; do
            IFS='|' read -r rshort rmodel <<< "$rr"
            conds+=("reranked|reranked_${rshort}|${rmodel}")
        done
        for c in "${conds[@]}"; do
            IFS='|' read -r mode cond reranker <<< "$c"
            selected "$cond" "$CONDITIONS_SEL" || continue
            n_shards=$(shards "$gshort" "$dataset" "$mode")
            shard_size=$(( (pool_size + n_shards - 1) / n_shards ))   # ceil
            for (( start=0; start<pool_size; start+=shard_size )); do
                end=$(( start + shard_size < pool_size ? start + shard_size : pool_size ))
                submit "$gshort" "$gmodel" "$dataset" "$pool" "$mode" "$cond" "$reranker" "$start" "$end" "$n_shards"
            done
        done
    done
done
