#!/bin/bash
# Debug runs (DEBUG_N queries) for the reference context modes none / random / gold,
# plus the standard reranked / full modes on BioASQ as a regression check.
#
# Every run gets its own self-explaining folder:
#   evaluation/result/debug/<date>_n<DEBUG_N>_<dataset>_ctx-<mode>/{generation,reranker}
# and a job name debug_n<DEBUG_N>_<dataset>_ctx-<mode> (log: logs/<job name>_<job id>.out).
#
# Run from anywhere:   bash scripts/submit_debug_context_modes.sh
# Dry run (print the sbatch commands, submit nothing):   DRY_RUN=1 bash scripts/submit_debug_context_modes.sh

REPO_DIR="/home/users/v/vollert/TM-QA-combined"
cd "$REPO_DIR" || exit 1

N="${N:-10}"
DATE=$(date +%Y-%m-%d)

# dataset | pool path (relative to evaluation/) | modes to run
# gold needs gold sentence labels -> BioASQ only (testingScript.py refuses it on PubMedQA).
RUNS=(
    "BioASQ-training14b|test_pool.json|none random gold reranked full"
    "PubMedQA_Oracle|pubmedqa_oracle_pool_fixed.json|none random"
    "PubMedQA_RAG|../data/PubMedQA/pubmedqa_rag_pool_fixed.json|none random"
)

for entry in "${RUNS[@]}"; do
    IFS='|' read -r dataset pool modes <<< "$entry"
    for mode in $modes; do
        name="n${N}_${dataset}_ctx-${mode}"
        out="result/debug/${DATE}_${name}"
        # Reranker metrics only in the reranked regression run (checks that saving still works);
        # the other modes don't need the reranker at all.
        test_reranker=false
        [ "$mode" = reranked ] && test_reranker=true
        cmd=(sbatch
            --job-name="debug_${name}"
            --gres=gpu:nvidia_geforce_rtx_3090:1
            --time=00:45:00
            --mem=32G
            --export="ALL,DEBUG_N=${N},START_IDX=,END_IDX=,\
MODEL_NAME_RERANKER=ncbi/MedCPT-Cross-Encoder,\
MODEL_NAME_GEN=stanford-crfm/BioMedLM,\
TEST_RERANKER=${test_reranker},\
DATASET=${dataset},\
POOL_PATH=${pool},\
MODE_CONTEXT_ASSEMBLING=${mode},\
RANDOM_SEED=42,\
MAX_NEW_TOKEN=256,\
REPETITION_PENALTY=1.2,\
OUTPUT_DIR_RERANKER_RESULT=${out}/reranker,\
OUTPUT_DIR_GEN=${out}/generation"
            scripts/run_testing_pipeline.sh)
        if [ -n "$DRY_RUN" ]; then
            printf '%q ' "${cmd[@]}"; echo
        else
            "${cmd[@]}"
        fi
    done
done
