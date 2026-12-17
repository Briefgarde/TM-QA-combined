#!/bin/bash
# Debug runs of one new generator through the real pipeline (DEBUG_N queries), then the checks.
# Usage: sbatch ... logs/debug_generators.sh <HF model name> <short name>
MODEL=$1; SHORT=$2; STEPS=${3:-12345c}   # which runs to do: 1-5 below, c = checks
W=/home/users/v/vollert/TM-QA-generators
ROOT=result/debug/2026-12-08_generators_n20
export REPO_DIR=$W DEBUG_N=20 START_IDX= END_IDX= MODEL_NAME_GEN=$MODEL USE_CHAT_TEMPLATE=true GEN_DTYPE=bfloat16 \
       MAX_NEW_TOKEN=256 MAX_CONTEXT_TOKEN=8192 REPETITION_PENALTY=1.0 USE_NEWLINE_STOP=false BATCH_SIZE_GEN=8 \
       TEST_RERANKER=false RANDOM_SEED=42
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
n=0
run() {  # dataset pool mode [reranker]
    n=$((n+1)); [[ $STEPS == *$n* ]] || return 0
    local bs=8; [ "$3" = full ] && bs=4
    echo; echo "################ $SHORT | $1 | $3 ${4:-} ################"
    BATCH_SIZE_GEN=$bs DATASET=$1 POOL_PATH=$2 MODE_CONTEXT_ASSEMBLING=$3 MODEL_NAME_RERANKER=${4:-} \
    OUTPUT_DIR_GEN=$ROOT/$1/generation/$SHORT/$3 bash $W/scripts/run_testing_pipeline.sh || echo "!!!! FAILED $1 $3"
}
run BioASQ-training14b test_pool.json none
run BioASQ-training14b test_pool.json reranked ../models/B1_MedCPT-FT
run BioASQ-training14b test_pool.json full
run PubMedQA_Oracle pubmedqa_oracle_pool_fixed.json full
run PubMedQA_RAG ../data/PubMedQA/pubmedqa_rag_pool_fixed.json full
[[ $STEPS == *c* ]] || exit 0
echo; echo "################ checks ################"
cd $W/evaluation && /home/users/v/vollert/.conda/envs/tmqa/bin/python ../logs/debug_generators_check.py "$MODEL" "$ROOT"
