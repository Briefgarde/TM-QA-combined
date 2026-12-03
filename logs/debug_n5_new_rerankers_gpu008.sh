#!/bin/bash
# One-off: DEBUG_N=5 test of two new rerankers on BioASQ (reranked mode), run inside the
# salloc 14677486 (gpu008), one job step per reranker, one after the other.
# Each step is cancelled as soon as the k=2 generation results are saved.
cd /home/users/v/vollert/TM-QA-combined || exit 1
ALLOC=14677486
DATE=$(date +%Y-%m-%d)

run_one() {  # short_name hf_model
    local short=$1 model=$2
    local name="n5_BioASQ-training14b_reranked_${short}"
    local out="result/debug/${DATE}_${name}"
    local log="logs/debug_${name}_gpu008_${ALLOC}.out"
    local step="dbg_${short}"
    echo "=== $(date +%H:%M:%S) start ${name} (${model}) -> evaluation/${out}, log ${log}"

    srun --jobid=$ALLOC --overlap --job-name="$step" env \
        DEBUG_N=5 START_IDX= END_IDX= \
        MODEL_NAME_RERANKER="$model" \
        MODEL_NAME_GEN=stanford-crfm/BioMedLM \
        TEST_RERANKER=true \
        DATASET=BioASQ-training14b POOL_PATH=test_pool.json \
        MODE_CONTEXT_ASSEMBLING=reranked \
        MAX_NEW_TOKEN=256 REPETITION_PENALTY=1.2 \
        OUTPUT_DIR_RERANKER_RESULT="${out}/reranker" \
        OUTPUT_DIR_GEN="${out}/generation" \
        bash scripts/run_testing_pipeline.sh > "$log" 2>&1 &
    local pid=$!

    # wait until the top-2 results are saved, or the step ends on its own (error, or finished)
    until grep -q "Generation results saved to .*_top2_reranked_" "$log" 2>/dev/null || ! kill -0 $pid 2>/dev/null; do
        sleep 15
    done
    if kill -0 $pid 2>/dev/null; then
        local stepid
        stepid=$(squeue -s -h -j $ALLOC -o "%i %j" | awk -v n="$step" '$2==n {print $1}')
        scancel "$stepid" && echo "    $(date +%H:%M:%S) top-2 saved -> cancelled step ${stepid}"
        wait $pid 2>/dev/null
    else
        wait $pid; echo "    $(date +%H:%M:%S) step ended BEFORE top-2 was saved (exit $?) -> check ${log}"
    fi
}

run_one MiniLM-L6 cross-encoder/ms-marco-MiniLM-L6-v2
run_one bge-m3    BAAI/bge-reranker-v2-m3
echo "ALL DONE $(date +%H:%M:%S)"
