#!/bin/bash
# BioMedLM regression: master code vs generator-comparison code, same queries, same GPU -> identical outputs?
ROOT=result/debug/2026-12-09_biomedlm_regression
export DEBUG_N=8 START_IDX= END_IDX= MODEL_NAME_GEN=stanford-crfm/BioMedLM MODEL_NAME_RERANKER=ncbi/MedCPT-Cross-Encoder \
       TEST_RERANKER=false DATASET=BioASQ-training14b POOL_PATH=test_pool.json MAX_NEW_TOKEN=256 REPETITION_PENALTY=1.2 \
       USE_CHAT_TEMPLATE= GEN_DTYPE= BATCH_SIZE_GEN=4
for mode in reranked none; do
  MODE_CONTEXT_ASSEMBLING=$mode OUTPUT_DIR_GEN=$ROOT/master/$mode bash /home/users/v/vollert/TM-QA-combined/scripts/run_testing_pipeline.sh
  MODE_CONTEXT_ASSEMBLING=$mode OUTPUT_DIR_GEN=$ROOT/branch/$mode REPO_DIR=/home/users/v/vollert/TM-QA-generators \
      bash /home/users/v/vollert/TM-QA-generators/scripts/run_testing_pipeline.sh
done
cd /home/users/v/vollert/TM-QA-combined/evaluation && /home/users/v/vollert/.conda/envs/tmqa/bin/python - <<'PY'
import json, glob
root = "result/debug/2026-12-09_biomedlm_regression"
def load(side):
    out = {}
    for f in glob.glob(f"{root}/{side}/*/*.json"):
        d = json.load(open(f)); g = d["metadata"]["generationMetadata"]
        out[(g["modeContextAssembling"], g["topk"])] = d
    return out
m, b = load("master"), load("branch")
print("runs master", sorted(m), "branch", sorted(b))
for key in sorted(m):
    pm, pb = m[key]["per_query_results"], b[key]["per_query_results"]
    same_prompt = all(x["prompt"] == y["prompt"] for x, y in zip(pm, pb))
    same_gen = sum(x["generated"] == y["generated"] for x, y in zip(pm, pb))
    same_tok = all(x["generated_tokens"] == y["generated_tokens"] for x, y in zip(pm, pb))
    metrics = [k for k in m[key]["averaged_metrics"] if not k.endswith("time_ms")]
    dmax = max(abs(m[key]["averaged_metrics"][k] - b[key]["averaged_metrics"][k]) for k in metrics)
    print(f"{key}: prompts identical {same_prompt}, outputs identical {same_gen}/{len(pm)}, token counts identical {same_tok}, max metric diff {dmax:.2e}")
PY
