#!/bin/bash
# Submits one stage of the hyperparameter search as a Slurm job array, sized
# from models/finetuning/hp_search_config.py. Run from the project root.
#
#   bash scripts/submit_hp_search.sh <noise|A|B|C> [extra sbatch args]
#
# Prints the job id, so stages can be chained, e.g.:
#   NOISE=$(bash scripts/submit_hp_search.sh noise)
#   A=$(bash scripts/submit_hp_search.sh A)
#   B=$(bash scripts/submit_hp_search.sh B --dependency=afterok:$A)
#   C=$(bash scripts/submit_hp_search.sh C --dependency=afterok:$A:$B)
# (afterok on an array waits for every task. If one task fails, the dependent
#  stage never starts: resubmit the failed stage, finished trials are skipped.)
#
# Limit parallelism with e.g. --array throttling: SLURM_ARRAY_LIMIT=5 bash scripts/submit_hp_search.sh A

set -euo pipefail

STAGE="${1:?usage: submit_hp_search.sh <noise|A|B|C> [sbatch args]}"
shift

N=$(cd models/finetuning && python3 hp_search_config.py "$STAGE")
LIMIT="${SLURM_ARRAY_LIMIT:+%$SLURM_ARRAY_LIMIT}"

# Full-data confirmation runs (stage C) need more time than proxy runs.
TIME="04:00:00"
if [ "$STAGE" = "C" ]; then
    TIME="12:00:00"
fi

sbatch --parsable \
    --array="0-$((N - 1))${LIMIT}" \
    --job-name="hp_${STAGE}" \
    --time="$TIME" \
    "$@" \
    scripts/hp_search.sh "$STAGE"
