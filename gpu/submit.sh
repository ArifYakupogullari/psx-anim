#!/usr/bin/env bash
# A Kimodo motion batch:  bash gpu/submit.sh [gpu/prompts.yaml] [run_name]
#   ONLY=test_wave bash gpu/submit.sh             # just some ids
# Validates the YAML first. Then, on a SLURM login node: sbatch (log: logs/kimodo_<jobid>.log).
# Anywhere else (a PC with an NVIDIA GPU, or inside a SLURM allocation): runs right here (log: logs/kimodo_<run>.log).
# Results: $STORE/out/<run>; gpu/sync.sh pull <run> copies them to motions/raw/.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source gpu/config.sh
PROMPTS="${1:-gpu/prompts.yaml}"
RUN="${2:-$(date +%Y%m%d-%H%M%S)}"
mkdir -p logs
export ONLY="${ONLY:-}"              # via the environment: sbatch --export=ALL,ONLY=a,b would split on the comma
apptainer exec "$SIF" python gpu/generate.py --prompts "$PROMPTS" --out /dev/null --validate
if gpu_slurm; then
  sbatch ${ACCOUNT:+-A "$ACCOUNT"} --gpus-per-node="$SLURM_GPUS" --export=ALL gpu/job.sbatch "$PROMPTS" "$RUN"
else
  gpu_local_check
  echo "running on this machine's GPU (log: logs/kimodo_$RUN.log)"
  bash gpu/job.sbatch "$PROMPTS" "$RUN" 2>&1 | tee "logs/kimodo_$RUN.log"
fi
echo "run name: $RUN   (results: $STORE/out/$RUN)"
