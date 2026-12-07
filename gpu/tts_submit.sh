#!/usr/bin/env bash
# A voice run (Qwen3-TTS):  bash gpu/tts_submit.sh [gpu/tts/lines.json] [run_name]
#   ONLY=lasse,mats bash gpu/tts_submit.sh        # only these voices or line ids
# Checks the lines file first. Then, on a SLURM login node: sbatch (log: logs/tts_<jobid>.log).
# Anywhere else (a PC with an NVIDIA GPU, or inside a SLURM allocation): runs right here (log: logs/tts_<run>.log).
# Results: $STORE/out/tts/<run>; gpu/sync.sh voices <run> copies them to audio/voices/raw/.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source gpu/config.sh
LINES="${1:-gpu/tts/lines.json}"
RUN="${2:-$(date +%Y%m%d-%H%M%S)}"
mkdir -p logs
export ONLY="${ONLY:-}"              # via the environment: sbatch --export=ALL,ONLY=a,b would split on the comma
# validate with the same ONLY, so a name that matches nothing stops here instead of costing a GPU job
apptainer exec "$TTS_SIF" python gpu/tts_generate.py --lines "$LINES" --out /dev/null --validate ${ONLY:+--only "$ONLY"}
if gpu_slurm; then
  sbatch ${ACCOUNT:+-A "$ACCOUNT"} --gpus-per-node="$SLURM_GPUS" --export=ALL gpu/tts_job.sbatch "$LINES" "$RUN"
else
  gpu_local_check
  echo "running on this machine's GPU (log: logs/tts_$RUN.log)"
  bash gpu/tts_job.sbatch "$LINES" "$RUN" 2>&1 | tee "logs/tts_$RUN.log"
fi
echo "run name: $RUN   (results: $STORE/out/tts/$RUN)"
