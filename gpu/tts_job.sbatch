#!/usr/bin/env bash
# Qwen3-TTS voices on one GPU: up to three 1.7B models in bf16 (~5 GB each, loaded one after another)
# + Whisper if present, so ~10 GB of VRAM. ~240 takes (narrator voiced three ways): allow 2 h, only the
# time used counts. Start it with gpu/tts_submit.sh: on a cluster that sbatches this file (account and
# GPU from gpu/site.sh), on a single machine it runs this file directly with bash.
#SBATCH -J tts
#SBATCH -t 0-02:00:00
#SBATCH -o logs/%x_%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source gpu/config.sh
LINES="${1:-gpu/tts/lines.json}"
RUN="${2:-$(date +%Y%m%d-%H%M%S)}"
OUT="$STORE/out/tts/$RUN"
echo "job ${SLURM_JOB_ID:-local} on $(hostname)  lines=$LINES  out=$OUT"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
apptainer exec --nv --env "HF_HOME=$HF_HOME,HF_HUB_OFFLINE=1,TRANSFORMERS_OFFLINE=1" "$TTS_SIF" \
  python gpu/tts_generate.py --lines "$LINES" --out "$OUT" \
    --design "$TTS_DESIGN_REPO@$TTS_DESIGN_REV" --base "$TTS_BASE_REPO@$TTS_BASE_REV" \
    --custom "$TTS_CUSTOM_REPO@$TTS_CUSTOM_REV" --asr "$ASR_REPO@$ASR_REV" \
    ${ONLY:+--only "$ONLY"}
echo "$RUN" > "$STORE/out/tts/LATEST"
echo "finished: $OUT"
