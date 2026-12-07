#!/usr/bin/env bash
# Kimodo batch generation on one GPU. The Llama-3-8B text encoder (~16 GB bf16) + Kimodo (~1 GB) need
# ~17 GB of VRAM (Vera: an A40; a 24 GB card such as an RTX 3090/4090 also fits). Start it with
# gpu/submit.sh: on a cluster that sbatches this file (account and GPU from gpu/site.sh), on a single
# machine it runs this file directly with bash.
#SBATCH -J kimodo
#SBATCH -t 0-01:00:00
#SBATCH -o logs/%x_%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source gpu/config.sh

PROMPTS="${1:-gpu/prompts.yaml}"
RUN="${2:-$(date +%Y%m%d-%H%M%S)}"
OUT="$STORE/out/$RUN"
echo "job ${SLURM_JOB_ID:-local} on $(hostname)  prompts=$PROMPTS  out=$OUT"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# Weights were downloaded on the login node; never touch the network here.
apptainer exec --nv \
  --env "HF_HOME=$HF_HOME,HF_HUB_OFFLINE=1,TRANSFORMERS_OFFLINE=1,TEXT_ENCODER_MODE=local" \
  "$SIF" python gpu/generate.py --prompts "$PROMPTS" --out "$OUT" ${ONLY:+--only "$ONLY"}

cp "$PROMPTS" "$OUT/prompts.yaml"
echo "$RUN" > "$STORE/out/LATEST"
echo "finished: $OUT"
