#!/usr/bin/env bash
# One-time Qwen3-TTS setup. Needs internet: on a single machine run it from the project folder, on a cluster
# on a LOGIN node from the synced copy (cd $STORE && ...):   bash gpu/tts_setup.sh [build|weights|custom|asr|check]
#
#   build    build $STORE/tts.sif from gpu/tts.def (official PyTorch image + pip qwen-tts 0.1.1; ~10-20 min)
#   weights  download the VoiceDesign + Base models into $STORE/hf (~9 GB, public, no token)
#   custom   optional: the CustomVoice model (~4.5 GB): preset voices (Ryan, Aiden) with per-line emotion
#   asr      optional: Whisper large-v3-turbo (~1.6 GB) so every take is transcribed and checked
#   check    versions, cached models, GPU visibility (no downloads)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source gpu/config.sh
STEP="${1:-}"
mkdir -p "$STORE"/{hf,out/tts,logs,build}

build() {
  export APPTAINER_TMPDIR="${TMPDIR:-/tmp}/apptainer-$USER"
  export APPTAINER_CACHEDIR="$APPTAINER_TMPDIR/cache"
  mkdir -p "$APPTAINER_CACHEDIR"
  echo "== building $TTS_SIF"
  apptainer build --force "$TTS_SIF.tmp" gpu/tts.def
  mv "$TTS_SIF.tmp" "$TTS_SIF"
  rm -rf "$APPTAINER_TMPDIR"
  ls -lh "$TTS_SIF"
}

run() { apptainer exec --env "HF_HOME=$HF_HOME" "$TTS_SIF" "$@"; }

weights() {
  [[ -f "$TTS_SIF" ]] || { echo "ERROR: $TTS_SIF missing, run: bash gpu/tts_setup.sh build" >&2; exit 1; }
  run hf download "$TTS_DESIGN_REPO" --revision "$TTS_DESIGN_REV"
  run hf download "$TTS_BASE_REPO" --revision "$TTS_BASE_REV"
  du -sh "$HF_HOME"
}

custom() {
  [[ -f "$TTS_SIF" ]] || { echo "ERROR: $TTS_SIF missing" >&2; exit 1; }
  run hf download "$TTS_CUSTOM_REPO" --revision "$TTS_CUSTOM_REV"
}

asr() {
  [[ -f "$TTS_SIF" ]] || { echo "ERROR: $TTS_SIF missing" >&2; exit 1; }
  run hf download "$ASR_REPO" --revision "$ASR_REV"
}

check() {
  [[ -f "$TTS_SIF" ]] || { echo "no $TTS_SIF yet"; return; }
  apptainer exec --nv --env "HF_HOME=$HF_HOME,HF_HUB_OFFLINE=1" "$TTS_SIF" python - <<'PY'
import torch, transformers, qwen_tts
from importlib.metadata import version
print("torch", torch.__version__, "| cuda available:", torch.cuda.is_available(), "| transformers", transformers.__version__,
      "| qwen-tts", version("qwen-tts"))
from huggingface_hub import scan_cache_dir
for r in scan_cache_dir().repos:
    if "TTS" in r.repo_id or "whisper" in r.repo_id:
        print(f"  cached: {r.repo_id:50s} {r.size_on_disk/1e9:6.2f} GB")
PY
}

case "$STEP" in
  build) build;;
  weights) weights;;
  custom) custom;;
  asr) asr;;
  check) check;;
  *) sed -n '2,11p' "$0" | sed 's/^# \{0,1\}//'; exit 1;;
esac
