#!/usr/bin/env bash
# One-time Kimodo setup. Needs internet: on a single machine run it from the project folder, on a cluster
# on a LOGIN node from the synced copy (cd $STORE && ...):   bash gpu/setup.sh [build|weights|check|all]
#
#   build    build $STORE/kimodo.sif from gpu/kimodo.def (~10-20 min)
#   weights  download Kimodo + LLM2Vec + Llama-3-8B-Instruct into $STORE/hf (~17 GB)
#   check    print versions, cache contents and GPU visibility (no downloads)
#   all      build + weights + check (default)
#
# HuggingFace token: needed once, for the gated meta-llama repo. Either
#   apptainer exec $STORE/kimodo.sif hf auth login     (stores it in $HF_TOKEN_PATH, in your home)
# or put `export HF_TOKEN=hf_...` in ~/.psx-anim.env (chmod 600). Never in $STORE: on a cluster,
# project storage is readable by the whole group. The script never prints it.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source gpu/config.sh
[[ -f "$HOME/.psx-anim.env" ]] && source "$HOME/.psx-anim.env"

STEP="${1:-all}"
mkdir -p "$STORE"/{hf,out,logs,build}

build() {
  case "$BASE_IMAGE" in
    docker://*) BOOT=docker; FROM="${BASE_IMAGE#docker://}";;
    /*)         BOOT=localimage; FROM="$BASE_IMAGE"
                [[ -r "$FROM" ]] || { echo "ERROR: $FROM is not readable" >&2; exit 1; };;
    *)          echo "ERROR: BASE_IMAGE must be docker://... or an absolute .sif path" >&2; exit 1;;
  esac
  sed -e "s|@BOOTSTRAP@|$BOOT|g" -e "s|@FROM@|$FROM|g" -e "s|@KIMODO_COMMIT@|$KIMODO_COMMIT|g" \
      gpu/kimodo.def > "$STORE/build/kimodo.def"
  # Build in node-local tmp (fast, no quota); only the final .sif lands in $STORE
  export APPTAINER_TMPDIR="${TMPDIR:-/tmp}/apptainer-$USER"
  export APPTAINER_CACHEDIR="$APPTAINER_TMPDIR/cache"
  mkdir -p "$APPTAINER_CACHEDIR"
  echo "== building $SIF from $BASE_IMAGE (kimodo @ ${KIMODO_COMMIT:0:7})"
  apptainer build --force "$SIF.tmp" "$STORE/build/kimodo.def"
  mv "$SIF.tmp" "$SIF"
  rm -rf "$APPTAINER_TMPDIR"
  ls -lh "$SIF"
}

weights() {
  [[ -f "$SIF" ]] || { echo "ERROR: $SIF missing, run: bash gpu/setup.sh build" >&2; exit 1; }
  if [[ -z "${HF_TOKEN:-}" && ! -s "$HF_TOKEN_PATH" ]]; then
    echo "ERROR: no HuggingFace token. Run:  apptainer exec $SIF hf auth login" >&2
    echo "       (with HF_TOKEN_PATH=$HF_TOKEN_PATH, set by gpu/config.sh)" >&2
    exit 1
  fi
  run() { apptainer exec --env "HF_HOME=$HF_HOME,HF_TOKEN_PATH=$HF_TOKEN_PATH" "$SIF" "$@"; }
  echo "== checking access to the gated $LLAMA_REPO"
  if ! run python - "$LLAMA_REPO" <<'EOF'
import sys
from huggingface_hub import HfApi
try:
    HfApi().auth_check(sys.argv[1])
    print("access OK")
except Exception as e:
    print(f"NO ACCESS: {type(e).__name__}. Request it at https://huggingface.co/{sys.argv[1]}")
    sys.exit(1)
EOF
  then exit 1; fi
  echo "== downloading (resumes if interrupted)"
  run hf download "$KIMODO_HF_REPO"
  run hf download "$LLM2VEC_MNTP"
  run hf download "$LLM2VEC_SUP"
  # safetensors only: skip original/consolidated.00.pth (another 16 GB copy)
  run hf download "$LLAMA_REPO" --exclude "original/*"
  du -sh "$HF_HOME"
  echo "files in HF cache: $(find "$HF_HOME" -type f | wc -l)"
}

check() {
  echo "== storage $STORE"; du -sh "$STORE"/* 2>/dev/null || true
  command -v C3SE_quota >/dev/null && C3SE_quota || true
  [[ -f "$SIF" ]] || { echo "no $SIF yet"; return; }
  apptainer exec --env "HF_HOME=$HF_HOME,HF_HUB_OFFLINE=1" "$SIF" python - "$KIMODO_MODEL" <<'EOF'
import os, sys, torch, transformers, kimodo
from kimodo.model.registry import KIMODO_MODELS
print("torch", torch.__version__, "| cuda available:", torch.cuda.is_available(), "| transformers", transformers.__version__)
print("kimodo commit", os.environ.get("KIMODO_COMMIT"))
print("model keys:", ", ".join(KIMODO_MODELS))
print("requested:", sys.argv[1], "OK" if sys.argv[1] in KIMODO_MODELS else "NOT FOUND - set KIMODO_MODEL in gpu/config.sh")
from huggingface_hub import scan_cache_dir
for r in scan_cache_dir().repos:
    print(f"  cached: {r.repo_id:60s} {r.size_on_disk/1e9:6.2f} GB")
EOF
}

case "$STEP" in
  build) build;;
  weights) weights;;
  check) check;;
  all) build; weights; check;;
  *) sed -n '2,15p' "$0"; exit 1;;
esac
