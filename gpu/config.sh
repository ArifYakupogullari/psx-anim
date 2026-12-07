# Shared settings for everything in gpu/: the GPU steps (Kimodo motions, Qwen3-TTS voices). Sourced by the
# setup, submit and job scripts and by sync.sh. No secrets and nothing personal in here: your machine or
# cluster goes in gpu/site.sh (not in git; start from gpu/site.example.sh).
#
# Where the GPU steps run:
#   this machine     the default: an NVIDIA GPU with >= 24 GB and Apptainer; everything stays under $STORE
#   a SLURM cluster  GPU_HOST etc. in gpu/site.sh; the scripts run there from $STORE, sync.sh moves files
# this file's folder, whether bash or zsh (your terminal on macOS) sources it
if [[ -n "${BASH_SOURCE[0]:-}" ]]; then _psx_cfg="${BASH_SOURCE[0]}"
elif [[ -n "${ZSH_VERSION:-}" ]]; then eval '_psx_cfg="${(%):-%x}"'
else _psx_cfg="$0"; fi
GPU_DIR="$(cd "$(dirname "$_psx_cfg")" && pwd)"; unset _psx_cfg
[[ -f "$GPU_DIR/site.sh" ]] && source "$GPU_DIR/site.sh"

# --- where ---------------------------------------------------------------
GPU_HOST="${GPU_HOST:-}"                          # empty: this machine; else the cluster's login node
GPU_USER="${GPU_USER:-${USER:-$(id -un)}}"        # your user name on GPU_HOST
GPU_SOCK="${GPU_SOCK:-$HOME/.ssh/psx-gpu.sock}"   # shared SSH connection you open yourself (README "GPU steps")
ACCOUNT="${ACCOUNT:-}"                            # sbatch -A, if the cluster wants one
SLURM_GPUS="${SLURM_GPUS:-1}"                     # sbatch --gpus-per-node, e.g. A40:1
STORE="${STORE:-$(dirname "$GPU_DIR")/gpu_store}" # containers, weights (~30 GB) and outputs; on a cluster,
                                                  # project storage (not $HOME: quotas)

# SLURM when sbatch is here and we are not inside a job already; otherwise this machine's GPU.
# GPU_RUN=local or GPU_RUN=slurm forces one.
gpu_slurm() {
  case "${GPU_RUN:-auto}" in slurm) return 0;; local) return 1;; esac
  [[ -z "${SLURM_JOB_ID:-}" ]] && command -v sbatch >/dev/null
}
gpu_local_check() {
  command -v nvidia-smi >/dev/null || { echo "ERROR: no NVIDIA GPU here (nvidia-smi missing). Run the GPU steps" \
    "on a machine that has one, or set GPU_HOST in gpu/site.sh for a SLURM cluster (README \"GPU steps\")." >&2; exit 1; }
}

# --- container + model ---------------------------------------------------
# Base image: NVIDIA's NGC PyTorch 25.11 (torch 2.8), pulled from NGC (public, no login). A readable local
# .sif path also works here. (On C3SE's Vera the site's own copy of this image is not user-readable, hence NGC.)
BASE_IMAGE="${BASE_IMAGE:-docker://nvcr.io/nvidia/pytorch:25.11-py3}"
SIF="$STORE/kimodo.sif"
KIMODO_REPO="https://github.com/nv-tlabs/kimodo.git"
KIMODO_COMMIT="e1c219c99b4b94ba48be1fb6a1cbc64ecee4c954"   # main @ 2026-10-15 (SOMA-RP-v1.2)
KIMODO_MODEL="${KIMODO_MODEL:-kimodo-soma-rp-v1.2}"
KIMODO_HF_REPO="nvidia/Kimodo-SOMA-RP-v1.2"
# Text encoder: Kimodo's denoiser was trained on these exact embeddings
# (LLM2Vec on Llama-3-8B-Instruct, 4096-d). It cannot be swapped for another LLM.
LLAMA_REPO="meta-llama/Meta-Llama-3-8B-Instruct"      # gated: request access on HF
LLM2VEC_MNTP="McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp"
LLM2VEC_SUP="McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp-supervised"

# HF cache under $STORE (weights ~17 GB for Kimodo, ~9 GB for the voices, a few dozen files)
export HF_HOME="$STORE/hf"
# ...but the token stays private in your home dir (cluster project storage is group-readable)
export HF_TOKEN_PATH="${HF_TOKEN_PATH:-$HOME/.cache/huggingface/token}"
export HF_HUB_DISABLE_TELEMETRY=1

# --- Qwen3-TTS (voices; gpu/tts_setup.sh, gpu/tts_job.sbatch) ----------
# Apache-2.0 code and weights; public repos (no token needed). Pinned to the commits checked 2026-12-06.
TTS_SIF="$STORE/tts.sif"
TTS_DESIGN_REPO="Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"
TTS_DESIGN_REV="5ecdb67327fd37bb2e042aab12ff7391903235d3"
TTS_BASE_REPO="Qwen/Qwen3-TTS-12Hz-1.7B-Base"
TTS_BASE_REV="fd4b254389122332181a7c3db7f27e918eec64e3"
# Optional (`tts_setup.sh custom`): Qwen's preset voices (Ryan, Aiden, ...) with per-line emotion, Apache-2.0
TTS_CUSTOM_REPO="Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
TTS_CUSTOM_REV="0c0e3051f131929182e2c023b9537f8b1c68adfe"
# Optional, only if you run `tts_setup.sh asr`: Whisper transcribes every take so wrong or
# skipped words are caught without listening (MIT licence).
ASR_REPO="openai/whisper-large-v3-turbo"
ASR_REV="41f01f3fe87f28c78e2fbf8b568835947dd65ed9"
