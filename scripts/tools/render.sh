#!/usr/bin/env bash
# Render a scene to PNG frames, then (optionally) encode to MP4.
#
#   scripts/tools/render.sh <scene.blend> <out_dir> [--frames A-B] [--mp4 out.mp4] [encode options...]
#
# Frames go to <out_dir>/0001.png ...; --mp4 runs encode.sh on them afterwards
# (extra options such as --step 2 or --audio file.wav are passed to encode.sh).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
[[ $# -lt 2 ]] && { sed -n '2,8p' "$0" | sed 's/^# \{0,1\}//'; exit 1; }
BLEND="$1"; OUT="$2"; shift 2
FRAMES=(); MP4=""; ENC=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --frames) FRAMES=(--frames "$2"); shift 2;;
    --mp4) MP4="$2"; shift 2;;
    *) ENC+=("$1"); shift;;
  esac
done
"$ROOT/scripts/tools/run_blender.sh" "$BLEND" "$ROOT/scripts/tools/render_frames.py" -- --out "$OUT" ${FRAMES[@]+"${FRAMES[@]}"}
if [[ -n "$MP4" ]]; then
  "$ROOT/scripts/tools/encode.sh" "$OUT" "$MP4" ${ENC[@]+"${ENC[@]}"}
fi
