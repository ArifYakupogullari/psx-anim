#!/usr/bin/env bash
# PNG frames -> MP4 with a nearest-neighbour upscale (480x270 x4 = 1920x1080).
#
#   scripts/tools/encode.sh <frames_dir> <out.mp4> [options]
#
#   --fps N        frame rate of the PNG sequence (default 30)
#   --scale N      integer upscale factor (default 4)
#   --crf N        x264 quality, lower = better (default 14; dither noise needs bits)
#   --audio FILE   mux an audio track (AAC 192k), cut to the video length
#   --step N       hold every Nth frame N times (e.g. 2 = 15 fps animation on a 30 fps timeline)
#
# Frames are read in name order (*.png). Colour is tagged BT.709 so players
# don't shift it; chroma is 4:2:0 (yuv420p) for compatibility.
set -euo pipefail

usage() { sed -n '2,14p' "$0" | sed 's/^# \{0,1\}//'; exit 1; }
[[ $# -lt 2 ]] && usage

IN="$1"; OUT="$2"; shift 2
FPS=30; SCALE=4; CRF=14; AUDIO=""; STEP=1
while [[ $# -gt 0 ]]; do
  case "$1" in
    --fps) FPS="$2"; shift 2;;
    --scale) SCALE="$2"; shift 2;;
    --crf) CRF="$2"; shift 2;;
    --audio) AUDIO="$2"; shift 2;;
    --step) STEP="$2"; shift 2;;
    *) echo "unknown option $1"; usage;;
  esac
done

[[ -d "$IN" ]] || { echo "ERROR: $IN is not a directory" >&2; exit 1; }
N=$(find "$IN" -maxdepth 1 -name '*.png' | wc -l | tr -d ' ')
[[ "$N" -gt 0 ]] || { echo "ERROR: no PNG frames in $IN" >&2; exit 1; }
mkdir -p "$(dirname "$OUT")"

VF="scale=iw*${SCALE}:ih*${SCALE}:flags=neighbor:out_color_matrix=bt709:out_range=tv,format=yuv420p"
if [[ "$STEP" -gt 1 ]]; then
  # keep every STEPth frame, then duplicate it back up to FPS
  VF="select='not(mod(n\,${STEP}))',setpts=N/(${FPS}/${STEP})/TB,fps=${FPS},${VF}"
fi

CMD=(ffmpeg -hide_banner -loglevel warning -stats -y
     -framerate "$FPS" -pattern_type glob -i "$IN/*.png")
[[ -n "$AUDIO" ]] && CMD+=(-i "$AUDIO")
CMD+=(-sws_flags neighbor -vf "$VF"
      -c:v libx264 -preset slow -tune animation -crf "$CRF"
      -colorspace bt709 -color_primaries bt709 -color_trc bt709 -color_range tv
      -movflags +faststart)
[[ -n "$AUDIO" ]] && CMD+=(-c:a aac -b:a 192k -shortest)
CMD+=("$OUT")

echo "[encode] $N frames @ ${FPS} fps, x${SCALE} nearest -> $OUT"
"${CMD[@]}"
ffprobe -v error -select_streams v:0 -show_entries stream=width,height,r_frame_rate,pix_fmt,nb_frames \
  -show_entries format=duration,bit_rate -of default=nw=1 "$OUT" | sed 's/^/[encode] /'
