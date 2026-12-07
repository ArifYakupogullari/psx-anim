#!/usr/bin/env bash
# Lay the 2D overlay frames over a shot's 3D frames, upscale x4 nearest-neighbour, encode.
#
#   scripts/tools/composite.sh <frames_dir> <overlay_dir> <out.mp4> [options]
#
#   --fps N        frame rate (default 30)
#   --scale N      integer upscale factor (default 4: 480x270 -> 1920x1080)
#   --crf N        x264 quality (default 14, as encode.sh)
#   --audio FILE   mux an audio track (AAC 192k), cut to the video length
#   --step N       hold every Nth 3D frame (15 fps animation); the overlay stays at full rate
#
# Both dirs hold 480x270 PNGs read in name order (frame 1 = first frame of the shot).
#  - overlay_dir missing or empty: pass-through (same result as encode.sh).
#  - frames_dir missing or empty (card shots): the overlay alone over opaque black.
#  - both present: the length is the 3D frames' length; overlay frames past it are ignored,
#    a shorter overlay simply ends.
# Overlay happens in RGB at 480x270, then the nearest upscale, then yuv420p with BT.709
# tags: the same x264 settings as encode.sh (-preset slow -tune animation, faststart).
set -euo pipefail

usage() { sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'; exit 1; }
[[ $# -lt 3 ]] && usage

FR="$1"; OV="$2"; OUT="$3"; shift 3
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

count() { [[ -d "$1" ]] && find "$1" -maxdepth 1 -name '*.png' | wc -l | tr -d ' ' || echo 0; }
NF=$(count "$FR"); NO=$(count "$OV")
[[ "$NF" -gt 0 || "$NO" -gt 0 ]] || { echo "ERROR: no PNG frames in $FR or $OV" >&2; exit 1; }
mkdir -p "$(dirname "$OUT")"

UP="scale=iw*${SCALE}:ih*${SCALE}:flags=neighbor:out_color_matrix=bt709:out_range=tv,format=yuv420p"
HOLD=""
if [[ "$STEP" -gt 1 ]]; then
  HOLD=",select='not(mod(n\,${STEP}))',setpts=N/(${FPS}/${STEP})/TB,fps=${FPS}"
fi

CMD=(ffmpeg -hide_banner -loglevel warning -stats -y)
if [[ "$NF" -gt 0 && "$NO" -gt 0 ]]; then
  MODE="3D frames ($NF) + overlay ($NO)"
  CMD+=(-framerate "$FPS" -pattern_type glob -i "$FR/*.png"
        -framerate "$FPS" -pattern_type glob -i "$OV/*.png")
  FC="[0:v]format=rgb24${HOLD}[b];[1:v]format=rgba[o];[b][o]overlay=0:0:format=rgb:eof_action=pass:repeatlast=0,${UP}[v]"
elif [[ "$NF" -gt 0 ]]; then
  MODE="3D frames ($NF), no overlay (pass-through)"
  CMD+=(-framerate "$FPS" -pattern_type glob -i "$FR/*.png")
  FC="[0:v]format=rgb24${HOLD},${UP}[v]"
else
  MODE="overlay only ($NO, card shot over black)"
  CMD+=(-f lavfi -i "color=c=black:s=480x270:r=${FPS}"
        -framerate "$FPS" -pattern_type glob -i "$OV/*.png")
  FC="[0:v]format=rgb24[b];[1:v]format=rgba[o];[b][o]overlay=0:0:format=rgb:shortest=1,${UP}[v]"
fi
AIDX=$(( NF > 0 && NO > 0 ? 2 : (NF > 0 ? 1 : 2) ))
[[ -n "$AUDIO" ]] && CMD+=(-i "$AUDIO")
CMD+=(-filter_complex "sws_flags=neighbor;${FC}" -map "[v]")
[[ -n "$AUDIO" ]] && CMD+=(-map "${AIDX}:a" -c:a aac -b:a 192k -shortest)
CMD+=(-c:v libx264 -preset slow -tune animation -crf "$CRF"
      -colorspace bt709 -color_primaries bt709 -color_trc bt709 -color_range tv
      -movflags +faststart "$OUT")

echo "[composite] $MODE @ ${FPS} fps, x${SCALE} nearest -> $OUT"
"${CMD[@]}"
ffprobe -v error -select_streams v:0 -show_entries stream=width,height,r_frame_rate,pix_fmt,nb_frames \
  -show_entries format=duration,bit_rate -of default=nw=1 "$OUT" | sed 's/^/[composite] /'
