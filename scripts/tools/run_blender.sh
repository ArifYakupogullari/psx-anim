#!/usr/bin/env bash
# Run a bpy script headlessly against a .blend and log everything to logs/.
#
#   scripts/tools/run_blender.sh <file.blend | -> <script.py> [-- script args...]
#
# Use "-" instead of a .blend to start from an empty factory scene.
# Blender is found via $BLENDER, then `blender` on PATH, then /Applications.
# Startup is always --factory-startup (no user prefs/add-ons, reproducible)
# and -Y off: scripts embedded in .blend files never auto-run.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MIN_VERSION="5.0.1"

find_blender() {
  if [[ -n "${BLENDER:-}" ]]; then echo "$BLENDER"; return; fi
  if command -v blender >/dev/null 2>&1; then command -v blender; return; fi
  if [[ -x /Applications/Blender.app/Contents/MacOS/Blender ]]; then
    echo /Applications/Blender.app/Contents/MacOS/Blender; return
  fi
  echo "ERROR: Blender not found. Set BLENDER=/path/to/blender" >&2
  exit 2
}

if [[ $# -lt 2 ]]; then
  sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'
  exit 1
fi

BLEND="$1"; SCRIPT="$2"; shift 2
if [[ "${1:-}" == "--" ]]; then shift; fi
BL="$(find_blender)"

# Version check (Blender prints e.g. "Blender 5.2.2 LTS")
VER="$("$BL" --version 2>/dev/null | head -1 | awk '{print $2}')"
if [[ "$(printf '%s\n%s\n' "$MIN_VERSION" "$VER" | sort -V | head -1)" != "$MIN_VERSION" ]]; then
  echo "ERROR: Blender $VER found, need >= $MIN_VERSION" >&2
  exit 2
fi

mkdir -p "$ROOT/logs"
STAMP="$(date +%Y%m%d-%H%M%S)"
LOG="$ROOT/logs/$(basename "${SCRIPT%.py}")_${STAMP}.log"

ARGS=(-b --factory-startup -Y)
if [[ "$BLEND" != "-" ]]; then ARGS+=("$BLEND"); fi
ARGS+=(--python-exit-code 1 --python "$SCRIPT")

{
  echo "# $(date -Iseconds)  Blender $VER  ($BL)"
  echo "# blend:  $BLEND"
  echo "# script: $SCRIPT $*"
} > "$LOG"

set +e
"$BL" "${ARGS[@]}" -- "$@" 2>&1 | tee -a "$LOG"
STATUS=${PIPESTATUS[0]}
set -e
echo "# exit $STATUS" >> "$LOG"
echo "[run_blender] log: $LOG (exit $STATUS)" >&2
exit "$STATUS"
