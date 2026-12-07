#!/usr/bin/env bash
# End-to-end test after `gpu/sync.sh pull`: retarget every motion of a run
# onto the test character, build a test scene per motion, render each clip at
# its own length (3.5-4 s for the test prompts), encode to 1080p MP4.
# renders/test/test.mp4 = the slip-and-fall clip.
#
#   scripts/tools/e2e_test.sh [RUN]      (default: newest run in motions/raw/)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
RB=scripts/tools/run_blender.sh
RUN="${1:-$(ls -1t motions/raw | grep -v -e '^synthetic$' -e '^\.gitkeep$' | head -1)}"
[[ -n "$RUN" && -d "motions/raw/$RUN" ]] || { echo "no run in motions/raw/ (gpu/sync.sh pull first)"; exit 1; }
echo "== run $RUN"

$RB characters/testguy.blend scripts/lib/retarget.py -- --run "motions/raw/$RUN"

for npz in $(find "motions/raw/$RUN" -name '*.npz' | sort); do
  stem="$(basename "$npz" .npz)"
  case "$stem" in            # one face swap per clip, at a moment that suits the motion
    *slip*|*fall*) swap="40:surprised";;
    *celebrat*)    swap="30:happy";;
    *wave*)        swap="45:happy";;
    *)             swap="60:surprised";;
  esac
  frames="$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['frames'])" "motions/retargeted/${stem}__testguy.json")"
  scene="scenes/test_${stem#test_}.blend"   # test_wave_v00 -> scenes/test_wave_v00.blend (one prefix)
  $RB - scripts/build/build_test_scene.py -- --action "motions/retargeted/${stem}__testguy.blend" \
      --frames "$frames" --swap "$swap" --out "$scene"
  scripts/tools/render.sh "$scene" "renders/test/${stem}" --mp4 "renders/test/${stem}.mp4"
done

first_fall="$(ls renders/test/*slip*_v00.mp4 2>/dev/null | head -1 || true)"
[[ -n "$first_fall" ]] && cp "$first_fall" renders/test/test.mp4
echo "== foot slide (cm per contact frame, rig / Kimodo source), grounding and limbs below floor (cm):"
for j in motions/retargeted/*__testguy.json; do
  python3 - "$j" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
slide = "  ".join(f"{k} {v['mean_cm_per_frame']:.3f}/{v.get('source_mean_cm_per_frame', float('nan')):.3f}"
                  for k, v in d["foot_slide"].items())
g = d.get("grounding") or {}
gs = (f"offset {g['ground_offset_cm']:+.1f}, floor lift max {g['floor_lift_max_cm']:.1f}, "
      f"sole {g.get('contact_sole_cm_median', float('nan')):+.1f}") if g else "not grounded"
f = d.get("floor_ik") or {}
if "below_floor_max_cm_after" in f:
    b, a = f["below_floor_max_cm_before"], f["below_floor_max_cm_after"]
    fs = f"limbs below floor {max(b.values()):.1f} -> {max(a.values()):.1f}"
else:
    fs = "no floor IK"
print(f"  {d['action']:34s} {slide}   | {gs} | {fs}")
PY
done
ls -lh renders/test/*.mp4
