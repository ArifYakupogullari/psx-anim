# psx-anim

Production pipeline for a short PS1/PSX-style animation, "From Hybrid to Hive": headless Blender (bpy)
for everything visual, NVIDIA Kimodo for text-to-motion, Qwen3-TTS for the voices, ffmpeg for
upscale/encode/audio. Output is 16:9: rendered at 480x270, upscaled 4x nearest-neighbour to 1920x1080.

It runs on **one machine** (a Linux PC with a strong NVIDIA GPU does everything), or split the way the
film was made: a laptop for Blender, the cut and the sound, and a **SLURM cluster** (Chalmers C3SE's
Vera) for the two GPU steps. See "GPU steps".

## Requirements

On the machine that renders, cuts and mixes (macOS or Linux):

| Tool | Tested | Notes |
|---|---|---|
| Blender | 5.2.2 LTS | needs >= 5.0.1; found via `$BLENDER`, then `blender` on PATH, then `/Applications/Blender.app` |
| ffmpeg | 9.0 (Homebrew) | needs libx264 |
| ruby | macOS built-in | only to read YAML (`sudo apt install ruby` on Linux) |
| python3, git, bash, rsync, ssh | macOS built-ins | standard library only; rsync can be Apple's openrsync |

No Python packages are installed: Blender scripts run in Blender's own Python (numpy included), the
rest uses the standard library (or re-runs itself in Blender's Python when it needs numpy). macOS only:
the `say` voices (scratch voices of the short, the long film's narrator).

For the GPU steps (here or on a cluster): Linux, an NVIDIA GPU with >= 24 GB (Kimodo needs ~17 GB, the
voices ~10 GB; the film used an A40), Apptainer >= 1.2, ~45 GB of disk for the containers and weights.

## Layout

```
assets/_incoming/      downloaded packs (zips or folders) - not in git
assets/library/        <pack>.blend + <pack>_contact.png + <pack>_import.txt (made by import_assets.py)
assets/LICENSES.md     one row per pack
characters/            prepared rigged characters (.blend, rebuilt by scripts)
faces/<character>/     64x64 expression PNGs, one file per expression
motions/raw/<run>/     Kimodo output copied from the GPU store (NPZ + BVH + manifest.json)
motions/retargeted/    <motion>__<character>.blend (one Action) + .json (foot-slide check)
scripts/lib/           shared bpy modules (psx, characters, faces, import_assets, retarget, soma, common)
scripts/build/         scripts that build things (test character, test scene, faces, synthetic motion)
scripts/tools/         wrappers: run_blender.sh, render.sh, encode.sh, e2e_test.sh, preview_character.py
gpu/                   the GPU steps (Kimodo, Qwen3-TTS): containers, jobs, prompts; site.sh = your machine/cluster
gpu_store/             containers, weights and GPU outputs when they run on this machine - not in git
scenes/  renders/  audio/  logs/
```

`.blend` files, renders, motions and media are gitignored: they are rebuilt by
the scripts. If you start hand-editing `.blend` files, track them with git-lfs.

## Running Blender headless

```bash
scripts/tools/run_blender.sh <file.blend | -> <script.py> -- [script args]
```

`-` starts from an empty scene. Always runs `--factory-startup` (no user
add-ons/prefs) and with auto-run of embedded scripts off. Full output goes to
`logs/<script>_<timestamp>.log`; the exit code is the script's.

## The PSX look (`scripts/lib/psx.py`)

```python
import psx
psx.apply(scene, psx.PSXSettings(wobble_px=2.0, fog_start=7, fog_end=26))
```

| Setting | Default | What it does |
|---|---|---|
| `width`, `height`, `fps` | 480, 270, 30 | EEVEE, 1 sample (no AA), pixel filter 0, Standard view transform |
| `texture_max_px` | 128 | every image downscaled to <= this; all image nodes use Closest |
| `flat_shading` | True | flat polygons |
| `wobble`, `wobble_px` | True, 2.0 | Geometry Nodes `PSX_Wobble` (pinned last in the stack): vertices snap to a `wobble_px` pixel grid in the active camera's screen space, every frame. 1 = subtle, 3+ = strong |
| `wobble_mode`, `wobble_world_grid` | SCREEN, 0.02 | `WORLD` snaps to a world grid instead |
| `affine`, `affine_strength` | True, 1.0 | PS1 affine texture warp (UVs interpolated in screen space, via a `psx_uvw` attribute). Big polygons warp more; subdivide floors |
| `fog`, `fog_start`, `fog_end`, `fog_color` | on, 6, 30 m | mist-pass distance fog in the compositor; world colour = fog colour |
| `dither`, `color_bits`, `dither_strength` | on, 5, 1.0 | the real PS1 4x4 ordered-dither table, then 5 bits per channel (15-bit colour), done in sRGB space. Output PNGs have exactly 32 levels per channel |
| `shadows` | False | PS1 had none: use `characters.add_blob_shadow()` |

Objects with the custom property `psx_no_wobble` are left unsnapped.

Look-dev scene (textured ground, boxes, fog pillars):

```bash
scripts/tools/run_blender.sh - scripts/build/psx_lookdev.py -- --out renders/lookdev/still.png [--wobble-px 3] [--no-affine] [--no-dither] [--no-fog]
scripts/tools/run_blender.sh - scripts/build/psx_lookdev.py -- --out renders/lookdev/dolly/f.png --frames 1-48
```

## Rendering and encoding

```bash
scripts/tools/render.sh scenes/x.blend renders/x/frames [--frames 1-120] [--mp4 renders/x/x.mp4] [encode options]
scripts/tools/encode.sh renders/x/frames renders/x/x.mp4 [--fps 30] [--scale 4] [--crf 14] [--audio audio/x.wav] [--step 2]
```

`encode.sh`: x264 `-preset slow -tune animation`, nearest-neighbour upscale
(`flags=neighbor`, `-sws_flags neighbor`), yuv420p, BT.709 tags, faststart.
CRF 14 gives ~4-14 Mbit/s (dither noise needs bits). `--step 2` holds every
2nd frame (15 fps animation on a 30 fps timeline, a cheap extra-PS1 feel).
`--audio` muxes AAC 192k cut to the video length.

## Assets

Imported so far (2026-12-06), both CC0:

- `ankers_construction_pack`: Low Poly Construction Pack by Anker's Assets
  (itch.io, formerly 'lowpolyassets'), 80 FBX props. It is modelled at roughly
  2x real size, so `assets/_incoming/ankers_construction_pack.json` sets a
  real-world height per item.
- `majadroid_construction_site`: 3D House Construction Site by Majadroid
  (OpenGameArt / itch.io). The pack's .blend copies and its all-in-one FBX are
  skipped (duplicates of the separate FBX files); its scale is metres (`"scale": 1`).

1. Drop the downloaded zip (or an extracted folder) into `assets/_incoming/`.
2. Import:

   ```bash
   scripts/tools/run_blender.sh - scripts/lib/import_assets.py -- [--pack NAME] [--force]
   ```

   Extracts each zip into its own folder (paths checked, nothing executed),
   imports FBX/GLB/GLTF/OBJ/.blend (one collection per file, one format per
   model if a pack ships several), converts to metres (auto: anything over
   25 m is assumed to be cm), applies rotation and scale, packs textures,
   marks collections as assets, and writes `assets/library/<pack>.blend`.
3. Look at `assets/library/<pack>_contact.png` (labelled 3/4 thumbnails with
   real sizes) and `<pack>_import.txt` (scale decisions; `CHECK` marks
   suspicious sizes).
4. Fix sizes if needed with `assets/_incoming/<pack>.json`, e.g.
   `{"scale": 0.01, "ground": true, "target_height": {"Worker": 1.78}, "skip": ["Demo.fbx"]}`,
   then rerun with `--force`.
5. Complete the pack's row in `assets/LICENSES.md` (author/URL/licence are
   read from the pack's licence/readme files; anything missing says ASK).

## Characters (`scripts/lib/characters.py`, `scripts/lib/faces.py`)

- `attach_prop(prop, armature, bone, location, rotation, scale)`: bone-parent with an
  offset in the bone's rest space; `prop_offset_from_world()` gives that offset
  from a prop you placed by hand.
- `new_texture()`, `paint_region(obj, img, color, vertex_groups=[...], z_range=(z0, z1))`:
  low-res body textures painted by vertex group and height band (that's how the
  hi-vis vest and its reflective stripes are made). `recolor_image()` hue-shifts
  an existing texture (e.g. orange vest to lime).
- `ensure_face_material(obj, name, head_group="Head")`: moves the front-facing
  head polygons to their own material with an image node (`FACE`) and maps them
  to the full face image.
- `add_blob_shadow(armature)`: translucent disc following the hips on the ground.
- Faces: put `faces/<character>/<expression>.png` (64x64). `faces.setup_face(obj, char)`
  packs them into one atlas; `faces.key_expressions(obj, char, [(1, "neutral"), (60, "surprised")])`
  keys the switch with constant interpolation (exact frames).

Placeholder character and faces (until real ones arrive):

```bash
scripts/tools/run_blender.sh - scripts/build/make_placeholder_faces.py -- --character testguy
scripts/tools/run_blender.sh - scripts/build/build_test_character.py          # -> characters/testguy.blend
scripts/tools/run_blender.sh characters/testguy.blend scripts/tools/preview_character.py -- --out renders/preview/testguy.png
```

`testguy` is a segmented PS1-style worker (hard hat, hi-vis vest) whose bones
carry the SOMA joint names at SOMA T-pose positions, so Kimodo motions map 1:1.

## GPU steps (Kimodo and Qwen3-TTS): this machine or a cluster

Two steps need a big NVIDIA GPU: Kimodo (motions) and Qwen3-TTS (voices). Each runs from one Apptainer
image (`kimodo.sif`, `tts.sif`, not a venv: on clusters the quota counts files) with its weights in
`$STORE/hf`. Settings are in `gpu/config.sh`; where they run is in `gpu/site.sh` (yours, not in git):

- **This machine** (no `gpu/site.sh`, the default): `$STORE` is `gpu_store/` in this folder. Every
  command below runs here, `gpu/sync.sh push` does nothing, and `pull`/`voices` copy from `gpu_store/`.
- **A SLURM cluster**: copy `gpu/site.example.sh` to `gpu/site.sh` and fill in the login node, user,
  account, GPU type and project storage. `gpu/sync.sh push` copies `gpu/` to `$STORE/gpu/` there; the
  setup and submit commands then run on a login node from `$STORE`, and `submit.sh` uses `sbatch`. Inside
  an allocation (`srun ... bash gpu/submit.sh`) they run on the node directly, as on a single machine.

Kimodo (github.com/nv-tlabs/kimodo, pinned to commit `e1c219c`, 2026-10-15) generates motion for
NVIDIA's SOMA skeleton (77 joints, Y up, 30 fps). It needs ~17 GB of VRAM, mostly for its text encoder
(LLM2Vec on Meta-Llama-3-8B-Instruct). Its image is built on NVIDIA's `nvcr.io/nvidia/pytorch:25.11-py3`
(torch 2.8), pulled from NGC. (On Vera, C3SE's own copy of that image is not user-readable, so it can't be
the build base.)

**Cluster connection.** Open one shared SSH connection per working session (you type the password and
2FA once); `sync.sh` and the commands below reuse it:

```bash
source gpu/config.sh && ssh -M -S "$GPU_SOCK" -o ControlPersist=8h -fN "$GPU_USER@$GPU_HOST"
```

Close it with `ssh -S "$GPU_SOCK" -O exit "$GPU_USER@$GPU_HOST"`. Scripted calls use `-o BatchMode=yes`
so a stale connection fails instead of falling back to a password prompt.

### One-time setup

1. On huggingface.co, request access to `meta-llama/Meta-Llama-3-8B-Instruct`
   (gated; usually approved quickly) and make a **read** token.
2. Cluster only: push the scripts (`gpu/sync.sh push`), log in (`ssh -S "$GPU_SOCK" "$GPU_USER@$GPU_HOST"`)
   and `cd` to `$STORE`. On a single machine, stay in this folder.
3. Build, log in to Hugging Face, download:

   ```bash
   bash gpu/setup.sh build                                   # ~15-30 min (pulls ~9 GB), makes kimodo.sif
   source gpu/config.sh && apptainer exec "$SIF" hf auth login   # paste the token; stored in ~/.cache/huggingface/token
   bash gpu/setup.sh weights                                 # ~17 GB into $STORE/hf
   bash gpu/setup.sh check
   ```

   The token stays in your home directory (cluster project storage is group-readable).
   Alternative: `export HF_TOKEN=...` in `~/.psx-anim.env` with `chmod 600`.

4. Optional: check that both LLM2Vec LoRA adapters really load (the text
   encoder prints a harmless `MISSING lora` warning on its first load attempt):

   ```bash
   source gpu/config.sh
   apptainer exec --nv --env HF_HOME=$HF_HOME,HF_HUB_OFFLINE=1,TRANSFORMERS_OFFLINE=1 $SIF python gpu/check_encoder.py
   # on a cluster, prefix: srun -A $ACCOUNT --gpus-per-node=$SLURM_GPUS -t 0:15:00
   ```

   It compares the merged and stacked weights with the adapter files and ends
   with `RESULT: OK` (checked 2026-12-06).

Vera note: A40 jobs get 16 CPU cores per GPU automatically. Do **not** add
`--cpus-per-task` to `gpu/job.sbatch`: SLURM rejects any other number.

### Generating motions

1. Edit `gpu/prompts.yaml` (id, prompt, duration <= 10 s, variants, seed).
2. Submit (cluster: `gpu/sync.sh push` first, then run it on the login node from `$STORE`):

   ```bash
   bash gpu/submit.sh                       # ONLY=id1,id2 bash gpu/submit.sh reruns some ids
   ```

   `submit.sh` validates the YAML, then runs `gpu/job.sbatch`: with `sbatch` on a cluster (1 h limit;
   the test batch takes minutes; log `$STORE/logs/kimodo_<jobid>.log`), directly on a single machine
   (log `logs/kimodo_<run>.log`).
3. Copy the results here and retarget:

   ```bash
   gpu/sync.sh runs                 # list runs
   gpu/sync.sh pull [RUN]           # -> motions/raw/RUN/ (default: latest)
   scripts/tools/run_blender.sh characters/testguy.blend scripts/lib/retarget.py -- --run motions/raw/RUN
   ```

Per motion you get `<id>_vNN.npz` (Kimodo NPZ plus joint names, rest joints,
fps, prompt), `<id>_vNN.bvh` (standard T-pose, cm) and `manifest.json` (prompt,
seed, model, Kimodo commit, job id).

### Retargeting (`scripts/lib/retarget.py`)

Global-rotation transfer from SOMA onto any rig: each mapped bone gets
Kimodo's global rotation turned into Blender's Z-up frame, applied on top of
its rest orientation; only the hips translate (scaled by hip height), so limbs
never stretch. Rest directions are aligned per bone, so A-pose rigs work too
(bone twist is not corrected). Mappings: `scripts/lib/retarget_maps/soma.json`
(SOMA-named rigs) and `mixamo.json`; `--map auto` picks one, `--map file.json`
for anything else (SOMA joint name -> bone name).

Grounding (on by default, `--no-ground` for raw Kimodo heights) is measured on
the character's own skinned mesh: one constant offset puts the soles on z = 0
while Kimodo marks foot contact and the body is upright (Kimodo's standing
feet sit ~1 cm above its T-pose, and every model's boots differ), and a floor
clamp lifts the hips wherever pelvis/spine/head geometry would go below the
floor (lying, sitting), smoothed over +-2 frames. Arms and legs are not
clamped (lifting the body for a hand would make it pop); floor IK does those.

Floor IK (on by default, `--no-floor-ik` to skip) runs after grounding:
wherever an arm (upper arm, forearm, hand) or a leg (thigh, shin, foot) would
go more than 5 mm below z = 0 (Kimodo pushes hands and forearms up to 11 cm
through the floor when a fall lands, and knees when kneeling), that limb is
bent so its mesh rests 3 mm above the floor. Shoulder/hip stays put, the
hand/foot keeps its orientation, the rest of the body is untouched. Solver:
exact two-bone IK (law of cosines, bend kept on the side of the original
elbow/knee) with the wrist/ankle raised as needed; if the elbow/knee itself
would still be under the floor, a FABRIK pass with height floors tilts the
upper bone up just enough. The needed raises are eased in/out over +-3
frames (never below what is needed) and baked into the same action as
rotation overrides of the upper and lower limb bones. A limb whose shoulder
or hip is itself under the floor can't be fixed this way; that shows up as
`residual_max_cm`.

The `.json` next to each action reports foot slide per foot (cm per frame
while Kimodo marks the heel or toe in contact; heel = Foot joint, toe =
ToeBase; Kimodo's `foot_contacts` columns are [L heel, L toe, L toe end, R
heel, R toe, R toe end]) next to the same number for Kimodo's own joints
(`source_mean_cm_per_frame`: slide the retarget did not add), plus the
grounding offset, the largest floor lift and the sole height while standing
in contact (should be ~0), and under `floor_ik` the worst depth of each limb
below the floor before and after the IK (`below_floor_max_cm_before` /
`_after`, cm, measured on the deformed mesh) and how many frames it touched.

Written for this project. The approach matches the GPL-3.0
`atticus-lv/kimodo_motion` add-on (read for reference, **no code copied**),
so no GPL obligations here.

## Sets (`scripts/build/build_site.py`)

All twelve settings of the shooting script share one site scene, so the crane,
the paper tower and the fog stay continuous between cuts.

```bash
scripts/tools/run_blender.sh - scripts/build/build_site.py              # -> scenes/site.blend
scripts/tools/run_blender.sh scenes/site.blend scripts/tools/render_marks.py               # all marks
scripts/tools/run_blender.sh scenes/site.blend scripts/tools/render_marks.py -- --only S6 --sheet contact_S6.png
```

`render_marks.py` writes `renders/sets/CAM_<set>_<mark>.png` (480x270) plus a
labelled contact sheet (`--sheet`, default `contact.png`). Build options:
`--stair-view north|south`, `--out <file>`, `--no-psx` (no wobble/affine, for
checking geometry).

- **Layout:** `scripts/lib/site_layout.py` is the single source of truth: metres,
  +X east, +Y north, building centre at the origin (40 x 16 m, 6 storeys of
  3.3 m). Positions follow the script's site plan; where plan and text disagree,
  the text's dimensions win.
- **Stair view:** `STAIR_VIEW = "south"` (default since 2026-12-06): the
  side-scroller looks south, steps 3->6 climb left to right, with the building,
  crane and harbour fog behind them. `"north"` is the script's literal wording,
  but there the crane mast stands in front of step 3.
- **Kit:** `scripts/lib/kit.py` builds one mesh per zone (`MB`): world-projected
  UVs, a baked per-vertex `shade` attribute (PS1-style vertex lighting, no
  shadow maps), alpha-cut materials and simple-expression drivers (crane slew,
  hook swing, gulls, paper ribbon), so no Python auto-run is needed.
  Textures are generated by `scripts/lib/textures.py` (seeded, so builds are
  repeatable); signs use the project's own 5x7 font `scripts/lib/pixfont.py`.
- **Lighting states:** `scripts/lib/lighting.py`: `day`, `dawn`, `night`,
  `sunrise`, `hive`. A state sets the sun, the world/fog colour and switches
  light groups (`flood`, `door`, `interior`, `container`, `nav`) and the
  matching `lamp_<group>` emissive materials:
  `lighting.apply_state(scene, "night", fog=(8, 60))`.
- **Camera marks:** cameras named `CAM_<set>_<mark>` (32 of them) carry custom
  properties: `shots` (script shot numbers), `light` (state), `fog`
  (`[start, end]` m), `hide` (comma-separated object names to hide, e.g. a wall
  for a cutaway) and `note`. Shot scenes link the site and pick a mark.
- **Movable parts** are separate objects with their pivot at the hinge or
  base: `S3_gate_L/R`, `S3_turnstile_rotor`, `S2_door`, `S3_door_ground`,
  `S5_skip_lid`, `S5_tower_00..23` (parented chain, tip it from the base),
  `S6_step_3..6` (origin bottom centre), `S10_door`, `S2_note_00..29`,
  `S10_drone_00..11`, `CRANE_slew`, `CRANE_hook`. Story marks are empties named
  `MARK_*` (e.g. `MARK_bee_land`, `MARK_S9_pelle`, `MARK_step_<n>_top`).
- **S8 dollhouse** is a second, cut-open copy of the building at
  `DOLLHOUSE_ORIGIN` (600 m north), with takt-zone tints and the takt-train path.
- **Stored materials:** `building_materials()` fills storeys 1-5 with pallets,
  bricks, pipes, spools, ladders etc. from the CC0 Anker's pack (seeded, so
  repeatable) and puts back-props under the top slab. It keeps the shot areas
  clear (S7 west ground floor and Spot's corridor, the S4 bay, the core). The
  pack is loaded through `scripts/lib/packs.py` as collection instances; if
  `assets/library/ankers_construction_pack.blend` is missing, the build skips
  the materials and says so.
- **Built per shot, not in the set file:** the hive honeycomb (`honeycomb()` in
  `scripts/film/staging.py`, shots 10.2-10.4), the 8.4 patrol hexagon, the 5.2
  hologram and the S12 2D overlays (`scripts/tools/render_overlays.py`, see Overlays).
- **Not built yet:** 3D signal icons and trails in S11 (10.3 uses the 2D overlay icons instead); night stars.

All set code and textures were written for this project (no copied code). The
only third-party content in the site is the CC0 pack models used as stored
materials.

## End-to-end test

```bash
gpu/sync.sh pull                    # after the test batch ran
scripts/tools/e2e_test.sh            # retarget + test scene + render + encode, per motion
```

-> `scenes/test_<motion>_vNN.blend` and `renders/test/<motion>_vNN.mp4` per
variant (each at the clip's own length) and `renders/test/test.mp4`
(slip-and-fall, v00); it ends by printing foot slide (rig / Kimodo source),
grounding and the worst limb depth below the floor before -> after floor IK,
per motion. Before Kimodo output exists, the same path runs on a hand-made
motion:

```bash
scripts/tools/run_blender.sh - scripts/build/make_synthetic_motion.py
scripts/tools/run_blender.sh characters/testguy.blend scripts/lib/retarget.py -- --run motions/raw/synthetic
scripts/tools/run_blender.sh - scripts/build/build_test_scene.py -- --action motions/retargeted/synthetic_wave_v00__testguy.blend
scripts/tools/render.sh scenes/test_scene.blend renders/test/frames --mp4 renders/test/test_synthetic.mp4
```

## Licences of the tools

| Component | Licence |
|---|---|
| Kimodo code | Apache-2.0 |
| Kimodo SOMA weights | NVIDIA Open Model License (commercial use allowed) |
| Meta-Llama-3-8B-Instruct | Meta Llama 3 Community License (gated) |
| LLM2Vec adapters (McGill-NLP, `-mntp` and `-mntp-supervised`) | MIT (Hugging Face model cards, checked 2026-12-06); they sit on the Llama 3 weights, so the Llama 3 licence applies to the combination |
| `scripts/lib/soma.py` joint table | generated from Kimodo's Apache-2.0 skeleton asset |
| Asset packs | `assets/LICENSES.md`: Anker's Assets Low Poly Construction Pack (CC0 1.0), Majadroid 3D House Construction Site (CC0) |
| Sound effects, ambience, stingers | made by `scripts/audio/synth.py` (written for this project, no samples or third-party code) |
| Narrator voice (long film v1) | macOS `say`, voice Daniel (en_GB): Apple's system voices are licensed for personal, non-commercial use. Replace before any public or commercial release (see Audio) |
| Voices of the short cut | Qwen3-TTS (`qwen-tts` 0.1.1 from PyPI, github.com/QwenLM/Qwen3-TTS): code Apache-2.0; weights `Qwen3-TTS-12Hz-1.7B-VoiceDesign` and `-1.7B-Base` Apache-2.0 (Hugging Face model cards, checked 2026-12-06). Container base: official `pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime` image |
| Whisper large-v3-turbo (optional take check) | MIT (openai/whisper-large-v3-turbo model card) |
| Scratch voices of the short (`voices.py scratch`) | macOS `say`: timing preview only, never in a release |

## Props (`scripts/lib/props.py`)

Custom scripted props for the short: Spot, the drone, the bee, the takt train
and the CONTRACT stamp. PSX budget (bee 54, drone 282, stamp 216 + 8, Spot
614, train 860 tris), flat kit materials named `prop_*`. Switchable lamps are
named `lamp_<group>.<what>` (`lamp_nav.drone_red`, `lamp_nav.spot_headlamp`, ...)
so `lighting.apply_state()` turns them on and off with the `nav` group.

```bash
scripts/tools/run_blender.sh - scripts/build/build_props.py                          # -> library/props.blend
scripts/tools/run_blender.sh library/props.blend scripts/tools/preview_props.py      # -> renders/props/contact.png (+ tiles/)
```

In a scene script:

```python
import props
spot = props.append_prop("Spot", location=(3, 2, 0))     # collection PROP_<Name>; returns the root
props.key_trot(spot, 1, 64, period=16, travel=True)       # also key_sit(), key_wiggle(), spot_pose()
drone = props.append_prop("Drone", location=(0, 0, 2))
more = [props.duplicate(drone, f".{i:02d}") for i in range(10)]   # drivers re-targeted per copy
```

- **Spot**: armature `Spot`, rigid-skinned `Spot_Mesh`, `Spot_Headlamp` spot light
  (`light_group = nav`). Bones `root`, `body` (pivot at the body centre), `head`,
  `lidar`, `thigh_/shin_` + `F.L F.R B.L B.R`; knees point backwards. The key
  helpers use a small planar 2-bone IK, so feet stay planted (no slip at
  the returned speed) and the result is plain FK keys you can edit.
- **Drone**: rotors spin by driver from `root["spin"]` (rad/frame, 0 = off).
  Origin at the body centre; the landing legs are 0.065 m below it.
- **Bee**: wings flap by driver from `root["flap"]` (0 = still) and
  `root["flap_rate"]`. 0.12 m long; scale the root for macro shots.
- **Takt train**: empty `TaktTrain` with `TaktTrain_Loco` and four
  `TaktTrain_Wagon_<LABEL>` children, each with `train_offset` (m behind the
  loco) for Follow Path offsets. The labels read when about 9 m or less of
  train fills the frame width, not at whole-section framing.
- **ContractStamp**: 2.2 m stamp, origin at the centre of the rubber face (mirrored
  CONTRACT underneath), plus the separate unlit `ContractDecal` plane (4:1, unmirrored).

## Film ("From Hybrid to Hive", `scripts/film/`)

The shooting script (2026-12-06) is broken into 46 shots, 226 s at 30 fps.

A new film starts from `docs/script-writing-prompt.md`. Paste the whole file into a new chat: it
interviews you, then writes a shooting script in a fixed form. The form covers shots, exact lines with
acting notes, motion prompts, voices, expressions and new assets, all within what this pipeline can build.

| File | What it is |
|---|---|
| `scripts/film/shots.yaml` | the shot list, edited by hand: id, duration, camera mark (or `card` for a 2D-only shot), lighting state, narrator line, caption, speech bubbles, overlays, face keys, sound notes |
| `scripts/film/shots.json` | the copy Blender reads (Blender's Python has no PyYAML) |
| `scripts/film/shot.py` | the framework: opens a fresh `scenes/site.blend` per shot, applies the camera mark, runs the shot's staging, renders `renders/film/<shot>/####.png` (480x270) plus `anchors.json` (screen positions of heads, hands and props for the overlays) |
| `scripts/film/staging.py` | one `s_<scene>_<shot>(sh)` per shot: cast positions and motions, camera moves, animated set pieces (stairs rising, tower toppling, gates, trucks, drones, takt train, notes, honeycomb) |
| `gpu/prompts_film.yaml` | the 32 Kimodo prompts (3 variants each) the staging uses, run as `film-v1` |

After editing `shots.yaml`, regenerate the JSON:

```bash
ruby -ryaml -rjson -e 'puts JSON.pretty_generate(YAML.load_file(ARGV[0]))' scripts/film/shots.yaml > scripts/film/shots.json
```

Motions (once per change of `prompts_film.yaml`):

```bash
gpu/sync.sh push
bash gpu/submit.sh gpu/prompts_film.yaml film-v1        # on the GPU machine / cluster (~3 min on an A40)
gpu/sync.sh pull film-v1
scripts/tools/run_blender.sh characters/testguy.blend scripts/lib/retarget.py -- --run motions/raw/film-v1
```

Rendering:

```bash
scripts/tools/run_blender.sh scenes/site.blend scripts/film/shot.py -- --all --frames mid --out renders/film_check   # one test frame per shot
scripts/tools/run_blender.sh - scripts/tools/film_sheet.py -- --dir renders/film_check                               # labelled contact sheet
scripts/tools/run_blender.sh scenes/site.blend scripts/film/shot.py -- --shot 5.2 --frames 70,90                   # part of one shot
scripts/tools/run_blender.sh scenes/site.blend scripts/film/shot.py -- --all [--from 6.1]                           # everything -> renders/film/
```

Staging conventions:

- A character faces −Y at rotation 0; `facing(dx, dy)` gives the rotation for a direction.
- Kimodo motions start at the rig origin and travel along the rig's local −Y, so a rig is placed where its motion begins.
- `sh.play()` stacks motions as NLA strips with a cross-fade.
- The side-scroller shots use the S6_C mark at lens 100 with the north fence hidden. `jump()` adds the missing distance and a height arc to Kimodo's jump (M12b v01: takeoff about f44, landing about f69).
- Effects that must follow a bone (the bee on Erik's shoulder and hat) are baked to keys. A per-frame callback would be overwritten by the object's own animation at render time.
- Until `characters/<name>.blend` exists for a cast member, `sh.char()` uses the `testguy` stand-in, and faces and held props are skipped with a log line.
- `sh.play()` carries position and heading across strips: a later motion continues from where the previous one left the body instead of snapping back to the rig origin (keys on the rig across the blend). `carry=False` turns it off.
- Grounding: after staging, every cast member not grounded by its staging is lifted where a foot would sink into the set (`sh.ground(arm, "lift")`, rays under the foot joints, cast/props/effects hidden). Stairs use `"follow"` (lowest foot on the floor every frame). Seated Erik is grounded by `seated_erik()` (pallet corner + a footrest) and excluded.

Checking animation and cutting:

```bash
scripts/tools/run_blender.sh scenes/site.blend scripts/tools/anim_check.py -- [--shots 2.7,8.6]   # no render: feet below/above floor, pops, spins, bumps
python3 scripts/tools/cut_film.py --out renders/film_v1.mp4                                        # per-shot 1080p segments (3D + overlays) -> one MP4
```

`anim_check.py` prints `CHECK <shot> <char> <kind> <amount> f<frame>` per problem (below > 3 cm,
hover > 12 cm for 6+ frames outside jumps, hips jump > 0.35 m/frame, spin > 25°/frame, two cast
hips < 0.45 m apart) and writes `renders/film/anim_check.json`. Known false positives: the lying
Revisions in 4.1 (hover/spin while on the ground). `cut_film.py` re-makes a segment only when its
frames or overlays are newer; delete `renders/cut/seg/` to force a full re-cut. Sound is added by
`scripts/audio/mix_film.py` (see Audio).

## Overlays (`scripts/lib/overlays.py`, `scripts/tools/render_overlays.py`)

Every 2D element of the shooting script (S12): narrator subtitles, caption banner, level and
result cards, speech bubbles, the TOTAL BIM label, the RTS cursor/selection/wall panel, the
tablet screens, the phone, the hive signal icons and the RTS HUD. PS1 menu style: the 5x7
`pixfont` at integer scales (1x subtitles, 2x-3x cards), dark translucent boxes with a
dithered gradient and a bevel, colours on the render's 32 levels per channel, the ladder
colours from `site_layout.STEP_COLORS`. Pure numpy (no bpy, no Pillow); if `python3` has no
numpy the script re-runs itself with Blender's bundled Python.

```bash
scripts/tools/render_overlays.py --all                     # every shot + JSON sidecars + contact sheet (~40 s)
scripts/tools/render_overlays.py --shot 2.6 [--shot 5.4] [--frames 1-30]
scripts/tools/render_overlays.py --all --tablet texture    # tablet screens only as textures (3D tablet shows them)
scripts/tools/composite.sh renders/film/2.6 renders/overlays/2.6 renders/edit/2.6.mp4 [--step 2] [--audio x.wav]
```

- `renders/overlays/<shot>/0001.png ...`: 480x270 RGBA, frame 1 = the shot's first frame,
  transparent where empty. Only shots with something on screen get a folder. Card shots
  (5.4, 6.4, 7.4, 9.2) and the phone part of 9.1 (from 40 % of the shot) are opaque.
- `renders/overlays/subtitles.json`: narration chunks with owner shot, text, frames (1-based,
  inclusive, relative to the owner shot and to the whole film) and the shots they appear
  in, plus a per-shot fit report. Rules: one line per chunk (<= 10 words, <= 52 characters,
  split at sentence ends, then commas, never after "a/the/of/..."), 2.5 words/s, at least
  1.2 s per chunk, 6 frames after the cut. A line may run on into the next shots but never
  over another shot's narration; a line that still doesn't fit is shown faster and reported.
- `renders/overlays/events.json`: frames where things pop, click, chime (for SFX).
- `renders/overlays/textures/tablet_model|tablet_report/0001.png ...`: 64x64 opaque screen
  textures for the 3D tablet, numbered like the shot (1.2, 8.5); `--tex-size` changes the size.
- `renders/overlays/contact.png`: one frame of each element over a checker, 2x.

**Anchors.** Positions come from `renders/film/<shot>/anchors.json` (written by
`scripts/film/shot.py`); without it the defaults in `render_overlays.py` are used. A value is
`[x, y]`, `[x0, y0, x1, y1]`, a list of points (e.g. a wall's 4 corners) or `null` (hidden).
Bubbles wait until the speaker is on screen and after a camera cut (a jump > 60 px), and
follow the head smoothed over +-4 frames. Names read per shot:

| Shot | Anchors |
|---|---|
| 1.2, 8.5 | `tablet_screen` (rect / corners; falls back to the `tablet` point) |
| 2.3 | `rev_b_head`, `rev_d_head`, `rev_f_head` |
| 2.7, 5.3 | `lasse_head` (5.3: bubble beside the head, it is a close-up) |
| 5.1, 9.1 | `erik_head` (TOTAL BIM label; phone ping before the cut) |
| 6.2 | `wall_w204` (4 corners -> polygon outline, or a rect) |
| 6.3 | `mats_head` |
| 10.3 | `sig_safety`, `sig_bcf`, `sig_truck`, `sig_scan`, `sig_progress`, `sig_receipt` |
| 10.4 | `crew_1_head` (selected, READY!), `crew_2_head`, `crew_3_head`, `crew_select` (rect), `flow_concrete`, `flow_rebar`, `flow_plasterboard` |

`composite.sh` overlays in RGB at 480x270, then upscales x4 nearest and encodes with the
`encode.sh` settings. No overlay folder = pass-through; no 3D frames (card shots) = the
overlay over black; otherwise the 3D frames set the length. `--step 2` holds 3D frames
only, the overlay stays at 30 fps. Screen shake (5.2) belongs to the 3D frames, not here.
All figures on the overlays (costs, quantities, counters) are placeholders.

## Cast (`scripts/lib/cast.py`, `scripts/build/build_cast.py`)

```bash
scripts/tools/run_blender.sh - scripts/build/build_cast.py [-- --only erik,sofia] [--no-faces] [--no-props]   # ~2 s
scripts/tools/run_blender.sh - scripts/tools/preview_cast.py [-- --tiles]   # -> renders/cast/contact.png (+ tiles/)
scripts/tools/run_blender.sh - scripts/tools/test_cast.py                   # checks + renders/cast/test_wave_erik.png
```

-> `characters/<name>.blend` (collection `<name>`: `<name>_rig`, `<name>_body`, blob shadow, default props),
`characters/cast_props.blend` (one object `prop_<name>` per prop), `faces/<folder>/<expression>.png`.
Builders: `scripts/lib/cast_build.py` (bodies, texture painting, props), `scripts/lib/cast_faces.py` (faces).

Every cast member uses testguy's armature: the same 23 SOMA bones, parents and T-pose rest, and
the same boots (retarget grounding is measured on them). Any action retargeted onto testguy plays
unchanged; `test_cast.py` checks this pose for pose. Bodies are one skinned mesh with one 128 px
texture (painted per texel from the rest-pose position) plus the face quad.

| Name | Look | Default props | Body tris | Faces |
|---|---|---|---|---|
| `erik` | orange hi-vis over navy fleece, white hard hat | `tablet` (pocket), `glasses` (up) | 590 | `erik` (10, the expression sheet) |
| `sofia` | grey hoodie, yellow vest, blue hard hat, slim | `laptop` (under_arm) | 558 | `sofia`: neutral, deadpan, small_smile |
| `lasse` | flannel, dark trousers, knee pads, tool belt, grey beard, pencil, old hard hat | `drawing_folded` (back_pocket) | 630 | `lasse`: neutral, sceptical, surprised, grin |
| `rev_b`, `rev_d`, `rev_f` | identical yellow hi-vis, orange hats | `drawing_rev_b/d/f` (hand) | 566 | `revisions`: neutral, angry |
| `mats` | green jacket, big beard, cap | | 530 | `mats`: neutral, happy |
| `pelle` | blue overalls, red hard hat | `pipe_wrench` (hand) | 534 | `pelle`: neutral, happy |
| `worker` | generic hi-vis; `variant=1..5` recolours hat/vest/trousers | | 534 | `worker`: neutral |

API (all take the armature `append_character` returns):

```python
arm = cast.append_character(name, location=(0, 0, 0), rotation_z=0.0, collection=None, variant=0)
cast.assign_action(arm, "motions/retargeted/X02_idle_v00__testguy.blend")   # or an Action / "file.blend:Name"
cast.set_expressions(arm, [(1, "neutral"), (40, "proud")], clear=True)       # CONSTANT keys, per copy
cast.set_expression(arm, "proud"); cast.expressions(arm)
ob = cast.attach_prop(arm, prop, bone=None, grip=None, location=None, rotation=None, scale=None, new=False)
cast.hide_prop(arm, prop, frame=None); cast.show_prop(arm, prop, frame=None)  # frame -> keyed from there on
cast.detach_prop(arm, prop, keep_world=True)
cast.key_prop_grips(arm, "glasses", [(1, "up"), (60, "nose_low")])           # same bone only
cast.set_screen(ob, image=None, color=None, strength=1.0)                    # tablet/phone, emissive
cast.append_prop(name, location=(0, 0, 0), rotation=(0, 0, 0), collection=None)   # free-standing copy
```

`attach_prop` uses the rig's own copy (Erik's tablet leaves the pocket) or appends one; `new=True`
always appends. Grips are offsets in the bone's rest frame, so the same numbers work on either
hand. `location/rotation/scale` nudge the prop in its own axes after the grip.

| Prop | Grips (default first) | Tris |
|---|---|---|
| `tablet` (screen `prop_tablet_screen`) | hand, show, palm, pocket (Chest), under_arm (LeftArm) | 20 |
| `phone` (screen `prop_phone_screen`) | hand | 20 |
| `laptop` | under_arm (LeftArm/RightArm), hand | 22 |
| `mug`, `thermos_cup`, `thermos` | hand (thumb up), hanging (fingers down) | 80, 44, 44 |
| `drawing_crumpled`, `drawing_folded` | hand; folded also back_pocket (Hips) | 20, 6 |
| `drawing_rev_b`, `drawing_rev_d`, `drawing_rev_f` | hand (dangles from the fingers, always upright, facing the rig's front), hanging, raised, side (rigid) | 4 each |
| `drawing_sheet`, `paper_plane` | hand (+ raised for the sheet) | 4, 4 |
| `pipe_wrench`, `tape_roll` | hand | 80, 64 |
| `glasses` | up (on the hat brim), nose, nose_low (Head) | 20 |

- Bones: `LeftHand`/`RightHand` for hand grips, `LeftArm`/`RightArm` (under_arm), `Chest` (pocket),
  `Hips` (back_pocket), `Head` (glasses).
- A hand bone without a grip picks from the rig's current motion within the scene frame range
  (assign the motion first): cups get the grip that keeps them upright, the tablet faces out
  (`show`) when the hand is above the head for a third of the motion (M01), else towards the face.
  The REV drawings' `hand` grip is a "dangle": parented to the rig object and carried by a Copy
  Location constraint on the hand bone, so the letters stay readable while M04 shakes them.
- Aliases: `wrench`, `drawing` (= crumpled), `drawing_b/d/f`, `cup`, `tape`, `plane`.
- REV letters are drawn into the drawing texture with `pixfont`, readable at 480x270 in a wide shot.
- Faces: procedural 64x64 PNGs (`cast_faces.py`). The face atlas keeps full resolution (image
  property `psx_keep_size`); the 128 px texture cap used to halve the 64 px cells. At a ~20 px head
  only the mouth shapes still read, so pick expressions for close-ups.
- Appended objects get the vertex wobble only through `psx.apply(scene, s, objects=[...])`, as for testguy.
- Actions are grounded on testguy's geometry. The boots are identical, so feet sit right; in lying or
  sitting poses a bigger head or belly (Mats) can touch the floor a little differently.

## Audio (`scripts/audio/`)

Narrator, retro sound effects and ambience, mixed to the cut. No music yet: the mix leaves room for
a track and can take one with `--music` (or lay the stems under one in any editor).

```bash
python3 scripts/audio/synth.py                                                       # optional: every effect -> audio/sfx/*.wav for listening
python3 scripts/audio/narrate.py                                                     # subtitles.json -> audio/narration/*.wav + narration.json
scripts/tools/run_blender.sh scenes/site.blend scripts/tools/foot_contacts.py        # footsteps + body thuds -> audio/cues/footsteps.json
python3 scripts/audio/mix_film.py --video renders/film_v1.mp4 --out renders/film_v1_sound.mp4   # stems + mix + mux (~30 s)
```

| File | What it does |
|---|---|
| `scripts/audio/synth.py` | standard-library chiptune synth at 22050 Hz: square/triangle/saw/sine/NES-style noise, envelopes, pitch sweeps, one-pole filters, bit crusher. ~70 effects (`SFX` table: pop, pickup, jump, land, steps per surface, record scratch, PSX garble voices, bee, drone, rumble, unlock jingle, stamp thud, crash, gull, horn, whistle, chug, ping, nav chime, counter, ding, wind, hive hum, sad trombone, final chord, ...) |
| `scripts/audio/narrate.py` | one clip per subtitle sentence with macOS `say -v Daniel -r 165`, silence-trimmed, then a lo-fi chain (110 Hz–4.6 kHz band, compressor, 11 kHz resample, light 9-bit crush, limiter). A sentence split over two subtitles is one clip. A clip that would overrun the next subtitle is re-spoken faster (up to 195 wpm); the next clip may start up to 0.35 s late instead. Cached by text, voice, rate, room and filter |
| `scripts/tools/foot_contacts.py` | Blender pass with the render's staging and grounding: a step is a foot dropping from > 5 cm to < 2.5 cm over the floor, 12+ frames and 15+ cm after that foot's last step; a thud is the hips falling > 1 m/s and stopping < 60 cm over the floor. Per cue: surface object, screen scale, pan, in view |
| `scripts/audio/mix_film.py` | places everything on the film timeline (`scripts/audio/timeline.py`: the long film from `shots.json`, or the short cut with `--short`) into six buses: narration, dialogue (the short's character voices), sfx, ambience, stingers, music. Writes `audio/mix/*.wav` stems and `mix.wav`, then muxes AAC 192k into the video with two-pass `loudnorm` to −16 LUFS, −1.5 dBTP |

Where the sounds come from, in `mix_film.py`:

- `CUES`: hand-placed effects per shot frame, from the shooting script's Sound lines and the staging's own frames (jump takeoff/landing, stamp at 5.2 f76, tower crash, drones from 8.3 f45, hexagon segments at 8.4 f10+18k, pipe click at 9.3 f62, honeycomb rings in 10.2, ...).
- `EVENT_MAP`: overlay events from `renders/overlays/events.json`, matched by wording (speech bubble = pop + garble in that character's `VOICE` pitch, chimes, panels, clicks, signal icons, cost-bar counter). An event with no match is reported.
- `BEDS`: ambience per shot as `(frame, {bed: gain}, fade)`: site (generator hum + air, with random gulls, a far harbour horn, reversing beeps and crane creaks), office, night, wind, hive. The site fades out over 3.1 for the bee and everything cuts to wind at 10.1, as the script asks.
- Footsteps: surface from the object name (`STEP_SURFACE`: cabins stairs, scaffold = metal; office = wood; else ground), louder in close-ups (screen scale), panned by screen position, halved out of view.
- Ducking: while the narrator (or, in the short, anyone) talks, ambience drops to 0.4, effects and stingers to 0.6, music to 0.5. Per narrator line the voice is ≥ 8.5 dB over everything else (median ~15 dB) in v1.
- Stingers: the musical moments the script gives the score (sustained synth note in 3.1, rising arpeggio in 3.4, final chord in 10.6). `--no-stingers` drops them once real music is in.
- Music (`--music track`, any format ffmpeg reads): plays from 0:00 under `MUSIC_KEYS` (intro, full in 1.4, stop on the record scratch at the end of 2.4, silent through the bee, theme at the 4.3 run-up, quieter at night, cut at 10.1, back at 10.3, fade at the end), ducked 10 dB while anyone talks. The short cut takes its track, sync point and keys from `short.yaml` (see "Short cut").

Checks done without listening: per-stem loudness (narration −16, effects −24, ambience −30 LUFS
integrated), voice-to-background ratio per narrator line, and the effects stem rising 15–20 dB on
the cue frames. Effects are not yet tuned by ear.

Voice licence: `say` output is fine for personal and internal viewing. For release, swap the voice:
`narrate.py --voice` takes any installed macOS voice; an open model such as Kokoro-82M (Apache-2.0)
would need installing first.

## Short cut (`scripts/film/short.yaml`, `scripts/tools/cut_short.py`)

A ~104 s version for YouTube Shorts / Instagram Reels (16:9), cut from the rendered shots without
re-rendering. The long film stays as it is.

```bash
python3 scripts/audio/voices.py pick [RUN ...]                  # voices -> audio/voices/current.json (see Voices)
python3 scripts/tools/cut_short.py                              # -> renders/short_v2.mp4 (silent, ~1-2 min)
python3 scripts/audio/mix_film.py --short --video renders/short_v2.mp4   # -> renders/short_v2_sound.mp4 (~20 s)
```

Checks without listening (`scripts/tools/check_short.py`, standard library + ffmpeg, ~1 s each):

```bash
python3 scripts/tools/check_short.py mix                        # voice over the rest per line (lowest 5, median), overlaps, music sync, length, LUFS, peak
python3 scripts/tools/check_short.py frames 6.2:80 8.6:125 99.6 # frames of the cut (<shot>:<frame> as in short.yaml, or seconds) -> renders/check/frames.png
python3 scripts/tools/check_short.py takes full1 [8.6_narrator] # takes of a voice run: length, words/s, pauses, suspect; with ids a spectrogram sheet
```

A line under 6 dB over the rest is flagged; 7-9 dB is where the quietest lines sit now.

Pacing rules, from the short-form playbook (creator and tool-vendor guides, not platform documentation:
[dev.to hook engineering](https://dev.to/bulkdl/hook-engineering-the-science-of-the-first-3-seconds-in-short-form-video-2026-2jp9),
[OpusClip hook formulas](https://www.opus.pro/blog/youtube-shorts-hook-formulas),
[OpusClip length and retention](https://www.opus.pro/blog/ideal-youtube-shorts-length-format-retention)):

- Hook in the first 1.5–3 s; no intro cards, logos or slow establishing wides (the 1.1 harbour wide is gone). A person on screen in the first seconds: Erik shouts "Behold!" at 0.3 s.
- Claim, then twist, inside about 6 s: "Today, he finally embraced BIM." ... record scratch ... "Well. Sort of."
- A new picture or story beat every 1.5–4 s; dead air and slow camera moves trimmed; 2.1, 2.4, 3.2, 3.5, 4.3, 8.4 and 10.6 dropped; 2.5 and 10.2 play faster (frame skipping).
- The voice drives the edit: each sentence sits on the picture it names ("Every piece knows where it goes" on the material routes in 6.2, "The paper retires" on the falling tower) and runs across cuts.
- Big burned-in captions, a few words at a time, timed to the voice (many watch muted): the PS1 subtitle font at 2x, at most 28 characters per caption.
- Characters talk: every speech bubble is voiced, plus five new lines (Erik "Behold!", "Good boy!", "Wait... what?"; Sofia "Yay."; Pelle "Fixed.").
- Under 3 minutes, so it fits both platforms' current limits.

The ending says what the hive means: the information is already out there (every scan, issue and
delivery is a signal), and connecting the signals and analysing their strength lets the site think.
The bee line ("never seen a bee wait for a meeting") is gone: it read as a site run without people
having a say, which is not the idea.

`short.yaml` holds the whole edit: per shot `in`/`out` frames (and `speed`, `cap_t`, `banner_t`, `tail`,
`overlay` to replace the long film's overlay list),
every line (`shot`, start frame `f`, `voice`, `text`, `say` for pronunciation, `act` acting note),
`cues` that replace the mixer's hand cues for a shot, and the music (`music_track`, `music_sync`, `music` keys). Change it
and re-run the three commands. `cut_short.py` prints each line's start, slip and any narrator/character
overlap. Bubbles of voiced lines pop two frames before the voice and leave after 36 frames + 2 per
character. The mixer moves every hand cue, overlay event, footstep and ambience key through
`renders/short/timeline.json` (`scripts/audio/timeline.py`): a cue on an unused frame is dropped, a long
sound that started earlier plays from the cut, and long effects stop at the cut.

**Music:** Arif's pick, "Money For Nothing [8 Bit Tribute to Dire Straits]" by 8 Bit Universe
(`assets/music/`, local only; licence not cleared, see `assets/LICENSES.md`). `music_sync: ["3.4", 84, 34.0]`
puts the song's 0:34 on Erik's inspiration (shot 3.4 frame 84, 24.0 s): the sync follows the picture,
not the clock, so re-timing the edit keeps it. The song runs throughout (Arif), from its 0:10 on the
first frame to a fade over the black tail, ducked 10 dB under every voice; the score's musical
stingers (3.1 synth note, 3.4 arpeggio, final chord) are left out of the short so they don't clash
with it. Checked by cross-correlating the music stem with the song: the stem at 25.0 s is the song
at 35.000 s.

**Level 4 picture (6.2, short only):** instead of wall W-204's cost and pour date, its panel shows
where it is (truck 3, 07:40), where it goes (level 2, grid C4), its crane slot and its IFC recipe,
and four pieces in the yard draw dashed routes to their spots on the building (`inventory_routes`,
`wall_panel_route` in `render_overlays.py`; positions picked from the static camera). The line:
"Every piece knows where it goes and where it connects, through its IFC recipe." The report line
in 8.6 keeps a human in the loop: "The report drafts itself. Erik just checks it."

Measured on the Qwen3-TTS voices (runs `full1`, `fix1`, `fix2`) with the song running throughout:
105.5 s; −16.0 LUFS, peak −1.3 dBFS; voice a median 11.5 dB over effects, ambience and music, lowest
7.3 dB ("Drones see every floor" under the drone); the song sits 10 dB lower under every voice. In 8.6,
"Good boy!" comes as Erik bends to Spot (f118), so its bubble stays clear of the result banner.

## Voices (Qwen3-TTS)

The narrator and the site crew are voiced by Qwen3-TTS (Apache-2.0), one of the two GPU steps (see "GPU
steps": this machine or a cluster; the film's voices were made on a Vera A40). The cast is in
`scripts/audio/voices.yaml`; the acting note per line (`act`) is in `scripts/film/short.yaml`.

The narrator should sound like a lively, warm male storyteller, not a reader. A run can voice every
narrator line in several ways, to choose by ear (`narrator_audition`):

- `narrator`: a voice designed from a description (a charismatic forty-something trailer narrator with
  a smile in the voice), read from an expressive reference text, then cloned for every line. It stays
  one consistent voice; its liveliness comes from the reference.
- `narrator_ryan`, `narrator_aiden`: Qwen's preset male voices (CustomVoice model, Ryan "dynamic",
  Aiden "sunny American"), with each line's acting note as the instruction. Consistent, and the
  emotion can change per line. Needs the optional `custom` download.

Set `narrator_use` to the winner and re-run `pick`; nothing else changes. Each character line is
designed directly from the character's description plus its acting note.

**Chosen (2026-12-06):** the designed + cloned `narrator`, candidate 1 of the sample run `samples1`
(`ref_run: samples1`, `pick: 1`), over Ryan and Aiden. `narrator_audition` is now just `[narrator]`.
The sample run (5 narrator lines in all three voices, 5 character lines, 2 takes) took 6.4 min.

One-time setup (single machine: in this folder; cluster: `gpu/sync.sh push`, then on the login node from
`$STORE`):

```bash
bash gpu/tts_setup.sh build            # ~10-20 min: tts.sif from the official PyTorch image + pip qwen-tts==0.1.1
bash gpu/tts_setup.sh weights          # ~9 GB: Qwen3-TTS VoiceDesign + Base (public, no token), pinned commits
bash gpu/tts_setup.sh custom           # optional, ~4.5 GB: Qwen3-TTS CustomVoice (preset voices Ryan, Aiden), pinned
bash gpu/tts_setup.sh asr              # optional, ~1.6 GB: Whisper large-v3-turbo transcribes every take
bash gpu/tts_setup.sh check
```

Each run:

```bash
python3 scripts/audio/voices.py lines   # short.yaml + voices.yaml -> gpu/tts/lines.json
gpu/sync.sh push                        # cluster only (a single machine has nothing to push)
bash gpu/tts_submit.sh [gpu/tts/lines.json] [RUN]   # on the GPU machine / cluster login node: ~8 min on one A40
                                        #   ONLY=lasse,mats or line ids for some only (8.6_narrator = 8.6_narrator@narrator;
                                        #   a name that matches nothing stops before anything runs)
gpu/sync.sh voices [RUN]                # -> audio/voices/raw/<run>/
python3 scripts/audio/voices.py audition   # one file per voice, every take back to back + index.txt (to listen)
python3 scripts/audio/voices.py pick    # best take per line, trimmed, filtered, levelled
python3 scripts/audio/voices.py pick full1 fix1   # several runs: fix1's lines replace full1's (re-voiced lines)
```

On a cluster with the shared SSH connection open (`$GPU_SOCK`), the submit step can also be run from
here: `source gpu/config.sh && ssh -o BatchMode=yes -S "$GPU_SOCK" "$GPU_USER@$GPU_HOST" "cd $STORE && bash gpu/tts_submit.sh"`.

A run writes `cast/narrator_<k>.wav` (narrator candidates to audition), three takes per line
(`lines/<id>_t<k>.wav`, fixed seeds) and `manifest.json`. With Whisper present, every take is
transcribed and scored, and `pick` takes the one heard best. Without it, `pick` takes the first take that
is not suspect: four or more words at under 1.3 words/s, which caught a broken take (6 s of breathy
noise before the line) in the sample run; `audition` marks those takes too. To keep another
narrator candidate, set `ref_run` and `pick` in `voices.yaml`. To force a take, add it to
`takes_pick`. Every picked take then goes through the retro filter (`filter: retro`), the same PS1
voice-over chain as the long film: 110 Hz–4.6 kHz band, compressor, 11 kHz resample, light 9-bit
crush, limiter. `filter: clean` (90 Hz–9.5 kHz, light compression) is there for comparison.

Until the Qwen voices exist, `voices.py scratch` makes temporary macOS `say` voices for the whole
cast, so the edit can be timed and previewed. They sound robotic and are never for release.

## Unresolved

- **Music licence:** the short uses an 8-bit cover of "Money For Nothing" (8 Bit Universe). Song and recording are under copyright and nothing is cleared: expect a Content ID claim on YouTube, and Instagram may mute it. Clear it or swap the track (`music_track` in `short.yaml`) before a public release. The long film has no music yet.
- **Narrator voice (long film):** macOS `say` (Daniel) is for personal, non-commercial use. The short cut moves to Qwen3-TTS (Apache-2.0) once the Vera run is done; the long film could follow the same way.
- **Short cut voices:** voiced by Qwen3-TTS (run `full1`, take 1 of 3 per line, all checked by spectrogram and pause scan, none broken). Takes were not chosen by ear: `voices.py audition full1` lays out every take, and `takes_pick` swaps one in. Whisper (optional) is not installed.
- **Short cut length:** 104 s, not 90. Going lower means dropping a story beat (e.g. the level 5 sticky notes or the three result cards, about 4 s each).
- **Sound not tuned by ear:** levels and timing are checked by measurement only. A listening pass will move some gains in `CUES`.
- **Footsteps:** small steps are missed (10.5 step-ins: 1 of about 4; one step in the 9.1 walk), so those moments are quiet.
- **Script gags not staged:** the party popper and confetti (1.2) and the glasses sliding (1.4). They have no sound either.
- **Not built:** 3D signal icons and trails (10.3 uses the 2D overlay icons) and the night stars.
- **Subtitles:** 2.5 runs at 2.7 words/s (10.8 s of text in 10 s), and the voice may start up to 0.5 s after its subtitle (6.3).
- **anim_check:** the lying Revisions in 4.1 still show as hover/spin (false positives).

