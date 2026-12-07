"""Render a .blend's frame range to numbered PNGs (used by render.sh).

    scripts/tools/run_blender.sh scenes/x.blend scripts/tools/render_frames.py -- --out renders/x/frames [--frames 1-120]
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "lib"))
import bpy  # noqa: E402

import common  # noqa: E402

ap = common.parser(__doc__)
ap.add_argument("--out", required=True)
ap.add_argument("--frames", help="A-B (default: scene range)")
args = common.parse(ap)
sc = bpy.context.scene
if args.frames:
    sc.frame_start, sc.frame_end = (int(x) for x in args.frames.split("-"))
out = common.p(args.out)
out.mkdir(parents=True, exist_ok=True)
for old in out.glob("*.png"):
    old.unlink()
sc.render.filepath = str(out / "####")
sc.render.image_settings.file_format = "PNG"
sc.render.use_overwrite = True
common.log(f"rendering {sc.frame_start}-{sc.frame_end} at {sc.render.resolution_x}x{sc.render.resolution_y} -> {out}")
bpy.ops.render.render(animation=True)
common.log("done", len(list(out.glob('*.png'))), "frames")
