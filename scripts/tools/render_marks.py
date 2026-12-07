"""Render every camera mark (CAM_*) of a set scene as a still + a labelled contact sheet.

    scripts/tools/run_blender.sh scenes/site.blend scripts/tools/render_marks.py -- \
        [--only S6] [--frame 1] [--out renders/sets] [--cols 4]

Per camera it applies the mark's lighting state (custom prop 'light', default
day), fog ('fog' = [start, end]) and hides the objects listed in 'hide'
(comma-separated). Output: <out>/<CAM>.png at 480x270 and <out>/contact.png
(cols x 480 px wide, mark name + shots under each tile).
"""
import fnmatch
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "lib"))
import bpy  # noqa: E402
import numpy as np  # noqa: E402

import common  # noqa: E402
import lighting  # noqa: E402
import pixfont  # noqa: E402


def main():
    ap = common.parser(__doc__.splitlines()[0])
    ap.add_argument("--only", default="", help="substring or glob of camera names, e.g. S6 or CAM_S2_*")
    ap.add_argument("--frame", type=int, default=1)
    ap.add_argument("--out", default="renders/sets")
    ap.add_argument("--cols", type=int, default=4)
    ap.add_argument("--sheet", default="contact.png")
    a = common.parse(ap)
    scene = bpy.context.scene
    out = common.p(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cams = [o for o in scene.objects if o.type == "CAMERA" and o.name.startswith("CAM_")]
    cams = sorted((c for c in cams if not a.only or a.only in c.name or fnmatch.fnmatch(c.name, a.only)),
                  key=lambda c: _key(c.name))
    if not cams:
        sys.exit(f"no cameras match {a.only!r}")
    scene.frame_set(a.frame)
    done = []
    for cam in cams:
        scene.camera = cam
        state = cam.get("light", "day")
        fog = tuple(cam.get("fog", (25, 120)))
        lighting.apply_state(scene, state, fog=fog)
        hidden = []
        for name in [n.strip() for n in str(cam.get("hide", "")).split(",") if n.strip()]:
            ob = bpy.data.objects.get(name)
            if ob and not ob.hide_render:
                ob.hide_render = True
                hidden.append(ob)
        path = out / f"{cam.name}.png"
        scene.render.filepath = str(path)
        bpy.ops.render.render(write_still=True)
        for ob in hidden:
            ob.hide_render = False
        common.log(f"{cam.name:12s} {state:7s} fog {fog}  -> {path}")
        done.append((cam, path))
    if len(done) > 1:
        sheet(done, out / a.sheet, a.cols)


def _key(name):
    # CAM_S10_A after CAM_S9_A
    parts = name.split("_")
    try:
        return (int(parts[1][1:]), parts[2])
    except (IndexError, ValueError):
        return (999, name)


def sheet(done, path, cols):
    W, H, lab = 480, 270, 12
    rows = (len(done) + cols - 1) // cols
    big = np.zeros((rows * (H + lab), cols * W, 4), np.float32)
    big[..., 3] = 1.0
    for i, (cam, p) in enumerate(done):
        img = bpy.data.images.load(str(p), check_existing=False)
        px = np.empty(img.size[0] * img.size[1] * 4, np.float32)
        img.pixels.foreach_get(px)
        px = px.reshape(img.size[1], img.size[0], 4)[::-1]          # top-down
        bpy.data.images.remove(img)
        r, c = divmod(i, cols)
        y, x = r * (H + lab), c * W
        big[y:y + H, x:x + W] = px[:H, :W]
        text = f"{cam.name[4:]}  {cam.get('shots', '')}  [{cam.get('light', 'day')}]"
        pixfont.draw_text(big, text, x + 3, y + H + 3, (1.0, 0.85, 0.2))
    out = bpy.data.images.new("contact", big.shape[1], big.shape[0], alpha=False)
    out.pixels.foreach_set(np.ascontiguousarray(big[::-1]).ravel())
    out.filepath_raw = str(path)
    out.file_format = "PNG"
    out.save()
    common.log(f"contact sheet -> {path}")


if __name__ == "__main__":
    main()
