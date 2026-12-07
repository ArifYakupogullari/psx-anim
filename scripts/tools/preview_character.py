"""Render front / three-quarter / side previews of a character .blend.

    scripts/tools/run_blender.sh characters/testguy.blend scripts/tools/preview_character.py -- \
        --out renders/preview/testguy.png [--action motions/retargeted/x.blend:ActionName --frame 40] [--raw]

Writes one PNG with the three views side by side (each 480x270, PSX look
unless --raw). Nothing is saved back to the .blend.
"""
import math
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "lib"))
import bpy  # noqa: E402
import numpy as np  # noqa: E402
from mathutils import Vector  # noqa: E402

import common  # noqa: E402
import psx  # noqa: E402


def main():
    ap = common.parser(__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--raw", action="store_true", help="no PSX look")
    ap.add_argument("--action", help="file.blend:ActionName to apply to the armature")
    ap.add_argument("--frame", type=int, default=1)
    ap.add_argument("--height", type=float, default=0.95, help="camera target height (m)")
    ap.add_argument("--dist", type=float, default=4.6)
    args = common.parse(ap)
    sc = bpy.context.scene
    arm = next(o for o in sc.objects if o.type == "ARMATURE")
    if args.action:
        path, name = args.action.rsplit(":", 1)
        with bpy.data.libraries.load(str(common.p(path)), link=False) as (src, dst):
            dst.actions = [name]
        arm.animation_data_create()
        arm.animation_data.action = dst.actions[0]
        if dst.actions[0].slots:
            arm.animation_data.action_slot = dst.actions[0].slots[0]
    bpy.ops.mesh.primitive_plane_add(size=8)
    ground = bpy.context.object
    m = bpy.data.materials.new("M_ground")
    m.use_nodes = True
    m.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.25, 0.25, 0.22, 1)
    ground.data.materials.append(m)
    bpy.ops.object.light_add(type="SUN", rotation=(math.radians(55), math.radians(10), math.radians(-35)))
    bpy.context.object.data.energy = 3.0
    bpy.ops.object.camera_add()
    cam = bpy.context.object
    cam.data.lens = 40
    sc.camera = cam
    s = psx.PSXSettings(fog=False) if not args.raw else None
    if s:
        psx.apply(sc, s)
    else:
        psx.setup_render(sc, psx.PSXSettings())
        sc.compositing_node_group = None
    sc.frame_set(args.frame)
    target = Vector((arm.matrix_world.translation.x, arm.matrix_world.translation.y, args.height))
    tiles = []
    tmp = common.p("renders", "_tmp_preview.png")
    for ang in (0, 35, 90):   # 0 = front (camera on -Y)
        a = math.radians(ang)
        cam.location = target + Vector((math.sin(a) * args.dist, -math.cos(a) * args.dist, 0.25))
        cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()
        sc.render.filepath = str(tmp)
        bpy.ops.render.render(write_still=True)
        img = bpy.data.images.load(str(tmp), check_existing=False)
        px = np.empty(img.size[0] * img.size[1] * 4, dtype=np.float32)
        img.pixels.foreach_get(px)
        tiles.append(px.reshape(img.size[1], img.size[0], 4))
        bpy.data.images.remove(img)
    tmp.unlink()
    sheet = np.concatenate(tiles, axis=1)
    out = common.p(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    im = bpy.data.images.new("sheet", sheet.shape[1], sheet.shape[0])
    im.pixels.foreach_set(sheet.ravel())
    im.filepath_raw = str(out)
    im.file_format = "PNG"
    im.save()
    common.log("preview", out)


main()
