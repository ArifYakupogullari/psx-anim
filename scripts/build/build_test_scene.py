"""End-to-end test scene: ground, a few crates, one light, one camera, the test
character playing a retargeted motion, one face swap mid-clip, PSX look.

    scripts/tools/run_blender.sh - scripts/build/build_test_scene.py -- \
        --action motions/retargeted/synthetic_wave_v00__testguy.blend \
        [--frames 120] [--swap 60:surprised] [--out scenes/test_scene.blend]

Then:  scripts/tools/render.sh scenes/test_scene.blend renders/test/frames --mp4 renders/test/test.mp4
"""
import math
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "lib"))
import bpy  # noqa: E402
import numpy as np  # noqa: E402

import characters  # noqa: E402
import common  # noqa: E402
import faces  # noqa: E402
import psx  # noqa: E402

RNG = np.random.default_rng(7)


def concrete_tex(size=64):
    a = np.ones((size, size, 4), dtype=np.float32)
    base = 0.42 + 0.06 * RNG.standard_normal((size, size))
    blot = np.kron(RNG.standard_normal((size // 8, size // 8)), np.ones((8, 8))) * 0.03
    g = np.clip(base + blot, 0.2, 0.7)
    a[..., 0], a[..., 1], a[..., 2] = g * 0.98, g * 0.96, g * 0.9
    a[size // 2 - 1:size // 2 + 1, :, :3] *= 0.6     # expansion joints
    a[:, size // 2 - 1:size // 2 + 1, :3] *= 0.6
    img = characters.new_texture("tex_concrete", (size, size))
    characters.write_array(img, a)
    return img


def crate_tex(size=32):
    a = np.ones((size, size, 4), dtype=np.float32)
    wood = 0.55 + 0.08 * RNG.standard_normal((size, 1)) + 0.04 * RNG.standard_normal((size, size))
    a[..., 0], a[..., 1], a[..., 2] = wood * 0.85, wood * 0.62, wood * 0.35
    for k in (0, 1, size - 2, size - 1):              # frame
        a[k, :, :3] *= 0.55
        a[:, k, :3] *= 0.55
    for i in range(size):                             # diagonal brace
        for d in (-1, 0, 1):
            j = min(max(i + d, 0), size - 1)
            a[i, j, :3] = a[i, j, :3] * 0.7
    img = characters.new_texture("tex_crate", (size, size))
    characters.write_array(img, a)
    return img


def mat_from(img, name):
    return characters.body_material(name, img)


def append_character(path):
    with bpy.data.libraries.load(str(path), link=False) as (src, dst):
        dst.collections = [c for c in src.collections]
    for c in dst.collections:
        if c.name in {"testguy"} or not any(c in p.children.values() for p in dst.collections):
            bpy.context.scene.collection.children.link(c)
    arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    body = next(o for o in bpy.data.objects if o.type == "MESH" and o.find_armature() == arm)
    return arm, body


def append_action(path):
    with bpy.data.libraries.load(str(path), link=False) as (src, dst):
        dst.actions = list(src.actions)
    return dst.actions[0]


def main():
    ap = common.parser(__doc__)
    ap.add_argument("--character", default="characters/testguy.blend")
    ap.add_argument("--action", default="motions/retargeted/synthetic_wave_v00__testguy.blend")
    ap.add_argument("--frames", type=int, default=120)
    ap.add_argument("--swap", default="60:surprised", help="frame:expression (start is neutral)")
    ap.add_argument("--wobble-px", type=float, default=2.0)
    ap.add_argument("--out", default="scenes/test_scene.blend")
    args = common.parse(ap)

    common.reset_scene()
    sc = bpy.context.scene
    sc.frame_start, sc.frame_end = 1, args.frames

    # ground
    bpy.ops.mesh.primitive_plane_add(size=24)
    ground = bpy.context.object
    ground.name = "Ground"
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.subdivide(number_cuts=11)            # 2 m quads: mild affine warp
    bpy.ops.object.mode_set(mode="OBJECT")
    for luv in ground.data.uv_layers.active.data:
        luv.uv = luv.uv * 6.0                         # one texture tile per 4 m
    ground.data.materials.append(mat_from(concrete_tex(), "M_concrete"))

    crate = mat_from(crate_tex(), "M_crate")
    for i, (x, y, s, rz) in enumerate([(-1.6, 1.2, 0.8, 0.3), (-1.6, 1.2, 0.6, -0.2), (1.9, 0.6, 0.7, 0.8),
                                       (2.6, 2.4, 1.0, 0.1), (-3.0, 3.5, 1.0, -0.5)]):
        z = s / 2 + (0.8 if i == 1 else 0.0)
        bpy.ops.mesh.primitive_cube_add(size=s, location=(x, y, z), rotation=(0, 0, rz))
        o = bpy.context.object
        o.name = f"Crate{i}"
        o.data.materials.append(crate)

    arm, body = append_character(common.p(args.character))
    act = append_action(common.p(args.action))
    arm.animation_data_create()
    arm.animation_data.action = act
    if act.slots:
        arm.animation_data.action_slot = act.slots[0]

    # face: neutral -> swap once
    sf, expr = args.swap.split(":")
    faces.key_expressions(body, arm.get("psx_character", "testguy"), [(1, "neutral"), (int(sf), expr)])

    # one light, one camera (slow push-in)
    bpy.ops.object.light_add(type="SUN", rotation=(math.radians(52), math.radians(8), math.radians(-30)))
    bpy.context.object.data.energy = 3.2
    bpy.ops.object.camera_add()
    cam = bpy.context.object
    cam.data.lens = 32
    sc.camera = cam
    tgt = bpy.data.objects.new("CamTarget", None)
    sc.collection.objects.link(tgt)
    tgt.location = (0, 0, 1.05)
    tc = cam.constraints.new("TRACK_TO")
    tc.target = tgt
    cam.location = (1.6, -5.2, 1.7)
    cam.keyframe_insert("location", frame=1)
    cam.location = (1.1, -4.2, 1.6)
    cam.keyframe_insert("location", frame=args.frames)

    psx.apply(sc, psx.PSXSettings(wobble_px=args.wobble_px, fog_start=7.0, fog_end=26.0))
    common.save_blend(common.p(args.out))


main()
