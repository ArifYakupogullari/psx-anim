"""Look-development scene for the PSX module: textured ground, boxes, a pillar
row into the fog, a camera. Renders one still (or a short camera move).

    scripts/tools/run_blender.sh - scripts/build/psx_lookdev.py -- \
        --out renders/lookdev/still.png [--frames 1-48] [--wobble-px 2] [--no-affine] ...
"""
import math
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "lib"))
import bpy  # noqa: E402

import common  # noqa: E402
import psx  # noqa: E402


def textured_mat(name, img):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    bsdf.inputs["Roughness"].default_value = 1.0
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.0
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = img
    tex.location = (-400, 200)
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    return m


def build(args):
    common.reset_scene()
    scene = bpy.context.scene
    grid = bpy.data.images.new("tex_grid", 1024, 1024)
    grid.generated_type = "COLOR_GRID"
    mat = textured_mat("M_Grid", grid)

    bpy.ops.mesh.primitive_plane_add(size=40)
    ground = bpy.context.object
    ground.name = "Ground"
    # PS1 levels were tessellated to hide affine warping; keep a few cuts
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.subdivide(number_cuts=args.ground_cuts)
    bpy.ops.object.mode_set(mode="OBJECT")
    # tile the texture: scale UVs
    for loop_uv in ground.data.uv_layers.active.data:
        loop_uv.uv = loop_uv.uv * 10.0
    ground.data.materials.append(mat)

    for i, (x, y, s) in enumerate([(0, 0, 1.0), (2.2, 1.5, 0.7), (-2.0, 2.5, 1.4)]):
        bpy.ops.mesh.primitive_cube_add(size=s, location=(x, y, s / 2), rotation=(0, 0, 0.4 * i))
        o = bpy.context.object
        o.name = f"Box{i}"
        o.data.materials.append(mat)
    for k in range(8):   # pillars receding into the fog
        bpy.ops.mesh.primitive_cylinder_add(vertices=8, radius=0.3, depth=3, location=(-4, 4 + k * 4, 1.5))
        bpy.context.object.data.materials.append(mat)

    bpy.ops.object.light_add(type="SUN", rotation=(math.radians(50), 0, math.radians(30)))
    bpy.context.object.data.energy = 3.0
    bpy.ops.object.camera_add(location=(4.5, -6.5, 2.2))
    cam = bpy.context.object
    cam.data.lens = 28
    tgt = bpy.data.objects.new("CamTarget", None)
    scene.collection.objects.link(tgt)
    tgt.location = (0, 1.5, 0.6)
    c = cam.constraints.new("TRACK_TO")
    c.target = tgt
    scene.camera = cam

    f0, f1 = args.frames
    scene.frame_start, scene.frame_end = f0, f1
    if f1 > f0:   # slow dolly so the wobble shows
        cam.location = (4.5, -6.5, 2.2)
        cam.keyframe_insert("location", frame=f0)
        cam.location = (2.5, -5.0, 1.6)
        cam.keyframe_insert("location", frame=f1)

    s = psx.PSXSettings(
        wobble=not args.no_wobble, wobble_px=args.wobble_px, wobble_mode=args.wobble_mode,
        affine=not args.no_affine, dither=not args.no_dither, fog=not args.no_fog,
        fog_start=args.fog_start, fog_end=args.fog_end, texture_max_px=args.tex_px,
    )
    psx.apply(scene, s)
    return scene


def main():
    ap = common.parser(__doc__)
    ap.add_argument("--out", default="renders/lookdev/still.png")
    ap.add_argument("--frames", default="1-1", type=lambda t: tuple(int(x) for x in t.split("-")))
    ap.add_argument("--wobble-px", type=float, default=2.0)
    ap.add_argument("--wobble-mode", default="SCREEN")
    ap.add_argument("--tex-px", type=int, default=128)
    ap.add_argument("--ground-cuts", type=int, default=15)
    ap.add_argument("--fog-start", type=float, default=6.0)
    ap.add_argument("--fog-end", type=float, default=30.0)
    ap.add_argument("--no-wobble", action="store_true")
    ap.add_argument("--no-affine", action="store_true")
    ap.add_argument("--no-dither", action="store_true")
    ap.add_argument("--no-fog", action="store_true")
    ap.add_argument("--save", help="also save the .blend here")
    args = common.parse(ap)
    scene = build(args)
    if args.save:
        common.save_blend(common.p(args.save))
    out = common.p(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    f0, f1 = args.frames
    if f0 == f1:
        scene.frame_set(f0)
        scene.render.filepath = str(out)
        bpy.ops.render.render(write_still=True)
    else:
        scene.render.filepath = str(out.with_suffix("")) + "_"
        bpy.ops.render.render(animation=True)
    common.log("rendered", out)


main()
