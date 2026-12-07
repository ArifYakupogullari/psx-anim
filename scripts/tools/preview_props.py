"""Render PSX previews of the custom props -> renders/props/<tile>.png + renders/props/contact.png.

    scripts/tools/run_blender.sh library/props.blend scripts/tools/preview_props.py -- \
        [--out renders/props/contact.png] [--raw] [--only spot_sit,bee]

Tiles (480x270 each, PSX look unless --raw): Spot stand / sit / mid-trot,
drone, bee, takt train (3/4 and side-on), stamp, stamp face from below,
CONTRACT decal, a night shot (headlamp, LiDAR puck, nav lights) and a lineup
next to a 1.8 m figure. Nothing is saved back to the .blend.
"""
import math
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "lib"))
import bpy  # noqa: E402
import numpy as np  # noqa: E402
from mathutils import Vector  # noqa: E402

import common  # noqa: E402
import kit  # noqa: E402
import pixfont  # noqa: E402
import props  # noqa: E402
import psx  # noqa: E402

W, H = 480, 270
COLS = 3


def ground_tex():
    arr = np.empty((64, 64, 4), np.float32)
    yy, xx = np.mgrid[0:64, 0:64]
    on = ((xx // 32) + (yy // 32)) % 2 == 0
    arr[..., :3] = np.where(on[..., None], (0.40, 0.40, 0.37), (0.33, 0.33, 0.31))
    arr[..., 3] = 1
    img = bpy.data.images.new("tex_preview_ground", 64, 64, alpha=True)
    img.pixels.foreach_set(np.ascontiguousarray(arr[::-1]).ravel())
    img.pack()
    return img


def make_ground():
    mb = kit.MB("preview_ground", max_edge=4.0)
    m = kit.mat("preview_ground", ground_tex())
    s = 30.0
    mb.quad((-s, -s, 0), (s, -s, 0), (s, s, 0), (-s, s, 0), m, tile=2.0)   # 2 m per texture = 1 m squares
    return mb.build()


def make_person():
    """1.8 m reference figure (hard hat at the top)."""
    mb = kit.MB("preview_person", max_edge=0)
    navy = kit.flat("preview_navy", (0.2, 0.24, 0.35))
    vest = kit.flat("preview_vest", (1.0, 0.45, 0.05))
    skin = kit.flat("preview_skin", (0.9, 0.72, 0.56))
    hat = kit.flat("preview_hat", (0.95, 0.95, 0.92))
    for sx in (-1, 1):
        mb.box((sx * 0.1, 0, 0.42), (0.15, 0.2, 0.84), navy)
    mb.box((0, 0, 1.15), (0.46, 0.26, 0.62), vest)
    mb.box((0, 0, 1.6), (0.22, 0.24, 0.26), skin)
    mb.box((0, 0, 1.77), (0.28, 0.3, 0.06), hat)
    return mb.build()


def bbox_points(objs):
    dg = bpy.context.evaluated_depsgraph_get()
    pts = []
    for o in objs:
        if o.type != "MESH" or o.hide_render:
            continue
        oe = o.evaluated_get(dg)
        M = oe.matrix_world
        pts.extend(M @ v.co for v in oe.data.vertices)
    return pts


def aim(cam, objs, az, el, margin=1.04, target_z=None, extra=()):
    """Camera looking from azimuth az (deg, 0 = front/-Y, + toward +X) and elevation el, fitted to objs
    (exact perspective fit of all evaluated vertices, then pulled back by margin)."""
    bpy.context.view_layer.update()
    pts = bbox_points(objs) + [Vector(p) for p in extra]
    lo = Vector([min(p[i] for p in pts) for i in range(3)])
    hi = Vector([max(p[i] for p in pts) for i in range(3)])
    c = (lo + hi) / 2
    if target_z is not None:
        c.z = target_z
    a, e = math.radians(az), math.radians(el)
    d = Vector((math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)))
    rot = (-d).to_track_quat("-Z", "Y")
    right, up = rot @ Vector((1, 0, 0)), rot @ Vector((0, 1, 0))
    th = cam.data.sensor_width / 2 / cam.data.lens            # tan(hfov/2), sensor fit horizontal
    tv = th * H / W
    dist = max(max((p - c).dot(d) + abs((p - c).dot(right)) / th, (p - c).dot(d) + abs((p - c).dot(up)) / tv)
               for p in pts)
    cam.rotation_euler = rot.to_euler()
    cam.location = c + d * dist * margin
    return hi - lo


def render_tile(sc, tmp):
    sc.render.filepath = str(tmp)
    bpy.ops.render.render(write_still=True)
    img = bpy.data.images.load(str(tmp), check_existing=False)
    px = np.empty(img.size[0] * img.size[1] * 4, dtype=np.float32)
    img.pixels.foreach_get(px)
    arr = px.reshape(img.size[1], img.size[0], 4)[::-1].copy()   # top-down
    bpy.data.images.remove(img)
    return arr


def label(arr, text, y=4):
    tw, th = pixfont.text_size(text)
    arr[y - 2:y + th + 2, 2:tw + 6, :3] *= 0.25
    pixfont.draw_text(arr, text, 4, y, (1.0, 1.0, 0.85))


def save_png(arr, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    im = bpy.data.images.new(path.stem, arr.shape[1], arr.shape[0])
    im.pixels.foreach_set(np.ascontiguousarray(arr[::-1]).ravel())
    im.filepath_raw = str(path)
    im.file_format = "PNG"
    im.save()
    bpy.data.images.remove(im)


def main():
    ap = common.parser(__doc__)
    ap.add_argument("--out", default="renders/props/contact.png")
    ap.add_argument("--raw", action="store_true", help="no PSX look")
    ap.add_argument("--only", default="", help="comma-separated tile ids")
    args = common.parse(ap)
    sc = bpy.context.scene
    out = common.p(args.out)
    tiles_dir = out.parent

    cols = {c.name[5:]: c for c in bpy.data.collections if c.name.startswith("PROP_")}
    roots = {n: next(o for o in c.objects if o.get("prop_root") == n) for n, c in cols.items()}
    home = {n: r.location.copy() for n, r in roots.items()}
    decal = bpy.data.objects.get("ContractDecal")
    rig = roots["Spot"]

    ground = make_ground()
    person = make_person()
    person.hide_render = True
    sun_d = bpy.data.lights.new("preview_sun", "SUN")
    sun_d.energy = 3.0
    sun_d.use_shadow = False
    sun = bpy.data.objects.new("preview_sun", sun_d)
    sc.collection.objects.link(sun)
    sun.rotation_euler = (math.radians(50), math.radians(10), math.radians(-30))
    cam_d = bpy.data.cameras.new("preview_cam")
    cam_d.lens = 35
    cam_d.sensor_width = 36
    cam_d.clip_start = 0.05
    cam_d.clip_end = 200
    cam = bpy.data.objects.new("preview_cam", cam_d)
    sc.collection.objects.link(cam)
    sc.camera = cam
    if args.raw:
        psx.setup_render(sc, psx.PSXSettings())
        sc.compositing_node_group = None
    else:
        psx.apply(sc, psx.PSXSettings(fog=False))
    sc.frame_set(1)
    world_bg = next(n for n in sc.world.node_tree.nodes if n.type == "BACKGROUND")
    day_bg = (tuple(world_bg.inputs["Color"].default_value), world_bg.inputs["Strength"].default_value)

    def show(*names, gnd=True, per=False, dec=False):
        cam.data.clip_start = 0.05
        roots["Bee"]["flap"] = 0.0          # wings at rest (gliding) for the stills
        if decal:
            decal.hide_render = not dec
        for n, c in cols.items():
            c.hide_render = n not in names
        ground.hide_render = not gnd
        person.hide_render = not per
        for n, r in roots.items():
            r.location = home[n]
        if decal:
            decal.location = home["ContractStamp"] + Vector((2.15, 0, 1.2))
        rig.rotation_euler = (0, 0, 0)

    def day():
        sun.hide_render = False
        world_bg.inputs["Color"].default_value = day_bg[0]
        world_bg.inputs["Strength"].default_value = day_bg[1]

    def objs(*names):
        return [o for n in names for o in cols[n].all_objects]

    tris = {n: props.prop_tris(r) for n, r in roots.items()}
    stamp_objs = [o for o in cols["ContractStamp"].objects if o is not decal]
    extra_drones = []

    def t_spot(pose, az, el, phase=0.0):
        def f():
            show("Spot")
            props.spot_pose(rig, pose, phase=phase)
            aim(cam, objs("Spot"), az, el)
        return f

    def t_drone():
        show("Drone")
        aim(cam, objs("Drone"), 35, 28)

    def t_bee():
        show("Bee", gnd=False)
        cam.data.clip_start = 0.003
        aim(cam, objs("Bee"), 35, 30)

    def t_train(az, el, margin=1.12):
        def f():
            show("TaktTrain")
            aim(cam, objs("TaktTrain"), az, el, margin)
        return f

    def t_stamp():
        show("ContractStamp")
        aim(cam, stamp_objs, 28, 8)

    def t_stamp_face():
        show("ContractStamp", gnd=False)
        aim(cam, stamp_objs, 0, -78, 1.0)

    def t_decal():
        show("ContractStamp", gnd=False, dec=True)
        for o in stamp_objs:
            o.location.x += 50
        aim(cam, [decal], 0, 0, 1.15)

    def t_night():
        show("Spot", "Drone")
        props.spot_pose(rig, "trot", phase=0.25)
        base = rig.location.copy()
        dr = roots["Drone"]
        dr.location = base + Vector((0.5, -0.9, 1.1))
        while len(extra_drones) < 2:
            extra_drones.append(props.duplicate(dr, f".prev{len(extra_drones)}"))
        for i, d in enumerate(extra_drones):
            d.location = base + Vector((-0.6 + 1.3 * i, 0.2 + 0.9 * i, 1.5 + 0.3 * i))
            d.hide_render = False
            for ch in d.children_recursive:
                ch.hide_render = False
        sun.hide_render = True
        world_bg.inputs["Color"].default_value = (0.03, 0.045, 0.12, 1)
        world_bg.inputs["Strength"].default_value = 1.0
        aim(cam, objs("Spot", "Drone") + [o for d in extra_drones for o in [d, *d.children_recursive]], -35, 16,
            1.05, extra=[base + Vector((0, -2.2, 0))])

    def t_lineup():
        show(*cols.keys(), per=True)
        lay = {"Spot": (0.0, 0), "Drone": (1.15, 1.0), "Bee": (1.75, 1.0), "TaktTrain": (3.2, 0),
               "ContractStamp": (5.6, 0)}
        for n, (x, z) in lay.items():
            roots[n].location = Vector((x, 0, z))
        roots["TaktTrain"].location = Vector((3.0, -0.6, 0))
        person.location = Vector((-1.2, 0, 0))
        props.spot_pose(rig, "stand")
        aim(cam, [person, *stamp_objs, *objs("Spot", "Drone")], 18, 10, 1.05, target_z=1.1)

    tiles = [
        ("spot_stand", f"SPOT STAND {tris['Spot']} TRIS", t_spot("stand", 35, 12)),
        ("spot_sit", "SPOT SIT", t_spot("sit", 62, 12)),
        ("spot_trot", "SPOT MID-TROT", t_spot("trot", 80, 8, phase=0.25)),
        ("drone", f"DRONE {tris['Drone']} TRIS", t_drone),
        ("bee", f"BEE {tris['Bee']} TRIS", t_bee),
        ("night", "NIGHT: HEADLAMP LIDAR NAV", t_night),
        ("train", f"TAKT TRAIN {tris['TaktTrain']} TRIS", t_train(40, 14, 1.0)),
        ("train_side", "TAKT TRAIN SIDE-ON", t_train(90, 4, 1.04)),
        ("stamp", f"CONTRACT STAMP {tris['ContractStamp']} TRIS", t_stamp),
        ("stamp_face", "STAMP FACE FROM BELOW", t_stamp_face),
        ("decal", "CONTRACT DECAL", t_decal),
        ("lineup", "LINEUP WITH 1.8 M PERSON", t_lineup),
    ]
    only = {s for s in args.only.split(",") if s}
    tmp = common.p("renders", "_tmp_props.png")
    imgs = []
    for tid, text, setup in tiles:
        if only and tid not in only:
            continue
        day()
        for d in extra_drones:
            d.hide_render = True
            for ch in d.children_recursive:
                ch.hide_render = True
        setup()
        arr = render_tile(sc, tmp)
        label(arr, text)
        save_png(arr, tiles_dir / "tiles" / f"{tid}.png")
        imgs.append(arr)
        common.log("tile", tid)
    tmp.unlink(missing_ok=True)
    if only:
        return
    rows = math.ceil(len(imgs) / COLS)
    sheet = np.zeros((rows * H, COLS * W, 4), np.float32)
    sheet[..., 3] = 1
    for i, a in enumerate(imgs):
        r, c = divmod(i, COLS)
        sheet[r * H:(r + 1) * H, c * W:(c + 1) * W] = a
    save_png(sheet, out)
    common.log("contact", out.relative_to(common.ROOT))


main()
