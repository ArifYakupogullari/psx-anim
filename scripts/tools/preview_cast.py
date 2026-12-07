"""Contact sheet of the cast with the PSX look -> renders/cast/contact.png

    scripts/tools/run_blender.sh - scripts/tools/preview_cast.py [-- --out renders/cast/contact.png] [--tiles]

Everything goes through the cast API (scripts/lib/cast.py), so this is also
its smoke test. Rows (all renders 480x270, PSX look, shown at 1:1):
  1. every character, front three-quarter, idle pose (X02_idle) - 160 px crops
  2. the same from behind
  3. holding props in retargeted Kimodo motions (actions made for testguy)
  4. a wide shot of everyone | the prop library | Erik playing test_wave_v00__testguy
  5. Erik's ten expressions, close up
  6. the same at medium distance (head ~20 px tall), shown 2x
--tiles also writes each render to renders/cast/tiles/.
"""
import math
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "lib"))
import bpy  # noqa: E402
import numpy as np  # noqa: E402
from bpy_extras.object_utils import world_to_camera_view  # noqa: E402
from mathutils import Vector  # noqa: E402

import cast  # noqa: E402
import characters  # noqa: E402
import common  # noqa: E402
import pixfont  # noqa: E402
import psx  # noqa: E402

W, H = 480, 270
RET = "motions/retargeted"
IDLE = f"{RET}/X02_idle_v00__testguy.blend"
SPACING = 4.0
TMP = common.p("renders", "cast", "_tmp.png")

# (character, motion, frame, props [(name, bone, grip)], label)
MOTION_TILES = [
    ("erik", "M01_erik_lift_v00", 55, [("tablet", "RightHand", None)], "ERIK M01"),
    ("sofia", "X03_sofia_walk_laptop_v00", 40, [], "SOFIA X03"),
    ("rev_b", "M04_rev_argue_v00", 50, [("drawing_b", "RightHand", None)], "REV B M04"),
    ("lasse", "M14_lasse_sip_v00", 35, [("thermos_cup", "RightHand", None)], "LASSE M14"),
    ("mats", "X06_mats_thumbs_v00", 40, [], "MATS X06"),
    ("pelle", "M20_pelle_fix_v00", 30, [("wrench", "RightHand", None)], "PELLE M20"),
    ("erik", "X01_erik_walk_phone_v00", 45, [("phone", "LeftHand", None)], "ERIK X01"),
    ("erik", "M18_erik_drop_cheer_v00", 12, [("mug", "RightHand", None)], "ERIK M18"),
    ("worker", "X08_walk_v00", 40, [], "WORKER X08"),
]

TILE_CAM = {"ERIK M01": (1.25, 5.4)}   # motion tile: (target height, distance); arms overhead
TILE_RANGE = {"ERIK M18": (1, 110)}    # scene range during the tile, as in shot 8.5 (auto grip samples it)


def ground_and_light():
    bpy.ops.mesh.primitive_plane_add(size=80, location=(16, 0, 0))
    g = bpy.context.object
    g.name = "Ground"
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.subdivide(number_cuts=19)
    bpy.ops.object.mode_set(mode="OBJECT")
    for luv in g.data.uv_layers.active.data:
        luv.uv = luv.uv * 20.0
    a = np.ones((32, 32, 4), dtype=np.float32)
    rng = np.random.default_rng(3)
    v = 0.40 + 0.03 * rng.standard_normal((32, 32))
    a[..., 0], a[..., 1], a[..., 2] = v * 0.98, v * 0.97, v * 0.92
    a[0, :, :3] *= 0.7
    a[:, 0, :3] *= 0.7
    img = characters.new_texture("tex_preview_ground", (32, 32))
    characters.write_array(img, a)
    g.data.materials.append(characters.body_material("M_preview_ground", img))
    bpy.ops.object.light_add(type="SUN", rotation=(math.radians(50), math.radians(12), math.radians(-30)))
    bpy.context.object.data.energy = 3.0
    bpy.ops.object.camera_add()
    cam = bpy.context.object
    bpy.context.scene.camera = cam
    return cam


def look_at(cam, eye, target, lens):
    cam.location = Vector(eye)
    cam.rotation_euler = (Vector(target) - Vector(eye)).to_track_quat("-Z", "Y").to_euler()
    cam.data.lens = lens


def render(cam, eye, target, lens=40):
    look_at(cam, eye, target, lens)
    sc = bpy.context.scene
    sc.render.filepath = str(TMP)
    bpy.ops.render.render(write_still=True)
    img = bpy.data.images.load(str(TMP), check_existing=False)
    w, h = img.size
    px = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(px)
    bpy.data.images.remove(img)
    return np.flipud(px.reshape(h, w, 4)).copy()     # top-down


def project(cam, p):
    v = world_to_camera_view(bpy.context.scene, cam, Vector(p))
    return int(v.x * W), int((1 - v.y) * H)


def crop(img, cx, cy, w, h):
    x0 = int(min(max(cx - w // 2, 0), img.shape[1] - w))
    y0 = int(min(max(cy - h // 2, 0), img.shape[0] - h))
    return img[y0:y0 + h, x0:x0 + w]


def label(a, text, x, y, scale=1, anchor="tl"):
    pixfont.draw_text(a, text, x + 1, y + 1, (0, 0, 0, 1), scale=scale, anchor=anchor)
    pixfont.draw_text(a, text, x, y, (1, 1, 0.85, 1), scale=scale, anchor=anchor)


def hips(arm):
    return arm.matrix_world @ arm.pose.bones["Hips"].head


def main():
    ap = common.parser(__doc__.splitlines()[0])
    ap.add_argument("--out", default="renders/cast/contact.png")
    ap.add_argument("--tiles", action="store_true")
    args = common.parse(ap)
    common.reset_scene()
    sc = bpy.context.scene
    cam = ground_and_light()
    rigs = {}
    for i, name in enumerate(cast.CAST):
        arm = cast.append_character(name, location=(i * SPACING, 0, 0))
        cast.assign_action(arm, IDLE)
        rigs[name] = arm
    psx.apply(sc, psx.PSXSettings(fog=False))
    sc.frame_set(30)
    tiles_dir = common.p("renders", "cast", "tiles")
    if args.tiles:
        tiles_dir.mkdir(parents=True, exist_ok=True)

    def keep(img, name):
        if args.tiles:
            save(img, tiles_dir / f"{name}.png")
        return img

    rows = []
    # 1 + 2: front / back three-quarter
    for ang, tag in ((28, "front"), (152, "back")):
        row = []
        for name, arm in rigs.items():
            t = Vector((arm.location.x, 0, 0.95))
            a = math.radians(ang)
            eye = t + Vector((math.sin(a) * 4.3, -math.cos(a) * 4.3, 0.35))
            img = keep(render(cam, eye, t), f"{tag}_{name}")
            tile = crop(img, W // 2, H // 2, 160, H).copy()
            label(tile, name.upper(), 4, H - 12)
            row.append(tile)
        rows.append((f"{tag.upper()} 3/4 - IDLE (X02_IDLE_V00__TESTGUY)", np.concatenate(row, axis=1)))

    # 3: props in motion
    row = []
    for name, motion, frame, props, text in MOTION_TILES:
        arm = rigs[name]
        cast.assign_action(arm, f"{RET}/{motion}__testguy.blend")
        before = {k: (o.parent_bone, o.get("cast_grip")) for k, o in cast.character_props(arm).items()}
        keep_range = sc.frame_start, sc.frame_end
        sc.frame_start, sc.frame_end = TILE_RANGE.get(text, keep_range)
        for pname, bone, grip in props:   # names and calls as scripts/film/staging.py uses them
            ob = cast.attach_prop(arm, pname, bone, grip=grip)
            common.log(f"{text}: {pname} -> {ob['cast_prop']} grip {ob['cast_grip']}")
        sc.frame_set(frame)
        hp = hips(arm)
        tz, dist = TILE_CAM.get(text, (0.95, 4.3))
        t = Vector((hp.x, hp.y, tz))
        eye = t + Vector((math.sin(math.radians(30)) * dist, -math.cos(math.radians(30)) * dist, 0.35))
        img = keep(render(cam, eye, t), f"motion_{text.replace(' ', '_').lower()}")
        tile = crop(img, W // 2, H // 2, 160, H).copy()
        label(tile, text, 4, H - 12)
        row.append(tile)
        # put things back: idle action, own props back to their grips, borrowed props hidden
        for pname, bone, grip in props:
            pname = cast.prop_name(pname)
            ob = cast.character_props(arm)[pname]
            if pname in before:
                cast.attach_prop(arm, ob, grip=before[pname][1] or None)
            else:
                cast.hide_prop(arm, ob)
        cast.assign_action(arm, IDLE)
        sc.frame_start, sc.frame_end = keep_range
        sc.frame_set(30)
    rows.append(("PROPS IN RETARGETED KIMODO MOTIONS (ACTIONS MADE FOR TESTGUY)", np.concatenate(row, axis=1)))

    # 4a: wide shot of everyone (move the rigs into a group, then back)
    home = {n: a.location.copy() for n, a in rigs.items()}
    order = ["worker", "mats", "rev_b", "rev_d", "lasse", "erik", "sofia", "rev_f", "pelle"]
    for k, n in enumerate(order):
        rigs[n].location = (12 + (k - 4) * 0.85, 0.35 * abs(k - 4) ** 1.2 * 0.5, 0)
        rigs[n].rotation_euler.z = math.radians(-(k - 4) * 6)
    sc.frame_set(30)
    wide = keep(render(cam, (13.5, -8.5, 2.2), (12, 0.3, 0.9), 35), "wide")
    label(wide, "WIDE SHOT, 480X270 1:1", 4, 4)
    for n, a in rigs.items():
        a.location = home[n]
        a.rotation_euler.z = 0
    # 4b: prop library
    shelf = []
    for k, pname in enumerate(cast.PROPS):
        ob = cast.append_prop(pname, location=(0, 0, 0))
        shelf.append(ob)
    xs = 40.0
    layout = {  # name: (x, y, z, rot)
        "tablet": (0, 0, 0.30, (math.radians(70), 0, 0)), "phone": (0.32, 0, 0.30, (math.radians(70), 0, 0)),
        "laptop": (0.70, 0.1, 0.30, (math.radians(65), 0, math.radians(90))),
        "mug": (1.05, 0, 0.05, (0, 0, math.radians(-60))), "thermos_cup": (1.25, 0, 0.035, (0, 0, 0)),
        "thermos": (1.42, 0, 0.14, (0, 0, 0)), "drawing_crumpled": (1.62, 0, 0.05, (0, 0, 0)),
        "drawing_folded": (1.85, 0, 0.12, (0, 0, 0)), "paper_plane": (2.12, 0, 0.12, (0.3, 0, 0.6)),
        "drawing_sheet": (0.25, 0.55, 0.16, (0, 0, 0)), "drawing_rev_b": (0.85, 0.55, 0.30, (0, 0, 0)),
        "drawing_rev_d": (1.35, 0.55, 0.30, (0, 0, 0)), "drawing_rev_f": (1.85, 0.55, 0.30, (0, 0, 0)),
        "pipe_wrench": (2.40, 0.35, 0.12, (math.radians(65), 0, math.radians(-8))), "tape_roll": (2.30, -0.1, 0.05, (0, 0, 0)),
        "glasses": (0.45, -0.25, 0.03, (math.radians(-20), 0, 0)),
    }
    for ob in shelf:
        x, y, z, r = layout[ob["cast_prop"]]
        ob.location = (xs + x, y, z)
        ob.rotation_euler = r
    psx.apply(sc, psx.PSXSettings(fog=False), objects=shelf)
    propimg = keep(render(cam, (xs + 1.22, -2.9, 1.25), (xs + 1.22, 0.22, 0.20), 38), "props")
    label(propimg, "PROP LIBRARY (CAST_PROPS.BLEND)", 4, 4)
    # 4c: the requested check: Erik playing testguy's test_wave action
    erik = rigs["erik"]
    cast.assign_action(erik, f"{RET}/test_wave_v00__testguy.blend")
    sc.frame_set(45)
    hp = hips(erik)
    t = Vector((hp.x, hp.y, 1.0))
    wave = keep(render(cam, t + Vector((1.2, -4.2, 0.3)), t, 40), "erik_test_wave_f45")
    label(wave, "ERIK + TEST_WAVE_V00__TESTGUY F45", 4, 4)
    rows.append(("", np.concatenate([wide, propimg, wave], axis=1)))
    cast.assign_action(erik, IDLE)
    sc.frame_set(30)

    # 5 + 6: Erik's expressions
    exprs = cast.expressions(erik)
    head = lambda: erik.matrix_world @ erik.pose.bones["Head"].head + Vector((0, 0, 0.09))  # noqa: E731
    close, far = [], []
    order = ["neutral", "proud", "shocked", "sad", "curious", "inspired", "hyped", "confused", "delighted", "smug"]
    for e in [x for x in order if x in exprs]:
        cast.set_expression(erik, e)
        hpos = head()
        eye = hpos + Vector((0.55, -1.9, 0.08))
        img = render(cam, eye, hpos, 50)
        tile = crop(img, *project(cam, hpos), 144, 144).copy()
        label(tile, e.upper(), 4, 132)
        close.append(tile)
        eye = hpos + Vector((2.6, -9.2, 0.2))
        img = render(cam, eye, hpos + Vector((0, 0, -0.5)), 50)
        small = crop(img, *project(cam, hpos + Vector((0, 0, -0.12))), 72, 72)
        small = np.kron(small, np.ones((2, 2, 1))).astype(np.float32)
        label(small, e.upper(), 4, 132)
        far.append(small)
    rows.append(("ERIK EXPRESSIONS, CLOSE UP", np.concatenate(close, axis=1)))
    rows.append(("ERIK EXPRESSIONS, HEAD ABOUT 20 PX TALL (SHOWN 2X)", np.concatenate(far, axis=1)))
    cast.set_expression(erik, "neutral")

    width = max(r.shape[1] for _, r in rows)
    parts = []
    for title, r in rows:
        if title:
            bar = np.zeros((16, width, 4), dtype=np.float32)
            bar[..., :3] = 0.08
            bar[..., 3] = 1
            label(bar, title, 4, 5)
            parts.append(bar)
        if r.shape[1] < width:
            r = np.pad(r, ((0, 0), (0, width - r.shape[1]), (0, 0)), constant_values=0.1)
        parts.append(r)
    sheet = np.concatenate(parts, axis=0)
    sheet[..., 3] = 1
    out = common.p(args.out)
    save(sheet, out)
    TMP.unlink(missing_ok=True)
    common.log("contact sheet", out, sheet.shape[1], "x", sheet.shape[0])


def save(a, path):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    im = bpy.data.images.new(path.stem, a.shape[1], a.shape[0], alpha=True)
    im.pixels.foreach_set(np.ascontiguousarray(np.flipud(a), dtype=np.float32).ravel())
    im.filepath_raw = str(path)
    im.file_format = "PNG"
    im.save()
    bpy.data.images.remove(im)


if __name__ == "__main__":
    main()
