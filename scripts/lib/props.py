"""Custom low-poly props for "From Hybrid to Hive": Spot, drone, bee, takt train, CONTRACT stamp.

Each builder makes its prop in the current scene and returns the root object:

    import props
    rig   = props.spot()             # armature 'Spot' + skinned 'Spot_Mesh' + 'Spot_Headlamp' light
    drone = props.drone()            # mesh 'Drone' + 4 'Drone_Rotor.*' children (spin by driver)
    bee   = props.bee()              # mesh 'Bee' + 'Bee_Wing.L/R' children (flap by driver)
    train = props.takt_train()       # empty 'TaktTrain' + loco + FORMWORK/MEP/DRYWALL/PAINT wagons
    stamp = props.contract_stamp()   # mesh 'ContractStamp' (+ separate 'ContractDecal' plane)

From the built library (scripts/build/build_props.py -> library/props.blend):

    root = props.append_prop("Spot", location=(3, 2, 0))

Conventions: metres, Z up, front faces -Y, origin at the natural pivot
(ground contact under the centre; body centre for the bee and the drone).
Materials are kit PSX materials named prop_*. Switchable lamps are named
lamp_<group>.<what>: lighting.apply_state() reads the group up to the first
dot, so 'lamp_nav.drone_red' switches with the 'nav' group.

Animation
  Spot   armature, rigid-skinned (each part 100 % on one bone), Euler XYZ pose bones:
           root   ground, points -Y            move/turn the whole robot inside an action
           body   body centre (z 0.54), up     local X = +X (pitch, + = nose down),
                                               Y = up (yaw = whole-body wiggle), Z = forward (roll)
           head   front sensor block, up       X nod (+ = nose down), Y turn, Z tilt
           lidar  base of the puck, up         Y spin / X,Z tilt
           thigh_F.L ... thigh_B.R  hip joint -> knee   local X = +X on every leg:
           shin_F.L  ... shin_B.R   knee -> foot ball   + X swings the bone tip backwards
         (F/B = front/back, L = +X = Spot's left). Knees point backwards (Spot style).
         Helpers: spot_pose(rig, "stand"|"sit"|"trot", phase), key_trot(), key_sit(), key_wiggle()
         place the feet with a small planar 2-bone IK and key the result as plain FK.
  Drone  rotors spin by driver: rotation Z = root['spin'] * frame (rad/frame, 0 = stopped);
         FL/BR turn one way, FR/BL the other.
  Bee    wings flap by driver: rotation Y = +-root['flap'] * 0.9 * cos(frame * root['flap_rate']);
         flap 0 = wings still (sitting), 1 = flying.
  Use duplicate(root) for extra drones/bees: it re-targets the drivers to the copy.
"""
from __future__ import annotations

import math
from contextlib import contextmanager

import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector

import kit
import pixfont

LIBRARY = "library/props.blend"

# sRGB colours
SPOT_YELLOW = (0.96, 0.72, 0.08)
SPOT_BLACK = (0.08, 0.08, 0.09)
SPOT_GREY = (0.30, 0.31, 0.33)
RUBBER = (0.16, 0.16, 0.17)
INK_RED = (0.86, 0.09, 0.08)

# ----------------------------------------------------------------------------
# Small helpers (geometry on top of kit.MB, textures, bookkeeping)
# ----------------------------------------------------------------------------


def _img(name, arr):
    """Packed image 'tex_prop_<name>' from a top-down RGBA float array (sRGB)."""
    arr = np.clip(arr, 0.0, 1.0).astype(np.float32)
    h, w = arr.shape[:2]
    key = f"tex_prop_{name}"
    img = bpy.data.images.get(key)
    if img is not None and tuple(img.size) != (w, h):
        bpy.data.images.remove(img)
        img = None
    img = img or bpy.data.images.new(key, w, h, alpha=True)
    img.pixels.foreach_set(np.ascontiguousarray(arr[::-1]).ravel())
    img.update()
    img.pack()
    return img


def _blank(w, h, rgb, a=1.0):
    arr = np.empty((h, w, 4), np.float32)
    arr[..., :3] = rgb[:3]
    arr[..., 3] = a
    return arr


@contextmanager
def _part(mb, groups=None, bone=None):
    """Record the vertex range (for a vertex group) and face range (for normal checks) of a part."""
    v0, f0 = len(mb.verts), len(mb.faces)
    yield
    if groups is not None and bone:
        groups.setdefault(bone, []).append((v0, len(mb.verts)))
    if not hasattr(mb, "_parts"):
        mb._parts = []
    mb._parts.append((f0, len(mb.faces)))


def check_normals(mb):
    """Faces of convex parts whose normal points into the part (should be 0)."""
    bad = 0
    V = np.asarray(mb.verts, dtype=np.float64)
    for f0, f1 in getattr(mb, "_parts", []):
        if f1 - f0 < 4:
            continue
        idx = sorted({i for f in mb.faces[f0:f1] for i in f})
        c = V[idx].mean(axis=0)
        for f in mb.faces[f0:f1]:
            p = V[f]
            n = np.cross(p[1] - p[0], p[2] - p[0])
            ln = np.linalg.norm(n)
            if ln < 1e-12:
                continue
            if np.dot(n / ln, p.mean(axis=0) - c) < -0.002:     # 2 mm tolerance for flat card groups
                bad += 1
    return bad


def tris(ob):
    """Triangle count of a mesh object."""
    if ob.type != "MESH":
        return 0
    return sum(len(p.vertices) - 2 for p in ob.data.polygons)


def prop_tris(root):
    return sum(tris(o) for o in [root, *root.children_recursive])


def _frame(ydir, xhint=(1, 0, 0)):
    """4x4 rotation whose local Y = ydir and local X is as close as possible to xhint."""
    y = Vector(ydir).normalized()
    x = Vector(xhint) - Vector(xhint).dot(y) * y
    if x.length < 1e-6:
        x = Vector((0, 0, 1)) - y.z * y
    x.normalize()
    z = x.cross(y)
    return Matrix((x, y, z)).transposed().to_4x4()


def _limb(mb, p0, p1, w, d, mat, ext=0.0, xhint=(1, 0, 0)):
    """Box from p0 to p1 (cross-section w along xhint, d across), extended by ext at both ends."""
    p0, p1 = Vector(p0), Vector(p1)
    mb.box((p0 + p1) / 2, (w, (p1 - p0).length + 2 * ext, d), mat, matrix=_frame(p1 - p0, xhint))


def _cyl(mb, p0, p1, r, mat, n=8, r1=None, caps=True, cap_mat=None, phase=None):
    """n-gon cylinder/cone from p0 to p1; default phase puts flat faces at the 'top' and 'bottom'."""
    p0, p1 = Vector(p0), Vector(p1)
    d = p1 - p0
    q = d.normalized().to_track_quat("Z", "Y")
    ph = math.pi / n if phase is None else phase
    M = Matrix.Translation(p0) @ q.to_matrix().to_4x4() @ Matrix.Rotation(ph, 4, "Z")
    mb.cyl(None, r, d.length, mat, n=n, caps=caps, matrix=M, radius_top=r1, cap_material=cap_mat)


def _lathe(mb, prof, mat, n=8, base=(0, 0, 0), phase=None, cap_mat=None):
    """Surface of revolution about a vertical axis; prof = [(radius, z), ...] bottom to top."""
    ph = math.pi / n if phase is None else phase
    bx, by, bz = base
    rings = [[(bx + r * math.cos(ph + 2 * math.pi * k / n), by + r * math.sin(ph + 2 * math.pi * k / n), bz + z)
              for k in range(n)] for r, z in prof]
    for i in range(len(prof) - 1):
        r0, r1 = prof[i][0], prof[i + 1][0]
        for k in range(n):
            k1 = (k + 1) % n
            a, b, c, d = rings[i][k], rings[i][k1], rings[i + 1][k1], rings[i + 1][k]
            if r0 <= 1e-9:
                mb.poly([a, c, d], mat)
            elif r1 <= 1e-9:
                mb.poly([a, b, c], mat)
            else:
                mb.poly([a, b, c, d], mat)
    if prof[0][0] > 1e-9:
        mb.poly(list(reversed(rings[0])), cap_mat or mat)
    if prof[-1][0] > 1e-9:
        mb.poly(rings[-1], cap_mat or mat)


def _loft_y(mb, rings, n, mat, phase=math.pi / 2):
    """Closed loft along +Y. rings = [(y, rx, rz, z_offset)], rx = rz = 0 for a tip.
    UVs: u = around (0..1), v = along the length (0 at the first ring, 1 at the last)."""
    y0, y1 = rings[0][0], rings[-1][0]

    def P(k, ring):
        y, rx, rz, zo = ring
        a = phase + 2 * math.pi * k / n
        return (rx * math.cos(a), y, zo + rz * math.sin(a))

    for i in range(len(rings) - 1):
        ra, rb = rings[i], rings[i + 1]
        va, vb = (ra[0] - y0) / (y1 - y0), (rb[0] - y0) / (y1 - y0)
        for k in range(n):
            ua, ub = k / n, (k + 1) / n
            a, b, c, d = P(k, ra), P(k, rb), P(k + 1, rb), P(k + 1, ra)
            if ra[1] == 0:
                mb.poly([a, b, c], mat, [((ua + ub) / 2, va), (ua, vb), (ub, vb)])
            elif rb[1] == 0:
                mb.poly([a, b, d], mat, [(ua, va), ((ua + ub) / 2, vb), (ub, va)])
            else:
                mb.poly([a, b, c, d], mat, [(ua, va), (ua, vb), (ub, vb), (ub, va)])


def _ccw(pts):
    area = sum(pts[i][0] * pts[(i + 1) % len(pts)][1] - pts[(i + 1) % len(pts)][0] * pts[i][1]
               for i in range(len(pts)))
    return list(pts) if area > 0 else list(reversed(pts))


def _extrude(mb, prof, w0, w1, mat, M, skip=None):
    """kit.MB.prism with an optional skip(a, b) -> bool to leave out the side face of edge a-b."""
    prof = _ccw(prof)
    lo = [M @ Vector((u, v, w0)) for u, v in prof]
    hi = [M @ Vector((u, v, w1)) for u, v in prof]
    n = len(prof)
    for k in range(n):
        k1 = (k + 1) % n
        if skip and skip(prof[k], prof[k1]):
            continue
        mb.poly([lo[k], lo[k1], hi[k1], hi[k]], mat)
    mb.poly(list(reversed(lo)), mat)
    mb.poly(hi, mat)


def _prism_x(mb, prof_yz, x0, x1, mat, skip=None):
    """Extrude a side profile [(y, z), ...] along X from x0 to x1."""
    M = Matrix(((0, 0, 1, 0), (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 0, 1)))   # local (u,v,w) -> world (w,u,v)
    _extrude(mb, prof_yz, x0, x1, mat, M, skip)


def _prism_y(mb, prof_xz, y0, y1, mat, skip=None):
    """Extrude a front profile [(x, z), ...] along Y from y0 to y1."""
    M = Matrix(((1, 0, 0, 0), (0, 0, -1, 0), (0, 1, 0, 0), (0, 0, 0, 1)))  # local (u,v,w) -> world (u,-w,v)
    _extrude(mb, prof_xz, -y1, -y0, mat, M, skip)


# corners per face as seen from outside: bottom-left, bottom-right, top-right, top-left (unit UVs read upright)
_FACE_CORNERS = {
    "-y": ((-1, -1, -1), (1, -1, -1), (1, -1, 1), (-1, -1, 1)),
    "+y": ((1, 1, -1), (-1, 1, -1), (-1, 1, 1), (1, 1, 1)),
    "+x": ((1, -1, -1), (1, 1, -1), (1, 1, 1), (1, -1, 1)),
    "-x": ((-1, 1, -1), (-1, -1, -1), (-1, -1, 1), (-1, 1, 1)),
}


def _face(mb, center, size, key, mat, max_edge=0.0, uv_rect=(0, 0, 1, 1)):
    """One axis-aligned box face with unit UVs (texture upright, readable from outside)."""
    c, h = Vector(center), Vector(size) / 2
    pts = [c + Vector((sx * h.x, sy * h.y, sz * h.z)) for sx, sy, sz in _FACE_CORNERS[key]]
    mb.quad(*pts, mat, uv="unit", max_edge=max_edge, uv_rect=uv_rect)


def _box_uv(mb, center, size, mat, faces, skip=(), max_edge=0.0, tile=2.0):
    """Axis-aligned box; faces = {key: material} get unit UVs (labels, windows, lenses), the rest mat."""
    mb.box(center, size, mat, skip=tuple(faces) + tuple(skip), tile=tile)
    for key, m in faces.items():
        _face(mb, center, size, key, m, max_edge=max_edge)


def _frustum(mb, c, w0, d0, w1, d1, h, mat, bottom=False):
    """Truncated pyramid: bottom w0 x d0 at c (bottom centre), top w1 x d1 at c.z + h."""
    cx, cy, cz = c
    lo = [(cx - w0 / 2, cy - d0 / 2, cz), (cx + w0 / 2, cy - d0 / 2, cz), (cx + w0 / 2, cy + d0 / 2, cz),
          (cx - w0 / 2, cy + d0 / 2, cz)]
    hi = [(cx - w1 / 2, cy - d1 / 2, cz + h), (cx + w1 / 2, cy - d1 / 2, cz + h), (cx + w1 / 2, cy + d1 / 2, cz + h),
          (cx - w1 / 2, cy + d1 / 2, cz + h)]
    for k in range(4):
        k1 = (k + 1) % 4
        mb.poly([lo[k], lo[k1], hi[k1], hi[k]], mat)
    mb.poly(hi, mat)
    if bottom:
        mb.poly(list(reversed(lo)), mat)


def _add_vgroups(ob, groups):
    for bone, ranges in groups.items():
        vg = ob.vertex_groups.get(bone) or ob.vertex_groups.new(name=bone)
        for v0, v1 in ranges:
            vg.add(list(range(v0, v1)), 1.0, "REPLACE")


def _prop_driver(ob, path, index, expr, root, props):
    """Driver on ob.path[index] reading custom properties of root as variables."""
    fc = ob.driver_add(path, index)
    drv = fc.driver
    drv.type = "SCRIPTED"
    for v in list(drv.variables):
        drv.variables.remove(v)
    for p in props:
        var = drv.variables.new()
        var.name = p
        var.type = "SINGLE_PROP"
        var.targets[0].id_type = "OBJECT"
        var.targets[0].id = root
        var.targets[0].data_path = f'["{p}"]'
    drv.expression = expr
    return fc


def _root_props(ob, name, **kw):
    ob["prop_root"] = name
    for k, v in kw.items():
        ob[k] = v


# ----------------------------------------------------------------------------
# Textures
# ----------------------------------------------------------------------------


def _label_on(arr, text, board=(0.95, 0.92, 0.80), ink=(0.06, 0.06, 0.06), pad=6, scale=2,
              edge=(0.25, 0.25, 0.25)):
    """Draw a framed label board with centred pixel-font text into a top-down array (in place)."""
    h, w = arr.shape[:2]
    arr[pad:h - pad, pad:w - pad, :3] = board
    arr[pad, pad:w - pad, :3] = arr[h - pad - 1, pad:w - pad, :3] = edge
    arr[pad:h - pad, pad, :3] = arr[pad:h - pad, w - pad - 1, :3] = edge
    pixfont.draw_text(arr, text, w // 2, h // 2, (*ink, 1.0), scale=scale, anchor="cc")
    return arr


def _wood_arr(w, h, seed=73):
    r = np.random.default_rng(seed)
    grain = 0.06 * np.sin(np.arange(w)[None, :] * 0.9 + 3 * np.sin(np.arange(h)[:, None] * 0.11)) \
        + 0.04 * r.standard_normal((h, w))
    v = 0.92 + grain
    arr = _blank(w, h, (0, 0, 0))
    arr[..., 0] = v * 0.62
    arr[..., 1] = v * 0.38
    arr[..., 2] = v * 0.18
    return arr


def _wood_tex(size=64):
    return _img("wood", _wood_arr(size, size))


def _stamp_side_tex():
    """Long side of the stamp block (1.30 x 0.32 m): wood with a cream CONTRACT label."""
    return _img("stamp_side", _label_on(_wood_arr(128, 32, 74), "CONTRACT", ink=INK_RED, pad=4))


def _wagon_side_tex(key, label, rgb):
    """Wagon side (1.16 x 0.36 m -> 128 x 40 px, square texels): body colour + label board."""
    arr = _blank(128, 40, rgb)
    arr[-3:, :, :3] *= 0.7                      # darker bottom edge
    return _img(f"wagon_{key}", _label_on(arr, label, pad=6))


def _spot_face_tex():
    """Upper front of Spot's head (0.30 x 0.09 m): black sensor plate with two blue camera 'eyes'."""
    arr = _blank(64, 20, SPOT_BLACK)
    for cx in (17, 47):
        arr[5:16, cx - 8:cx + 8, :3] = (0.30, 0.48, 0.70)
        arr[5, cx - 8, :3] = arr[5, cx + 7, :3] = arr[15, cx - 8, :3] = arr[15, cx + 7, :3] = SPOT_BLACK
        arr[7:9, cx - 5:cx - 2, :3] = (0.85, 0.92, 1.0)                 # glint
    return _img("spot_face", arr)


def _spot_lamp_tex():
    """Lower front of Spot's head (0.30 x 0.06 m): black with the white headlamp bar (only it glows)."""
    arr = _blank(64, 12, SPOT_BLACK)
    arr[3:10, 14:50, :3] = (1.0, 0.97, 0.86)
    return _img("spot_lamp", arr)


def _cab_side_tex(cab_rgb):
    """Loco cab side (0.56 x 0.52 m): window on top, TAKT plate below."""
    arr = _blank(64, 64, cab_rgb)
    arr[8:26, 12:52, :3] = (0.10, 0.14, 0.22)
    arr[8:26, 31:33, :3] = cab_rgb
    plate = arr[36:54, 6:58]
    plate[...] = (0.10, 0.10, 0.11, 1.0)
    pixfont.draw_text(plate, "TAKT", 26, 2, (0.95, 0.82, 0.25, 1.0), scale=2, anchor="tc")
    return _img("loco_cab_side", arr)


def _cab_front_tex(cab_rgb):
    arr = _blank(64, 64, cab_rgb)
    for x0 in (8, 38):
        arr[6:22, x0:x0 + 18, :3] = (0.10, 0.14, 0.22)
    return _img("loco_cab_front", arr)


def _rubber_face_tex():
    """Underside of the stamp: inked CONTRACT, MIRRORED (as on a real rubber stamp)."""
    w, h = 128, 64
    arr = _blank(w, h, (0.30, 0.10, 0.08))
    ink = _blank(w, h, (0, 0, 0), 0.0)
    pixfont.draw_text(ink, "CONTRACT", w // 2, h // 2, (*INK_RED, 1.0), scale=2, anchor="cc")
    m = ink[..., 3] > 0.5
    b = 6
    m[b:b + 2, b:w - b] = m[h - b - 2:h - b, b:w - b] = True
    m[b:h - b, b:b + 2] = m[b:h - b, w - b - 2:w - b] = True
    arr[m, :3] = INK_RED
    return _img("stamp_rubber", arr[:, ::-1].copy())


def _decal_tex():
    """Flat red CONTRACT stamp mark (unmirrored), alpha-cut, slightly worn."""
    w, h = 128, 32
    arr = _blank(w, h, INK_RED, 0.0)
    m = pixfont.text_mask("CONTRACT", scale=2)
    th, tw = m.shape
    y0, x0 = (h - th) // 2, (w - tw) // 2
    a = np.zeros((h, w), bool)
    a[y0:y0 + th, x0:x0 + tw] = m
    a[1:3, 2:w - 2] = a[h - 3:h - 1, 2:w - 2] = True
    a[1:h - 1, 2:4] = a[1:h - 1, w - 4:w - 2] = True
    wear = np.random.default_rng(5).random((h, w)) < 0.05
    a &= ~wear
    arr[..., 3] = a.astype(np.float32)
    return _img("contract_decal", arr)


BEE_BANDS = ((0.36, 0.50), (0.60, 0.72), (0.82, 0.93))     # yellow bands along v (head tip = 0)
BEE_EYES = ((0.30, 0.215), (0.70, 0.215))                   # (u, v) centres on the two side faces


def _bee_tex():
    """Bee body: v = 0 at the head tip, 1 at the stinger; u = around the pentagon starting at the bottom
    vertex (faces 1 and 3 are the left/right sides of the head, face 2 is the flat top)."""
    w, h = 64, 64
    v = (1.0 - (np.arange(h) + 0.5) / h)[:, None]           # row -> v (top row = v 1)
    u = ((np.arange(w) + 0.5) / w)[None, :]
    black, yellow = (0.07, 0.06, 0.05), (1.0, 0.80, 0.10)
    arr = _blank(w, h, black)
    for lo, hi in BEE_BANDS:
        arr[((v >= lo) & (v < hi))[:, 0], :, :3] = yellow
    for uc, vc in BEE_EYES:
        d = np.hypot((u - uc) / 0.075, (v - vc) / 0.095)
        arr[d < 1.0, :3] = (0.97, 0.97, 0.95)
        arr[d < 0.48, :3] = (0.02, 0.02, 0.03)
        hl = np.hypot((u - uc + 0.018) / 0.075, (v - vc - 0.025) / 0.095) < 0.18
        arr[hl & (d < 0.48), :3] = (1.0, 1.0, 1.0)
    return _img("bee_body", arr)


def _wing_tex():
    w, h = 32, 16
    arr = _blank(w, h, (0.86, 0.93, 1.0), 0.0)
    yy, xx = np.mgrid[0:h, 0:w]
    d = ((xx - (w - 1) / 2) / (w / 2)) ** 2 + ((yy - (h - 1) / 2) / (h / 2)) ** 2
    arr[..., 3] = (d < 1.0).astype(np.float32)
    rim = (d < 1.0) & (d > 0.62)
    arr[rim, :3] = (0.45, 0.5, 0.6)
    arr[h // 2, 2:w - 4, :3] = (0.45, 0.5, 0.6)       # vein
    return _img("bee_wing", arr)


def _rotor_tex():
    """Spinning rotor: rim ring + two blades, alpha-cut."""
    s = 32
    arr = _blank(s, s, (0.12, 0.12, 0.13), 0.0)
    yy, xx = np.mgrid[0:s, 0:s] - (s - 1) / 2
    r = np.hypot(xx, yy)
    ring = (r > 13.2) & (r < 15.6)
    blade = (np.abs(yy) < 1.6) & (r < 15.0)
    hub = r < 3.0
    arr[..., 3] = (ring | blade | hub).astype(np.float32)
    arr[ring, :3] = (0.55, 0.56, 0.58)
    return _img("drone_rotor", arr)


# ----------------------------------------------------------------------------
# 1. Spot (generic yellow quadruped, rigged)
# ----------------------------------------------------------------------------

SPOT_LEGS = ("F.L", "F.R", "B.L", "B.R")
SPOT_HIP = {"F": -0.36, "B": 0.36}       # hip joint y
SPOT_LEG_X = 0.235                       # leg plane |x|
SPOT_HIP_Z, SPOT_KNEE_Z, SPOT_FOOT_Z = 0.50, 0.27, 0.045
SPOT_KNEE_BACK = 0.10                    # knee sits this far behind the hip/foot line at rest


def _spot_leg_points(leg):
    fb, side = leg.split(".")
    sx = 1.0 if side == "L" else -1.0
    y = SPOT_HIP[fb]
    x = sx * SPOT_LEG_X
    return Vector((x, y, SPOT_HIP_Z)), Vector((x, y + SPOT_KNEE_BACK, SPOT_KNEE_Z)), Vector((x, y, SPOT_FOOT_Z))


def _spot_bones():
    """(name, head, tail, parent, z_axis_hint)."""
    up_fwd = (0, -1, 0)
    bones = [
        ("root", (0, 0, 0), (0, -0.25, 0), None, (0, 0, 1)),
        ("body", (0, 0, 0.54), (0, 0, 0.74), "root", up_fwd),
        ("head", (0, -0.50, 0.50), (0, -0.50, 0.66), "body", up_fwd),
        ("lidar", (0, 0.14, 0.77), (0, 0.14, 0.87), "body", up_fwd),
    ]
    for leg in SPOT_LEGS:
        H, K, F = _spot_leg_points(leg)
        x0 = Vector((1, 0, 0))
        bones.append((f"thigh_{leg}", H, K, "body", x0.cross((K - H).normalized())))
        bones.append((f"shin_{leg}", K, F, f"thigh_{leg}", x0.cross((F - K).normalized())))
    return bones


def _make_armature(name, bones, col):
    arm = bpy.data.armatures.new(f"{name}_Rig")
    arm.display_type = "STICK"
    ob = bpy.data.objects.new(name, arm)
    col.objects.link(ob)
    ob.show_in_front = True
    vl = bpy.context.view_layer
    prev = vl.objects.active
    vl.objects.active = ob
    bpy.ops.object.mode_set(mode="EDIT")
    for bname, head, tail, parent, zaxis in bones:
        eb = arm.edit_bones.new(bname)
        eb.head, eb.tail = Vector(head), Vector(tail)
        eb.align_roll(Vector(zaxis))
        if parent:
            pe = arm.edit_bones[parent]
            eb.parent = pe
            eb.use_connect = (pe.tail - eb.head).length < 1e-6
    bpy.ops.object.mode_set(mode="OBJECT")
    vl.objects.active = prev
    for pb in ob.pose.bones:
        pb.rotation_mode = "XYZ"
    return ob


def spot(name="Spot", col=None):
    """Generic yellow quadruped robot. Returns the armature object (root)."""
    col = col or bpy.context.scene.collection
    yellow = kit.flat("prop_spot_yellow", SPOT_YELLOW)
    black = kit.flat("prop_spot_black", SPOT_BLACK)
    grey = kit.flat("prop_spot_grey", SPOT_GREY)
    rubber = kit.flat("prop_spot_rubber", RUBBER)
    face = kit.mat("prop_spot_face", _spot_face_tex())
    lamp = kit.mat("lamp_nav.spot_headlamp", _spot_lamp_tex(), emit=4.0)
    lidar_glass = kit.flat("lamp_nav.spot_lidar", (0.25, 1.0, 0.55), emit=2.0)

    mb = kit.MB(f"{name}_Mesh", max_edge=0)
    g = {}
    # --- body: black chassis, two yellow top shells, rear bumper
    with _part(mb, g, "body"):
        mb.box((0, 0, 0.54), (0.30, 0.92, 0.20), black)
    shell = [(-0.165, 0.60), (0.165, 0.60), (0.165, 0.665), (0.115, 0.715), (-0.115, 0.715), (-0.165, 0.665)]
    for y0, y1 in ((-0.46, -0.035), (0.035, 0.46)):
        with _part(mb, g, "body"):
            _prism_y(mb, shell, y0, y1, yellow)
    with _part(mb, g, "body"):
        mb.box((0, 0.485, 0.53), (0.26, 0.05, 0.13), grey)
    with _part(mb, g, "body"):
        mb.box((0, 0, 0.655), (0.08, 0.07, 0.03), grey)             # payload rail between the shells
    # --- head: yellow sensor block; its front face is textured (camera 'eyes' + headlamp bar), no decals
    yf = -0.585
    head_prof = [(-0.44, 0.45), (-0.55, 0.45), (yf, 0.485), (yf, 0.635), (-0.55, 0.675), (-0.44, 0.69)]
    with _part(mb, g, "head"):
        _prism_x(mb, head_prof, -0.15, 0.15, yellow, skip=lambda a, b: a[0] == yf and b[0] == yf)
    with _part(mb, g, "head"):
        _face(mb, (0, yf, 0.59), (0.30, 0, 0.09), "-y", face)
        _face(mb, (0, yf, 0.515), (0.30, 0, 0.06), "-y", lamp)
    # --- lidar puck on a short mast
    with _part(mb, g, "lidar"):
        mb.box((0, 0.14, 0.745), (0.07, 0.07, 0.06), black)
    with _part(mb, g, "lidar"):
        _cyl(mb, (0, 0.14, 0.77), (0, 0.14, 0.795), 0.085, grey)
    with _part(mb, g, "lidar"):
        _cyl(mb, (0, 0.14, 0.795), (0, 0.14, 0.835), 0.078, lidar_glass, caps=False)
    with _part(mb, g, "lidar"):
        _cyl(mb, (0, 0.14, 0.835), (0, 0.14, 0.86), 0.085, grey, r1=0.065)
    # --- legs
    for leg in SPOT_LEGS:
        H, K, F = _spot_leg_points(leg)
        sx = 1.0 if leg.endswith("L") else -1.0
        with _part(mb, g, f"thigh_{leg}"):
            _cyl(mb, (sx * 0.15, H.y, H.z), (sx * 0.28, H.y, H.z), 0.072, grey)
        with _part(mb, g, f"thigh_{leg}"):
            _limb(mb, H, K, 0.08, 0.10, yellow, ext=0.03)
        with _part(mb, g, f"shin_{leg}"):
            _cyl(mb, K - Vector((0.05, 0, 0)), K + Vector((0.05, 0, 0)), 0.048, grey)
        with _part(mb, g, f"shin_{leg}"):
            _limb(mb, K, F, 0.058, 0.065, black, ext=0.0)
        with _part(mb, g, f"shin_{leg}"):
            _cyl(mb, F - Vector((0.04, 0, 0)), F + Vector((0.04, 0, 0)), SPOT_FOOT_Z, rubber, phase=0.0)

    rig = _make_armature(name, _spot_bones(), col)
    me_ob = mb.build(col)
    assert len(me_ob.data.vertices) == len(mb.verts), "vertex order changed; vertex groups would be wrong"
    _add_vgroups(me_ob, g)
    me_ob.parent = rig
    mod = me_ob.modifiers.new("Armature", "ARMATURE")
    mod.object = rig
    me_ob["normals_bad"] = check_normals(mb)

    # headlamp light (hidden by lighting.apply_state when 'nav' is off)
    ld = bpy.data.lights.new(f"{name}_Headlamp", "SPOT")
    ld.energy = 250.0
    ld.color = (1.0, 0.93, 0.78)
    ld.spot_size = math.radians(55)
    ld.spot_blend = 0.35
    ld.use_shadow = False
    lo = bpy.data.objects.new(f"{name}_Headlamp", ld)
    col.objects.link(lo)
    lo["light_group"] = "nav"
    lo.parent = rig
    lo.parent_type = "BONE"
    lo.parent_bone = "head"
    hb = rig.data.bones["head"]
    P = hb.matrix_local @ Matrix.Translation((0, hb.length, 0))
    W = Matrix.Translation((0, -0.60, 0.515)) @ Euler((math.radians(-82), 0, 0)).to_matrix().to_4x4()
    lo.matrix_parent_inverse = Matrix.Identity(4)
    lo.matrix_basis = P.inverted() @ W

    _root_props(rig, name, size_m="1.08 x 0.56 x 0.86 (0.72 at the shoulder)")
    return rig


# --- Spot posing --------------------------------------------------------------

def _body_delta(rig):
    b = rig.data.bones["body"]
    B = b.matrix_local
    return B @ rig.pose.bones["body"].matrix_basis @ B.inverted()


def _solve_leg(rig, leg, target, knee=1.0, D=None):
    """Planar 2-bone IK: place the foot ball centre at target (armature space, root not posed)."""
    D = D if D is not None else _body_delta(rig)
    arm = rig.data
    tb, sb = arm.bones[f"thigh_{leg}"], arm.bones[f"shin_{leg}"]
    H = D @ tb.head_local
    L1, L2 = tb.length, sb.length
    d = Vector((0.0, target[1] - H.y, target[2] - H.z))
    dist = d.length
    dn = d / dist if dist > 1e-6 else Vector((0, 0, -1))
    dc = min(max(dist, abs(L1 - L2) + 1e-4), L1 + L2 - 1e-4)
    alpha = knee * math.acos(max(-1.0, min(1.0, (L1 * L1 + dc * dc - L2 * L2) / (2 * L1 * dc))))
    ca, sa = math.cos(alpha), math.sin(alpha)
    a = Vector((0.0, dn.y * ca - dn.z * sa, dn.y * sa + dn.z * ca))
    K = H + a * L1
    b = (H + dn * dc - K).normalized()
    Rt = D.to_3x3() @ tb.matrix_local.to_3x3()
    al = Rt.inverted() @ a
    th1 = math.atan2(al.z, al.y)
    Q = tb.matrix_local.to_3x3().inverted() @ sb.matrix_local.to_3x3()
    bl = (Rt @ Matrix.Rotation(th1, 3, "X") @ Q).inverted() @ b
    th2 = math.atan2(bl.z, bl.y)
    rig.pose.bones[f"thigh_{leg}"].rotation_euler = (th1, 0.0, 0.0)
    rig.pose.bones[f"shin_{leg}"].rotation_euler = (th2, 0.0, 0.0)
    return dist <= L1 + L2


def _foot_rest(rig, leg):
    return rig.data.bones[f"shin_{leg}"].tail_local.copy()


def _pose_params(pose, phase=0.0, stride=0.24, lift=0.08):
    """Pose as parameters (blendable): body (drop, back, pitch_up, yaw, roll), head (x, y, z),
    foot offsets from rest per leg, knee direction per leg."""
    p = dict(body=[0.0, 0.0, 0.0, 0.0, 0.0], head=[0.0, 0.0, 0.0],
             feet={leg: [0.0, 0.0, 0.0] for leg in SPOT_LEGS}, knee={leg: 1.0 for leg in SPOT_LEGS})
    if pose == "stand":
        pass
    elif pose == "sit":
        p["body"] = [0.20, 0.06, 0.45, 0.0, 0.0]
        p["head"] = [-0.30, 0.0, 0.0]
        for leg in ("B.L", "B.R"):
            p["feet"][leg] = [0.0, 0.13, 0.0]
        for leg in ("F.L", "F.R"):
            p["feet"][leg] = [0.0, -0.02, 0.0]
    elif pose == "trot":
        w = 2 * math.pi * phase
        p["body"] = [0.012 * math.cos(2 * w), 0.0, -0.03 + 0.015 * math.sin(2 * w), 0.0, 0.025 * math.sin(w)]
        p["head"] = [0.04 * math.sin(2 * w), 0.0, 0.0]
        for leg in SPOT_LEGS:
            off = 0.0 if leg in ("F.L", "B.R") else 0.5
            q = (phase + off) % 1.0
            if q < 0.5:              # stance: foot slides from front to back under the body
                s = q / 0.5
                dy, dz = -stride / 2 + stride * s, 0.0
            else:                    # swing: lifted, back to the front
                s = (q - 0.5) / 0.5
                dy = stride / 2 - stride * (0.5 - 0.5 * math.cos(math.pi * s))
                dz = lift * math.sin(math.pi * s)
            p["feet"][leg] = [0.0, dy, dz]
    else:
        raise ValueError(f"unknown Spot pose {pose!r}")
    return p


def _blend_params(a, b, t):
    lerp = lambda x, y: [x[i] + (y[i] - x[i]) * t for i in range(len(x))]  # noqa: E731
    return dict(body=lerp(a["body"], b["body"]), head=lerp(a["head"], b["head"]),
                feet={k: lerp(a["feet"][k], b["feet"][k]) for k in SPOT_LEGS},
                knee={k: (a["knee"][k] if t < 0.5 else b["knee"][k]) for k in SPOT_LEGS})


def _apply_params(rig, p):
    drop, back, pitch, yaw, roll = p["body"]
    pb = rig.pose.bones["body"]
    pb.location = (0.0, -drop, -back)          # body bone: local Y = up, local Z = forward
    pb.rotation_euler = (-pitch, yaw, roll)
    rig.pose.bones["head"].rotation_euler = p["head"]
    D = _body_delta(rig)
    for leg in SPOT_LEGS:
        _solve_leg(rig, leg, _foot_rest(rig, leg) + Vector(p["feet"][leg]), p["knee"][leg], D)


def spot_pose(rig, pose="stand", phase=0.0, frame=None, **kw):
    """Pose Spot: 'stand', 'sit' or 'trot' (phase 0..1 through the gait cycle). Keys it if frame is given.
    The root bone is left alone (it carries travel)."""
    _apply_params(rig, _pose_params(pose, phase, **kw))
    if frame is not None:
        key_pose(rig, frame)


def key_pose(rig, frame, bones=None):
    for pb in rig.pose.bones:
        if bones and pb.name not in bones:
            continue
        pb.keyframe_insert("location", frame=frame, group=pb.name)
        pb.keyframe_insert("rotation_euler", frame=frame, group=pb.name)


def key_trot(rig, f0, f1, period=16, stride=0.24, lift=0.08, travel=False):
    """Key a trot (diagonal pairs) every frame from f0 to f1. Returns the no-slip ground speed in
    m/frame; with travel=True the root bone is keyed moving forward at that speed."""
    speed = stride / (period / 2)
    root = rig.pose.bones["root"]
    for f in range(f0, f1 + 1):
        spot_pose(rig, "trot", phase=((f - f0) / period) % 1.0, stride=stride, lift=lift)
        key_pose(rig, f, bones=[b.name for b in rig.pose.bones if b.name != "root"])
    if travel:
        for f, y in ((f0, 0.0), (f1, speed * (f1 - f0))):
            root.location = (0.0, y, 0.0)               # root bone points -Y: local +Y = forward
            root.keyframe_insert("location", frame=f, group="root")
        _linear(rig, 'pose.bones["root"].location')
    return speed


def key_sit(rig, f0, f1, sit=True):
    """Key a stand -> sit transition (or sit -> stand with sit=False) between f0 and f1."""
    a, b = _pose_params("stand"), _pose_params("sit")
    if not sit:
        a, b = b, a
    for f in range(f0, f1 + 1):
        t = (f - f0) / max(1, f1 - f0)
        t = t * t * (3 - 2 * t)
        _apply_params(rig, _blend_params(a, b, t))
        key_pose(rig, f, bones=[pb.name for pb in rig.pose.bones if pb.name != "root"])


def key_wiggle(rig, f0, f1, period=8, amp=0.2, base="sit"):
    """Dog-waiting-for-praise wiggle: whole body yaws/rolls about the body centre, head tilted."""
    for f in range(f0, f1 + 1):
        w = 2 * math.pi * (f - f0) / period
        p = _pose_params(base)
        p["body"][3] += amp * math.sin(w)
        p["body"][4] += 0.35 * amp * math.sin(w + 0.8)
        p["head"][2] += 0.28 + 0.08 * math.sin(w * 0.5)
        _apply_params(rig, p)
        key_pose(rig, f, bones=[pb.name for pb in rig.pose.bones if pb.name != "root"])


def _linear(ob, data_path):
    ad = ob.animation_data
    if not ad or not ad.action:
        return
    for fc in _fcurves(ad):
        if fc.data_path == data_path:
            for kp in fc.keyframe_points:
                kp.interpolation = "LINEAR"


def _fcurves(ad):
    act = ad.action
    if hasattr(act, "fcurves") and len(getattr(act, "fcurves", [])):
        return list(act.fcurves)
    out = []   # slotted actions (Blender >= 4.4)
    for layer in getattr(act, "layers", []):
        for strip in layer.strips:
            for bag in strip.channelbags:
                out.extend(bag.fcurves)
    return out


# ----------------------------------------------------------------------------
# 2. Drone
# ----------------------------------------------------------------------------

DRONE_ARM = 0.092     # motor offset along x and y (motor-to-motor diagonal 0.26 m, ~0.39 m over the rotors)


def drone(name="Drone", col=None):
    """Small quadcopter, origin at the body centre; 4 separate rotor objects; red/green nav lights."""
    col = col or bpy.context.scene.collection
    body_m = kit.flat("prop_drone_body", (0.80, 0.81, 0.82))
    arm_m = kit.flat("prop_drone_arm", (0.20, 0.21, 0.23))
    dark = kit.flat("prop_drone_dark", (0.06, 0.06, 0.07))
    lens = kit.flat("prop_drone_lens", (0.15, 0.25, 0.45), emit=0.3)
    red = kit.flat("lamp_nav.drone_red", (1.0, 0.08, 0.05), emit=8.0)
    green = kit.flat("lamp_nav.drone_green", (0.1, 1.0, 0.25), emit=8.0)
    rotor_m = kit.mat("prop_drone_rotor", _rotor_tex(), alpha=True)

    mb = kit.MB(name, max_edge=0)
    with _part(mb):
        mb.box((0, 0, 0), (0.10, 0.15, 0.045), body_m)
    with _part(mb):
        _frustum(mb, (0, 0.005, 0.0225), 0.085, 0.125, 0.055, 0.08, 0.025, body_m)
    with _part(mb):
        _box_uv(mb, (0, -0.062, -0.038), (0.042, 0.038, 0.034), dark, {"-y": lens})   # camera gimbal
    for sx in (1, -1):
        for sy in (1, -1):
            M = Vector((sx * DRONE_ARM, sy * DRONE_ARM, 0.0))
            with _part(mb):
                _limb(mb, (sx * 0.03, sy * 0.045, 0.0), M, 0.026, 0.02, arm_m,
                      xhint=Vector((0, 0, 1)).cross(M.normalized()))
            with _part(mb):
                _cyl(mb, M + Vector((0, 0, -0.014)), M + Vector((0, 0, 0.022)), 0.022, dark, n=6)
            with _part(mb):
                mb.box(M + Vector((0, 0, -0.04)), (0.012, 0.012, 0.05), dark)     # landing leg
            with _part(mb):
                light = red if sx > 0 else green                                # red = port (left, +X)
                mb.box(M + Vector((sx * 0.028, sy * 0.014, -0.008)), (0.042, 0.042, 0.03), light)
    body = mb.build(col)
    body["normals_bad"] = check_normals(mb)
    _root_props(body, name, spin=1.1, size_m="0.39 x 0.39 x 0.10 over the rotors",
                ground_offset=0.065)
    for key, sx, sy, direction in (("FL", 1, -1, 1), ("FR", -1, -1, -1), ("BL", 1, 1, -1), ("BR", -1, 1, 1)):
        rmb = kit.MB(f"{name}_Rotor.{key}", max_edge=0)
        r, n = 0.075, 8
        pts = [(r * math.cos(2 * math.pi * k / n + math.pi / n), r * math.sin(2 * math.pi * k / n + math.pi / n), 0)
               for k in range(n)]
        rmb.poly(pts, rotor_m, [(0.5 + p[0] / (2 * r), 0.5 + p[1] / (2 * r)) for p in pts])
        ro = rmb.build(col)
        ro.parent = body
        ro.location = (sx * DRONE_ARM, sy * DRONE_ARM, 0.026)
        ro["spin_dir"] = direction
        _prop_driver(ro, "rotation_euler", 2, f"{'-' if direction < 0 else ''}spin*frame", body, ["spin"])
    return body


# ----------------------------------------------------------------------------
# 3. The bee
# ----------------------------------------------------------------------------

BEE_HINGE = (0.012, -0.010, 0.027)


def bee(name="Bee", col=None, length=None):
    """Chunky ~40-tri bee, origin at the body centre; wings are separate children (pivot at the hinge)."""
    col = col or bpy.context.scene.collection
    body_m = kit.mat("prop_bee_body", _bee_tex())
    wing_m = kit.mat("prop_bee_wing", _wing_tex(), alpha=True)
    mb = kit.MB(name, max_edge=0)
    rings = [(-0.062, 0.0, 0.0, 0.004), (-0.050, 0.019, 0.019, 0.005), (-0.034, 0.025, 0.025, 0.006),
             (-0.016, 0.022, 0.022, 0.005), (0.016, 0.040, 0.036, 0.0), (0.046, 0.026, 0.024, -0.005),
             (0.066, 0.0, 0.0, -0.011)]
    with _part(mb):
        _loft_y(mb, rings, 5, body_m, phase=-math.pi / 2)      # bottom vertex, flat top, eyes on the sides
    body = mb.build(col)
    body["normals_bad"] = check_normals(mb)
    _root_props(body, name, flap=1.0, flap_rate=2.5, size_m="0.12 long (scale freely)")
    for side, sx in (("L", 1.0), ("R", -1.0)):
        wmb = kit.MB(f"{name}_Wing.{side}", max_edge=0)
        rot = Matrix.Rotation(math.radians(-sx * 18), 3, "Y") @ Matrix.Rotation(sx * math.radians(12), 3, "Z")
        pts = [(0.0, -0.016, 0.0), (0.088, -0.004, 0.0), (0.088, 0.036, 0.0), (0.0, 0.024, 0.0)]
        pts = [rot @ Vector((sx * x, y, z)) for x, y, z in pts]
        uvs = [(0, 0), (1, 0), (1, 1), (0, 1)]
        if sx < 0:
            pts, uvs = pts[::-1], uvs[::-1]
        wmb.poly(pts, wing_m, uvs)
        wo = wmb.build(col)
        wo.parent = body
        wo.location = (sx * BEE_HINGE[0], BEE_HINGE[1], BEE_HINGE[2])
        sign = "-" if sx > 0 else ""
        _prop_driver(wo, "rotation_euler", 1, f"{sign}flap*0.9*cos(frame*flap_rate)", body, ["flap", "flap_rate"])
    if length:
        body.scale = (length / 0.124,) * 3
    return body


# ----------------------------------------------------------------------------
# 4. Takt train
# ----------------------------------------------------------------------------

WAGONS = (  # label, body colour, cargo
    ("FORMWORK", (0.88, 0.52, 0.16), "formwork"),
    ("MEP", (0.20, 0.45, 0.86), "mep"),
    ("DRYWALL", (0.78, 0.80, 0.82), "drywall"),
    ("PAINT", (0.22, 0.62, 0.30), "paint"),
)
WAGON_HALF = 0.62       # coupler end to wagon centre
LOCO_REAR = 0.71        # loco centre to its rear coupler end
TRAIN_GAP = 0.02


def _wheelset(mb, y, r, half_w, mat, n=8):
    _cyl(mb, (-half_w, y, r), (half_w, y, r), r, mat, n=n, phase=0.0)


def _loco(name, col):
    cab_rgb = (0.13, 0.38, 0.24)
    red = kit.flat("prop_train_red", (0.82, 0.12, 0.09))
    cab = kit.flat("prop_train_cab", cab_rgb)
    black = kit.flat("prop_train_black", (0.10, 0.10, 0.11))
    gold = kit.flat("prop_train_gold", (0.92, 0.70, 0.22))
    head = kit.flat("lamp_train.headlight", (1.0, 0.95, 0.70), emit=3.0)
    cab_side = kit.mat("prop_train_cab_side", _cab_side_tex(cab_rgb))
    cab_front = kit.mat("prop_train_cab_front", _cab_front_tex(cab_rgb))
    mb = kit.MB(name, max_edge=0)
    for y, r in ((-0.42, 0.11), (-0.02, 0.14), (0.36, 0.14)):
        with _part(mb):
            _wheelset(mb, y, r, 0.27, red)
    with _part(mb):
        mb.box((0, 0, 0.19), (0.50, 1.30, 0.10), black)
    with _part(mb):
        _cyl(mb, (0, -0.66, 0.46), (0, 0.08, 0.46), 0.21, red, n=8, cap_mat=black)          # boiler
    with _part(mb):
        _cyl(mb, (0, -0.48, 0.62), (0, -0.48, 0.88), 0.055, black, n=6, r1=0.085)          # chimney
    with _part(mb):
        _cyl(mb, (0, -0.13, 0.63), (0, -0.13, 0.72), 0.07, gold, n=6, r1=0.05)             # dome
    with _part(mb):
        _box_uv(mb, (0, 0.34, 0.50), (0.56, 0.56, 0.52), cab, {"+x": cab_side, "-x": cab_side, "-y": cab_front})
    with _part(mb):
        mb.box((0, 0.34, 0.785), (0.68, 0.70, 0.05), black)
    with _part(mb):
        _prism_x(mb, [(-0.62, 0.24), (-0.80, 0.03), (-0.62, 0.03)], -0.24, 0.24, red)     # cow-catcher
    with _part(mb):
        mb.box((0, -0.65, 0.25), (0.58, 0.06, 0.10), black)                                # buffer beam
    with _part(mb):
        _box_uv(mb, (0, -0.62, 0.71), (0.13, 0.10, 0.10), black, {"-y": head})            # headlight
    with _part(mb):
        mb.box((0, 0.67, 0.19), (0.08, 0.08, 0.06), black)                                 # coupler
    ob = mb.build(col)
    ob["normals_bad"] = check_normals(mb)
    ob["length"] = 1.51
    return ob


def _wagon(name, label, color, cargo, col):
    key = label.lower()
    body_m = kit.flat(f"prop_train_{key}", color)
    black = kit.flat("prop_train_black", (0.10, 0.10, 0.11))
    red = kit.flat("prop_train_red", (0.82, 0.12, 0.09))
    side = kit.mat(f"prop_train_side_{key}", _wagon_side_tex(key, label, color))
    mb = kit.MB(name, max_edge=0)
    for y in (-0.36, 0.36):
        with _part(mb):
            _wheelset(mb, y, 0.12, 0.27, red)
    with _part(mb):
        mb.box((0, 0, 0.19), (0.50, 1.12, 0.10), black)
    with _part(mb):      # label painted on the sides (subdivided against affine warp)
        _box_uv(mb, (0, 0, 0.42), (0.62, 1.16, 0.36), body_m, {"+x": side, "-x": side}, max_edge=0.4)
    for sy in (-1, 1):
        with _part(mb):
            mb.box((0, sy * 0.59, 0.19), (0.08, 0.06, 0.06), black)
    if cargo == "formwork":
        ply = kit.flat("prop_train_ply", (0.80, 0.56, 0.30))
        ply2 = kit.flat("prop_train_ply_face", (0.62, 0.36, 0.16))
        with _part(mb):
            mb.box((0, 0, 0.69), (0.52, 0.98, 0.18), ply)
        with _part(mb):
            mb.box((0.02, -0.03, 0.80), (0.48, 0.92, 0.04), ply2)
    elif cargo == "mep":
        duct = kit.flat("prop_train_duct", (0.70, 0.73, 0.76))
        sprink = kit.flat("prop_train_sprinkler", (0.85, 0.14, 0.10))
        with _part(mb):
            mb.box((0.12, 0, 0.68), (0.26, 1.0, 0.16), duct)
        with _part(mb):
            _cyl(mb, (-0.15, -0.50, 0.665), (-0.15, 0.50, 0.665), 0.065, sprink, n=6)
        with _part(mb):
            _cyl(mb, (-0.15, -0.46, 0.79), (-0.15, 0.46, 0.79), 0.055, duct, n=6)
    elif cargo == "drywall":
        board = kit.flat("prop_train_board", (0.93, 0.93, 0.90))
        with _part(mb):
            mb.box((0, 0, 0.70), (0.54, 1.0, 0.20), board)
        with _part(mb):
            mb.box((0, 0.0, 0.815), (0.50, 0.96, 0.03), kit.flat("prop_train_board_top", (0.80, 0.82, 0.86)))
    elif cargo == "paint":
        tin = kit.flat("prop_train_tin", (0.92, 0.92, 0.90))
        lids = [kit.flat(f"prop_train_lid_{i}", c) for i, c in
                enumerate(((0.85, 0.15, 0.1), (0.2, 0.4, 0.9), (0.95, 0.8, 0.1), (0.2, 0.7, 0.3)))]
        for i, (x, y) in enumerate(((-0.14, -0.27), (0.14, -0.27), (-0.14, 0.27), (0.14, 0.27))):
            with _part(mb):
                _cyl(mb, (x, y, 0.60), (x, y, 0.78), 0.11, tin, n=6, cap_mat=lids[i])
    ob = mb.build(col)
    ob["normals_bad"] = check_normals(mb)
    ob["length"] = 2 * WAGON_HALF
    ob["label"] = label
    return ob


def takt_train(name="TaktTrain", col=None):
    """Toy locomotive + FORMWORK, MEP, DRYWALL, PAINT wagons, front -Y. Root is an empty at the loco
    centre; each car is its own object (origin at rail level under its centre) with a custom property
    'train_offset' = distance behind the loco centre (for Follow Path offsets)."""
    col = col or bpy.context.scene.collection
    root = kit.empty(name, (0, 0, 0), col, kind="PLAIN_AXES", size=0.6)
    loco = _loco(f"{name}_Loco", col)
    loco.parent = root
    loco["train_offset"] = 0.0
    y = LOCO_REAR + TRAIN_GAP + WAGON_HALF
    for label, color, cargo in WAGONS:
        w = _wagon(f"{name}_Wagon_{label}", label, color, cargo, col)
        w.parent = root
        w.location = (0, y, 0)
        w["train_offset"] = y
        y += 2 * WAGON_HALF + TRAIN_GAP
    _root_props(root, name, size_m=f"{y - WAGON_HALF + 0.80 - TRAIN_GAP:.2f} long, 0.62 wide, 0.88 high",
                car_pitch=2 * WAGON_HALF + TRAIN_GAP)
    return root


# ----------------------------------------------------------------------------
# 5. CONTRACT stamp (+ flat decal)
# ----------------------------------------------------------------------------


def contract_stamp(name="ContractStamp", col=None, decal=True):
    """Door-sized rubber stamp, 2.2 m tall, origin at the centre of the rubber face (z = 0).
    The rubber face carries CONTRACT mirrored; both long sides of the block carry a readable
    CONTRACT label. decal=True also builds the flat 'ContractDecal' plane (not parented)."""
    col = col or bpy.context.scene.collection
    wood = kit.mat("prop_stamp_wood", _wood_tex())
    rubber = kit.flat("prop_stamp_rubber", (0.30, 0.10, 0.08))
    face = kit.mat("prop_stamp_face", _rubber_face_tex(), emit=0.35)    # stays readable in its own shadow
    handle = kit.flat("prop_stamp_handle", (0.10, 0.09, 0.09))
    brass = kit.flat("prop_stamp_brass", (0.82, 0.64, 0.26))
    side = kit.mat("prop_stamp_side", _stamp_side_tex())
    W, D = 1.30, 0.62
    mb = kit.MB(name, max_edge=0)
    rw, rd = W - 0.06, D - 0.06
    with _part(mb):
        mb.box((0, 0, 0.03), (rw, rd, 0.06), rubber, skip=("-z",))
        # underside, seen from below: screen-right = -X, so the mirrored texture reads mirrored
        mb.quad((rw / 2, -rd / 2, 0), (-rw / 2, -rd / 2, 0), (-rw / 2, rd / 2, 0), (rw / 2, rd / 2, 0), face,
                uv="unit", max_edge=0.35)
    with _part(mb):      # CONTRACT label painted on both long sides; top hidden under the bevel
        _box_uv(mb, (0, 0, 0.22), (W, D, 0.32), wood, {"-y": side, "+y": side}, skip=("+z",), max_edge=0.45,
                tile=0.8)
    with _part(mb):
        _frustum(mb, (0, 0, 0.38), W, D, W - 0.24, D - 0.18, 0.09, wood)
    with _part(mb):
        _cyl(mb, (0, 0, 0.47), (0, 0, 0.54), 0.17, brass, n=10)
    with _part(mb):
        _cyl(mb, (0, 0, 0.54), (0, 0, 1.80), 0.09, handle, n=8, r1=0.075)
    with _part(mb):
        _lathe(mb, [(0.075, 1.78), (0.20, 1.86), (0.25, 1.97), (0.23, 2.08), (0.14, 2.17), (0.0, 2.20)], handle, n=10)
    ob = mb.build(col)
    ob["normals_bad"] = check_normals(mb)
    _root_props(ob, name, size_m="1.30 x 0.62 x 2.20")
    if decal:
        d = contract_decal(col=col)
        d.location = (W / 2 + 1.5, 0, 1.2)
    return ob


def contract_decal(name="ContractDecal", col=None, width=2.4):
    """Flat red CONTRACT mark (unmirrored, unlit, alpha-cut) facing -Y, origin at its centre, 4:1."""
    col = col or bpy.context.scene.collection
    m = kit.mat("prop_contract_decal", _decal_tex(), alpha=True, unlit=True, emit=1.0)
    mb = kit.MB(name, max_edge=0)
    mb.card((0, 0, 0), width, width / 4, m, max_edge=width / 4 * 1.001)
    ob = mb.build(col)
    ob["prop_part"] = "ContractStamp"
    ob["prop_root"] = name
    ob["psx_no_wobble"] = True     # a flat overlay on the hologram: keep the letters steady
    return ob


# ----------------------------------------------------------------------------
# Library helpers
# ----------------------------------------------------------------------------

BUILDERS = {"Spot": spot, "Drone": drone, "Bee": bee, "TaktTrain": takt_train, "ContractStamp": contract_stamp}


def build(name, col=None):
    return BUILDERS[name](col=col)


def append_prop(name, path=None, location=None, link_to=None):
    """Append collection PROP_<name> from the props library into the scene; returns the root object.
    location moves every top-level object of the prop so the root lands there."""
    import common
    path = common.p(path or LIBRARY)
    cname = f"PROP_{name}"
    with bpy.data.libraries.load(str(path), link=False) as (src, dst):
        if cname not in src.collections:
            raise KeyError(f"{cname} not in {path}")
        dst.collections = [cname]
    col = dst.collections[0]
    (link_to or bpy.context.scene.collection).children.link(col)
    tops = [o for o in col.objects if o.parent is None]
    root = next(o for o in tops if o.get("prop_root") == name)
    if location is not None:
        delta = Vector(location) - root.location
        for o in tops:
            o.location += delta
    return root


def duplicate(root, suffix=None, col=None, link_data=True):
    """Copy a prop hierarchy (linked mesh data by default) and point its drivers at the copy's root."""
    col = col or (root.users_collection[0] if root.users_collection else bpy.context.scene.collection)
    mapping = {}

    def copy(ob, parent):
        c = ob.copy()
        if ob.data is not None and not link_data:
            c.data = ob.data.copy()
        if suffix:
            c.name = f"{ob.name}{suffix}"
        col.objects.link(c)
        if parent is not None:
            c.parent = parent
            c.matrix_parent_inverse = ob.matrix_parent_inverse.copy()
        mapping[ob] = c
        for ch in ob.children:
            copy(ch, c)
        return c

    new_root = copy(root, None)
    for old, new in mapping.items():
        for mod in getattr(new, "modifiers", []):
            if mod.type == "ARMATURE" and mod.object in mapping:
                mod.object = mapping[mod.object]
        ad = new.animation_data
        if not ad:
            continue
        for fc in ad.drivers:
            for var in fc.driver.variables:
                for t in var.targets:
                    if t.id in mapping:
                        t.id = mapping[t.id]
    return new_root
