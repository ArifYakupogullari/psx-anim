"""Building blocks for the cast (used by scripts/build/build_cast.py).

Same construction as the placeholder testguy: rigid low-poly parts, one bone
each, on an armature with the SOMA bone names at SOMA T-pose positions (the
armature code is the same as build_test_character.py's, so retargeted
actions play unchanged). What is new here:

- Kit: a mesh builder (prisms, multi-ring prisms, boxes, domes, free meshes)
  that records each face's rest-pose position, bone and texture region.
- Kit.paint(fn): paints the 128 px body texture by rest-pose world position
  and normal (stripes at a height, a zip down the front, a check pattern...),
  so details don't depend on the UV layout. Small parts take flat colours
  from a 64-swatch palette in one corner of the same texture.
- recipes for the nine cast members and the hand props.

Rest pose: Z up, the character faces -Y, +X is the character's left.
"""
from __future__ import annotations

import math

import bpy
import numpy as np
from mathutils import Matrix, Vector

import cast_faces
import characters
import pixfont
import soma

TEX = 128

# texture regions (x, y, w, h) in pixels, UV origin bottom-left
REGION = {
    "torso": (0, 64, 64, 64),
    "head": (64, 96, 32, 32),
    "hat": (96, 96, 32, 32),
    "arm": (64, 64, 32, 32),
    "leg": (96, 64, 32, 32),
    "boot": (64, 32, 32, 16),
    "hand": (64, 48, 16, 16),
    "neck": (80, 48, 16, 16),
    "palette": (96, 32, 32, 32),
}
ARM_X = (0.12, 0.74)       # |x| range mapped onto the arm region (T-pose)
LEG_Z = (0.06, 0.96)       # z range mapped onto the leg region
TORSO_Z = (0.78, 1.50)


def J(name):
    return Vector(soma.to_blender(soma.TPOSE_M[name]))


# ----------------------------------------------------------------------------
# Armature (identical to build_test_character.py)
# ----------------------------------------------------------------------------

BONES = {   # bone -> tail joint (head = the joint of the same name)
    "Hips": "Spine1", "Spine1": "Spine2", "Spine2": "Chest", "Chest": "Neck1",
    "Neck1": "Neck2", "Neck2": "Head", "Head": "HeadEnd",
    "LeftShoulder": "LeftArm", "LeftArm": "LeftForeArm", "LeftForeArm": "LeftHand", "LeftHand": "LeftHandMiddleEnd",
    "RightShoulder": "RightArm", "RightArm": "RightForeArm", "RightForeArm": "RightHand", "RightHand": "RightHandMiddleEnd",
    "LeftLeg": "LeftShin", "LeftShin": "LeftFoot", "LeftFoot": "LeftToeBase", "LeftToeBase": "LeftToeEnd",
    "RightLeg": "RightShin", "RightShin": "RightFoot", "RightFoot": "RightToeBase", "RightToeBase": "RightToeEnd",
}


def build_armature(name):
    arm_data = bpy.data.armatures.new(f"{name}_rig")
    arm = bpy.data.objects.new(f"{name}_rig", arm_data)
    bpy.context.scene.collection.objects.link(arm)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm_data.edit_bones
    for b in soma.BODY:
        bone = eb.new(b)
        bone.head = J(b)
        bone.tail = J(BONES[b])
        bone.roll = 0.0
    for b in soma.BODY:
        par = soma.PARENT[b]
        if par:
            eb[b].parent = eb[par]
            eb[b].use_connect = False
    bpy.ops.object.mode_set(mode="OBJECT")
    arm_data.display_type = "STICK"
    arm["soma_tpose"] = True
    return arm


# ----------------------------------------------------------------------------
# Mesh kit + painter
# ----------------------------------------------------------------------------

def _rgb(c):
    return tuple(float(x) for x in c[:3])


def shade(c, k):
    return tuple(min(1.0, max(0.0, x * k)) for x in c[:3])


class Kit:
    def __init__(self, name):
        self.name = name
        self.V, self.G = [], []                 # vertex positions (Vector), bone per vertex
        self.F, self.UV, self.TAG, self.REG = [], [], [], []
        self.arr = np.zeros((TEX, TEX, 4), dtype=np.float32)
        self.arr[..., 3] = 1.0
        self.palette = {}
        self.face_quad = None
        self.torso = None                       # [(z, rx, ry, cy)] profile, see base_body

    # --- palette -------------------------------------------------------------
    def pal(self, color):
        key = tuple(round(x, 4) for x in _rgb(color))
        x0, y0, _, _ = REGION["palette"]
        if key not in self.palette:
            i = len(self.palette)
            if i >= 64:
                raise RuntimeError(f"{self.name}: palette full")
            self.palette[key] = i
            px, py = x0 + (i % 8) * 4, y0 + (i // 8) * 4
            self.arr[py:py + 4, px:px + 4, :3] = key
        i = self.palette[key]
        return ((x0 + (i % 8) * 4 + 2) / TEX, (y0 + (i // 8) * 4 + 2) / TEX)

    # --- primitives ----------------------------------------------------------
    def face(self, idx, uvs, tag, region=None):
        self.F.append(tuple(idx))
        self.UV.append(list(uvs))
        self.TAG.append(tag)
        self.REG.append(region)
        return len(self.F) - 1

    def verts(self, pts, bone):
        base = len(self.V)
        for p in pts:
            self.V.append(Vector(p))
            self.G.append(bone)
        return base

    def rings(self, bone, rings, region, vs, tag, caps=(None, None), us=None):
        """Side faces between consecutive rings (same vertex count, CCW seen
        from the end of the last ring), UV'd into `region` (u around, v from
        vs[i] per ring, 0..1). caps: palette colours for the first/last ring
        (None = open). Returns the list of side-face indices per band."""
        n = len(rings[0])
        base = self.verts([p for r in rings for p in r], bone)
        x0, y0, W, H = REGION[region]
        pad = 0.5
        us = us or [k / n for k in range(n + 1)]
        bands = []
        for i in range(len(rings) - 1):
            band = []
            va = (y0 + pad + (H - 2 * pad) * vs[i]) / TEX
            vb = (y0 + pad + (H - 2 * pad) * vs[i + 1]) / TEX
            for k in range(n):
                k2 = (k + 1) % n
                u0 = (x0 + pad + (W - 2 * pad) * us[k]) / TEX
                u1 = (x0 + pad + (W - 2 * pad) * us[k + 1]) / TEX
                a, b = base + i * n, base + (i + 1) * n
                band.append(self.face((a + k, a + k2, b + k2, b + k), [(u0, va), (u1, va), (u1, vb), (u0, vb)],
                                      tag, region))
            bands.append(band)
        for ring, col, rev in ((0, caps[0], True), (len(rings) - 1, caps[1], False)):
            if col is None:
                continue
            idx = [base + ring * n + k for k in range(n)]
            self.face(idx[::-1] if rev else idx, [self.pal(col)] * n, tag + "_cap")
        return bands

    def ring(self, center, axis, rx, ry, sides, angle0=None, ref=None):
        axis = Vector(axis).normalized()
        ref = Vector(ref) if ref else (Vector((1, 0, 0)) if abs(axis.x) < 0.9 else Vector((0, 1, 0)))
        u = (ref - ref.dot(axis) * axis).normalized()
        w = axis.cross(u)
        angle0 = math.pi / sides if angle0 is None else angle0
        return [Vector(center) + u * (rx * math.cos(angle0 + 2 * math.pi * k / sides)) +
                w * (ry * math.sin(angle0 + 2 * math.pi * k / sides)) for k in range(sides)]

    def prism(self, bone, a, b, ra, rb, sides, region, v=(0.0, 1.0), tag="part", caps=(None, None),
              angle0=None, ref=None):
        a, b = Vector(a), Vector(b)
        axis = b - a
        r0 = self.ring(a, axis, ra[0], ra[1], sides, angle0, ref)
        r1 = self.ring(b, axis, rb[0], rb[1], sides, angle0, ref)
        return self.rings(bone, [r0, r1], region, list(v), tag, caps)

    def box(self, bone, center, size, color, rot=None, tag="acc", colors=None, skip=()):
        """Axis-aligned box (optionally rotated by a 3x3 `rot` about its centre)
        with flat palette colours; colors={"-y": rgb, ...} per side."""
        c = Vector(center)
        hx, hy, hz = (s / 2 for s in size)
        R = rot or Matrix.Identity(3)
        pts = [c + R @ Vector((sx * hx, sy * hy, sz * hz)) for sz in (-1, 1) for sy in (-1, 1) for sx in (-1, 1)]
        base = self.verts(pts, bone)
        sides = {"-z": (0, 2, 3, 1), "+z": (4, 5, 7, 6), "-y": (0, 1, 5, 4), "+y": (2, 6, 7, 3),
                 "-x": (0, 4, 6, 2), "+x": (1, 3, 7, 5)}
        out = []
        for key, q in sides.items():
            if key in skip:
                continue
            col = (colors or {}).get(key, color)
            out.append(self.face([base + i for i in q], [self.pal(col)] * 4, tag))
        return out

    def mesh(self, bone, pts, faces, color, tag="acc", colors=None):
        base = self.verts(pts, bone)
        for i, f in enumerate(faces):
            col = colors[i] if colors else color
            self.face([base + k for k in f], [self.pal(col)] * len(f), tag)
        return base

    def dome(self, bone, center, rx, ry, rz, segs, nrings, region, tag, z_scale=1.0, angle0=0.0):
        """Upper half ellipsoid: base ring at center.z, UV'd into region.
        Returns the base ring vertex indices (for a brim)."""
        c = Vector(center)
        rings = []
        for j in range(nrings):
            phi = (math.pi / 2) * j / nrings
            rings.append([c + Vector((rx * math.cos(phi) * math.cos(angle0 + 2 * math.pi * k / segs),
                                      ry * math.cos(phi) * math.sin(angle0 + 2 * math.pi * k / segs),
                                      rz * math.sin(phi) * z_scale)) for k in range(segs)])
        vs = [j / nrings for j in range(nrings)]
        base = len(self.V)
        self.rings(bone, rings, region, vs, tag)
        top = self.verts([c + Vector((0, 0, rz * z_scale))], bone)
        x0, y0, W, H = REGION[region]
        last = base + (nrings - 1) * segs
        for k in range(segs):
            k2 = (k + 1) % segs
            u0, u1 = (x0 + 0.5 + (W - 1) * k / segs) / TEX, (x0 + 0.5 + (W - 1) * (k + 1) / segs) / TEX
            va, vb = (y0 + 0.5 + (H - 1) * vs[-1]) / TEX, (y0 + H - 0.5) / TEX
            self.face((last + k, last + k2, top), [(u0, va), (u1, va), ((u0 + u1) / 2, vb)], tag, region)
        return list(range(base, base + segs))

    # --- painting ------------------------------------------------------------
    def _tris(self, tags=None, regions=None, bones=None):
        for f, uvs, tag, reg in zip(self.F, self.UV, self.TAG, self.REG):
            if reg is None or (tags and tag not in tags) or (regions and reg not in regions):
                continue
            if bones and self.G[f[0]] not in bones:
                continue
            P = [self.V[i] for i in f]
            n = (P[1] - P[0]).cross(P[2] - P[0])
            if n.length < 1e-12 and len(P) > 3:
                n = (P[2] - P[0]).cross(P[3] - P[0])
            n = np.array(n.normalized())
            for k in range(1, len(f) - 1):
                yield (np.array([P[0], P[k], P[k + 1]]), np.array([uvs[0], uvs[k], uvs[k + 1]]) * TEX, n)

    def paint(self, fn, tags=None, regions=None, bones=None):
        """fn(P[k,3], N[3]) -> (mask[k], rgb or rgb[k,3]); P = rest-pose world
        position of each texel, N = the face normal."""
        for P, uv, n in self._tris(tags, regions, bones):
            x0, y0 = np.floor(uv.min(0)).astype(int)
            x1, y1 = np.ceil(uv.max(0)).astype(int)
            x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, TEX), min(y1, TEX)
            if x1 <= x0 or y1 <= y0:
                continue
            gx, gy = np.meshgrid(np.arange(x0, x1) + 0.5, np.arange(y0, y1) + 0.5)
            (ax, ay), (bx, by), (cx, cy) = uv
            den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
            if abs(den) < 1e-9:
                continue
            l0 = ((by - cy) * (gx - cx) + (cx - bx) * (gy - cy)) / den
            l1 = ((cy - ay) * (gx - cx) + (ax - cx) * (gy - cy)) / den
            l2 = 1 - l0 - l1
            inside = (l0 >= -1e-3) & (l1 >= -1e-3) & (l2 >= -1e-3)
            if not inside.any():
                continue
            pos = l0[inside, None] * P[0] + l1[inside, None] * P[1] + l2[inside, None] * P[2]
            res = fn(pos, n)
            if res is None:
                continue
            m, col = res
            m = np.asarray(m, dtype=bool) & np.ones(len(pos), dtype=bool)
            if not m.any():
                continue
            sub = self.arr[y0:y1, x0:x1, :3]
            vals = sub[inside]
            col = np.asarray(col, dtype=np.float32)
            vals[m] = col[m] if col.ndim == 2 else col
            sub[inside] = vals

    def fill(self, color, **kw):
        self.paint(lambda P, N: (True, _rgb(color)), **kw)

    def noise(self, regions, amount=0.05, seed=1):
        rng = np.random.default_rng(seed)
        for r in regions:
            x0, y0, w, h = REGION[r]
            n = rng.standard_normal((h // 2 + 1, w // 2 + 1))
            n = np.kron(n, np.ones((2, 2)))[:h, :w] * 0.6 + rng.standard_normal((h, w)) * 0.4
            sub = self.arr[y0:y0 + h, x0:x0 + w, :3]
            sub *= (1 + amount * n)[..., None]
            np.clip(sub, 0, 1, out=sub)

    # --- output --------------------------------------------------------------
    def tri_count(self):
        return sum(len(f) - 2 for f in self.F)

    def build(self, obj_name):
        me = bpy.data.meshes.new(obj_name)
        me.from_pydata([tuple(v) for v in self.V], [], self.F)
        uvl = me.uv_layers.new(name="UVMap")
        for poly, uvs in zip(me.polygons, self.UV):
            for k, li in enumerate(poly.loop_indices):
                uvl.data[li].uv = uvs[k]
        ob = bpy.data.objects.new(obj_name, me)
        bpy.context.scene.collection.objects.link(ob)
        for bone in sorted(set(self.G)):
            vg = ob.vertex_groups.new(name=bone)
            vg.add([i for i, g in enumerate(self.G) if g == bone], 1.0, "REPLACE")
        img = characters.new_texture(f"{self.name}_body_tex", (TEX, TEX))
        characters.write_array(img, self.arr)
        me.materials.append(characters.body_material(f"M_{self.name}_body", img))
        return ob

    # --- torso helpers -------------------------------------------------------
    def torso_at(self, z):
        """(rx, ry, cy) of the torso cross-section at height z."""
        zs = [r[0] for r in self.torso]
        return tuple(float(np.interp(z, zs, [r[i] for r in self.torso])) for i in (1, 2, 3))

    def front_y(self, z):
        rx, ry, cy = self.torso_at(z)
        return cy - ry * math.cos(math.pi / 8)

    def back_y(self, z):
        rx, ry, cy = self.torso_at(z)
        return cy + ry * math.cos(math.pi / 8)


# ----------------------------------------------------------------------------
# Paint predicates (vectorised over texels)
# ----------------------------------------------------------------------------

def zband(z0, z1, col):
    return lambda P, N: ((P[:, 2] >= z0) & (P[:, 2] < z1), col)


def xband(x0, x1, col):
    """band across the arms (|x| in the T-pose)"""
    return lambda P, N: ((np.abs(P[:, 0]) >= x0) & (np.abs(P[:, 0]) < x1), col)


def where(cond, col):
    return lambda P, N: (cond(P, N), col)


def checks(c1, c2, size=0.045, axis_pair=(0, 2)):
    """Two-colour check pattern (buffalo plaid), with a mid tone where stripes cross."""
    mid = tuple((a + b) / 2 for a, b in zip(c1, c2))

    def fn(P, N):
        a = np.floor(P[:, axis_pair[0]] / size + 100).astype(int) % 2
        b = np.floor(P[:, axis_pair[1]] / size + 100).astype(int) % 2
        out = np.where((a + b == 2)[:, None], np.array(c2), np.where((a + b == 1)[:, None], np.array(mid),
                                                                      np.array(c1)))
        return True, out.astype(np.float32)
    return fn


def arm_checks(c1, c2, size=0.045):
    """Checks on the sleeves: along the arm (|x|) and around it (angle)."""
    mid = tuple((a + b) / 2 for a, b in zip(c1, c2))

    def fn(P, N):
        a = np.floor(np.abs(P[:, 0]) / size).astype(int) % 2
        ang = np.arctan2(P[:, 2] - 1.429, P[:, 1] - 0.013)
        b = np.floor((ang + math.pi) / (2 * math.pi) * 6).astype(int) % 2
        out = np.where((a + b == 2)[:, None], np.array(c2), np.where((a + b == 1)[:, None], np.array(mid),
                                                                      np.array(c1)))
        return True, out.astype(np.float32)
    return fn


# ----------------------------------------------------------------------------
# Body
# ----------------------------------------------------------------------------

STRIPE = (0.86, 0.88, 0.86)      # retro-reflective tape
BOOT = (0.24, 0.16, 0.10)
SOLE = (0.10, 0.09, 0.08)


class Look:
    """Proportions and base colours of one character."""

    def __init__(self, **kw):
        self.slim = 1.0           # torso width/depth factor
        self.limb = 1.0           # arm/leg thickness factor
        self.belly = 0.0          # m pushed forward at the waist
        self.bulk = 1.0           # jacket bulk (torso + upper arms)
        self.head_w = 0.10        # half width of the head box
        self.skin = (0.9, 0.7, 0.6)
        self.top = (0.5, 0.5, 0.5)
        self.sleeve = None
        self.trousers = (0.2, 0.25, 0.4)
        self.boot = BOOT
        self.hair = (0.3, 0.2, 0.1)
        self.hand = None
        self.__dict__.update(kw)
        self.sleeve = self.sleeve or self.top
        self.hand = self.hand or self.skin


def base_body(kit, look):
    """Torso, neck, head, arms, hands, legs and boots. Records kit.face_quad."""
    s, b = look.slim * look.bulk, look.bulk
    z1, z2, zc = J("Spine1").z, J("Spine2").z, J("Chest").z
    prof = [  # z, rx, ry, cy
        (0.80, 0.175 * s, 0.115 * s, 0.0),
        (z1, 0.163 * s, 0.112 * s + look.belly * 0.8, -look.belly * 0.7),
        (z2, 0.168 * s, 0.117 * s + look.belly, -look.belly * 0.9),
        (zc, 0.178 * s, 0.121 * s + look.belly * 0.6, -look.belly * 0.5),
        (1.37, 0.198 * s, 0.123 * s, 0.0),
        (1.47, 0.192 * s, 0.098 * s, 0.012),
    ]
    kit.torso = prof
    tv = lambda z: (z - TORSO_Z[0]) / (TORSO_Z[1] - TORSO_Z[0])  # noqa: E731
    top, bot = look.top, look.trousers

    def ring_at(i):
        z, rx, ry, cy = prof[i]
        return kit.ring((0, cy, z), (0, 0, 1), rx, ry, 8)

    kit.rings("Hips", [ring_at(0), ring_at(1)], "torso", [tv(prof[0][0]), tv(prof[1][0])], "torso", caps=(bot, top))
    kit.rings("Spine1", [ring_at(1), ring_at(2)], "torso", [tv(prof[1][0]), tv(prof[2][0])], "torso", caps=(top, top))
    kit.rings("Spine2", [ring_at(2), ring_at(3)], "torso", [tv(prof[2][0]), tv(prof[3][0])], "torso", caps=(top, top))
    kit.rings("Chest", [ring_at(3), ring_at(4), ring_at(5)], "torso", [tv(p[0]) for p in prof[3:]], "torso",
              caps=(top, top))
    # neck
    kit.prism("Neck1", (0, 0.008, 1.43), (0, -0.012, 1.575), (0.060, 0.058), (0.057, 0.055), 6, "neck", tag="neck")
    # head: two bands (face band + crown under the hat), hexagonal section with a full-width front
    hw = look.head_w

    def sec(z, w, yf, ym, yb):
        return [Vector(p) for p in ((-w, yf, z), (w, yf, z), (w, ym, z), (0.72 * w, yb, z), (-0.72 * w, yb, z),
                                    (-w, ym, z))]
    hz = HEAD_Z    # chin, bottom of the face quad, top of the face quad (under the brim), crown
    rings = [sec(hz[0], hw * 0.80, -0.110, 0.025, 0.080), sec(hz[1], hw * 0.95, -0.125, 0.03, 0.092),
             sec(hz[2], hw, -0.125, 0.035, 0.098), sec(hz[3], hw * 0.88, -0.11, 0.03, 0.08)]
    hv = [(z - 1.52) / 0.33 for z in hz]
    us = [0.0, 0.22, 0.37, 0.5, 0.63, 0.78, 1.0]
    bands = kit.rings("Head", rings, "head", hv, "head", caps=(shade(look.skin, 0.8), look.hair), us=us)
    kit.face_quad = bands[1][0]
    # arms
    for side in ("Left", "Right"):
        sg = 1 if side == "Left" else -1
        av = lambda x: (abs(x) - ARM_X[0]) / (ARM_X[1] - ARM_X[0])  # noqa: E731
        a0 = J(f"{side}Arm") + Vector((-sg * 0.03, 0, 0))
        a1, a2 = J(f"{side}ForeArm"), J(f"{side}Hand")
        L = look.limb
        kit.prism(f"{side}Arm", a0, a1, (0.064 * L * b, 0.062 * L * b), (0.051 * L, 0.050 * L), 6, "arm",
                  v=(av(a0.x), av(a1.x)), tag="arm", caps=(None, look.sleeve))
        kit.prism(f"{side}ForeArm", a1, a2, (0.051 * L, 0.050 * L), (0.043 * L, 0.042 * L), 6, "arm",
                  v=(av(a1.x), av(a2.x)), tag="arm", caps=(look.sleeve, look.sleeve))
        hand_parts(kit, side, look)
        # legs
        lv = lambda z: (z - LEG_Z[0]) / (LEG_Z[1] - LEG_Z[0])  # noqa: E731
        l0 = J(f"{side}Leg") + Vector((0, 0, 0.04))
        l1, l2 = J(f"{side}Shin"), J(f"{side}Foot") + Vector((0, 0, 0.02))
        kit.prism(f"{side}Leg", l0, l1, (0.088 * L, 0.088 * L), (0.064 * L, 0.064 * L), 6, "leg",
                  v=(lv(l0.z), lv(l1.z)), tag="leg", caps=(None, bot))
        kit.prism(f"{side}Shin", l1, l2, (0.064 * L, 0.064 * L), (0.052, 0.052), 6, "leg",
                  v=(lv(l1.z), lv(l2.z)), tag="leg", caps=(bot, look.boot))
        # boots: exactly testguy's (the retarget's grounding was measured on these soles)
        fx = J(f"{side}Foot").x
        tb = J(f"{side}ToeBase")
        kit.prism(f"{side}Foot", (fx, 0.07, 0.045), (fx, tb.y, 0.045), (0.055, 0.045), (0.055, 0.045), 4, "boot",
                  v=(0.0, 0.5), tag="boot", caps=(look.boot, None), angle0=math.pi / 4)
        kit.prism(f"{side}ToeBase", (fx, tb.y, 0.035), (fx, -0.19, 0.035), (0.055, 0.035), (0.05, 0.03), 4, "boot",
                  v=(0.5, 1.0), tag="boot", caps=(None, look.boot), angle0=math.pi / 4)


def hand_parts(kit, side, look):
    sg = 1 if side == "Left" else -1
    h = J(f"{side}Hand")
    kit.prism(f"{side}Hand", h, h + Vector((sg * 0.15, 0, 0)), (0.05, 0.022), (0.045, 0.018), 4, "hand",
              tag="hand", caps=(None, look.hand))
    # thumb: towards the front (-Y), angled out
    R = Matrix.Rotation(sg * math.radians(-35), 3, "Z")
    kit.box(f"{side}Hand", h + Vector((sg * 0.05, -0.05, -0.006)), (0.06, 0.026, 0.024), look.hand, rot=R, tag="hand")


def paint_base(kit, look):
    """Base colours by part, boots, ears, hair. Character recipes paint on top."""
    kit.fill(look.top, tags=["torso"])
    kit.fill(look.sleeve, tags=["arm"])
    kit.fill(look.trousers, tags=["leg"])
    kit.fill(look.boot, tags=["boot"])
    kit.fill(look.hand, tags=["hand"])
    kit.fill(look.skin, tags=["neck", "head"])
    kit.paint(lambda P, N: (P[:, 2] < 0.86, look.trousers), tags=["torso"])
    kit.paint(lambda P, N: (P[:, 2] < 0.205, shade(look.boot, 0.7)), tags=["leg"])   # boot shaft + collar
    kit.paint(lambda P, N: (P[:, 2] < 0.19, look.boot), tags=["leg"])
    kit.paint(lambda P, N: (N[2] < -0.5, SOLE), tags=["boot"])
    kit.paint(lambda P, N: ((P[:, 2] < 0.022), SOLE), tags=["boot"])
    paint_head(kit, look)


def paint_head(kit, look, hair_line=1.62, sideburn=True):
    hair = look.hair
    side = lambda N: abs(N[0]) > 0.6  # noqa: E731

    def hair_fn(P, N):
        back = N[1] > 0.3
        m = P[:, 2] > 1.72
        if back:
            m |= P[:, 2] > hair_line
        elif side(N):
            m |= (P[:, 1] > 0.035) & (P[:, 2] > hair_line + 0.02)
            if sideburn:
                m |= (P[:, 1] < -0.105) & (P[:, 2] > 1.667)
        return m, hair
    kit.paint(hair_fn, tags=["head"])

    def ear(P, N):
        if not side(N):
            return None
        m = (P[:, 2] > 1.615) & (P[:, 2] < 1.70) & (P[:, 1] > -0.035) & (P[:, 1] < 0.025)
        inner = (P[:, 2] > 1.63) & (P[:, 2] < 1.685) & (P[:, 1] > -0.022) & (P[:, 1] < 0.010)
        col = np.where(inner[:, None], np.array(shade(look.skin, 0.72)), np.array(shade(look.skin, 0.88)))
        return m, col.astype(np.float32)
    kit.paint(ear, tags=["head"])


# ----------------------------------------------------------------------------
# Accessories (merged into the body mesh, rigid on one bone)
# ----------------------------------------------------------------------------

HAT_C = (0, -0.015, 1.772)
HEAD_Z = (1.535, 1.565, 1.765, 1.84)


def hard_hat(kit, color, brim=None, ridge=True, scuffs=None, sticker=None, seed=3):
    """PS1 hard hat on the Head bone: dome (texture region 'hat'), brim with a
    front peak, ridge on top."""
    rx, ry, rz = 0.158, 0.170, 0.13
    segs = 10
    base = kit.dome("Head", HAT_C, rx, ry, rz, segs, 3, "hat", "hat", angle0=math.pi / segs)
    brim = brim or shade(color, 0.9)
    c = Vector(HAT_C)
    outer_t, outer_b, inner_b = [], [], []
    for k in range(segs):
        t = math.pi / segs + 2 * math.pi * k / segs
        d = Vector((math.cos(t), math.sin(t), 0))
        front = max(0.0, -math.sin(t)) ** 2
        r = Vector((rx * d.x, ry * d.y, 0))
        grow = 0.024 + 0.07 * front
        o = c + r + d * grow
        outer_t.append(o + Vector((0, 0, 0.004 - 0.012 * front)))
        outer_b.append(o + Vector((0, 0, -0.010 - 0.012 * front)))
        inner_b.append(c + r * 0.97 + Vector((0, 0, -0.012)))
    ot = kit.verts(outer_t, "Head")
    ob = kit.verts(outer_b, "Head")
    ib = kit.verts(inner_b, "Head")
    uv = kit.pal(brim)
    uvd = kit.pal(shade(brim, 0.7))
    for k in range(segs):
        k2 = (k + 1) % segs
        kit.face((base[k], ot + k, ot + k2, base[k2]), [uv] * 4, "hat_brim")       # top
        kit.face((ot + k, ob + k, ob + k2, ot + k2), [uv] * 4, "hat_brim")         # edge
        kit.face((ob + k, ib + k, ib + k2, ob + k2), [uvd] * 4, "hat_brim")        # underside
    if ridge:
        kit.box("Head", (0, -0.02, 1.772 + rz - 0.006), (0.036, 0.15, 0.022), shade(color, 1.0), tag="hat_brim")
    kit.fill(color, tags=["hat"])
    if scuffs:
        rng = np.random.default_rng(seed)
        spots = rng.uniform((-0.15, -0.17, 1.78), (0.15, 0.17, 1.90), (14, 3))

        def fn(P, N):
            d = np.min(np.linalg.norm(P[:, None, :] - spots[None], axis=-1), axis=1)
            return d < 0.016, scuffs
        kit.paint(fn, tags=["hat"])
    if sticker:   # (rgb, side) small square sticker on the dome side
        col, sgn = sticker
        kit.paint(lambda P, N: ((P[:, 0] * sgn > 0.10) & (np.abs(P[:, 1] + 0.01) < 0.03) &
                                (P[:, 2] > 1.80) & (P[:, 2] < 1.845), col), tags=["hat"])


def cap(kit, color, front=None, visor=None):
    """Trucker cap: low dome + visor (Mats)."""
    rx, ry, rz = 0.150, 0.162, 0.095
    segs = 10
    c = (0, -0.012, 1.765)
    kit.dome("Head", c, rx, ry, rz, segs, 3, "hat", "hat", angle0=math.pi / segs)
    visor = visor or color
    pts, n = [], 5
    for k in range(n):
        t = math.radians(215 + (325 - 215) * k / (n - 1))
        d = Vector((math.cos(t), math.sin(t), 0))
        inner = Vector(c) + Vector((rx * d.x * 0.98, ry * d.y * 0.98, 0.002))
        outer = inner + Vector((d.x * 0.03, -0.11 * abs(d.y) ** 0.5, -0.02))
        pts.append((inner, outer))
    top = kit.verts([p for io in pts for p in io], "Head")
    bot = kit.verts([p + Vector((0, 0, -0.012)) for io in pts for p in io], "Head")
    uv = kit.pal(visor)
    uvd = kit.pal(shade(visor, 0.6))
    for k in range(n - 1):
        i0, o0, i1, o1 = 2 * k, 2 * k + 1, 2 * k + 2, 2 * k + 3
        kit.face((top + i0, top + o0, top + o1, top + i1), [uv] * 4, "hat_brim")
        kit.face((bot + i0, bot + i1, bot + o1, bot + o0), [uvd] * 4, "hat_brim")
        kit.face((top + o0, bot + o0, bot + o1, top + o1), [uv] * 4, "hat_brim")
    kit.fill(color, tags=["hat"])
    if front:
        kit.paint(lambda P, N: ((N[1] < -0.35) & (P[:, 2] > 1.772), front), tags=["hat"])
        kit.paint(lambda P, N: ((N[1] < -0.35) & (np.abs(P[:, 0]) < 0.035) & (P[:, 2] > 1.79) &
                                (P[:, 2] < 1.825), color), tags=["hat"])


def collar(kit, color, z0=1.43, z1=1.50, rx=0.088, ry=0.078, bone="Chest", tag="acc"):
    r0 = kit.ring((0, 0.0, z0), (0, 0, 1), rx, ry, 8)
    r1 = kit.ring((0, 0.004, z1), (0, 0, 1), rx * 0.86, ry * 0.86, 8)
    base = kit.verts(r0 + r1, bone)
    uv = kit.pal(color)
    for k in range(8):
        k2 = (k + 1) % 8
        kit.face((base + k, base + k2, base + 8 + k2, base + 8 + k), [uv] * 4, tag)
    # top rim (ring face between collar and neck, seen from above)
    inner = kit.verts(kit.ring((0, 0.004, z1), (0, 0, 1), 0.055, 0.053, 8), bone)
    uvd = kit.pal(shade(color, 0.7))
    for k in range(8):
        k2 = (k + 1) % 8
        kit.face((base + 8 + k, base + 8 + k2, inner + k2, inner + k), [uvd] * 4, tag)


def chest_pocket(kit, x, z, w, h, color, depth=0.03, flap=None):
    y = kit.front_y(z) - depth / 2 + 0.006
    kit.box("Chest", (x, y, z), (w, depth, h), color, tag="acc",
            colors={"-y": color, "+z": shade(color, 0.8), "-x": shade(color, 0.85), "+x": shade(color, 0.85)})
    if flap:
        kit.box("Chest", (x, y - 0.004, z + h / 2 - 0.012), (w + 0.01, depth + 0.004, 0.026), flap, tag="acc")


def beard_box(kit, color, size=(0.17, 0.07, 0.06), z=1.548, y=-0.10):
    kit.box("Head", (0, y, z), size, color, tag="acc",
            colors={"-z": shade(color, 0.75), "-y": color, "+z": color})


# ----------------------------------------------------------------------------
# Character recipes
# ----------------------------------------------------------------------------

ORANGE = (1.00, 0.42, 0.04)
YELLOW_HV = (0.86, 0.95, 0.10)
NAVY = (0.10, 0.13, 0.30)
WHITE_HAT = (0.94, 0.94, 0.91)


def hivis_stripes(kit, bands=((0.955, 0.995), (1.145, 1.185)), sleeves=((0.37, 0.41), (0.57, 0.61)),
                  braces=True, front_gap=0.0):
    for z0, z1 in bands:
        kit.paint(lambda P, N, z0=z0, z1=z1: ((P[:, 2] >= z0) & (P[:, 2] < z1) &
                                              ~((np.abs(P[:, 0]) < front_gap) & (N[1] < -0.5)), STRIPE),
                  tags=["torso"])
    for x0, x1 in sleeves:
        kit.paint(xband(x0, x1, STRIPE), tags=["arm"])
    if braces:   # over-the-shoulder bands, front and back
        kit.paint(lambda P, N: ((np.abs(P[:, 0]) > 0.075) & (np.abs(P[:, 0]) < 0.112) & (P[:, 2] > 1.185) &
                                (np.abs(N[0]) < 0.8), STRIPE), tags=["torso"])


def erik(kit):
    sk = cast_faces.SKIN["erik"]
    look = Look(skin=sk, hair=cast_faces.HAIR["erik"], top=ORANGE, trousers=(0.16, 0.18, 0.26), bulk=1.06)
    base_body(kit, look)
    paint_base(kit, look)
    # open jacket: navy fleece down the front, zip line, darker hem and cuffs
    kit.paint(lambda P, N: ((np.abs(P[:, 0]) < 0.024) & (N[1] < -0.5) & (P[:, 2] > 0.88), NAVY), tags=["torso"])
    kit.paint(lambda P, N: ((P[:, 2] > 0.84) & (P[:, 2] < 0.875), shade(ORANGE, 0.78)), tags=["torso"])
    kit.paint(xband(0.69, 0.75, shade(ORANGE, 0.78)), tags=["arm"])
    hivis_stripes(kit, front_gap=0.024)
    collar(kit, NAVY, z0=1.42, z1=1.505, rx=0.09, ry=0.08)
    chest_pocket(kit, 0.085, 1.285, 0.105, 0.11, shade(ORANGE, 0.95), depth=0.034, flap=shade(ORANGE, 0.8))
    hard_hat(kit, WHITE_HAT, sticker=((0.15, 0.45, 0.85), 1))
    kit.noise(["torso", "arm", "leg"], 0.04, seed=11)
    return look, {"tablet": "pocket", "glasses": "up"}


def sofia(kit):
    sk = cast_faces.SKIN["sofia"]
    grey = (0.55, 0.56, 0.58)
    vest = (0.98, 0.88, 0.10)
    look = Look(skin=sk, hair=cast_faces.HAIR["sofia"], top=grey, trousers=(0.10, 0.10, 0.12), slim=0.88,
                limb=0.88, head_w=0.096)
    base_body(kit, look)
    paint_base(kit, look)
    # vest: torso between the hips and the armholes, open sides near the shoulders
    kit.paint(lambda P, N: ((P[:, 2] > 0.90) & (P[:, 2] < 1.44) &
                            ~((np.abs(P[:, 0]) > 0.135) & (P[:, 2] > 1.30)) &
                            ~((np.abs(P[:, 0]) < 0.035) & (N[1] < -0.5) & (P[:, 2] > 1.32)), vest), tags=["torso"])
    for z0, z1 in ((1.00, 1.035), (1.17, 1.205)):
        kit.paint(lambda P, N, z0=z0, z1=z1: ((P[:, 2] >= z0) & (P[:, 2] < z1), STRIPE), tags=["torso"])
    kit.paint(lambda P, N: ((P[:, 2] > 0.86) & (P[:, 2] < 0.90), shade(grey, 0.8)), tags=["torso"])   # hoodie hem
    kit.paint(xband(0.70, 0.75, shade(grey, 0.8)), tags=["arm"])                                     # cuffs
    # hoodie strings
    kit.paint(lambda P, N: ((np.abs(np.abs(P[:, 0]) - 0.03) < 0.007) & (N[1] < -0.5) & (P[:, 2] > 1.33) &
                            (P[:, 2] < 1.45), (0.95, 0.95, 0.95)), tags=["torso"])
    # hood bunched behind the neck
    by = kit.back_y(1.44)
    kit.box("Chest", (0, by - 0.005, 1.475), (0.20, 0.075, 0.10), shade(grey, 0.92), tag="acc",
            colors={"+z": shade(grey, 0.75)})
    # ponytail out of the back of the hat
    R = Matrix.Rotation(math.radians(-25), 3, "X")
    kit.box("Head", (0, 0.118, 1.70), (0.055, 0.05, 0.17), look.hair, rot=R, tag="acc")
    hard_hat(kit, (0.12, 0.32, 0.78))
    kit.noise(["torso", "arm", "leg"], 0.04, seed=12)
    return look, {"laptop": "under_arm"}


def lasse(kit):
    sk = cast_faces.SKIN["lasse"]
    red, black = (0.66, 0.12, 0.10), (0.13, 0.09, 0.09)
    char = (0.17, 0.17, 0.19)
    look = Look(skin=sk, hair=cast_faces.HAIR["lasse"], top=red, trousers=char, belly=0.012, boot=(0.30, 0.22, 0.14))
    base_body(kit, look)
    paint_base(kit, look)
    kit.paint(checks(red, black, 0.042), tags=["torso"])
    kit.paint(lambda P, N: (P[:, 2] < 0.90, char), tags=["torso"])
    kit.paint(arm_checks(red, black, 0.045), tags=["arm"])
    kit.paint(lambda P, N: ((np.abs(P[:, 0]) < 0.012) & (N[1] < -0.5) & (P[:, 2] > 0.9), (0.85, 0.82, 0.75)),
              tags=["torso"])   # button placket
    # tool belt
    belt = (0.40, 0.24, 0.12)
    kit.paint(zband(0.90, 0.955, belt), tags=["torso"])
    kit.paint(lambda P, N: ((np.abs(P[:, 0]) < 0.022) & (N[1] < -0.5) & (P[:, 2] > 0.905) & (P[:, 2] < 0.95),
                            (0.75, 0.75, 0.72)), tags=["torso"])   # buckle
    for sg in (1, -1):
        kit.box("Hips", (sg * 0.175, -0.035, 0.87), (0.075, 0.11, 0.13), belt, tag="acc",
                colors={"+z": shade(belt, 0.7), "-y": shade(belt, 1.12)})
    # hammer hanging at the left hip (head up, handle down)
    kit.box("Hips", (0.215, 0.045, 0.80), (0.022, 0.022, 0.25), (0.62, 0.44, 0.22), tag="acc")
    kit.box("Hips", (0.215, 0.045, 0.935), (0.03, 0.11, 0.032), (0.55, 0.56, 0.58), tag="acc")
    # knee pads on the shins
    for side, sg in (("Left", 1), ("Right", -1)):
        x = J(f"{side}Shin").x
        kit.box(f"{side}Shin", (x, -0.068, 0.455), (0.10, 0.03, 0.14), (0.50, 0.50, 0.52), tag="acc",
                colors={"-y": (0.55, 0.55, 0.57)})
    # back pocket patch on the trousers, where the folded drawing sits
    kit.paint(lambda P, N: ((N[1] > 0.5) & (P[:, 0] < -0.035) & (P[:, 0] > -0.135) & (P[:, 2] > 0.80) &
                            (P[:, 2] < 0.875), shade(char, 0.75)), tags=["torso"])
    # grey beard (chin box + sides), pencil behind the right ear
    beard_box(kit, (0.84, 0.84, 0.81), size=(0.172, 0.06, 0.05), z=1.552, y=-0.098)
    kit.paint(lambda P, N: (((abs(N[0]) > 0.6) & (P[:, 2] < 1.62) & (P[:, 1] < -0.02)) | (P[:, 2] < HEAD_Z[1] + 0.001),
                            (0.84, 0.84, 0.81)), tags=["head"])
    R = Matrix.Rotation(math.radians(12), 3, "X")
    kit.box("Head", (-0.103, -0.025, 1.705), (0.014, 0.13, 0.014), (0.85, 0.15, 0.10), rot=R, tag="acc",
            colors={"-y": (0.95, 0.85, 0.55)})
    hard_hat(kit, (0.28, 0.42, 0.26), scuffs=(0.20, 0.25, 0.17), sticker=((0.9, 0.85, 0.2), -1))
    kit.noise(["torso", "arm", "leg"], 0.05, seed=13)
    return look, {"drawing_folded": "back_pocket"}


def revision(kit):
    sk = cast_faces.SKIN["revisions"]
    look = Look(skin=sk, hair=cast_faces.HAIR["revisions"], top=YELLOW_HV, trousers=(0.12, 0.14, 0.22), bulk=1.04)
    base_body(kit, look)
    paint_base(kit, look)
    kit.paint(lambda P, N: ((np.abs(P[:, 0]) < 0.010) & (N[1] < -0.5) & (P[:, 2] > 0.88), (0.30, 0.32, 0.25)),
              tags=["torso"])   # zip
    kit.paint(lambda P, N: ((P[:, 2] > 0.84) & (P[:, 2] < 0.87), shade(YELLOW_HV, 0.75)), tags=["torso"])
    hivis_stripes(kit)
    collar(kit, shade(YELLOW_HV, 0.85), z0=1.43, z1=1.49, rx=0.085, ry=0.075)
    hard_hat(kit, (1.00, 0.48, 0.06))
    kit.noise(["torso", "arm", "leg"], 0.04, seed=14)
    return look, {}


def mats(kit):
    sk = cast_faces.SKIN["mats"]
    green = (0.16, 0.30, 0.20)
    look = Look(skin=sk, hair=cast_faces.HAIR["mats"], top=green, trousers=(0.18, 0.24, 0.42), belly=0.045,
                bulk=1.08, limb=1.05)
    base_body(kit, look)
    paint_base(kit, look)
    kit.paint(lambda P, N: ((np.abs(P[:, 0]) < 0.010) & (N[1] < -0.5) & (P[:, 2] > 0.88), (0.10, 0.12, 0.10)),
              tags=["torso"])
    kit.paint(lambda P, N: ((P[:, 2] > 0.84) & (P[:, 2] < 0.88), shade(green, 0.75)), tags=["torso"])
    kit.paint(xband(0.70, 0.75, shade(green, 0.75)), tags=["arm"])
    # hi-vis strip across the shoulders (driver's jacket)
    kit.paint(lambda P, N: ((P[:, 2] > 1.36) & (P[:, 2] < 1.40), (1.0, 0.75, 0.10)), tags=["torso"])
    kit.paint(xband(0.20, 0.30, (1.0, 0.75, 0.10)), tags=["arm"])
    beard = cast_faces.HAIR["mats"]
    beard_box(kit, beard, size=(0.20, 0.09, 0.12), z=1.53, y=-0.105)
    kit.paint(lambda P, N: (((abs(N[0]) > 0.6) & (P[:, 2] < 1.70) & (P[:, 1] < 0.0)) | (P[:, 2] < HEAD_Z[1] + 0.001),
                            beard), tags=["head"])
    collar(kit, shade(green, 0.8), z0=1.43, z1=1.49, rx=0.088, ry=0.078)
    cap(kit, (0.78, 0.12, 0.10), front=(0.95, 0.95, 0.92))
    kit.noise(["torso", "arm", "leg"], 0.05, seed=15)
    return look, {}


def pelle(kit):
    sk = cast_faces.SKIN["pelle"]
    blue = (0.10, 0.28, 0.68)
    tee = (0.80, 0.80, 0.78)
    look = Look(skin=sk, hair=cast_faces.HAIR["pelle"], top=tee, sleeve=tee, trousers=blue, bulk=1.03, belly=0.02)
    base_body(kit, look)
    paint_base(kit, look)
    kit.paint(xband(0.33, 1.0, sk), tags=["arm"])                    # short sleeves
    kit.paint(lambda P, N: (P[:, 2] < 1.10, blue), tags=["torso"])  # overall trousers
    # bib front + back panel, straps over the shoulders
    kit.paint(lambda P, N: ((np.abs(P[:, 0]) < 0.115) & (np.abs(N[1]) > 0.35) & (P[:, 2] < 1.33), blue),
              tags=["torso"])
    kit.paint(lambda P, N: ((np.abs(P[:, 0]) > 0.07) & (np.abs(P[:, 0]) < 0.11) & (np.abs(N[0]) < 0.8), blue),
              tags=["torso"])
    kit.paint(lambda P, N: ((np.abs(np.abs(P[:, 0]) - 0.09) < 0.014) & (N[1] < -0.3) & (P[:, 2] > 1.30) &
                            (P[:, 2] < 1.33), (0.85, 0.80, 0.30)), tags=["torso"])   # buckles
    kit.paint(lambda P, N: ((np.abs(P[:, 0]) < 0.07) & (N[1] < -0.5) & (P[:, 2] > 1.17) & (P[:, 2] < 1.27),
                            shade(blue, 0.8)), tags=["torso"])                       # bib pocket
    # reflective bands round the lower legs, darker knee patches
    kit.paint(zband(0.26, 0.30, STRIPE), tags=["leg"])
    kit.paint(lambda P, N: ((N[1] < -0.3) & (P[:, 2] > 0.40) & (P[:, 2] < 0.56), shade(blue, 0.72)), tags=["leg"])
    kit.paint(lambda P, N: (P[:, 2] < 0.19, look.boot), tags=["leg"])
    hard_hat(kit, (0.82, 0.12, 0.10))
    kit.noise(["torso", "arm", "leg"], 0.04, seed=16)
    return look, {"pipe_wrench": "hand"}


def worker(kit):
    sk = cast_faces.SKIN["worker"]
    shirt = (0.30, 0.38, 0.55)
    look = Look(skin=sk, hair=cast_faces.HAIR["worker"], top=shirt, trousers=(0.20, 0.27, 0.45))
    base_body(kit, look)
    paint_base(kit, look)
    kit.paint(lambda P, N: ((P[:, 2] > 0.92) & (P[:, 2] < 1.45) & ~((np.abs(P[:, 0]) > 0.14) & (P[:, 2] > 1.30)),
                            ORANGE), tags=["torso"])
    for z0, z1 in ((1.02, 1.055), (1.20, 1.235)):
        kit.paint(lambda P, N, z0=z0, z1=z1: ((P[:, 2] >= z0) & (P[:, 2] < z1), STRIPE), tags=["torso"])
    kit.paint(lambda P, N: ((P[:, 2] > 0.86) & (P[:, 2] < 0.92), (0.28, 0.20, 0.12)), tags=["torso"])   # belt
    hard_hat(kit, (1.00, 0.80, 0.08))
    kit.noise(["torso", "arm", "leg"], 0.04, seed=17)
    return look, {}


# colour variants for crowds: [{"from": rgb, "to": rgb}, ...] per variant (cast.append_character variant=)
WORKER_VARIANTS = [
    [{"from": (1.00, 0.80, 0.08), "to": (0.94, 0.94, 0.91)}],                                     # white hat
    [{"from": ORANGE, "to": (0.86, 0.95, 0.10)}],                                                 # yellow vest
    [{"from": (1.00, 0.80, 0.08), "to": (0.12, 0.32, 0.78)}, {"from": ORANGE, "to": (0.86, 0.95, 0.10)}],
    [{"from": (1.00, 0.80, 0.08), "to": (1.00, 0.48, 0.06)}, {"from": (0.30, 0.38, 0.55), "to": (0.30, 0.30, 0.32)}],
    [{"from": (0.30, 0.38, 0.55), "to": (0.55, 0.18, 0.15)}, {"from": (1.00, 0.80, 0.08), "to": (0.94, 0.94, 0.91)}],
]

RECIPES = {
    "erik": (erik, "erik"),
    "sofia": (sofia, "sofia"),
    "lasse": (lasse, "lasse"),
    "rev_b": (revision, "revisions"),
    "rev_d": (revision, "revisions"),
    "rev_f": (revision, "revisions"),
    "mats": (mats, "mats"),
    "pelle": (pelle, "pelle"),
    "worker": (worker, "worker"),
}
DEFAULT_PROPS = {"rev_b": {"drawing_rev_b": "hand"}, "rev_d": {"drawing_rev_d": "hand"},
                 "rev_f": {"drawing_rev_f": "hand"}}


# ----------------------------------------------------------------------------
# Props
# ----------------------------------------------------------------------------

def flat_mat(name, color, cull=False):
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bs = nt.nodes.new("ShaderNodeBsdfDiffuse")
    bs.inputs["Color"].default_value = (*_srgb_to_lin(color), 1.0)
    nt.links.new(bs.outputs[0], out.inputs["Surface"])
    m.diffuse_color = (*_srgb_to_lin(color), 1.0)
    m.use_backface_culling = cull
    return m


def image_mat(name, img, cull=False):
    m = characters.body_material(name, img)
    m.use_backface_culling = cull
    return m


def screen_mat(name, w=48, h=32, landscape=True):
    """Emissive screen: Image Texture SCREEN -> Emission SCREEN_EMIT. Default
    image = a dark 'standby' screen with a glare streak."""
    img = characters.new_texture(f"{name}_standby", (w, h), (0.05, 0.07, 0.10, 1))
    a = characters.image_array(img)
    yy, xx = np.mgrid[0:h, 0:w]
    glare = np.abs((xx - yy * (w / h) * 0.9) - w * 0.55) < w * 0.07
    a[glare, :3] = (0.12, 0.15, 0.20)
    a[:1, :, :3] = a[-1:, :, :3] = 0.02
    characters.write_array(img, a)
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial"); out.location = (300, 0)
    em = nt.nodes.new("ShaderNodeEmission"); em.location = (100, 0)
    em.name = em.label = "SCREEN_EMIT"
    tex = nt.nodes.new("ShaderNodeTexImage"); tex.location = (-200, 0)
    tex.name = tex.label = "SCREEN"
    tex.image = img
    tex.interpolation = "Closest"
    tex.extension = "EXTEND"
    nt.links.new(tex.outputs["Color"], em.inputs["Color"])
    nt.links.new(em.outputs[0], out.inputs["Surface"])
    em.inputs["Strength"].default_value = 1.0
    return m


def _srgb_to_lin(c):
    return tuple(x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c[:3])


class PropMesh:
    """Tiny mesh builder for props: per-face material index and UVs."""

    def __init__(self):
        self.V, self.F, self.M, self.UV = [], [], [], []

    def add(self, pts, faces, mat=0, uvs=None):
        base = len(self.V)
        self.V.extend(Vector(p) for p in pts)
        for i, f in enumerate(faces):
            self.F.append(tuple(base + k for k in f))
            self.M.append(mat if isinstance(mat, int) else mat[i])
            self.UV.append(uvs[i] if uvs else [(0.5, 0.5)] * len(f))
        return base

    def box(self, center, size, mat=0, rot=None, skip=(), mats=None):
        c = Vector(center)
        hx, hy, hz = (s / 2 for s in size)
        R = rot or Matrix.Identity(3)
        pts = [c + R @ Vector((sx * hx, sy * hy, sz * hz)) for sz in (-1, 1) for sy in (-1, 1) for sx in (-1, 1)]
        sides = {"-z": (0, 2, 3, 1), "+z": (4, 5, 7, 6), "-y": (0, 1, 5, 4), "+y": (2, 6, 7, 3),
                 "-x": (0, 4, 6, 2), "+x": (1, 3, 7, 5)}
        keys = [k for k in sides if k not in skip]
        self.add(pts, [sides[k] for k in keys], [(mats or {}).get(k, mat) for k in keys])

    def cylinder(self, center, r, h, sides=8, mat=0, cap_mats=(None, None), axis="z"):
        c = Vector(center)
        pts = []
        for z in (-h / 2, h / 2):
            for k in range(sides):
                t = 2 * math.pi * (k + 0.5) / sides
                p = Vector((r * math.cos(t), r * math.sin(t), z))
                if axis == "x":
                    p = Vector((p.z, p.x, p.y))
                elif axis == "y":
                    p = Vector((p.y, p.z, p.x))
                pts.append(c + p)
        faces = [(k, (k + 1) % sides, sides + (k + 1) % sides, sides + k) for k in range(sides)]
        mats = [mat] * sides
        if cap_mats[0] is not None:
            faces.append(tuple(range(sides))[::-1])
            mats.append(cap_mats[0])
        if cap_mats[1] is not None:
            faces.append(tuple(range(sides, 2 * sides)))
            mats.append(cap_mats[1])
        self.add(pts, faces, mats)

    def sheet(self, w, h, mat, two_sided=True, y=0.0):
        """Rectangle in the XZ plane (normal -Y = front), UV 0..1 reading
        correctly from the front; with two_sided, a back face whose UVs read
        correctly from behind (both need backface culling on)."""
        pts = [(-w / 2, y, -h / 2), (w / 2, y, -h / 2), (w / 2, y, h / 2), (-w / 2, y, h / 2)]
        self.add(pts, [(0, 1, 2, 3)], mat, [[(0, 0), (1, 0), (1, 1), (0, 1)]])
        if two_sided:
            self.add(pts, [(1, 0, 3, 2)], mat, [[(0, 0), (1, 0), (1, 1), (0, 1)]])

    def build(self, name, mats):
        me = bpy.data.meshes.new(name)
        me.from_pydata([tuple(v) for v in self.V], [], self.F)
        uvl = me.uv_layers.new(name="UVMap")
        for poly, uvs, mi in zip(me.polygons, self.UV, self.M):
            poly.material_index = mi
            for k, li in enumerate(poly.loop_indices):
                uvl.data[li].uv = uvs[k]
        for m in mats:
            me.materials.append(m)
        ob = bpy.data.objects.new(name, me)
        bpy.context.scene.collection.objects.link(ob)
        return ob

    def tris(self):
        return sum(len(f) - 2 for f in self.F)


def _framed_screen(pm, w, h, t, border, case_mat, screen_mat_i, uv_long_x=True):
    """Device (centred, thickness t, screen on +Z): case box without top +
    a border ring + the screen quad, all coplanar (no z-fighting under wobble)."""
    pm.box((0, 0, 0), (w, h, t), case_mat, skip=("+z",))
    z = t / 2
    ox, oy, ix, iy = w / 2, h / 2, w / 2 - border, h / 2 - border
    pts = [(-ox, -oy, z), (ox, -oy, z), (ox, oy, z), (-ox, oy, z), (-ix, -iy, z), (ix, -iy, z), (ix, iy, z), (-ix, iy, z)]
    pm.add(pts, [(0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)], case_mat)
    uv = [(0, 0), (1, 0), (1, 1), (0, 1)]
    pm.add([pts[4], pts[5], pts[6], pts[7]], [(0, 1, 2, 3)], screen_mat_i, [uv])


def drawing_texture(name, label=None, w=96, h=128, seed=0):
    """Paper with blue plan lines; label = (small, big) text drawn with pixfont,
    e.g. ("REV", "B"), sized to read at 480x270."""
    rng = np.random.default_rng(seed)
    a = np.ones((h, w, 4), dtype=np.float32)           # top-down while drawing
    a[..., :3] = (0.96, 0.96, 0.92)
    blue = np.array((0.45, 0.58, 0.85))
    for x in range(6, w - 6, 12):
        a[6:h - 6, x, :3] = a[6:h - 6, x, :3] * 0.6 + blue * 0.4
    for y in range(6, h - 6, 12):
        a[y, 6:w - 6, :3] = a[y, 6:w - 6, :3] * 0.6 + blue * 0.4
    # plan: a few rooms in darker blue
    for _ in range(5):
        x0, y0 = rng.integers(8, w - 30), rng.integers(8, h - 30)
        x1, y1 = x0 + rng.integers(14, 28), y0 + rng.integers(14, 28)
        a[y0:y1, [x0, min(x1, w - 7)], :3] = (0.20, 0.30, 0.65)
        a[[y0, min(y1, h - 7)], x0:x1, :3] = (0.20, 0.30, 0.65)
    a[:3, :, :3] = a[-3:, :, :3] = (0.25, 0.30, 0.45)    # border
    a[:, :3, :3] = a[:, -3:, :3] = (0.25, 0.30, 0.45)
    if label:
        small, big = label
        white = (0.97, 0.97, 0.93)
        sw, sh = pixfont.text_size(small, 3)
        bw, bh = pixfont.text_size(big, 10)
        y0 = (h - (sh + 6 + bh)) // 2
        pad = 4
        a[y0 - pad:y0 + sh + 6 + bh + pad, (w - max(sw, bw)) // 2 - pad:(w + max(sw, bw)) // 2 + pad, :3] = white
        pixfont.draw_text(a, small, w // 2, y0, (0.08, 0.08, 0.10), scale=3, anchor="tc")
        pixfont.draw_text(a, big, w // 2, y0 + sh + 6, (0.75, 0.06, 0.05), scale=10, anchor="tc")
    img = characters.new_texture(name, (w, h))
    characters.write_array(img, np.flipud(a).copy())
    return img


def make_prop(name):
    """Build one hand prop as its own object (origin = grip point), material
    names prop_<name>[_part]. Returns the object."""
    pm = PropMesh()
    mats = []
    if name == "tablet":
        mats = [flat_mat("prop_tablet", (0.62, 0.64, 0.68)), screen_mat("prop_tablet_screen", 48, 34)]
        _framed_screen(pm, 0.24, 0.17, 0.012, 0.014, 0, 1)
    elif name == "phone":
        mats = [flat_mat("prop_phone", (0.08, 0.08, 0.09)), screen_mat("prop_phone_screen", 24, 48)]
        _framed_screen(pm, 0.075, 0.15, 0.009, 0.006, 0, 1)
    elif name == "laptop":
        lid = np.ones((32, 32, 4), dtype=np.float32)
        lid[..., :3] = (0.20, 0.20, 0.23)
        lid[:1, :, :3] = lid[-1:, :, :3] = lid[:, :1, :3] = lid[:, -1:, :3] = (0.70, 0.72, 0.75)
        lid[6:13, 5:13, :3] = (0.95, 0.75, 0.10)       # stickers
        lid[18:26, 19:27, :3] = (0.20, 0.55, 0.85)
        lid[20:24, 6:10, :3] = (0.90, 0.30, 0.35)
        img = characters.new_texture("prop_laptop_lid_tex", (32, 32))
        characters.write_array(img, lid)
        mats = [flat_mat("prop_laptop", (0.16, 0.16, 0.18)), image_mat("prop_laptop_lid", img),
                flat_mat("prop_laptop_edge", (0.70, 0.72, 0.75))]
        pm.box((0, 0, -0.0065), (0.23, 0.33, 0.013), 0, mats={"-x": 2, "+x": 2, "-y": 2, "+y": 2})
        pm.box((0, 0, 0.0055), (0.23, 0.33, 0.011), 0, skip=("+z", "-z"))
        pm.add([(-0.115, -0.165, 0.011), (0.115, -0.165, 0.011), (0.115, 0.165, 0.011), (-0.115, 0.165, 0.011)],
               [(0, 1, 2, 3)], 1, [[(0, 0), (1, 0), (1, 1), (0, 1)]])
    elif name == "mug":
        mats = [flat_mat("prop_mug", (0.95, 0.95, 0.92)), flat_mat("prop_mug_coffee", (0.25, 0.14, 0.07)),
                flat_mat("prop_mug_band", (0.15, 0.40, 0.80))]
        pm.cylinder((0, 0, -0.02), 0.042, 0.055, 8, 0, cap_mats=(0, None))       # z -0.0475 .. 0.0075
        pm.cylinder((0, 0, 0.0225), 0.042, 0.03, 8, 2, cap_mats=(None, 1))       # band + coffee top
        for (x, z, sx, sz) in ((0.058, 0.0, 0.012, 0.06), (0.048, 0.026, 0.026, 0.012), (0.048, -0.026, 0.026, 0.012)):
            pm.box((x, 0, z), (sx, 0.014, sz), 0)
    elif name == "thermos_cup":
        mats = [flat_mat("prop_thermos_cup", (0.62, 0.64, 0.66)), flat_mat("prop_thermos_cup_rim", (0.75, 0.12, 0.10)),
                flat_mat("prop_thermos_cup_coffee", (0.25, 0.14, 0.07))]
        pm.cylinder((0, 0, -0.008), 0.034, 0.05, 8, 0, cap_mats=(0, None))
        pm.cylinder((0, 0, 0.0245), 0.038, 0.017, 8, 1, cap_mats=(None, 2))
    elif name == "thermos":
        mats = [flat_mat("prop_thermos", (0.18, 0.42, 0.25)), flat_mat("prop_thermos_cap", (0.62, 0.64, 0.66))]
        pm.cylinder((0, 0, -0.025), 0.045, 0.23, 8, 0, cap_mats=(0, None))
        pm.cylinder((0, 0, 0.12), 0.04, 0.06, 8, 1, cap_mats=(None, 1))
    elif name == "drawing_crumpled":
        mats = [flat_mat("prop_drawing_crumpled", (0.95, 0.95, 0.90)),
                flat_mat("prop_drawing_crumpled_ink", (0.70, 0.78, 0.92))]
        rng = np.random.default_rng(5)
        phi = (1 + 5 ** 0.5) / 2
        ico = [(-1, phi, 0), (1, phi, 0), (-1, -phi, 0), (1, -phi, 0), (0, -1, phi), (0, 1, phi), (0, -1, -phi),
               (0, 1, -phi), (phi, 0, -1), (phi, 0, 1), (-phi, 0, -1), (-phi, 0, 1)]
        fs = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2),
              (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11),
              (6, 2, 10), (8, 6, 7), (9, 8, 1)]
        pts = [Vector(p).normalized() * 0.055 * rng.uniform(0.75, 1.15) for p in ico]
        pts = [Vector((p.x, p.y * 0.9, p.z * 0.85)) for p in pts]
        pm.add(pts, fs, [int(rng.random() < 0.35) for _ in fs])
    elif name in ("drawing_folded", "drawing_sheet", "paper_plane") or name.startswith("drawing_rev_"):
        if name.startswith("drawing_rev_"):
            letter = name[-1].upper()
            img = drawing_texture(f"prop_{name}_tex", ("REV", letter), seed=ord(letter))
            mats = [image_mat(f"prop_{name}", img, cull=True)]
            pm.sheet(0.42, 0.59, 0)
        elif name == "drawing_sheet":
            img = drawing_texture("prop_drawing_sheet_tex", None, 128, 96, seed=7)
            mats = [image_mat("prop_drawing_sheet", img, cull=True)]
            pm.sheet(0.42, 0.30, 0)
        elif name == "drawing_folded":
            img = drawing_texture("prop_drawing_folded_tex", None, 64, 64, seed=9)
            mats = [image_mat("prop_drawing_folded", img)]
            w, h = 0.15, 0.21                         # folded in three, slight zigzag
            xs = [-w / 2, -w / 6, w / 6, w / 2]
            ys = [0.0, -0.008, 0.0, -0.008]
            pts = [(x, y, z) for z in (-h / 2, h / 2) for x, y in zip(xs, ys)]
            fs = [(k, k + 1, 5 + k, 4 + k) for k in range(3)]
            pm.add(pts, fs, 0, [[(k / 3, 0), ((k + 1) / 3, 0), ((k + 1) / 3, 1), (k / 3, 1)] for k in range(3)])
        else:
            mats = [flat_mat("prop_paper_plane", (0.96, 0.96, 0.92))]
            pts = [(0, 0.16, 0), (-0.01, -0.06, 0), (0.01, -0.06, 0), (-0.09, -0.07, 0.025), (0.09, -0.07, 0.025),
                   (0, -0.06, -0.025)]
            pm.add(pts, [(0, 1, 3), (0, 4, 2), (0, 5, 1), (0, 2, 5)], 0)
    elif name == "pipe_wrench":
        mats = [flat_mat("prop_pipe_wrench", (0.78, 0.10, 0.08)), flat_mat("prop_pipe_wrench_steel", (0.55, 0.57, 0.60)),
                flat_mat("prop_pipe_wrench_dark", (0.22, 0.22, 0.24))]
        # Stillson profile in the XY plane, jaws opening towards +X: a red handle
        # and housing, the knurled nut, the fixed heel jaw, then a clear gap
        # under the hook jaw so the head reads as a "C", not an axe blade.
        pm.box((0, 0.20, 0), (0.045, 0.60, 0.028), 0)                  # handle: y -0.10 .. 0.50
        pm.box((0, 0.56, 0), (0.062, 0.12, 0.038), 0)                  # housing: y 0.50 .. 0.62
        pm.cylinder((0.0, 0.555, 0), 0.034, 0.042, 6, 2, cap_mats=(2, 2), axis="y")  # adjusting nut
        pm.box((0.055, 0.6175, 0), (0.11, 0.035, 0.036), 1)            # heel jaw: x 0 .. 0.11
        pm.box((-0.016, 0.68, 0), (0.028, 0.12, 0.03), 1)              # shank: y 0.62 .. 0.74
        pm.box((0.046, 0.72, 0), (0.152, 0.04, 0.036), 1)              # hook jaw: x -0.03 .. 0.12
    elif name == "tape_roll":
        mats = [flat_mat("prop_tape_roll", (0.62, 0.63, 0.66)), flat_mat("prop_tape_roll_core", (0.55, 0.42, 0.28))]
        n, ro, ri, hw = 8, 0.05, 0.033, 0.024
        pts = []
        for z in (-hw, hw):
            for r in (ro, ri):
                for k in range(n):
                    t = 2 * math.pi * (k + 0.5) / n
                    pts.append((r * math.cos(t), r * math.sin(t), z))
        o0, i0, o1, i1 = 0, n, 2 * n, 3 * n
        fs, ms = [], []
        for k in range(n):
            k2 = (k + 1) % n
            fs += [(o0 + k, o0 + k2, o1 + k2, o1 + k), (i0 + k2, i0 + k, i1 + k, i1 + k2),
                   (o1 + k, o1 + k2, i1 + k2, i1 + k), (o0 + k2, o0 + k, i0 + k, i0 + k2)]
            ms += [0, 1, 0, 0]
        pm.add(pts, fs, ms)
    elif name == "glasses":
        mats = [flat_mat("prop_glasses", (0.06, 0.06, 0.07))]
        cx, iw, ih, bar = 0.0375, 0.050, 0.034, 0.009
        for sg in (-1, 1):
            x = sg * cx
            ox, oy = iw / 2 + bar, ih / 2 + bar
            ix, iy = iw / 2, ih / 2
            pts = [(x - ox, 0, -oy), (x + ox, 0, -oy), (x + ox, 0, oy), (x - ox, 0, oy),
                   (x - ix, 0, -iy), (x + ix, 0, -iy), (x + ix, 0, iy), (x - ix, 0, iy)]
            pm.add(pts, [(0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)], 0)
            # temple arm back along +Y
            tx = sg * (cx + ox)
            pm.add([(tx, 0, oy * 0.6), (tx, 0.09, oy * 0.6), (tx, 0.09, oy * 0.6 - 0.008), (tx, 0, oy * 0.6 - 0.008)],
                   [(0, 1, 2, 3)], 0)
    else:
        raise KeyError(name)
    ob = pm.build(f"prop_{name}", mats)
    ob["cast_prop"] = name
    ob["tris"] = pm.tris()
    return ob


PROP_NAMES = ["tablet", "phone", "laptop", "mug", "thermos_cup", "thermos", "drawing_crumpled", "drawing_folded",
              "paper_plane", "drawing_sheet", "drawing_rev_b", "drawing_rev_d", "drawing_rev_f", "pipe_wrench",
              "tape_roll", "glasses"]
