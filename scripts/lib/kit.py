"""Low-poly set kit: one MeshBuilder per zone, PSX materials, a baked 'shade'.

Static set geometry is accumulated in a MeshBuilder and built as ONE object
per zone (few objects = fast wobble/GN evaluation). Anything that moves or is
hidden per shot (doors, lids, sticky notes, blocks, crane slew) gets its own
builder/object.

UVs: 'world' mode projects each face along its dominant axis with `tile`
metres per texture repeat (constant texel density); 'unit' maps each face to
0..1 (signs, digits, labels).

Lighting is PS1-style: no shadow maps; every mesh carries a float point
attribute 'shade' (1 = fully lit) that kit materials multiply in, so interiors
can be darkened by baking shade from position (see shade_by()).
"""
from __future__ import annotations

import math

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

AXES = {"+x": (1, 0, 0), "-x": (-1, 0, 0), "+y": (0, 1, 0), "-y": (0, -1, 0), "+z": (0, 0, 1), "-z": (0, 0, -1)}

# ----------------------------------------------------------------------------
# Materials
# ----------------------------------------------------------------------------


def mat(name, img=None, color=(1, 1, 1), alpha=False, emit=0.0, unlit=False, scroll=None,
        tint=None):
    """PSX material: image (Closest) x colour x shade -> Diffuse (or Emission if unlit).

    alpha:  binary alpha-cut from the image alpha (DITHERED render method, exact at 1 TAA sample)
    emit:   add emission of the base colour with this strength (lamps, numbers, screens)
    unlit:  emission only, ignores lights (billboards, skies, glowing signs)
    scroll: (du, dv) per frame UV scroll (water, paper ribbon) via a driver on a Mapping node
    """
    m = bpy.data.materials.get(name)
    if m is not None:
        # names are the identity: a second call with different settings returns the first material
        if img is not None and m.node_tree and not any(
                n.type == "TEX_IMAGE" and n.image == img for n in m.node_tree.nodes):
            print(f"[kit] WARNING: material {name!r} exists with another image; reusing it (rename to get a new one)")
        return m
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    m["psx_kit"] = True
    nt = m.node_tree
    nt.nodes.clear()
    N, L = nt.nodes, nt.links
    out = N.new("ShaderNodeOutputMaterial"); out.location = (900, 0)
    col = None
    a_sock = None
    if img is not None:
        tex = N.new("ShaderNodeTexImage"); tex.location = (-500, 0)
        tex.image = img
        tex.interpolation = "Closest"
        if scroll:
            mp = N.new("ShaderNodeMapping"); mp.location = (-750, 0)
            uv = N.new("ShaderNodeTexCoord"); uv.location = (-950, 0)
            L.new(uv.outputs["UV"], mp.inputs["Vector"])
            L.new(mp.outputs["Vector"], tex.inputs["Vector"])
            for i, rate in enumerate(scroll):
                if rate:
                    fc = mp.inputs["Location"].driver_add("default_value", i)
                    fc.driver.type = "SCRIPTED"
                    fc.driver.expression = f"frame*{rate}"
        col = tex.outputs["Color"]
        a_sock = tex.outputs["Alpha"]
    rgb = N.new("ShaderNodeRGB"); rgb.location = (-500, -250)
    rgb.outputs[0].default_value = (*_lin(tint or color), 1.0)
    if col is None:
        col = rgb.outputs[0]
    elif tint or tuple(color) != (1, 1, 1):
        mul = N.new("ShaderNodeMix"); mul.location = (-250, 0)
        mul.data_type = "RGBA"; mul.blend_type = "MULTIPLY"
        mul.inputs["Factor"].default_value = 1.0
        L.new(col, mul.inputs[6]); L.new(rgb.outputs[0], mul.inputs[7])
        col = mul.outputs[2]
    # baked shade
    att = N.new("ShaderNodeAttribute"); att.location = (-250, -300)
    att.attribute_type = "GEOMETRY"; att.attribute_name = "shade"
    sh = N.new("ShaderNodeMix"); sh.location = (0, -100)
    sh.data_type = "RGBA"; sh.blend_type = "MULTIPLY"
    sh.inputs["Factor"].default_value = 1.0
    L.new(col, sh.inputs[6]); L.new(att.outputs["Fac"], sh.inputs[7])
    shaded = sh.outputs[2]
    if unlit:
        em = N.new("ShaderNodeEmission"); em.location = (300, 0)
        L.new(col, em.inputs["Color"])
        em.inputs["Strength"].default_value = emit or 1.0
        surf = em.outputs[0]
    else:
        bsdf = N.new("ShaderNodeBsdfDiffuse"); bsdf.location = (300, 0)
        L.new(shaded, bsdf.inputs["Color"])
        surf = bsdf.outputs[0]
        if emit:
            em = N.new("ShaderNodeEmission"); em.location = (300, -200)
            L.new(col, em.inputs["Color"])
            em.inputs["Strength"].default_value = emit
            add = N.new("ShaderNodeAddShader"); add.location = (500, 0)
            L.new(surf, add.inputs[0]); L.new(em.outputs[0], add.inputs[1])
            surf = add.outputs[0]
            m["psx_emit"] = emit
    if alpha and a_sock is not None:
        gt = N.new("ShaderNodeMath"); gt.location = (300, 250)
        gt.operation = "GREATER_THAN"; gt.inputs[1].default_value = 0.5
        L.new(a_sock, gt.inputs[0])
        tr = N.new("ShaderNodeBsdfTransparent"); tr.location = (500, 200)
        mix = N.new("ShaderNodeMixShader"); mix.location = (700, 0)
        L.new(gt.outputs[0], mix.inputs[0])
        L.new(tr.outputs[0], mix.inputs[1]); L.new(surf, mix.inputs[2])
        surf = mix.outputs[0]
        m.surface_render_method = "DITHERED"
    L.new(surf, out.inputs["Surface"])
    m.diffuse_color = (*_lin(tint or color), 1.0)
    return m


def flat(name, color, emit=0.0, unlit=False):
    """Untextured colour material."""
    return mat(name, None, color=color, emit=emit, unlit=unlit)


def set_emission(m, strength):
    """Change the emission strength of a kit material (lights on/off)."""
    for n in m.node_tree.nodes:
        if n.type == "EMISSION":
            n.inputs["Strength"].default_value = strength


def _lin(c):
    c = np.asarray(c[:3], dtype=np.float64)
    return tuple(np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4))


# ----------------------------------------------------------------------------
# Mesh builder
# ----------------------------------------------------------------------------


class MB:
    """Accumulate polygons, then build one object."""

    def __init__(self, name, max_edge=3.0):
        self.name = name
        self.max_edge = max_edge
        self.verts: list[tuple] = []
        self.faces: list[list[int]] = []
        self.uvs: list[list[tuple]] = []
        self.mi: list[int] = []
        self.mats: list = []
        self.shade: list[float] = []

    # -- low level -----------------------------------------------------------
    def _m(self, material):
        if material not in self.mats:
            self.mats.append(material)
        return self.mats.index(material)

    def poly(self, pts, material, uvs=None, tile=2.0, shade=1.0):
        """Add one polygon (world-space points). UVs: given, or world-projected."""
        pts = [tuple(p) for p in pts]
        if uvs is None:
            uvs = world_uv(pts, tile)
        base = len(self.verts)
        self.verts.extend(pts)
        self.shade.extend([shade] * len(pts))
        self.faces.append(list(range(base, base + len(pts))))
        self.uvs.append(list(uvs))
        self.mi.append(self._m(material))

    def quad(self, p0, p1, p2, p3, material, uv="world", tile=2.0, max_edge=None, uv_rect=(0, 0, 1, 1),
             shade=1.0):
        """Quad p0..p3 (counter-clockwise seen from the front), split so edges <= max_edge."""
        p0, p1, p2, p3 = (Vector(p) for p in (p0, p1, p2, p3))
        me = self.max_edge if max_edge is None else max_edge
        # - 1e-6: an edge that max_edge divides exactly (2.4 / 0.6) must not gain a sliver row
        nu = max(1, math.ceil(max((p1 - p0).length, (p2 - p3).length) / me - 1e-6)) if me else 1
        nv = max(1, math.ceil(max((p3 - p0).length, (p2 - p1).length) / me - 1e-6)) if me else 1
        u0, v0, u1, v1 = uv_rect

        def P(i, j):
            a, b = i / nu, j / nv
            return p0.lerp(p1, a).lerp(p3.lerp(p2, a), b)

        for j in range(nv):
            for i in range(nu):
                pts = [P(i, j), P(i + 1, j), P(i + 1, j + 1), P(i, j + 1)]
                if uv == "unit":
                    uvs = [(u0 + (u1 - u0) * i / nu, v0 + (v1 - v0) * j / nv),
                           (u0 + (u1 - u0) * (i + 1) / nu, v0 + (v1 - v0) * j / nv),
                           (u0 + (u1 - u0) * (i + 1) / nu, v0 + (v1 - v0) * (j + 1) / nv),
                           (u0 + (u1 - u0) * i / nu, v0 + (v1 - v0) * (j + 1) / nv)]
                    self.poly(pts, material, uvs, shade=shade)
                else:
                    self.poly(pts, material, None, tile, shade=shade)

    # -- primitives ----------------------------------------------------------
    def box(self, center, size, material, rot=0.0, tile=2.0, uv="world", skip=(), max_edge=None,
            matrix=None, shade=1.0):
        """Axis box (optionally rotated about Z by rot radians, or a full matrix).

        material: one material, or a dict keyed by '+x','-x','+y','-y','+z','-z' with 'all' fallback.
        skip: face keys to leave out (e.g. '-z' for boxes standing on the ground).
        """
        sx, sy, sz = (s / 2 for s in size)
        M = Matrix.Translation(Vector(center)) @ (matrix if matrix is not None else Matrix.Rotation(rot, 4, "Z"))
        c = [M @ Vector(v) for v in [(-sx, -sy, -sz), (sx, -sy, -sz), (sx, sy, -sz), (-sx, sy, -sz),
                                      (-sx, -sy, sz), (sx, -sy, sz), (sx, sy, sz), (-sx, sy, sz)]]
        faces = {"-z": (0, 3, 2, 1), "+z": (4, 5, 6, 7), "-y": (0, 1, 5, 4), "+y": (2, 3, 7, 6),
                 "-x": (3, 0, 4, 7), "+x": (1, 2, 6, 5)}
        for key, idx in faces.items():
            if key in skip:
                continue
            m = material.get(key, material.get("all")) if isinstance(material, dict) else material
            if m is None:
                continue
            self.quad(*(c[i] for i in idx), m, uv=uv, tile=tile, max_edge=max_edge, shade=shade)

    def cyl(self, base, radius, height, material, n=8, axis="Z", caps=True, tile=2.0, matrix=None,
            radius_top=None, shade=1.0, cap_material=None):
        """n-sided prism / truncated cone along axis 'X', 'Y' or 'Z' from base.
        With matrix= the cylinder is built in that frame (local Z = axis) and base is
        ignored: put the position into the matrix."""
        rt = radius if radius_top is None else radius_top
        if matrix is None:
            rot = {"Z": Matrix.Identity(4), "X": Matrix.Rotation(math.pi / 2, 4, "Y"),
                   "Y": Matrix.Rotation(-math.pi / 2, 4, "X")}[axis]
            matrix = Matrix.Translation(Vector(base)) @ rot
        ring0 = [matrix @ Vector((radius * math.cos(2 * math.pi * k / n), radius * math.sin(2 * math.pi * k / n), 0))
                 for k in range(n)]
        ring1 = [matrix @ Vector((rt * math.cos(2 * math.pi * k / n), rt * math.sin(2 * math.pi * k / n), height))
                 for k in range(n)]
        circ = 2 * math.pi * radius
        for k in range(n):
            k1 = (k + 1) % n
            u0, u1 = k / n * circ / tile, (k + 1) / n * circ / tile
            self.poly([ring0[k], ring0[k1], ring1[k1], ring1[k]], material,
                      [(u0, 0), (u1, 0), (u1, height / tile), (u0, height / tile)], shade=shade)
        if caps:
            cm = cap_material or material
            self.poly(list(reversed(ring0)), cm, shade=shade, tile=tile)
            self.poly(ring1, cm, shade=shade, tile=tile)

    def prism(self, footprint, z0, z1, material, tile=2.0, caps=True, shade=1.0, matrix=None):
        """Extrude a CCW footprint polygon [(x, y), ...] from z0 to z1."""
        M = matrix or Matrix.Identity(4)
        lo = [M @ Vector((x, y, z0)) for x, y in footprint]
        hi = [M @ Vector((x, y, z1)) for x, y in footprint]
        n = len(footprint)
        for k in range(n):
            k1 = (k + 1) % n
            self.quad(lo[k], lo[k1], hi[k1], hi[k], material, tile=tile, shade=shade)
        if caps:
            self.poly(list(reversed(lo)), material, tile=tile, shade=shade)
            self.poly(hi, material, tile=tile, shade=shade)

    def card(self, center, w, h, material, rot=0.0, uv_rect=(0, 0, 1, 1), double=False, tilt=0.0, shade=1.0,
             max_edge=None):
        """Upright quad facing -Y (after rotating by rot about Z), for signs, netting, billboards."""
        M = Matrix.Translation(Vector(center)) @ Matrix.Rotation(rot, 4, "Z") @ Matrix.Rotation(tilt, 4, "X")
        p = [M @ Vector(v) for v in [(-w / 2, 0, -h / 2), (w / 2, 0, -h / 2), (w / 2, 0, h / 2), (-w / 2, 0, h / 2)]]
        self.quad(*p, material, uv="unit", uv_rect=uv_rect, max_edge=max_edge or 0, shade=shade)
        if double:
            u0, v0, u1, v1 = uv_rect
            self.quad(p[1], p[0], p[3], p[2], material, uv="unit", uv_rect=(u1, v0, u0, v1), max_edge=max_edge or 0,
                      shade=shade)

    def wall_with_opening(self, x0, x1, y, z0, z1, t, material, opening=None, axis="X", tile=2.0, shade=1.0,
                          mats=None):
        """Wall slab between x0..x1 (along axis) at offset y, thickness t, with an optional
        rectangular opening (o0, o1, oz0, oz1) in wall coordinates. Built from up to 4 boxes."""
        pieces = []
        if opening is None:
            pieces = [(x0, x1, z0, z1)]
        else:
            o0, o1, oz0, oz1 = opening
            pieces = [(x0, o0, z0, z1), (o1, x1, z0, z1), (o0, o1, z0, oz0), (o0, o1, oz1, z1)]
        for a0, a1, b0, b1 in pieces:
            if a1 - a0 < 1e-3 or b1 - b0 < 1e-3:
                continue
            c = ((a0 + a1) / 2, y, (b0 + b1) / 2)
            s = (a1 - a0, t, b1 - b0)
            if axis == "Y":
                c = (y, c[0], c[2]); s = (t, s[0], s[2])
            self.box(c, s, mats or material, tile=tile, shade=shade)

    # -- build ---------------------------------------------------------------
    def build(self, collection=None, name=None, origin=None):
        """Create the object. origin: put the object origin here (geometry stays put)."""
        name = name or self.name
        me = bpy.data.meshes.new(name)
        verts = np.array(self.verts, dtype=np.float64).reshape(-1, 3)
        if origin is not None:
            verts = verts - np.asarray(origin, dtype=np.float64)
        me.from_pydata(verts.tolist(), [], self.faces)
        uvl = me.uv_layers.new(name="UVMap")
        flat_uv = [uv for f in self.uvs for uv in f]
        uvl.data.foreach_set("uv", np.array(flat_uv, dtype=np.float32).ravel())
        for m in self.mats:
            me.materials.append(m)
        me.polygons.foreach_set("material_index", self.mi)
        att = me.attributes.new("shade", "FLOAT", "POINT")
        att.data.foreach_set("value", np.array(self.shade, dtype=np.float32))
        me.validate(clean_customdata=False)
        me.update()
        ob = bpy.data.objects.new(name, me)
        if origin is not None:
            ob.location = origin
        (collection or bpy.context.scene.collection).objects.link(ob)
        return ob

    def __len__(self):
        return len(self.faces)


def world_uv(pts, tile):
    """Planar UVs along the polygon's dominant axis, tile metres per repeat."""
    tu, tv = tile if isinstance(tile, (tuple, list)) else (tile, tile)
    a, b, c = (Vector(p) for p in pts[:3])
    n = (b - a).cross(c - a)
    ax = max(range(3), key=lambda i: abs(n[i]))
    out = []
    for p in pts:
        if ax == 0:
            u, v = p[1] * (1 if n[0] > 0 else -1), p[2]
        elif ax == 1:
            u, v = p[0] * (-1 if n[1] > 0 else 1), p[2]
        else:
            u, v = p[0], p[1]
        out.append((u / tu, v / tv))
    return out


# ----------------------------------------------------------------------------
# Scene helpers
# ----------------------------------------------------------------------------


def collection(name, parent=None):
    col = bpy.data.collections.get(name)
    if col is None:
        col = bpy.data.collections.new(name)
        (parent or bpy.context.scene.collection).children.link(col)
    return col


def empty(name, loc, col=None, kind="PLAIN_AXES", size=0.5, rot=(0, 0, 0)):
    ob = bpy.data.objects.new(name, None)
    ob.empty_display_type = kind
    ob.empty_display_size = size
    ob.location = loc
    ob.rotation_euler = rot
    (col or bpy.context.scene.collection).objects.link(ob)
    return ob


def camera(name, loc, target, lens=35.0, col=None, **props):
    """Camera at loc looking at target. Extra props are stored as custom properties
    (shots, light, fog, hide, note) for the shot builder and render_marks.py."""
    cd = bpy.data.cameras.new(name)
    cd.lens = lens
    cd.sensor_width = 36.0
    cd.clip_start = 0.05
    cd.clip_end = 1000.0
    ob = bpy.data.objects.new(name, cd)
    ob.location = loc
    look_at(ob, target)
    for k, v in props.items():
        ob[k] = v
    (col or bpy.context.scene.collection).objects.link(ob)
    return ob


def look_at(ob, target, roll=0.0):
    d = Vector(target) - Vector(ob.location)
    q = d.to_track_quat("-Z", "Y")
    ob.rotation_euler = (q @ Quaternion_roll(roll)).to_euler() if roll else q.to_euler()


def Quaternion_roll(roll):
    from mathutils import Quaternion
    return Quaternion((0, 0, 1), roll)


def ortho_camera(name, loc, target, ortho_scale, col=None, **props):
    ob = camera(name, loc, target, col=col, **props)
    ob.data.type = "ORTHO"
    ob.data.ortho_scale = ortho_scale
    return ob


def point_light(name, loc, energy=200.0, color=(1, 0.8, 0.5), radius=0.2, col=None):
    ld = bpy.data.lights.new(name, "POINT")
    ld.energy = energy
    ld.color = color
    ld.shadow_soft_size = radius
    ld.use_shadow = False
    ob = bpy.data.objects.new(name, ld)
    ob.location = loc
    (col or bpy.context.scene.collection).objects.link(ob)
    return ob


def shade_by(ob, fn):
    """Bake the 'shade' attribute from world position: fn(xyz array (n,3)) -> (n,) in 0..1."""
    bpy.context.view_layer.update()      # matrix_world is stale right after setting location
    me = ob.data
    co = np.empty(len(me.vertices) * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    M = np.array(ob.matrix_world)
    w = co @ M[:3, :3].T + M[:3, 3]
    att = me.attributes["shade"]
    old = np.empty(len(me.vertices), dtype=np.float32)
    att.data.foreach_get("value", old)
    att.data.foreach_set("value", (old * np.clip(fn(w), 0, 1)).astype(np.float32))
    me.update()


def driver(ob, path, expr, index=-1):
    """Simple-expression driver (no Python needed, works headless without auto-exec)."""
    fc = ob.driver_add(path, index) if index >= 0 else ob.driver_add(path)
    fc.driver.type = "SCRIPTED"
    fc.driver.expression = expr
    return fc
