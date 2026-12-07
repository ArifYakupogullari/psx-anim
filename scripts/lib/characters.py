"""Character preparation helpers (props, body texture, face material, blob shadow).

All functions work on any rigged character; the placeholder built by
scripts/build/build_test_character.py is just one user of them.
"""
from __future__ import annotations

import colorsys
import math

import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector

FACE_NODE = "FACE"          # image node holding the expression atlas
FACE_MAPPING = "FACE_MAP"   # mapping node whose X location selects the expression


# ----------------------------------------------------------------------------
# Props
# ----------------------------------------------------------------------------

def attach_prop(prop, armature, bone_name, location=(0, 0, 0), rotation=(0, 0, 0), scale=1.0,
                from_tail=False):
    """Parent prop to a bone with an offset given in the bone's rest space.

    location/rotation(Euler XYZ, radians)/scale are relative to the bone HEAD
    (or the tail with from_tail=True), in the bone's own axes (Y = along the
    bone, towards the tail). The prop's own mesh origin lands on that point.
    Blender bone parenting is relative to the tail, so we compensate here.
    """
    bone = armature.data.bones[bone_name]
    offset = Matrix.LocRotScale(Vector(location), Euler(rotation), Vector((scale,) * 3) if
                                isinstance(scale, (int, float)) else Vector(scale))
    if from_tail:
        offset = Matrix.Translation((0, bone.length, 0)) @ offset
    prop.parent = armature
    prop.parent_type = "BONE"
    prop.parent_bone = bone_name
    prop.matrix_parent_inverse = Matrix.Identity(4)
    prop.matrix_basis = Matrix.Translation((0, -bone.length, 0)) @ offset
    return prop


def prop_offset_from_world(prop, armature, bone_name):
    """Inverse helper: the (location, rotation, scale) that keeps prop where it
    is now in the rest pose. Use it after placing a prop by hand once."""
    bone = armature.data.bones[bone_name]
    bone_world = armature.matrix_world @ bone.matrix_local
    local = bone_world.inverted() @ prop.matrix_world
    loc, rot, sc = local.decompose()
    return tuple(loc), tuple(rot.to_euler()), tuple(sc)


# ----------------------------------------------------------------------------
# Body texture: generate, paint regions, recolour
# ----------------------------------------------------------------------------

def new_texture(name, size=(128, 128), color=(0.5, 0.5, 0.5, 1.0)):
    """Blank RGBA image filled with a colour (sRGB values 0..1)."""
    img = bpy.data.images.get(name)
    if img and tuple(img.size) != tuple(size):
        bpy.data.images.remove(img)
        img = None
    img = img or bpy.data.images.new(name, size[0], size[1], alpha=True)
    px = np.empty((size[1], size[0], 4), dtype=np.float32)
    px[:] = color if len(color) == 4 else (*color, 1.0)
    img.pixels.foreach_set(px.ravel())
    img.update()
    img.pack()   # generated pixels are lost on save unless packed
    return img


def image_array(img):
    w, h = img.size
    a = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(a)
    return a.reshape(h, w, 4)


def write_array(img, arr):
    img.pixels.foreach_set(np.ascontiguousarray(arr, dtype=np.float32).ravel())
    img.update()
    if img.packed_file or img.source == "GENERATED":
        try:
            img.pack()
        except RuntimeError:
            pass


def _face_selection(obj, vertex_groups=None, min_weight=0.5, materials=None):
    """Indices of polygons whose vertices all belong to the given groups."""
    me = obj.data
    if vertex_groups is None and materials is None:
        return [p.index for p in me.polygons]
    ok_vert = None
    if vertex_groups:
        gids = {obj.vertex_groups[g].index for g in vertex_groups if g in obj.vertex_groups}
        ok_vert = np.zeros(len(me.vertices), dtype=bool)
        for v in me.vertices:
            ok_vert[v.index] = any(e.group in gids and e.weight >= min_weight for e in v.groups)
    mat_ids = None
    if materials:
        mat_ids = {i for i, s in enumerate(obj.material_slots) if s.material and s.material.name in materials}
    out = []
    for p in me.polygons:
        if ok_vert is not None and not all(ok_vert[i] for i in p.vertices):
            continue
        if mat_ids is not None and p.material_index not in mat_ids:
            continue
        out.append(p.index)
    return out


def paint_region(obj, img, color, vertex_groups=None, z_range=None, min_weight=0.5,
                 uv_layer=None, materials=None):
    """Paint `color` into img wherever the selected faces' UVs land.

    Selection: faces fully weighted (>= min_weight) to any of vertex_groups
    (None = all faces), optionally only faces using `materials`.
    z_range=(zmin, zmax) further limits painting to texels whose rest-pose
    world height lies in that band (e.g. reflective stripes on a vest).
    Returns the number of texels painted.
    """
    me = obj.data
    uvl = me.uv_layers[uv_layer] if uv_layer else me.uv_layers.active
    arr = image_array(img)
    h, w = arr.shape[:2]
    sel = set(_face_selection(obj, vertex_groups, min_weight, materials))
    me.calc_loop_triangles()
    mw = obj.matrix_world
    col = np.array(color if len(color) == 4 else (*color, 1.0), dtype=np.float32)
    painted = 0
    for tri in me.loop_triangles:
        if tri.polygon_index not in sel:
            continue
        uv = np.array([uvl.data[li].uv[:] for li in tri.loops]) * (w, h)
        zs = np.array([(mw @ me.vertices[vi].co).z for vi in tri.vertices])
        x0, y0 = np.floor(uv.min(0)).astype(int)
        x1, y1 = np.ceil(uv.max(0)).astype(int)
        x0, y0 = max(x0, 0), max(y0, 0)
        x1, y1 = min(x1, w), min(y1, h)
        if x1 <= x0 or y1 <= y0:
            continue
        gx, gy = np.meshgrid(np.arange(x0, x1) + 0.5, np.arange(y0, y1) + 0.5)
        (ax, ay), (bx, by), (cx, cy) = uv
        den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(den) < 1e-12:
            continue
        l0 = ((by - cy) * (gx - cx) + (cx - bx) * (gy - cy)) / den
        l1 = ((cy - ay) * (gx - cx) + (ax - cx) * (gy - cy)) / den
        l2 = 1 - l0 - l1
        eps = -1e-4
        inside = (l0 >= eps) & (l1 >= eps) & (l2 >= eps)
        if z_range is not None:
            z = l0 * zs[0] + l1 * zs[1] + l2 * zs[2]
            inside &= (z >= z_range[0]) & (z <= z_range[1])
        sub = arr[y0:y1, x0:x1]
        sub[inside] = col
        painted += int(inside.sum())
    write_array(img, arr)
    return painted


def recolor_image(img, hue_from, hue_to=None, rgb_to=None, hue_tol=0.06, sat_min=0.25):
    """Recolour pixels whose hue is within hue_tol of hue_from (0..1).

    Either rotate them to hue_to (keeping saturation/value: shading survives)
    or replace with rgb_to scaled by the pixel's value.
    Example: orange vest -> lime: recolor_image(img, 0.08, hue_to=0.22).
    """
    arr = image_array(img)
    flat = arr.reshape(-1, 4)
    n = 0
    for i, (r, g, b, a) in enumerate(flat):
        hh, s, v = colorsys.rgb_to_hsv(r, g, b)
        dh = min(abs(hh - hue_from), 1 - abs(hh - hue_from))
        if s >= sat_min and dh <= hue_tol:
            if hue_to is not None:
                flat[i, :3] = colorsys.hsv_to_rgb(hue_to, s, v)
            elif rgb_to is not None:
                flat[i, :3] = np.array(rgb_to[:3]) * v
            n += 1
    write_array(img, arr)
    return n


def body_material(name, img):
    """Simple unlit-ish PSX material: image -> diffuse, Closest sampling."""
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial"); out.location = (300, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfDiffuse"); bsdf.location = (100, 0)
    tex = nt.nodes.new("ShaderNodeTexImage"); tex.location = (-250, 0)
    tex.image = img
    tex.interpolation = "Closest"
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Color"])
    nt.links.new(bsdf.outputs[0], out.inputs["Surface"])
    return m


# ----------------------------------------------------------------------------
# Face material
# ----------------------------------------------------------------------------

def ensure_face_material(obj, name, head_group="Head", forward=(0, -1, 0), max_angle_deg=50.0,
                         min_weight=0.5, faces=None):
    """Give the head its own material with an image node for the face.

    Faces fully weighted to head_group whose normal is within max_angle_deg of
    `forward` (rest pose) are moved to material `name` and front-projected so
    the face image covers them exactly once (UVs inset half a texel so the
    expression atlas never bleeds). Pass `faces=[poly indices]` to choose them
    yourself. The material gets an Image Texture node named FACE fed by a
    Mapping node named FACE_MAP (used by faces.py to switch expressions).
    Returns the material.
    """
    me = obj.data
    if faces is None:
        cand = _face_selection(obj, [head_group], min_weight)
        fwd = Vector(forward).normalized()
        nm = obj.matrix_world.to_3x3()
        cos_max = math.cos(math.radians(max_angle_deg))
        faces = [i for i in cand if (nm @ me.polygons[i].normal).normalized().dot(fwd) >= cos_max]
    if not faces:
        raise RuntimeError(f"{obj.name}: no faces found for the face material")

    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial"); out.location = (400, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfDiffuse"); bsdf.location = (200, 0)
    tex = nt.nodes.new("ShaderNodeTexImage"); tex.location = (-100, 0)
    tex.name = tex.label = FACE_NODE
    tex.interpolation = "Closest"
    tex.extension = "CLIP"
    mp = nt.nodes.new("ShaderNodeMapping"); mp.location = (-300, 0)
    mp.name = mp.label = FACE_MAPPING
    uv = nt.nodes.new("ShaderNodeTexCoord"); uv.location = (-500, 0)
    nt.links.new(uv.outputs["UV"], mp.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], tex.inputs["Vector"])
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Color"])
    nt.links.new(bsdf.outputs[0], out.inputs["Surface"])

    if mat.name not in [s.material.name for s in obj.material_slots if s.material]:
        me.materials.append(mat)
    mi = [s.material for s in obj.material_slots].index(mat)

    # front projection of the selected faces into [0,1]^2
    fwd = Vector(forward).normalized()
    up = Vector((0, 0, 1))
    right = up.cross(fwd).normalized()   # viewer's right when looking at the face
    verts = {vi for i in faces for vi in me.polygons[i].vertices}
    pts = {vi: obj.matrix_world @ me.vertices[vi].co for vi in verts}
    us = [p.dot(right) for p in pts.values()]
    vs = [p.dot(up) for p in pts.values()]
    u0, u1, v0, v1 = min(us), max(us), min(vs), max(vs)
    inset = 0.5 / 64
    uvl = me.uv_layers.active or me.uv_layers.new(name="UVMap")
    for i in faces:
        poly = me.polygons[i]
        poly.material_index = mi
        for li in poly.loop_indices:
            p = pts[me.loops[li].vertex_index]
            u = (p.dot(right) - u0) / max(u1 - u0, 1e-9)
            v = (p.dot(up) - v0) / max(v1 - v0, 1e-9)
            uvl.data[li].uv = (inset + u * (1 - 2 * inset), inset + v * (1 - 2 * inset))
    return mat


# ----------------------------------------------------------------------------
# Blob shadow (PS1 style)
# ----------------------------------------------------------------------------

def add_blob_shadow(armature, bone="Hips", radius=0.35, height=0.01, alpha=0.55, name=None):
    """Dark translucent disc on the ground that follows a bone in X/Y only."""
    name = name or f"{armature.name}_BlobShadow"
    me = bpy.data.meshes.new(name)
    n = 10
    verts = [(0, 0, 0)] + [(radius * math.cos(2 * math.pi * k / n), radius * math.sin(2 * math.pi * k / n), 0)
                           for k in range(n)]
    faces = [(0, k + 1, (k + 1) % n + 1) for k in range(n)]
    me.from_pydata(verts, [], faces)
    ob = bpy.data.objects.new(name, me)
    for c in armature.users_collection:
        c.objects.link(ob)
    mat = bpy.data.materials.get("M_BlobShadow") or bpy.data.materials.new("M_BlobShadow")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (0, 0, 0, 1)
    mix = nt.nodes.new("ShaderNodeMixShader")
    mix.inputs[0].default_value = alpha
    nt.links.new(tr.outputs[0], mix.inputs[1])
    nt.links.new(em.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])
    if hasattr(mat, "surface_render_method"):
        mat.surface_render_method = "BLENDED"
    me.materials.append(mat)
    c = ob.constraints.new("COPY_LOCATION")
    c.target, c.subtarget = armature, bone
    c.use_z = False
    ob.location.z = height
    ob["psx_no_wobble"] = True
    return ob
