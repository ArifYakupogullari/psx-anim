"""Expression swapping for PSX faces.

faces/<character>/<expression>.png (64x64) are packed side by side into one
atlas image. The face material (see characters.ensure_face_material) samples
it through a Mapping node; keying the Mapping's X location with CONSTANT
interpolation switches expressions on exact frames - one keyed value per
character, no node juggling, works with Closest sampling.

    import faces
    faces.setup_face(head_obj, "testguy")
    faces.key_expressions(head_obj, "testguy", [(1, "neutral"), (60, "surprised")])
"""
from __future__ import annotations

import pathlib

import bpy
import numpy as np

import common
from characters import FACE_MAPPING, FACE_NODE

FACE_PX = 64


def expression_files(character: str) -> dict[str, pathlib.Path]:
    d = common.p("faces", character)
    files = {f.stem: f for f in sorted(d.glob("*.png"))}
    if not files:
        raise FileNotFoundError(f"no expression PNGs in {d}")
    return files


def build_atlas(character: str) -> tuple[bpy.types.Image, list[str]]:
    """Load faces/<character>/*.png (sorted by name) into one packed atlas."""
    files = expression_files(character)
    names = list(files)
    atlas_name = f"FACES_{character}"
    old = bpy.data.images.get(atlas_name)
    if old:
        bpy.data.images.remove(old)
    W = FACE_PX * len(names)
    atlas = bpy.data.images.new(atlas_name, W, FACE_PX, alpha=True)
    arr = np.zeros((FACE_PX, W, 4), dtype=np.float32)
    for i, name in enumerate(names):
        img = bpy.data.images.load(str(files[name]), check_existing=False)
        if tuple(img.size) != (FACE_PX, FACE_PX):
            img.scale(FACE_PX, FACE_PX)
        px = np.empty(FACE_PX * FACE_PX * 4, dtype=np.float32)
        img.pixels.foreach_get(px)
        arr[:, i * FACE_PX:(i + 1) * FACE_PX] = px.reshape(FACE_PX, FACE_PX, 4)
        bpy.data.images.remove(img)
    atlas.pixels.foreach_set(arr.ravel())
    atlas.pack()
    atlas["expressions"] = names
    atlas["psx_keep_size"] = True   # psx.apply must not shrink the atlas (each cell is already 64 px)
    return atlas, names


def face_material(obj):
    for slot in obj.material_slots:
        m = slot.material
        if m and m.node_tree and FACE_NODE in m.node_tree.nodes:
            return m
    raise RuntimeError(f"{obj.name} has no face material (run characters.ensure_face_material)")


def setup_face(obj, character: str, start: str | None = None):
    """Plug the character's atlas into obj's face material."""
    mat = face_material(obj)
    atlas, names = build_atlas(character)
    nt = mat.node_tree
    tex = nt.nodes[FACE_NODE]
    tex.image = atlas
    tex.interpolation = "Closest"
    mp = nt.nodes[FACE_MAPPING]
    mp.inputs["Scale"].default_value = (1.0 / len(names), 1.0, 1.0)
    mat["expressions"] = names
    set_expression(obj, start or ("neutral" if "neutral" in names else names[0]))
    return names


def _index(mat, name):
    names = list(mat["expressions"])
    if name not in names:
        raise KeyError(f"expression {name!r} not in {names}")
    return names.index(name), len(names)


def set_expression(obj, name):
    mat = face_material(obj)
    i, n = _index(mat, name)
    mat.node_tree.nodes[FACE_MAPPING].inputs["Location"].default_value[0] = i / n


def key_expressions(obj, character: str, keys: list[tuple[int, str]], clear=True):
    """Key (frame, expression) pairs with CONSTANT interpolation."""
    mat = face_material(obj)
    if "expressions" not in mat:
        setup_face(obj, character)
    nt = mat.node_tree
    loc = nt.nodes[FACE_MAPPING].inputs["Location"]
    path = loc.path_from_id("default_value")
    if clear and nt.animation_data and nt.animation_data.action:
        nt.animation_data.action = None
    for frame, name in sorted(keys):
        i, n = _index(mat, name)
        loc.default_value[0] = i / n
        nt.keyframe_insert(path, index=0, frame=frame)
    _make_constant(nt)
    return mat


def _make_constant(idblock):
    ad = idblock.animation_data
    if not ad or not ad.action:
        return
    for fc in _fcurves(ad.action, ad):
        for kp in fc.keyframe_points:
            kp.interpolation = "CONSTANT"


def _fcurves(action, anim_data=None):
    """All F-Curves of an action (layered actions in Blender >= 4.4)."""
    if hasattr(action, "layers") and action.layers:
        out = []
        for layer in action.layers:
            for strip in layer.strips:
                for bag in strip.channelbags:
                    out.extend(bag.fcurves)
        return out
    return list(action.fcurves)
