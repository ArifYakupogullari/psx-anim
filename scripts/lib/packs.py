"""Use imported asset packs (assets/library/<pack>.blend, made by import_assets.py) in set scenes.

Collections are appended once into a hidden holder collection (LIB_packs, excluded
from the view layer) and placed as collection instances, so a hundred pallets cost
one mesh. Appended collections are renamed '<pack>:<name>' so they never clash with
set objects, their instance offset is moved to the bottom centre (place them by the
floor point), and their materials are made matte for the PSX look.

    import packs
    C = packs.load("ankers_construction_pack", ["Pallet", "Brick B"])
    packs.instance(C["Pallet"], "S7_pallet_0", (1.0, 2.0, 0.15), rot=0.3, col=some_collection)
"""
import math
import pathlib

import bpy
from mathutils import Vector

LIB = pathlib.Path(__file__).resolve().parents[2] / "assets" / "library"
HOLDER = "LIB_packs"


def available(pack: str) -> bool:
    return (LIB / f"{pack}.blend").exists()


def _holder(scene):
    col = bpy.data.collections.get(HOLDER)
    if col is None:
        col = bpy.data.collections.new(HOLDER)
        scene.collection.children.link(col)
    for vl in scene.view_layers:
        lc = vl.layer_collection.children.get(HOLDER)
        if lc:
            lc.exclude = True          # sources only show through their instances
    return col


def _bbox(col):
    pts = [o.matrix_world @ Vector(c) for o in col.all_objects if o.type == "MESH" for c in o.bound_box]
    if not pts:
        return Vector((0, 0, 0)), Vector((0, 0, 0))
    lo = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    hi = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    return lo, hi


def _matte(mat):
    if not mat or not mat.use_nodes:
        return
    for n in mat.node_tree.nodes:
        if n.type == "BSDF_PRINCIPLED":
            for name, v in (("Roughness", 1.0), ("Metallic", 0.0), ("Specular IOR Level", 0.0)):
                if name in n.inputs:
                    n.inputs[name].default_value = v
            nrm = n.inputs.get("Normal")
            if nrm is not None:
                for link in list(nrm.links):
                    mat.node_tree.links.remove(link)
        elif n.type == "TEX_IMAGE":
            n.interpolation = "Closest"


def load(pack: str, names, scene=None) -> dict:
    """Append collections `names` from a pack (once per file); returns {name: collection}."""
    scene = scene or bpy.context.scene
    have = {n: bpy.data.collections.get(f"{pack}:{n}") for n in names}
    need = [n for n, c in have.items() if c is None]
    if not need:
        return have
    path = LIB / f"{pack}.blend"
    with bpy.data.libraries.load(str(path), link=False) as (src, dst):
        missing = [n for n in need if n not in src.collections]
        if missing:
            raise KeyError(f"{pack}: no collections {missing}")
        dst.collections = list(need)
    holder = _holder(scene)
    bpy.context.view_layer.update()
    for n, c in zip(need, dst.collections):
        c.name = f"{pack}:{n}"
        if c.asset_data:
            c.asset_clear()
        holder.children.link(c)
        lo, hi = _bbox(c)
        c.instance_offset = ((lo.x + hi.x) / 2, (lo.y + hi.y) / 2, lo.z)
        c["size_m"] = [round(v, 3) for v in (hi - lo)]
        c["pack"] = pack
        for o in c.all_objects:
            for slot in o.material_slots:
                _matte(slot.material)
        have[n] = c
    return have


def size(col):
    """(x, y, z) size in metres of an appended collection."""
    return tuple(col.get("size_m", (1.0, 1.0, 1.0)))


def footprint(col, rot: float):
    """Axis-aligned (dx, dy) of the collection turned by rot (radians) about Z."""
    sx, sy, _ = size(col)
    c, s = abs(math.cos(rot)), abs(math.sin(rot))
    return sx * c + sy * s, sx * s + sy * c


def instance(col, name, loc, rot=0.0, coll=None, scale=1.0):
    ob = bpy.data.objects.new(name, None)
    ob.instance_type = "COLLECTION"
    ob.instance_collection = col
    ob.location = loc
    ob.rotation_euler.z = rot
    ob.scale = (scale, scale, scale)
    ob.empty_display_size = 0.3
    (coll or bpy.context.scene.collection).objects.link(ob)
    return ob
