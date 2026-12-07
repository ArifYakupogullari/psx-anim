"""Build the cast: faces, the hand-prop library and one rigged file per character.

    scripts/tools/run_blender.sh - scripts/build/build_cast.py [-- --only erik,sofia] [--no-faces] [--no-props]

-> faces/<folder>/<expression>.png    (procedural 64x64, scripts/lib/cast_faces.py)
-> characters/cast_props.blend        (hand props, one object prop_<name> each)
-> characters/<name>.blend            (collection <name>: <name>_rig, <name>_body, blob shadow, default props)

Every character uses testguy's armature (SOMA bone names, T-pose rest), so any
action retargeted onto testguy plays on it unchanged. Recipes live in
scripts/lib/cast_build.py; the shot API is scripts/lib/cast.py.
"""
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "lib"))
import bpy  # noqa: E402

import cast  # noqa: E402
import cast_build  # noqa: E402
import cast_faces  # noqa: E402
import characters  # noqa: E402
import common  # noqa: E402
import faces  # noqa: E402


def to_collection(name):
    col = bpy.data.collections.new(name)
    sc = bpy.context.scene
    sc.collection.children.link(col)
    for ob in list(sc.collection.objects):
        sc.collection.objects.unlink(ob)
        col.objects.link(ob)
    return col


def build_props():
    common.reset_scene()
    tris = {}
    for name in cast_build.PROP_NAMES:
        ob = cast_build.make_prop(name)
        tris[name] = ob["tris"]
    to_collection("cast_props")
    common.save_blend(common.p("characters", cast.PROPS_FILE))
    return tris


def build_character(name):
    common.reset_scene()
    recipe, folder = cast_build.RECIPES[name]
    arm = cast_build.build_armature(name)
    kit = cast_build.Kit(name)
    look, default_props = recipe(kit)
    default_props = {**default_props, **cast_build.DEFAULT_PROPS.get(name, {})}
    body = kit.build(f"{name}_body")
    body.parent = arm
    mod = body.modifiers.new("Armature", "ARMATURE")
    mod.object = arm
    characters.ensure_face_material(body, f"M_{name}_face", faces=[kit.face_quad], forward=(0, -1, 0))
    faces.setup_face(body, folder)
    characters.add_blob_shadow(arm, "Hips", radius=0.32)
    prop_tris = {}
    for pname, grip in default_props.items():
        ob = cast_build.make_prop(pname)
        cast.attach_prop(arm, ob, grip=grip)
        prop_tris[pname] = ob["tris"]
    arm["psx_character"] = name
    arm["psx_faces"] = folder
    arm["tris_body"] = kit.tri_count()
    if name == "worker":
        arm["psx_variants"] = json.dumps(cast_build.WORKER_VARIANTS)
    to_collection(name)
    common.save_blend(common.p("characters", f"{name}.blend"))
    return kit.tri_count(), prop_tris, len(kit.palette)


def main():
    ap = common.parser(__doc__.splitlines()[0])
    ap.add_argument("--only", default="", help="comma-separated character names (default: all)")
    ap.add_argument("--no-faces", action="store_true", help="keep the existing faces/ PNGs")
    ap.add_argument("--no-props", action="store_true", help="skip characters/cast_props.blend")
    args = common.parse(ap)
    names = [n.strip() for n in args.only.split(",") if n.strip()] or list(cast_build.RECIPES)
    bad = [n for n in names if n not in cast_build.RECIPES]
    if bad:
        raise SystemExit(f"unknown character(s) {bad}; known: {list(cast_build.RECIPES)}")
    if not args.no_faces:
        for folder, paths in cast_faces.write_faces(names).items():
            common.log(f"faces/{folder}: {', '.join(p.stem for p in paths)}")
    if not args.no_props:
        for name, t in build_props().items():
            common.log(f"prop {name:18s} {t:4d} tris")
    for name in names:
        tris, props, npal = build_character(name)
        extra = ", ".join(f"{k} {v}" for k, v in props.items())
        common.log(f"{name:8s} body {tris:4d} tris (palette {npal}/64)" + (f"; props: {extra}" if extra else ""))


main()
