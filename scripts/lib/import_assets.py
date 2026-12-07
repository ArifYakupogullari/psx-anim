"""Import downloaded asset packs into normalised .blend libraries.

    scripts/tools/run_blender.sh - scripts/lib/import_assets.py -- [--pack NAME] [--force]

For every pack in assets/_incoming/ (a .zip, or a folder you extracted):
  1. extract the zip into its own folder (paths are checked, nothing is run),
  2. import every FBX / GLB / GLTF / OBJ / .blend in it, one collection per file,
  3. normalise scale to metres, apply rotation + scale,
  4. pack textures and save assets/library/<pack>.blend (collections marked as assets),
  5. render assets/library/<pack>_contact.png (labelled thumbnail grid with sizes),
  6. add a row to assets/LICENSES.md with what the pack's licence/readme files say
     (anything not found is written as ASK).

Per-pack overrides: assets/_incoming/<pack>.json, e.g.
    {"scale": 0.01, "forward_axis": "NEGATIVE_Z", "ground": true,
     "skip": ["Demo_Scene.fbx"], "target_height": {"Worker": 1.78}}
"scale" multiplies everything (default: auto: x0.01 if a file comes in > 100 m);
"target_height" rescales one collection to a height in metres; "ground" moves
each collection so its lowest point sits on z = 0.
"""
from __future__ import annotations

import json
import math
import pathlib
import re
import sys
import zipfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import bpy  # noqa: E402
from mathutils import Euler, Matrix, Vector  # noqa: E402

import common  # noqa: E402

INCOMING = common.p("assets", "_incoming")
LIBRARY = common.p("assets", "library")
LICENSES = common.p("assets", "LICENSES.md")
MODEL_EXT = {".fbx", ".glb", ".gltf", ".obj", ".blend"}
DOC_RE = re.compile(r"(licen[cs]e|readme|credits?|attribution|copying|terms)", re.I)


# ----------------------------------------------------------------------------
# Extraction
# ----------------------------------------------------------------------------

def safe_extract(zpath: pathlib.Path, dest: pathlib.Path):
    dest.mkdir(parents=True, exist_ok=False)
    with zipfile.ZipFile(zpath) as z:
        for info in z.infolist():
            name = info.filename
            if name.startswith("__MACOSX/") or name.endswith("/.DS_Store"):
                continue
            target = (dest / name).resolve()
            if not target.is_relative_to(dest.resolve()):
                raise RuntimeError(f"{zpath.name}: unsafe path in zip: {name}")
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, open(target, "wb") as dst:
                dst.write(src.read())
    common.log("extracted", zpath.name, "->", dest.relative_to(common.ROOT))


def discover_packs(only=None):
    packs = {}
    for z in sorted(INCOMING.glob("*.zip")):
        d = INCOMING / z.stem
        if not d.exists():
            safe_extract(z, d)
        packs[z.stem] = d
    for d in sorted(INCOMING.iterdir()):
        if d.is_dir() and not d.name.startswith((".", "_")):
            packs.setdefault(d.name, d)
    if only:
        packs = {k: v for k, v in packs.items() if k == only}
        if not packs:
            raise SystemExit(f"pack {only!r} not found in {INCOMING}")
    return packs


# ----------------------------------------------------------------------------
# Import
# ----------------------------------------------------------------------------

def import_file(path: pathlib.Path, cfg: dict):
    """Import one file into the scene; return the new top-level objects."""
    before = set(bpy.data.objects)
    ext = path.suffix.lower()
    if ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=str(path), use_anim=True,
                                 automatic_bone_orientation=cfg.get("fbx_auto_bones", False),
                                 ignore_leaf_bones=True)
    elif ext in {".glb", ".gltf"}:
        bpy.ops.import_scene.gltf(filepath=str(path))
    elif ext == ".obj":
        kw = {}
        if "forward_axis" in cfg:
            kw["forward_axis"] = cfg["forward_axis"]
        if "up_axis" in cfg:
            kw["up_axis"] = cfg["up_axis"]
        bpy.ops.wm.obj_import(filepath=str(path), **kw)
    elif ext == ".blend":
        # Append data only. Scripts inside the file are never executed (-Y).
        with bpy.data.libraries.load(str(path), link=False) as (src, dst):
            dst.objects = [n for n in src.objects]
        for ob in dst.objects:
            if ob is not None and ob.type != "CAMERA" and ob.type != "LIGHT":
                bpy.context.scene.collection.objects.link(ob)
    new = [o for o in bpy.data.objects if o not in before]
    return new


def world_bbox(objs):
    pts = []
    dg = bpy.context.evaluated_depsgraph_get()
    for o in objs:
        if o.type not in {"MESH", "CURVE", "SURFACE", "META", "FONT"}:
            continue
        oe = o.evaluated_get(dg)
        pts += [oe.matrix_world @ Vector(c) for c in oe.bound_box]
    if not pts:
        return None
    mn = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    mx = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    return mn, mx


def apply_transforms(objs):
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        if o.name in bpy.context.view_layer.objects:
            o.select_set(True)
    sel = [o for o in objs if o.select_get()]
    if not sel:
        return
    bpy.context.view_layer.objects.active = sel[0]
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True, isolate_users=True)


def normalise(col, objs, cfg, report):
    roots = [o for o in objs if o.parent is None]
    bb = world_bbox(objs)
    if bb is None:
        report.append(f"{col.name}: no geometry")
        return
    size = bb[1] - bb[0]
    scale = cfg.get("scale")
    why = "config"
    if scale is None:
        scale, why = (0.01, "auto: >25 m, assumed cm") if max(size) > 25 else (1.0, "auto")
    th = cfg.get("target_height", {}).get(col.name)
    if th:
        scale, why = th / max(size.z, 1e-9), f"target height {th} m"
    if abs(scale - 1.0) > 1e-9:
        for r in roots:
            r.matrix_world = Matrix.Scale(scale, 4) @ r.matrix_world
    bpy.context.view_layer.update()
    acts = [o for o in objs if o.animation_data and o.animation_data.action]
    apply_transforms(objs)
    if cfg.get("ground"):
        bb = world_bbox(objs)
        for r in roots:
            r.location.z -= bb[0].z
    bb = world_bbox(objs)
    size = bb[1] - bb[0]
    col["size_m"] = [round(v, 3) for v in size]
    col["scale_applied"] = scale
    note = f"{col.name}: x{scale:g} ({why}) -> {size.x:.2f} x {size.y:.2f} x {size.z:.2f} m"
    if max(size) > 10 or max(size) < 0.05:
        note += "  [CHECK size: set \"scale\"/\"target_height\" in the pack .json if wrong]"
    if acts and abs(scale - 1.0) > 1e-9:
        note += "  [WARNING: has animation; location keys were not rescaled]"
    report.append(note)


def import_pack(name, folder: pathlib.Path, force=False):
    out = LIBRARY / f"{name}.blend"
    if out.exists() and not force:
        common.log("skip", name, "(library exists; --force to redo)")
        return None
    cfg_path = INCOMING / f"{name}.json"
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    common.reset_scene()
    report = []
    files = sorted(f for f in folder.rglob("*") if f.suffix.lower() in MODEL_EXT
                   and "__MACOSX" not in f.parts and f.name not in cfg.get("skip", []))
    # Prefer one format when a pack ships the same model several times
    by_stem = {}
    pref = {".blend": 0, ".glb": 1, ".gltf": 2, ".fbx": 3, ".obj": 4}
    for f in files:
        k = (f.parent, f.stem.lower())
        if k not in by_stem or pref[f.suffix.lower()] < pref[by_stem[k].suffix.lower()]:
            by_stem[k] = f
    files = sorted(by_stem.values())
    if not files:
        common.log("no model files in", folder)
        return None
    for f in files:
        try:
            objs = import_file(f, cfg)
        except Exception as e:   # keep going; report it
            report.append(f"{f.name}: IMPORT FAILED: {e}")
            continue
        col = bpy.data.collections.new(f.stem)
        bpy.context.scene.collection.children.link(col)
        for o in objs:
            for c in list(o.users_collection):
                c.objects.unlink(o)
            col.objects.link(o)
        col["source_file"] = str(f.relative_to(INCOMING))
        normalise(col, objs, cfg, report)
        col.asset_mark()
    try:
        bpy.ops.file.pack_all()
    except RuntimeError as e:
        report.append(f"pack textures: {e}")
    missing = [i.name for i in bpy.data.images if i.source == "FILE" and not i.packed_file]
    if missing:
        report.append(f"missing textures: {', '.join(missing[:12])}")
    common.save_blend(out)
    contact_sheet(name, LIBRARY / f"{name}_contact.png")
    update_licenses(name, folder)
    rep = LIBRARY / f"{name}_import.txt"
    rep.write_text("\n".join(report) + "\n")
    common.log(f"--- {name}\n" + "\n".join(report))
    return out


# ----------------------------------------------------------------------------
# Contact sheet
# ----------------------------------------------------------------------------

def contact_sheet(name, out: pathlib.Path, cell_px=220):
    cols_ = [c for c in bpy.data.collections if c.get("size_m") is not None]
    if not cols_:
        return
    scene = bpy.data.scenes.new("ContactSheet")
    n = len(cols_)
    ncol = max(1, math.ceil(math.sqrt(n * 1.6)))
    nrow = math.ceil(n / ncol)
    cw, ch = 1.2, 1.45
    # front ortho camera looks along +Y; turn each asset to a 3/4 view from above
    view_rot = Matrix.Rotation(math.radians(25), 4, "X") @ Matrix.Rotation(math.radians(30), 4, "Z")
    for i, col in enumerate(cols_):
        objs = [o for o in col.all_objects]
        bb = world_bbox(objs)
        if bb is None:
            continue
        centre = (bb[0] + bb[1]) / 2
        size = (bb[1] - bb[0]).length   # diagonal: fits whatever the rotation
        col.instance_offset = centre
        inst = bpy.data.objects.new(f"inst_{col.name}", None)
        inst.instance_type = "COLLECTION"
        inst.instance_collection = col
        r, c = divmod(i, ncol)
        cell = Vector((c * cw, 0, -r * ch))
        inst.matrix_world = Matrix.Translation(cell) @ view_rot @ Matrix.Scale(1.0 / max(size, 1e-6), 4)
        scene.collection.objects.link(inst)
        sz = col["size_m"]
        txt = bpy.data.curves.new(f"lbl_{col.name}", "FONT")
        txt.body = f"{col.name[:26]}\n{sz[0]:.2f} x {sz[1]:.2f} x {sz[2]:.2f} m"
        txt.size = 0.075
        txt.align_x = "CENTER"
        lbl = bpy.data.objects.new(f"lbl_{col.name}", txt)
        lbl.location = cell + Vector((0, -0.5, -0.58))
        lbl.rotation_euler = (math.radians(90), 0, 0)
        scene.collection.objects.link(lbl)
    cam_d = bpy.data.cameras.new("cs_cam")
    cam_d.type = "ORTHO"
    cam = bpy.data.objects.new("cs_cam", cam_d)
    cam.location = ((ncol - 1) * cw / 2, -10, -(nrow - 1) * ch / 2 - 0.05)
    cam.rotation_euler = (math.radians(90), 0, 0)
    scene.collection.objects.link(cam)
    scene.camera = cam
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.display.shading.light = "STUDIO"
    scene.display.shading.color_type = "TEXTURE"
    scene.display.shading.show_object_outline = True
    scene.render.resolution_x = ncol * cell_px
    scene.render.resolution_y = int(nrow * cell_px * ch / cw)
    cam_d.sensor_fit = "AUTO"
    cam_d.ortho_scale = max(ncol * cw, nrow * ch * scene.render.resolution_x / scene.render.resolution_y) * 1.02
    scene.render.filepath = str(out)
    scene.render.image_settings.file_format = "PNG"
    bpy.ops.render.render(write_still=True, scene=scene.name)
    bpy.data.scenes.remove(scene)
    common.log("contact sheet", out.relative_to(common.ROOT))


# ----------------------------------------------------------------------------
# LICENSES.md
# ----------------------------------------------------------------------------

HEADER = """# Asset licences

One row per asset pack. `import_assets.py` adds a row when it imports a pack,
filled from the pack's own licence/readme files; anything it could not read
says **ASK**. Check every auto row against the source page before release.

| Pack | Author | URL | Licence | Notes |
|---|---|---|---|---|
"""

LICENCE_PATTERNS = [
    (r"\bCC0\b|creative ?commons zero|public domain dedication", "CC0 1.0"),
    (r"CC[- ]BY[- ]NC[- ]SA|attribution-noncommercial-sharealike", "CC BY-NC-SA (non-commercial!)"),
    (r"CC[- ]BY[- ]NC|attribution-noncommercial", "CC BY-NC (non-commercial!)"),
    (r"CC[- ]BY[- ]SA|attribution-sharealike", "CC BY-SA"),
    (r"CC[- ]BY\b|creative commons attribution", "CC BY"),
    (r"\bMIT License\b", "MIT"),
    (r"royalty[- ]free", "Royalty-free (read terms)"),
    (r"personal use only|non-?commercial use", "Personal / non-commercial only (!)"),
]


def read_docs(folder: pathlib.Path):
    texts = []
    for f in folder.rglob("*"):
        if f.is_file() and DOC_RE.search(f.name) and f.suffix.lower() in {".txt", ".md", ".html", ".htm", ""}:
            try:
                texts.append((f.name, f.read_text(errors="replace")[:20000]))
            except OSError:
                pass
    return texts


def update_licenses(name, folder):
    if not LICENSES.exists():
        LICENSES.write_text(HEADER)
    content = LICENSES.read_text()
    if re.search(rf"^\| {re.escape(name)} \|", content, re.M):
        return   # never overwrite a row you may have edited
    docs = read_docs(folder)
    blob = "\n".join(t for _, t in docs)
    lic = next((label for pat, label in LICENCE_PATTERNS if re.search(pat, blob, re.I)), "ASK")
    url = re.search(r"https?://[^\s)\]>\"']+", blob)
    author = re.search(r"(?:author|created by|made by|copyright(?: \(c\))?(?: \d{4})?|\bby)[:\s]+([^\n\r,]{2,60})", blob, re.I)
    notes = f"auto from {', '.join(n for n, _ in docs)}" if docs else "no licence file in pack"
    row = f"| {name} | {author.group(1).strip() if author else 'ASK'} | {url.group(0) if url else 'ASK'} | {lic} | {notes} |\n"
    LICENSES.write_text(content.rstrip("\n") + "\n" + row)
    common.log("LICENSES.md +", row.strip())


def main():
    ap = common.parser(__doc__)
    ap.add_argument("--pack", help="only this pack (folder/zip name without .zip)")
    ap.add_argument("--force", action="store_true", help="re-import even if the library exists")
    args = common.parse(ap)
    LIBRARY.mkdir(parents=True, exist_ok=True)
    if not LICENSES.exists():
        LICENSES.write_text(HEADER)
    packs = discover_packs(args.pack)
    if not packs:
        common.log("nothing in", INCOMING)
    for name, folder in packs.items():
        import_pack(name, folder, args.force)


if __name__ == "__main__":
    main()
