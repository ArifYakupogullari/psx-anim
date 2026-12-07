"""Build the custom props (Spot, drone, bee, takt train, CONTRACT stamp) -> library/props.blend.

    scripts/tools/run_blender.sh - scripts/build/build_props.py [-- --out library/props.blend]

One collection per prop (PROP_<Name>), laid out in a row along +X so the file
is readable when opened; each collection's instance offset is its root's
location, so collection instances and props.append_prop() land on the root.
Root objects (and the collections) are asset-marked. No PSX look is applied
here: scenes call psx.apply() on whatever they append.
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "lib"))
import bpy  # noqa: E402

import common  # noqa: E402
import kit  # noqa: E402
import props  # noqa: E402

ORDER = [  # name, x position in the library file, asset description
    ("Spot", 0.0, "Generic yellow quadruped robot, rigged (armature 'Spot'), headlamp + LiDAR puck"),
    ("Drone", 2.0, "Small quadcopter, 4 rotor children spun by driver (root['spin']), red/green nav lamps"),
    ("Bee", 3.0, "Chunky low-poly bee, 0.12 m, wings flap by driver (root['flap'], root['flap_rate'])"),
    ("TaktTrain", 5.0, "Toy loco + FORMWORK / MEP / DRYWALL / PAINT wagons (separate objects)"),
    ("ContractStamp", 8.0, "Door-sized rubber stamp (mirrored CONTRACT face) + flat red ContractDecal plane"),
]


def main():
    ap = common.parser(__doc__)
    ap.add_argument("--out", default=props.LIBRARY)
    args = common.parse(ap)
    common.reset_scene()
    sc = bpy.context.scene
    sc.unit_settings.system = "METRIC"
    rows = []
    for name, x, desc in ORDER:
        col = kit.collection(f"PROP_{name}")
        root = props.build(name, col=col)
        for ob in col.objects:
            if ob.parent is None:
                ob.location.x += x
        col.instance_offset = root.location.copy()
        for ob in [o for o in col.objects if o.parent is None]:
            ob.asset_mark()
            ob.asset_data.description = desc if ob is root else f"Part of {name}"
            for tag in ("psx", "prop", "hybrid-to-hive"):
                ob.asset_data.tags.new(tag, skip_if_exists=True)
        col.asset_mark()
        col.asset_data.description = desc
        n_tris = props.prop_tris(root)
        extra = [o for o in col.objects if o.parent is None and o is not root]
        n_extra = sum(props.prop_tris(o) for o in extra)
        root["tris"] = n_tris
        bad = sum(o.get("normals_bad", 0) for o in col.objects)
        rows.append((name, n_tris, n_extra, len(col.objects), bad, root.get("size_m", "")))
    for name, n, ne, nobj, bad, size in rows:
        extra = f" (+{ne} decal)" if ne else ""
        common.log(f"{name:14s} {n:5d} tris{extra}  {nobj:2d} objects  inward normals {bad}  {size}")
    common.save_blend(common.p(args.out))


main()
