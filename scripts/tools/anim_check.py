"""Find animation problems in the film's shots without rendering: step every frame of every shot
and measure each cast member against the set.

    scripts/tools/run_blender.sh scenes/site.blend scripts/tools/anim_check.py -- [--shots 2.7,8.6] [--step 1]
                                [--out renders/film/anim_check.json]

Per character and frame:
  floor   ray cast straight down under each foot joint against the set (cast meshes, props and
          per-shot effects hidden). The lowest foot joint minus its standing height above the sole
          is the sole height.
          below  sole under the floor by more than 3 cm  (feet through the floor)
          hover  both feet more than 12 cm above the floor for 6+ frames, outside a jump
  jump    hips moving more than 0.35 m in one frame (a teleport / pop)
  spin    hips turning more than 25 degrees in one frame
  bump    two characters' hips closer than 0.45 m (walking into each other)
Writes a JSON report and prints one line per problem (worst frame first). Card shots are skipped.
"""
import json
import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "lib"))
sys.path.insert(0, str(ROOT / "scripts" / "film"))
import bpy  # noqa: E402
from mathutils import Vector  # noqa: E402

import common  # noqa: E402

FEET = ("LeftFoot", "RightFoot", "LeftToeBase", "RightToeBase")
EFFECTS = ("HIVE_", "HEXSEG", "LIDAR_band", "W204_outline", "HOLOGRAM", "SUNBEAM", "NIGHT_key", "S3_truck_")


def _joints(arm):
    out = {}
    for b in FEET:
        pb = arm.pose.bones.get(b)
        if pb:
            out[b] = arm.matrix_world @ pb.head
            out[b + ".tail"] = arm.matrix_world @ pb.tail
    return out


def _yaw(arm):
    m = arm.matrix_world @ arm.pose.bones["Hips"].matrix
    side = m.to_3x3() @ Vector((1, 0, 0))
    return math.atan2(side.y, side.x)


def _hide_for_rays(sh):
    hidden = []
    for arm in sh.chars.values():
        cols = arm.users_collection
        obs = set(arm.children_recursive)
        for c in cols:
            if c is not bpy.context.scene.collection:
                obs |= set(c.all_objects)
        for o in obs:
            if o.type != "ARMATURE":
                hidden.append(o)
    for o in bpy.data.objects:
        if o.name.startswith(EFFECTS) or o.name.startswith(("Bee", "Spot", "Drone", "TaktTrain", "ContractStamp", "ContractDecal")):
            hidden.append(o)
    for o in hidden:
        o.hide_viewport = True
    return hidden


def check_shot(sh, step=1):
    sc = sh.scene
    chars = dict(sh.chars)
    if not chars:
        return []
    _hide_for_rays(sh)
    # standing height of the lowest foot joint above the sole: from the cast's rest pose
    sole = {}
    for name, arm in chars.items():
        rest = [(arm.matrix_world.inverted() @ (arm.matrix_world @ b.head_local)).z for b in arm.data.bones if b.name in FEET]
        tails = [(b.tail_local).z for b in arm.data.bones if b.name in FEET]
        sole[name] = max(0.0, min(rest + tails))
    rows = {n: [] for n in chars}
    for f in range(1, sh.N + 1, step):
        sc.frame_set(f)
        for cb in sh.callbacks:
            try:
                cb(f)
            except Exception:  # noqa: BLE001
                pass
        dg = bpy.context.evaluated_depsgraph_get()
        for name, arm in chars.items():
            js = _joints(arm)
            lows = []
            for key, p in js.items():
                hit, loc, *_ = sc.ray_cast(dg, p + Vector((0, 0, 0.25)), Vector((0, 0, -1)), distance=8.0)
                floor = loc.z if hit else None
                lows.append((p.z - sole[name], floor, key))
            hips = arm.matrix_world @ arm.pose.bones["Hips"].head
            rows[name].append(dict(f=f, hips=tuple(hips), yaw=_yaw(arm), rigz=arm.matrix_world.translation.z,
                                   feet=[(round(z, 4), None if fl is None else round(fl, 4), k) for z, fl, k in lows]))
    problems = []
    for name, rs in rows.items():
        # below the floor: worst frame
        worst = max(((max((fl - z) for z, fl, _ in r["feet"] if fl is not None), r["f"]) for r in rs
                     if any(fl is not None for _, fl, _ in r["feet"])), default=(0, 0))
        if worst[0] > 0.03:
            problems.append(dict(char=name, kind="below", amount_cm=round(worst[0] * 100, 1), frame=worst[1]))
        # hover outside rig-z animation (jumps)
        run, best = [], []
        for i, r in enumerate(rs):
            gaps = [z - fl for z, fl, _ in r["feet"] if fl is not None]
            jumping = i > 0 and abs(r["rigz"] - rs[i - 1]["rigz"]) > 1e-4
            if gaps and min(gaps) > 0.12 and not jumping:
                run.append((r["f"], min(gaps)))
            else:
                if len(run) > len(best):
                    best = run
                run = []
        if len(run) > len(best):
            best = run
        if len(best) * step >= 6:
            problems.append(dict(char=name, kind="hover", amount_cm=round(max(g for _, g in best) * 100, 1),
                                 frame=best[0][0], frames=f"{best[0][0]}-{best[-1][0]}"))
        # pops and spins
        for i in range(1, len(rs)):
            a, b = Vector(rs[i - 1]["hips"]), Vector(rs[i]["hips"])
            jumping = abs(rs[i]["rigz"] - rs[i - 1]["rigz"]) > 1e-4
            dist = (b - a).length / step
            if dist > 0.35 and not jumping:
                problems.append(dict(char=name, kind="jump", amount_cm=round(dist * 100, 1), frame=rs[i]["f"]))
            dy = abs((rs[i]["yaw"] - rs[i - 1]["yaw"] + math.pi) % (2 * math.pi) - math.pi) / step
            if math.degrees(dy) > 25:
                problems.append(dict(char=name, kind="spin", amount_deg=round(math.degrees(dy), 1), frame=rs[i]["f"]))
    names = list(rows)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            ra, rb = rows[names[i]], rows[names[j]]
            close = [(Vector(a["hips"]).xy - Vector(b["hips"]).xy).length for a, b in zip(ra, rb)]
            k = min(range(len(close)), key=close.__getitem__)
            if close[k] < 0.45:
                problems.append(dict(char=f"{names[i]}+{names[j]}", kind="bump", amount_cm=round(close[k] * 100, 1),
                                     frame=ra[k]["f"]))
    return problems


def main():
    ap = common.parser(__doc__.splitlines()[0])
    ap.add_argument("--shots", default="")
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--out", default="renders/film/anim_check.json")
    a = common.parse(ap)
    import shot
    import staging
    shots = shot.load_shots()
    want = [s.strip() for s in a.shots.split(",") if s.strip()]
    report = {}
    for spec in shots:
        if spec.get("cam") == "card" or (want and spec["id"] not in want):
            continue
        bpy.ops.wm.open_mainfile(filepath=str(shot.SITE))
        sh = shot.Shot(spec)
        sh.setup()
        fn = getattr(staging, "s_" + spec["id"].replace(".", "_"), None)
        if fn:
            fn(sh)
            sh.ground_all()                 # same as shot.py renders it
        probs = check_shot(sh, a.step)
        report[spec["id"]] = probs
        for p in probs:
            amt = p.get("amount_cm", p.get("amount_deg"))
            unit = "cm" if "amount_cm" in p else "deg"
            print(f"CHECK {spec['id']:>5} {p['char']:<16} {p['kind']:<6} {amt:>6} {unit}  f{p['frame']} {p.get('frames', '')}")
        if not probs:
            print(f"CHECK {spec['id']:>5} ok ({len(sh.chars)} cast)")
    out = common.p(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    common.log(f"animation check -> {out}")


if __name__ == "__main__":
    main()
