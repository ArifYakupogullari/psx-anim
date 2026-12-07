"""Footstep cues for the sound mix: step every frame of every shot and note each moment a foot
lands, what it lands on, and where it is in the picture.

    scripts/tools/run_blender.sh scenes/site.blend scripts/tools/foot_contacts.py -- [--shots 2.1,4.3]
                                [--out audio/cues/footsteps.json]

Same set-up as the render (staging + grounding) and the same floor rays as scripts/tools/anim_check.py.
A foot lands when its sole drops from more than 5 cm above the floor to less than 2.5 cm, at least
12 frames and 15 cm of travel after that foot's last landing (idle sway and heel-toe rolls are not steps). Per
step: shot, frame, character, foot, the object under it (the mixer picks the step sound from the
name), its distance to the camera, its screen scale (frame widths per metre: how big the
character looks, so the mixer can make close-ups louder than long-lens wides) and its horizontal place in frame (-1 left .. 1 right) for
panning. Steps outside the camera's view are kept, flagged in_view false.
Also kind "thud": the hips fall faster than 1 m/s and stop less than 60 cm over the floor (a fall,
a slump onto a seat), with the fall speed.
"""
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "lib"))
sys.path.insert(0, str(ROOT / "scripts" / "film"))
sys.path.insert(0, str(ROOT / "scripts" / "tools"))
import bpy  # noqa: E402
from bpy_extras.object_utils import world_to_camera_view  # noqa: E402
from mathutils import Vector  # noqa: E402

import common  # noqa: E402
from anim_check import _hide_for_rays  # noqa: E402

FOOT = {"L": ("LeftFoot", "LeftToeBase"), "R": ("RightFoot", "RightToeBase")}
UP, DOWN = 0.05, 0.025
TRAVEL, GAP_FRAMES = 0.15, 12        # a new step: the foot moved 15 cm since its last landing, 12+ frames ago


def _scale(cam, dist):
    """Frame widths per metre at this distance: how big things look (ortho: fixed)."""
    if cam.data.type == "ORTHO":
        return 1.0 / cam.data.ortho_scale
    return cam.data.lens / cam.data.sensor_width / max(dist, 0.1)


def contacts(sh):
    sc = sh.scene
    chars = dict(sh.chars)
    if not chars:
        return []
    _hide_for_rays(sh)
    sole = {}
    for name, arm in chars.items():
        zs = []
        for b in arm.data.bones:
            if b.name in FOOT["L"] + FOOT["R"]:
                zs += [b.head_local.z, b.tail_local.z]
        sole[name] = max(0.0, min(zs))
    lifted = {(n, s): False for n in chars for s in FOOT}
    hips_prev = {}
    last = {}                          # (char, foot) -> (frame, position) of its last landing
    out = []
    for f in range(1, sh.N + 1):
        sc.frame_set(f)
        for cb in sh.callbacks:
            try:
                cb(f)
            except Exception:  # noqa: BLE001
                pass
        dg = bpy.context.evaluated_depsgraph_get()
        cam = sc.camera
        for name, arm in chars.items():
            # body impact: hips falling fast, then stopping, low over the floor (a fall or a slump)
            hp = arm.matrix_world @ arm.pose.bones["Hips"].head
            hit, loc, *_ = sc.ray_cast(dg, hp, Vector((0, 0, -1)), distance=8.0)
            h = hp.z - loc.z if hit else None
            vz = (hp.z - hips_prev[name][0]) * 30 if name in hips_prev else 0.0
            if name in hips_prev and h is not None and h < 0.6 and hips_prev[name][1] < -1.0 and vz > -0.3:
                v = world_to_camera_view(sc, cam, hp)
                dist = (hp - cam.matrix_world.translation).length
                out.append(dict(shot=sh.id, frame=f, char=name, kind="thud", surface="", speed=round(-hips_prev[name][1], 2),
                                dist=round(dist, 2), scale=round(_scale(cam, dist), 4),
                                pan=round(max(-1.0, min(1.0, (v.x - 0.5) * 2)), 2),
                                in_view=0 <= v.x <= 1 and 0 <= v.y <= 1 and v.z > 0))
            hips_prev[name] = (hp.z, vz)
            for side, bones in FOOT.items():
                best = None
                for bn in bones:
                    pb = arm.pose.bones.get(bn)
                    if not pb:
                        continue
                    for p in (arm.matrix_world @ pb.head, arm.matrix_world @ pb.tail):
                        hit, loc, _n, _i, ob, _m = sc.ray_cast(dg, p + Vector((0, 0, 0.25)), Vector((0, 0, -1)), distance=8.0)
                        if not hit:
                            continue
                        gap = (p.z - sole[name]) - loc.z
                        if best is None or gap < best[0]:
                            best = (gap, p.copy(), ob.name if ob else "")
                if best is None:
                    continue
                gap, p, obname = best
                key = (name, side)
                if gap > UP:
                    lifted[key] = True
                elif gap < DOWN and lifted[key]:
                    lifted[key] = False
                    lf = last.get(key)
                    if lf and (f - lf[0] < GAP_FRAMES or (p.xy - lf[1].xy).length < TRAVEL):
                        continue
                    last[key] = (f, p.copy())
                    v = world_to_camera_view(sc, cam, p)
                    in_view = 0 <= v.x <= 1 and 0 <= v.y <= 1 and v.z > 0
                    dist = (p - cam.matrix_world.translation).length
                    scale = _scale(cam, dist)
                    out.append(dict(shot=sh.id, frame=f, char=name, kind="step", foot=side, surface=obname,
                                    dist=round(dist, 2), scale=round(scale, 4),
                                    pan=round(max(-1.0, min(1.0, (v.x - 0.5) * 2)), 2), in_view=in_view))
    return out


def main():
    ap = common.parser(__doc__.splitlines()[0])
    ap.add_argument("--shots", default="")
    ap.add_argument("--out", default="audio/cues/footsteps.json")
    a = common.parse(ap)
    import shot
    import staging
    want = [s.strip() for s in a.shots.split(",") if s.strip()]
    out = common.p(a.out)
    steps = json.loads(out.read_text()) if (want and out.exists()) else {}
    for spec in shot.load_shots():
        if spec.get("cam") == "card" or (want and spec["id"] not in want):
            continue
        bpy.ops.wm.open_mainfile(filepath=str(shot.SITE))
        sh = shot.Shot(spec)
        sh.setup()
        fn = getattr(staging, "s_" + spec["id"].replace(".", "_"), None)
        if fn:
            fn(sh)
            sh.ground_all()
        steps[spec["id"]] = contacts(sh)
        surf = sorted({s["surface"] for s in steps[spec["id"]]})
        print(f"STEPS {spec['id']:>5} {len(steps[spec['id']]):3d}  {', '.join(surf)[:120]}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(steps, indent=1))
    common.log(f"footsteps -> {out}")


if __name__ == "__main__":
    main()
