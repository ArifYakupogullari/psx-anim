"""Retarget Kimodo motions (SOMA 77 joints, Y up) onto a Blender rig (Z up).

    scripts/tools/run_blender.sh characters/testguy.blend scripts/lib/retarget.py -- \
        --run motions/raw/<run>            # every *.npz in a pulled run
        [--npz path.npz ...] [--map auto|soma|mixamo|file.json] [--no-anchor] [--no-ground]
        [--no-floor-ik] [--out-dir motions/retargeted]

Writes motions/retargeted/<motion>__<character>.blend (one Action, fake user)
plus <motion>__<character>.json with the foot-slide, grounding and floor-IK checks.

Method: global rotation transfer (written for this project; the approach is the
textbook one, also used by the GPL kimodo_motion add-on, whose code was read
but not copied). Kimodo's global rotations are deltas from its T-pose (identity
at rest), so for each mapped bone b with Kimodo joint j:

    world_rot_b(t) = K · G_j(t) · K⁻¹ · D_b · rest_rot_b

K converts Kimodo's Y-up frame into the armature's space (+90° about X, then
the inverse of the armature object's rotation). D_b turns the target bone's
rest direction onto SOMA's T-pose direction (identity for a T-pose rig, a fix
for A-pose rigs; twist is not corrected). Only the hips get translation,
scaled by target/source hip height; every other bone keeps its rest offsets,
so limbs never stretch. Skipped joints (e.g. Mixamo has no Neck2) are fine:
each bone gets its own global rotation, not a chain of local ones.

Grounding (on unless --no-ground), measured on the character's own skinned
mesh so it works whatever the sole-to-ankle distance of the model is:
1. ground offset: one constant height shift so the soles sit on z = 0 while
   Kimodo marks a foot in contact and the body is upright (Kimodo's standing
   feet are ~1 cm above its T-pose heights, and every model's boots differ);
2. floor clamp: wherever pelvis/spine/neck/head geometry would go below the
   floor (lying, sitting), the hips are lifted by that amount, smoothed over
   +-2 frames. Arms and legs are not clamped here (lifting the body for a hand
   that dips through the floor would make it pop): see floor IK.

Floor IK (on unless --no-floor-ik), after grounding: wherever an arm (upper
arm, forearm, hand) or a leg (thigh, shin, foot) would go more than 5 mm below
z = 0, that limb is bent so its mesh rests 3 mm above the floor: exact
two-bone IK (law of cosines, pole = the original elbow/knee) on shoulder/hip
-> elbow/knee -> wrist/ankle with the wrist/ankle raised as needed; if the
elbow/knee would still be under the floor, FABRIK with height floors tilts
the upper bone up just enough instead. The root joint stays put, the hand/foot
keeps its orientation, the rest of the body is untouched. The needed
elbow/knee and wrist/ankle raises are eased in/out over +-3 frames (running
max + box blur, so never less than needed) and baked into the same action as
global-rotation overrides of the upper and lower limb bones.

Kimodo's foot_contacts has 6 columns [L heel, L toe, L toe end, R heel, R toe,
R toe end] (older files: 4, [L heel, L toe, R heel, R toe]); heel contact is
checked on the Foot joint, toe contact on ToeBase.
"""
from __future__ import annotations

import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import bpy  # noqa: E402
import numpy as np  # noqa: E402
from mathutils import Matrix, Quaternion, Vector  # noqa: E402

import common  # noqa: E402
import soma  # noqa: E402

MAPS_DIR = common.LIB / "retarget_maps"
# Kimodo Y-up -> Blender Z-up: (x, y, z) -> (x, -z, y)
C = Matrix(((1, 0, 0), (0, 0, -1), (0, 1, 0)))
# SOMA joint whose position defines each body joint's rest direction
DIR_CHILD = {
    "Hips": "Spine1", "Spine1": "Spine2", "Spine2": "Chest", "Chest": "Neck1", "Neck1": "Neck2",
    "Neck2": "Head", "Head": "HeadEnd",
    "LeftShoulder": "LeftArm", "LeftArm": "LeftForeArm", "LeftForeArm": "LeftHand", "LeftHand": "LeftHandMiddle1",
    "RightShoulder": "RightArm", "RightArm": "RightForeArm", "RightForeArm": "RightHand", "RightHand": "RightHandMiddle1",
    "LeftLeg": "LeftShin", "LeftShin": "LeftFoot", "LeftFoot": "LeftToeBase", "LeftToeBase": "LeftToeEnd",
    "RightLeg": "RightShin", "RightShin": "RightFoot", "RightFoot": "RightToeBase", "RightToeBase": "RightToeEnd",
}


# ----------------------------------------------------------------------------
# Inputs
# ----------------------------------------------------------------------------

def load_motion(path):
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    names = [str(n) for n in d["joint_names"]] if "joint_names" in d else soma.NAMES
    if d["global_rot_mats"].ndim == 5:          # batched file: take sample 0
        d = {k: (v[0] if hasattr(v, "ndim") and v.ndim > 0 and v.shape[0] != len(names) else v) for k, v in d.items()}
    d["names"] = names
    d["fps_val"] = float(d["fps"]) if "fps" in d else soma.FPS
    return d


def load_map(arm, which="auto"):
    bones = set(arm.data.bones.keys())
    if which == "auto":
        if all(b in bones for b in soma.BODY):
            which = "soma"
        elif "mixamorig:Hips" in bones:
            which = "mixamo"
        else:
            raise SystemExit(f"{arm.name}: can't guess the bone mapping; pass --map file.json "
                             f"(SOMA joint -> bone). Bones: {sorted(bones)[:20]}...")
    path = pathlib.Path(which)
    if not path.suffix:
        path = MAPS_DIR / f"{which}.json"
    m = json.loads(path.read_text())
    m = {k: v for k, v in m.items() if not k.startswith("_") and v}
    missing = [v for v in m.values() if v not in bones]
    if missing:
        raise SystemExit(f"map {path.name}: bones not in {arm.name}: {missing}")
    return m, path.stem


# ----------------------------------------------------------------------------
# Core
# ----------------------------------------------------------------------------

def rest_directions(arm, bmap):
    """Per mapped bone: rest-direction correction D_b (armature space)."""
    inv = {v: k for k, v in bmap.items()}
    D = {}
    for j, bname in bmap.items():
        bone = arm.data.bones[bname]
        child_j = DIR_CHILD.get(j)
        if child_j is None:
            D[bname] = Matrix.Identity(3)
            continue
        src = Vector(soma.to_blender(soma.TPOSE_M[child_j])) - Vector(soma.to_blender(soma.TPOSE_M[j]))
        # target direction: towards the mapped child bone's head if there is one
        child_bone = bmap.get(child_j)
        if child_bone and child_bone in arm.data.bones:
            dst = arm.data.bones[child_bone].head_local - bone.head_local
        else:
            dst = bone.tail_local - bone.head_local
        if src.length < 1e-6 or dst.length < 1e-6:
            D[bname] = Matrix.Identity(3)
            continue
        D[bname] = dst.normalized().rotation_difference(src.normalized()).to_matrix()
    return D


def hierarchy(arm):
    out = []
    def walk(b):
        out.append(b)
        for c in b.children:
            walk(c)
    for b in arm.data.bones:
        if b.parent is None:
            walk(b)
    return out


def retarget(arm, motion, bmap, name, anchor=True, rest_align=True, lift=None, rot_override=None):
    """Key the action. lift: optional [T] world-Z offsets (m) added to the hips.
    rot_override: optional {bone: {frame index: armature-space 3x3 Matrix}}
    replacing the transferred global rotation of a mapped bone (floor IK)."""
    names = motion["names"]
    idx = {n: i for i, n in enumerate(names)}
    G = motion["global_rot_mats"].astype(np.float64)         # [T,J,3,3]
    P = motion["posed_joints"].astype(np.float64)            # [T,J,3]
    T = G.shape[0]
    A = arm.matrix_world.to_3x3().normalized()
    K = A.inverted() @ C
    Kn = np.array(K)
    Kin = np.array(K.inverted())
    D = rest_directions(arm, bmap) if rest_align else {b: Matrix.Identity(3) for b in bmap.values()}

    # hip height ratio
    root_j = "Hips"
    hips_bone = arm.data.bones[bmap[root_j]]
    if "neutral_joints" in motion:
        src_h = -float(np.min(motion["neutral_joints"][:, 1]))
    else:
        src_h = soma.TPOSE_M["Hips"][1] - min(p[1] for p in soma.TPOSE_M.values())
    hips_world = arm.matrix_world @ hips_bone.head_local
    tgt_h = hips_world.z - arm.matrix_world.translation.z
    scale = tgt_h / max(src_h, 1e-6)

    bones = hierarchy(arm)
    rest = {b.name: b.matrix_local.copy() for b in bones}
    rest_rot = {k: v.to_3x3().normalized() for k, v in rest.items()}
    inv_map = {v: k for k, v in bmap.items()}
    root_xy0 = P[0, idx[root_j]].copy()

    quats = {b.name: np.zeros((T, 4)) for b in bones}
    root_loc = np.zeros((T, 3))
    world_inv = arm.matrix_world.inverted()
    for t in range(T):
        M = {}
        for b in bones:
            par = b.parent
            ov = rot_override.get(b.name, {}).get(t) if rot_override else None
            if ov is not None:
                R = ov
            elif b.name in inv_map:
                j = idx[inv_map[b.name]]
                R = Matrix((Kn @ G[t, j] @ Kin).tolist()) @ D[b.name] @ rest_rot[b.name]
            else:   # unmapped: follow the parent rigidly
                R = (M[par.name].to_3x3() @ rest_rot[par.name].inverted() @ rest_rot[b.name]) if par else rest_rot[b.name]
            if par is None:
                if b.name == hips_bone.name:
                    p = P[t, idx[root_j]].copy()
                    if anchor:
                        p[0] -= root_xy0[0]
                        p[2] -= root_xy0[2]
                    w = arm.matrix_world.translation + C @ Vector(p * scale)
                    if anchor:
                        w += Vector((hips_world.x - arm.matrix_world.translation.x,
                                     hips_world.y - arm.matrix_world.translation.y, 0))
                    if lift is not None:
                        w.z += float(lift[t])
                    loc = world_inv @ w
                else:
                    loc = rest[b.name].translation
            else:
                loc = (M[par.name] @ rest[par.name].inverted() @ rest[b.name]).translation
            Mb = R.to_4x4()
            Mb.translation = loc
            M[b.name] = Mb
            # local basis (what F-curves store)
            if par is None:
                basis = rest[b.name].inverted() @ Mb
            else:
                basis = (rest[par.name].inverted() @ rest[b.name]).inverted() @ M[par.name].inverted() @ Mb
            q = basis.to_quaternion()
            quats[b.name][t] = (q.w, q.x, q.y, q.z)
            if b.name == hips_bone.name:
                root_loc[t] = basis.translation

    # hemisphere continuity
    for q in quats.values():
        for t in range(1, T):
            if np.dot(q[t], q[t - 1]) < 0:
                q[t] = -q[t]

    act = bpy.data.actions.get(name)
    if act:
        bpy.data.actions.remove(act)
    act = bpy.data.actions.new(name)
    arm.animation_data_create()
    arm.animation_data.action = act
    frames = np.arange(1, T + 1, dtype=np.float64)

    def write(path, i, values):
        fc = act.fcurve_ensure_for_datablock(arm, path, index=i, group_name=path.split('"')[1] if '"' in path else "")
        fc.keyframe_points.clear()
        fc.keyframe_points.add(T)
        co = np.empty(2 * T)
        co[0::2], co[1::2] = frames, values
        fc.keyframe_points.foreach_set("co", co)
        fc.keyframe_points.foreach_set("interpolation", [bpy.types.Keyframe.bl_rna.properties["interpolation"].enum_items["LINEAR"].value] * T)
        fc.update()

    for b in bones:
        pb = arm.pose.bones[b.name]
        pb.rotation_mode = "QUATERNION"
        if b.name not in inv_map and not np.any(np.abs(quats[b.name][:, 1:]) > 1e-6):
            continue   # unmapped bone that never moves
        for i in range(4):
            write(f'pose.bones["{b.name}"].rotation_quaternion', i, quats[b.name][:, i])
    for i in range(3):
        write(f'pose.bones["{hips_bone.name}"].location', i, root_loc[:, i])
    act["kimodo_fps"] = motion["fps_val"]
    act["hip_scale"] = scale
    act.use_fake_user = True
    bpy.context.scene.frame_start, bpy.context.scene.frame_end = 1, T
    bpy.context.scene.render.fps = int(round(motion["fps_val"]))
    return act, scale


# ----------------------------------------------------------------------------
# Checks
# ----------------------------------------------------------------------------

def contact_columns(motion):
    """{side: [(soma_joint, bool[T]), ...]} from Kimodo's foot_contacts."""
    if "foot_contacts" not in motion:
        return {}
    fc = np.asarray(motion["foot_contacts"]) > 0.5
    if fc.shape[1] == 6:       # L heel, L toe, L toe end, R heel, R toe, R toe end
        cols = {"Left": (0, 1), "Right": (3, 4)}
    elif fc.shape[1] == 4:     # L heel, L toe, R heel, R toe
        cols = {"Left": (0, 1), "Right": (2, 3)}
    else:
        raise SystemExit(f"foot_contacts has {fc.shape[1]} columns; expected 4 or 6")
    return {side: [(f"{side}Foot", fc[:, h]), (f"{side}ToeBase", fc[:, k])]
            for side, (h, k) in cols.items()}


def _slide(pos, contacts):
    """pos: {joint: [T,2] xy in metres}; contacts: [(joint, bool[T])] -> drift stats (cm)."""
    T = len(next(iter(pos.values())))
    any_c = np.zeros(T, bool)
    drift = []
    for t in range(1, T):
        d = [float(np.hypot(*(pos[j][t] - pos[j][t - 1]))) * 100
             for j, c in contacts if j in pos and c[t] and c[t - 1]]
        if d:
            drift.append(max(d))
    for j, c in contacts:
        any_c |= c
    return {"contact_frames": int(any_c.sum()),
            "mean_cm_per_frame": round(float(np.mean(drift)), 3) if drift else 0.0,
            "max_cm_per_frame": round(float(np.max(drift)), 3) if drift else 0.0,
            "total_cm": round(float(np.sum(drift)), 2) if drift else 0.0}


def foot_slide(arm, motion, bmap, scale):
    """Horizontal drift (cm per frame) of each foot joint while Kimodo marks it
    in contact (heel -> Foot, toe -> ToeBase), for the retargeted rig and, for
    comparison, for Kimodo's own joints (scaled by the hip ratio)."""
    cc = contact_columns(motion)
    if not cc:
        return {}
    sc = bpy.context.scene
    idx = {n: i for i, n in enumerate(motion["names"])}
    P = motion["posed_joints"]
    T = P.shape[0]
    joints = [j for side in cc.values() for j, _ in side if bmap.get(j)]
    rig = {j: np.zeros((T, 2)) for j in joints}
    for t in range(T):
        sc.frame_set(t + 1)
        for j in joints:
            w = arm.matrix_world @ arm.pose.bones[bmap[j]].head
            rig[j][t] = (w.x, w.y)
    src = {j: np.stack([P[:, idx[j], 0], -P[:, idx[j], 2]], axis=1) * scale for j in joints}
    res = {}
    for side, contacts in cc.items():
        r = _slide(rig, contacts)
        r["source_mean_cm_per_frame"] = _slide(src, contacts)["mean_cm_per_frame"]
        res[side] = r
    return res


# ----------------------------------------------------------------------------
# Grounding
# ----------------------------------------------------------------------------

TORSO = ("Hips", "Spine1", "Spine2", "Chest", "Neck1", "Neck2", "Head")
FEET = {"Left": ("LeftFoot", "LeftToeBase"), "Right": ("RightFoot", "RightToeBase")}


def _part_bones(arm, bmap, joints):
    """Bones of the given SOMA joints plus their unmapped descendants."""
    mapped = set(bmap.values())
    out = set()

    def walk(b):
        out.add(b.name)
        for c in b.children:
            if c.name not in mapped:
                walk(c)
    for j in joints:
        if bmap.get(j) in arm.data.bones:
            walk(arm.data.bones[bmap[j]])
    return out


def _skinned_meshes(arm):
    return [o for o in bpy.data.objects if o.type == "MESH"
            and any(m.type == "ARMATURE" and m.object == arm for m in o.modifiers)]


def _vertex_sets(arm, parts):
    """[(mesh object, {part: vertex index array})], each vertex assigned to the
    part of its strongest vertex group."""
    sel = []
    for ob in _skinned_meshes(arm):
        dom = {}
        for v in ob.data.vertices:
            if v.groups:
                g = max(v.groups, key=lambda g: g.weight)
                dom[v.index] = ob.vertex_groups[g.group].name
        sel.append((ob, {p: np.array([i for i, g in dom.items() if g in bones], dtype=np.int64)
                         for p, bones in parts.items()}))
    return sel


def _world_verts(sel, dg):
    """{mesh object: [N,3] deformed world coordinates} at the current frame."""
    out = {}
    for ob, _ in sel:
        ev = ob.evaluated_get(dg)
        me = ev.to_mesh()
        co = np.empty(len(me.vertices) * 3)
        me.vertices.foreach_get("co", co)
        ev.to_mesh_clear()
        M = np.array(ev.matrix_world)
        out[ob] = co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
    return out


def _part_verts(sel, verts, part):
    """[N,3] world vertices of one part (all meshes), or None (no vertices /
    a modifier changed the vertex count)."""
    chunks = []
    for ob, vidx in sel:
        ii = vidx[part]
        if len(ii) and ii.max() < len(verts[ob]):
            chunks.append(verts[ob][ii])
    return np.concatenate(chunks) if chunks else None


def default_parts(arm, bmap):
    parts = {"Torso": _part_bones(arm, bmap, TORSO)}
    parts.update({side: _part_bones(arm, bmap, js) for side, js in FEET.items()})
    return parts


def lowest_points(arm, bmap, T, parts=None):
    """Per frame, lowest world Z (m) of each part ({name: bone set}; default:
    Torso and the Left/Right foot). Uses the deformed skinned meshes; falls
    back to bone heads/tails for parts without vertices."""
    parts = parts or default_parts(arm, bmap)
    sel = _vertex_sets(arm, parts)
    sc = bpy.context.scene
    low = {p: np.full(T, np.inf) for p in parts}
    for t in range(T):
        sc.frame_set(t + 1)
        verts = _world_verts(sel, bpy.context.evaluated_depsgraph_get())
        for p, bones in parts.items():
            v = _part_verts(sel, verts, p)
            if v is not None:
                low[p][t] = float(v[:, 2].min())
                continue
            for b in bones:
                pb = arm.pose.bones[b]
                low[p][t] = min(low[p][t], (arm.matrix_world @ pb.head).z, (arm.matrix_world @ pb.tail).z)
    return low


def _smooth_max(x, k=2):
    """Running max over +-k frames, then a box blur of the same width: never
    below x, no pops."""
    T = len(x)
    if T == 0 or not np.any(x > 0):
        return np.zeros(T)
    m = np.array([x[max(0, t - k):t + k + 1].max() for t in range(T)])
    pad = np.concatenate([np.full(k, m[0]), m, np.full(k, m[-1])])
    return np.convolve(pad, np.ones(2 * k + 1) / (2 * k + 1), mode="valid")


def _upright(motion):
    """[T] bool: Kimodo's hips above 70 % of the standing hip height."""
    idx = {n: i for i, n in enumerate(motion["names"])}
    hips_y = motion["posed_joints"][:, idx["Hips"], 1]
    stand_h = -float(np.min(motion["neutral_joints"][:, 1])) if "neutral_joints" in motion else 1.0
    return hips_y > 0.7 * stand_h


def _contact_soles(low, cc, T):
    """[(t, lowest z of the feet Kimodo marks in contact)] for frames with contact."""
    out = []
    for t in range(T):
        sides = [s for s, contacts in cc.items() if any(c[t] for _, c in contacts) and np.isfinite(low[s][t])]
        if sides:
            out.append((t, min(low[s][t] for s in sides)))
    return out


def ground(arm, motion, bmap):
    """World-Z lift per frame (m) for the hips: constant ground offset + floor
    clamp. Needs the un-lifted action on arm. Returns (lift[T], report)."""
    T = motion["global_rot_mats"].shape[0]
    low = lowest_points(arm, bmap, T)
    # 1. ground offset from upright contact frames
    upright = _upright(motion)
    soles = _contact_soles(low, contact_columns(motion), T)
    vals = [v for t, v in soles if upright[t]]
    use = vals if len(vals) >= 5 else [v for _, v in soles]
    offset = -float(np.median(use)) if len(use) >= 5 else 0.0
    # 2. floor clamp on pelvis/spine/head geometry
    pen = np.maximum(0.0, -(low["Torso"] + offset)) if np.all(np.isfinite(low["Torso"])) else np.zeros(T)
    clamp = _smooth_max(pen)
    lift = offset + clamp
    report = {"ground_offset_cm": round(offset * 100, 2),
              "ground_frames": len(use),
              "floor_lift_max_cm": round(float(clamp.max()) * 100, 2),
              "floor_lift_frames": int((clamp > 1e-4).sum()),
              "torso_below_floor_max_cm_before": round(float(pen.max()) * 100, 2)}
    return lift, report


def ground_check(arm, bmap, motion):
    """After grounding (cm): sole height in upright contact frames, and the
    lowest torso point over the clip."""
    T = motion["global_rot_mats"].shape[0]
    low = lowest_points(arm, bmap, T)
    upright = _upright(motion)
    soles = [v for t, v in _contact_soles(low, contact_columns(motion), T) if upright[t]]
    out = {"torso_lowest_cm": round(float(np.min(low["Torso"])) * 100, 2)}
    if soles:
        out["contact_sole_cm_median"] = round(float(np.median(soles)) * 100, 2)
        out["contact_sole_cm_min_max"] = [round(float(np.min(soles)) * 100, 2), round(float(np.max(soles)) * 100, 2)]
    return out


# ----------------------------------------------------------------------------
# Floor IK
# ----------------------------------------------------------------------------

# limb: (root joint, mid joint, end joint, joints whose geometry moves with the end)
LIMBS = {
    "LeftArm": ("LeftArm", "LeftForeArm", "LeftHand", ("LeftHand",)),
    "RightArm": ("RightArm", "RightForeArm", "RightHand", ("RightHand",)),
    "LeftLeg": ("LeftLeg", "LeftShin", "LeftFoot", ("LeftFoot", "LeftToeBase")),
    "RightLeg": ("RightLeg", "RightShin", "RightFoot", ("RightFoot", "RightToeBase")),
}
# natural bend: knees point forward, elbows backward (in the upper bone's posed frame)
BEND = {"LeftArm": -1.0, "RightArm": -1.0, "LeftLeg": 1.0, "RightLeg": 1.0}
POLE_BIAS = 0.02    # m: how strongly the natural bend breaks ties (a straight limb)
IK_TOL = 0.005      # m below the floor before a limb is corrected
IK_CLEAR = 0.003    # m above the floor the corrected limb aims for
IK_EASE = 3         # frames of ease-in/out
IK_MAX_RAISE = 0.4  # m: cap on any joint raise (a limb whose root is under the floor can't be fixed)


def _unit(v):
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else np.array([0.0, 0.0, 1.0])


def _lift_dir(d, length, dz_min):
    """Unit direction d, tilted up (heading kept) just enough that length*d.z >= dz_min."""
    if length * d[2] >= dz_min:
        return d
    s = float(np.clip(dz_min / length, -1.0, 1.0))
    h = d[:2]
    hn = float(np.linalg.norm(h))
    h = h / hn if hn > 1e-9 else np.array([1.0, 0.0])
    c = float(np.sqrt(max(0.0, 1.0 - s * s)))
    return np.array([h[0] * c, h[1] * c, s])


def _two_bone(p0, p1, p2, target, h_mid, h_end, pole, iters=48):
    """Two-bone IK with height floors (mid z >= h_mid, end z >= h_end).
    First the exact analytic solve (pole = current mid, nudged towards the
    natural bend direction `pole` so a straight limb still bends the right
    way); if that puts the mid under its floor, FABRIK with the floors
    instead, which tilts the upper bone up just enough (the end then
    follows). Returns (mid, end)."""
    l0, l1 = float(np.linalg.norm(p1 - p0)), float(np.linalg.norm(p2 - p1))
    v = target - p0
    d = float(np.linalg.norm(v))
    n = v / d if d > 1e-9 else _unit(p2 - p0)
    d = float(np.clip(d, abs(l0 - l1) + 1e-6, l0 + l1 - 1e-6))
    a = (l0 * l0 - l1 * l1 + d * d) / (2 * d)
    rho = float(np.sqrt(max(0.0, l0 * l0 - a * a)))
    u = (p1 - p0) + POLE_BIAS * pole
    u = u - float(np.dot(u, n)) * n
    if np.linalg.norm(u) < 1e-9:
        u = np.cross(n, (1.0, 0.0, 0.0) if abs(n[0]) < 0.9 else (0.0, 1.0, 0.0))
    mid, end = p0 + a * n + rho * _unit(u), p0 + d * n
    if mid[2] >= h_mid - 1e-4 and end[2] >= h_end - 1e-4:
        return mid, end
    p1 = p1 + 0.5 * POLE_BIAS * pole        # FABRIK can't leave a dead-straight chain
    for _ in range(iters):
        q1 = target + l1 * _lift_dir(_unit(p1 - target), l1, h_mid - target[2])
        p1 = p0 + l0 * _lift_dir(_unit(q1 - p0), l0, h_mid - p0[2])
        p2 = p1 + l1 * _lift_dir(_unit(target - p1), l1, h_end - p1[2])
    return p1, p2


def _rot_between(a, b):
    """Smallest rotation (3x3) turning direction a into direction b."""
    a, b = _unit(a), _unit(b)
    v = np.cross(a, b)
    c, s = float(np.dot(a, b)), float(np.linalg.norm(v))
    if s < 1e-9:
        if c > 0:
            return np.eye(3)
        ax = _unit(np.cross(a, (1.0, 0.0, 0.0) if abs(a[0]) < 0.9 else (0.0, 1.0, 0.0)))
        return 2 * np.outer(ax, ax) - np.eye(3)
    k = np.array(((0, -v[2], v[1]), (v[2], 0, -v[0]), (-v[1], v[0], 0)))
    return np.eye(3) + k + k @ k * ((1 - c) / s ** 2)


def _seg_param(v, a, b):
    ab = b - a
    return float(np.clip(np.dot(v - a, ab) / max(float(np.dot(ab, ab)), 1e-12), 0.0, 1.0))


def _pose_limb(f, n1, n2):
    """Move the limb's part vertices to a new mid/end (rigid per part).
    f: frame record with p0..p2 and vertex arrays. Returns (U, L, E, Ru, Rl)."""
    Ru = _rot_between(f["p1"] - f["p0"], n1 - f["p0"])
    Rl = _rot_between(f["p2"] - f["p1"], n2 - n1)
    U = f["p0"] + (f["U"] - f["p0"]) @ Ru.T
    L = n1 + (f["L"] - f["p1"]) @ Rl.T
    E = f["E"] + (n2 - f["p2"])
    return U, L, E, Ru, Rl


def _solve_raises(f):
    """Smallest raises (m) of the mid and end joint that keep the limb's mesh
    IK_CLEAR above the floor. Returns (r_mid, r_end, residual penetration)."""
    p0, p1, p2 = f["p0"], f["p1"], f["p2"]
    h_mid, h_end = p1[2], p2[2]
    pen = 0.0
    for _ in range(12):
        target = np.array([p2[0], p2[1], max(p2[2], h_end)])
        n1, n2 = _two_bone(p0, p1.copy(), p2.copy(), target, h_mid, h_end, f["pole"])
        U, L, E, _, _ = _pose_limb(f, n1, n2)
        pu, pl, pe = (IK_CLEAR - float(X[:, 2].min()) for X in (U, L, E))
        pen = max(pu, pl, pe)
        if pen <= 1e-4:
            break
        b_mid, b_end = max(h_mid, n1[2]), max(h_end, n2[2])
        d_mid = d_end = 0.0
        if pu > 0:     # upper segment: only the mid end can rise
            d_mid = pu / max(_seg_param(U[int(np.argmin(U[:, 2]))], p0, n1), 0.25)
        if pl > 0:     # lower segment: share between mid and end (least squares)
            t = _seg_param(L[int(np.argmin(L[:, 2]))], n1, n2)
            den = (1 - t) ** 2 + t ** 2
            d_mid = max(d_mid, pl * (1 - t) / den)
            d_end = max(d_end, pl * t / den)
        if pe > 0:     # hand/foot moves rigidly with the end joint
            d_end = max(d_end, pe)
        h_mid = min(b_mid + d_mid, p1[2] + IK_MAX_RAISE)
        h_end = min(b_end + d_end, p2[2] + IK_MAX_RAISE)
    return max(0.0, h_mid - p1[2]), max(0.0, h_end - p2[2]), max(0.0, pen - IK_CLEAR)


def _limb_parts(arm, bmap):
    limbs = {k: v for k, v in LIMBS.items()
             if all(bmap.get(j) in arm.data.bones for j in v[:3] + v[3])}
    parts = {}
    for name, (r, m, _, ends) in limbs.items():
        parts[f"{name}.U"] = _part_bones(arm, bmap, (r,))
        parts[f"{name}.L"] = _part_bones(arm, bmap, (m,))
        parts[f"{name}.E"] = _part_bones(arm, bmap, ends)
    return limbs, parts


def floor_ik(arm, bmap, T):
    """Per limb and frame, bend the limb so its mesh stays above the floor.
    Needs the (grounded) action on arm. Returns (rot_override, report)."""
    limbs, parts = _limb_parts(arm, bmap)
    sel = _vertex_sets(arm, parts)
    if not limbs or not sel:
        return {}, {"skipped": "no mapped limbs or no skinned mesh"}
    A = np.array(arm.matrix_world.to_3x3().normalized())
    Ainv = np.linalg.inv(A)
    fwd_rest = Ainv @ np.array(C) @ np.array((0.0, 0.0, 1.0))   # Kimodo +Z (facing) in armature space
    rest_up = {k: np.array(arm.data.bones[bmap[v[0]]].matrix_local.to_3x3().normalized()) for k, v in limbs.items()}
    sc = bpy.context.scene
    rec = {k: [] for k in limbs}
    for t in range(T):
        sc.frame_set(t + 1)
        verts = _world_verts(sel, bpy.context.evaluated_depsgraph_get())
        for k, (r, m, e, _) in limbs.items():
            pos = [np.array(arm.matrix_world @ arm.pose.bones[bmap[j]].head) for j in (r, m, e)]
            f = {"p0": pos[0], "p1": pos[1], "p2": pos[2],
                 "Rup": np.array(arm.pose.bones[bmap[r]].matrix.to_3x3().normalized()),
                 "Rlo": np.array(arm.pose.bones[bmap[m]].matrix.to_3x3().normalized())}
            f["pole"] = BEND[k] * _unit(A @ f["Rup"] @ rest_up[k].T @ fwd_rest)
            for x in "ULE":
                v = _part_verts(sel, verts, f"{k}.{x}")
                f[x] = v if v is not None else pos[{"U": 0, "L": 1, "E": 2}[x]][None]
            f["low"] = min(float(f[x][:, 2].min()) for x in "ULE")
            rec[k].append(f)
    override, report = {}, {"below_floor_max_cm_before": {}, "corrected_frames": {}, "residual_max_cm": {}}
    for k, (r, m, _, _) in limbs.items():
        frames = rec[k]
        r_mid, r_end, resid = np.zeros(T), np.zeros(T), np.zeros(T)
        for t, f in enumerate(frames):
            if f["low"] < -IK_TOL:
                r_mid[t], r_end[t], resid[t] = _solve_raises(f)
        report["below_floor_max_cm_before"][k] = round(max(0.0, -min(f["low"] for f in frames)) * 100, 2)
        report["residual_max_cm"][k] = round(float(resid.max()) * 100, 2)
        r_mid, r_end = _smooth_max(r_mid, IK_EASE), _smooth_max(r_end, IK_EASE)
        active = np.flatnonzero((r_mid > 1e-5) | (r_end > 1e-5))
        report["corrected_frames"][k] = int(len(active))
        for t in active:
            f = frames[t]
            p0, p1, p2 = f["p0"], f["p1"], f["p2"]
            h_mid, h_end = p1[2] + r_mid[t], p2[2] + r_end[t]
            target = np.array([p2[0], p2[1], max(p2[2], h_end)])
            n1, n2 = _two_bone(p0, p1.copy(), p2.copy(), target, h_mid, h_end, f["pole"])
            _, _, _, Ru, Rl = _pose_limb(f, n1, n2)
            for bone, Rw, Rold in ((bmap[r], Ru, f["Rup"]), (bmap[m], Rl, f["Rlo"])):
                override.setdefault(bone, {})[int(t)] = Matrix((Ainv @ Rw @ A @ Rold).tolist())
    return override, report


def floor_check(arm, bmap, T):
    """Worst limb penetration (cm) of the current action, per limb."""
    limbs, parts = _limb_parts(arm, bmap)
    chains = {k: set().union(*(parts[f"{k}.{x}"] for x in "ULE")) for k in limbs}
    low = lowest_points(arm, bmap, T, chains)
    return {k: round(max(0.0, -float(np.min(v))) * 100, 2) for k, v in low.items()}


def main():
    ap = common.parser(__doc__)
    ap.add_argument("--npz", nargs="*", default=[])
    ap.add_argument("--run", help="folder with <id>/<id>_vNN.npz (from gpu/sync.sh pull)")
    ap.add_argument("--map", default="auto")
    ap.add_argument("--armature", help="armature object name (default: the only one)")
    ap.add_argument("--out-dir", default="motions/retargeted")
    ap.add_argument("--no-anchor", action="store_true", help="keep Kimodo's absolute start position")
    ap.add_argument("--no-rest-align", action="store_true")
    ap.add_argument("--no-ground", action="store_true",
                    help="skip the ground offset and the torso floor clamp (raw Kimodo heights)")
    ap.add_argument("--no-floor-ik", action="store_true",
                    help="skip bending arms/legs that go through the floor")
    args = common.parse(ap)
    files = [common.p(f) for f in args.npz]
    if args.run:
        files += sorted(common.p(args.run).rglob("*.npz"))
    if not files:
        raise SystemExit("no motions: pass --npz or --run")
    arms = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    arm = bpy.data.objects[args.armature] if args.armature else arms[0]
    char = arm.get("psx_character") or arm.name
    bmap, map_name = load_map(arm, args.map)
    out_dir = common.p(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in files:
        motion = load_motion(f)
        name = f"{f.stem}__{char}"
        T = int(motion["global_rot_mats"].shape[0])
        kw = dict(anchor=not args.no_anchor, rest_align=not args.no_rest_align)
        act, scale = retarget(arm, motion, bmap, name, **kw)
        grounding, floor = {}, {}
        if not args.no_ground:
            lift, grounding = ground(arm, motion, bmap)
            kw["lift"] = lift
            act, scale = retarget(arm, motion, bmap, name, **kw)
        if not args.no_floor_ik:
            override, floor = floor_ik(arm, bmap, T)
            if override:
                act, scale = retarget(arm, motion, bmap, name, rot_override=override, **kw)
            if "skipped" not in floor:
                floor["below_floor_max_cm_after"] = floor_check(arm, bmap, T)
        if grounding:
            grounding.update(ground_check(arm, bmap, motion))
        act["source_npz"] = str(f.relative_to(common.ROOT)) if f.is_relative_to(common.ROOT) else str(f)
        if "prompt" in motion:
            act["prompt"] = str(motion["prompt"])
        slide = foot_slide(arm, motion, bmap, scale)
        out = out_dir / f"{name}.blend"
        bpy.data.libraries.write(str(out), {act}, fake_user=True)
        report = {"action": name, "frames": int(motion["global_rot_mats"].shape[0]), "map": map_name,
                  "hip_scale": round(scale, 4), "foot_slide": slide, "grounding": grounding,
                  "floor_ik": floor, "source": act["source_npz"]}
        out.with_suffix(".json").write_text(json.dumps(report, indent=2))
        common.log(f"{name}: {report['frames']} frames, hip scale {scale:.3f}, slide {slide}, "
                   f"grounding {grounding}, floor IK {floor}")


if __name__ == "__main__":
    main()
