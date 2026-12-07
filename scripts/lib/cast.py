"""Cast API for shot scripts: append characters, hold props, swap faces, play actions.

    import cast
    erik = cast.append_character("erik", location=(2, 0, 0), rotation_z=math.pi)
    cast.assign_action(erik, "motions/retargeted/M01_erik_lift_v00__testguy.blend")
    tab = cast.attach_prop(erik, "tablet", "RightHand")        # Erik's own tablet leaves the pocket
    cast.set_screen(tab, image=bpy.data.images["tablet_model"])
    cast.set_expressions(erik, [(1, "neutral"), (40, "proud")])
    cast.hide_prop(erik, "glasses", frame=90)

Every cast member (characters/<name>.blend, built by scripts/build/build_cast.py)
shares testguy's armature: same SOMA bone names, same T-pose rest, so any
action retargeted onto testguy plays on all of them unchanged. Props are
separate objects (custom property cast_prop=<name>) bone-parented to the rig;
props the character does not own are appended from characters/cast_props.blend.
Each append makes its own copy of the meshes/materials, so several Revisions or
workers in one scene each get their own face keys and props.
"""
from __future__ import annotations

import math

import bpy
from mathutils import Euler, Matrix, Vector

import common
import faces

CAST = ["erik", "sofia", "lasse", "rev_b", "rev_d", "rev_f", "mats", "pelle", "worker"]
PROPS_FILE = "cast_props.blend"

# ----------------------------------------------------------------------------
# Prop grips
#
# kind "hand": offset (f, t, p) in metres from the palm centre (hand bone head
#   + 7.5 cm along the bone). F = along the fingers, P = out of the palm (down
#   in the T-pose), T = towards the thumb (forward in the T-pose). The same
#   numbers work for either hand.
# kind "limb": the same frame, but from the head of the given bone.
# kind "body": absolute rest-pose position on the given bone (armature space,
#   metres, front = -Y), axes given as rest-pose vectors.
# kind "dangle": parented to the rig object (keeps its rotation: upright,
#   facing the rig's front) and carried by the point `at` (0..1) along the
#   hand bone (Copy Location constraint in the rig's space). off = (outwards,
#   forwards, up) in metres, "outwards" mirrored per hand. Paper held by a corner.
# axes: where two of the prop's local axes point ("F", "-P", or a vector);
#   the third follows (always a proper rotation, never mirrored).
# upright: the prop's +Z should point up (cups, drawings with letters). When a
#   prop has several upright hand grips and attach_prop gets a hand bone but
#   no grip, the one that keeps +Z most upright over the rig's current motion
#   is used (e.g. a mug: "hand" while drinking, "hanging" while carried).
# overhead: used instead of "hand" when the motion lifts that hand above the
#   head for at least a third of its length (the tablet's "show" grip: screen out of the palm, towards the audience).
# ----------------------------------------------------------------------------

_TILT = math.radians(8)
PROPS = {
    "tablet": {"default": "hand", "grips": {
        # gripped by its edge, screen (+Z) facing out of the back of the hand
        "hand": {"kind": "hand", "bone": "RightHand", "off": (0.115, 0.0, 0.0), "axes": {"y": "F", "z": "-P"}},
        # same edge grip, screen facing out of the palm: shown to others / held overhead
        # (picked automatically for a hand bone when the motion lifts the hand above the head)
        "show": {"kind": "hand", "bone": "RightHand", "off": (0.115, 0.0, 0.012), "axes": {"y": "F", "z": "P"},
                 "overhead": True},
        # held flat on the palm like a tray, screen up when the palm is up
        "palm": {"kind": "hand", "bone": "RightHand", "off": (0.03, 0.0, 0.03), "axes": {"x": "T", "z": "P"}},
        # Erik's chest pocket (left chest), top edge leaning out
        "pocket": {"kind": "body", "bone": "Chest", "loc": (0.085, -0.128, 1.315),
                   "axes": {"x": (0, -math.sin(_TILT), math.cos(_TILT)), "z": (0, -math.cos(_TILT), -math.sin(_TILT))}},
        "under_arm": {"kind": "limb", "bone": "LeftArm", "off": (0.15, 0.02, 0.072), "axes": {"x": "T", "z": "-P"}},
    }},
    "laptop": {"default": "under_arm", "grips": {
        # pinched between upper arm and ribs (Sofia), sticking out forward
        "under_arm": {"kind": "limb", "bone": "LeftArm", "off": (0.14, 0.10, 0.058), "axes": {"y": "T", "z": "-P"}},
        "hand": {"kind": "hand", "bone": "LeftHand", "off": (0.07, 0.0, 0.034), "axes": {"y": "T", "z": "-P"}},
    }},
    # cups: "hand" = upright while the thumb points up (forearm forward, drinking);
    # "hanging" = upright while the arm hangs (fingers down)
    "mug": {"default": "hand", "grips": {
        "hand": {"kind": "hand", "bone": "RightHand", "off": (0.02, 0.0, 0.064), "axes": {"z": "T", "x": "-P"}, "upright": True},
        "hanging": {"kind": "hand", "bone": "RightHand", "off": (0.03, 0.0, 0.064), "axes": {"z": "-F", "x": "-P"}, "upright": True}}},
    "thermos_cup": {"default": "hand", "grips": {
        "hand": {"kind": "hand", "bone": "RightHand", "off": (0.02, 0.0, 0.058), "axes": {"z": "T", "x": "-P"}, "upright": True},
        "hanging": {"kind": "hand", "bone": "RightHand", "off": (0.03, 0.0, 0.058), "axes": {"z": "-F", "x": "-P"}, "upright": True}}},
    "thermos": {"default": "hand", "grips": {
        "hand": {"kind": "hand", "bone": "LeftHand", "off": (0.0, 0.0, 0.066), "axes": {"z": "T", "x": "-P"}, "upright": True},
        "hanging": {"kind": "hand", "bone": "LeftHand", "off": (0.0, 0.0, 0.066), "axes": {"z": "-F", "x": "-P"}, "upright": True}}},
    "phone": {"default": "hand", "grips": {
        # lying on the palm, screen facing away from the palm
        "hand": {"kind": "hand", "bone": "RightHand", "off": (0.035, 0.0, 0.026), "axes": {"y": "F", "z": "P"}}}},
    "drawing_crumpled": {"default": "hand", "grips": {
        "hand": {"kind": "hand", "bone": "RightHand", "off": (0.03, 0.0, 0.062), "axes": {"z": "T", "y": "F"}}}},
    "drawing_folded": {"default": "hand", "grips": {
        "hand": {"kind": "hand", "bone": "RightHand", "off": (0.11, 0.0, 0.0), "axes": {"x": "F", "z": "-P"}},
        # Lasse's right back pocket, top third sticking out
        "back_pocket": {"kind": "body", "bone": "Hips", "loc": (-0.085, 0.118, 0.905),
                        "axes": {"x": (-1, 0, 0), "z": (0, 0, 1)}},
    }},
    "paper_plane": {"default": "hand", "grips": {
        "hand": {"kind": "hand", "bone": "RightHand", "off": (0.06, 0.0, 0.0), "axes": {"y": "T", "z": "-P"}}}},
    "drawing_sheet": {"default": "hand", "grips": {
        "hand": {"kind": "hand", "bone": "RightHand", "off": (0.20, 0.0, 0.0), "axes": {"z": "-F", "y": "T"}, "upright": True},
        "raised": {"kind": "hand", "bone": "RightHand", "off": (0.20, 0.0, 0.0), "axes": {"z": "F", "y": "T"}, "upright": True}}},
    "pipe_wrench": {"default": "hand", "grips": {
        # handle across the fist, jaw towards the thumb
        "hand": {"kind": "hand", "bone": "RightHand", "off": (0.0, 0.0, 0.0), "axes": {"y": "T", "x": "F"}}}},
    "tape_roll": {"default": "hand", "grips": {
        "hand": {"kind": "hand", "bone": "LeftHand", "off": (0.0, 0.0, 0.058), "axes": {"z": "F", "y": "T"}}}},
    "glasses": {"default": "up", "grips": {
        # pushed up onto the hard hat, resting on the brim
        "up": {"kind": "body", "bone": "Head", "loc": (0.0, -0.188, 1.803),
               "axes": {"x": (1, 0, 0), "y": (0, math.cos(math.radians(70)), math.sin(math.radians(70)))}},
        # worn on the nose, over the painted eyes
        "nose": {"kind": "body", "bone": "Head", "loc": (0.0, -0.133, 1.664), "axes": {"x": (1, 0, 0), "y": (0, 1, 0)}},
        # slid down to the tip of the nose (shot 1.4)
        "nose_low": {"kind": "body", "bone": "Head", "loc": (0.0, -0.136, 1.628),
                     "axes": {"x": (1, 0, 0), "y": (0, math.cos(math.radians(-8)), math.sin(math.radians(-8)))}},
    }},
}
for _rev in ("b", "d", "f"):
    PROPS[f"drawing_rev_{_rev}"] = {"default": "hand", "grips": {
        # pinched by its top inner corner and dangling: follows the fingers but stays upright,
        # letters facing the rig's front, whatever the hand does (M04 shaking it overhead)
        "hand": {"kind": "dangle", "bone": "RightHand", "at": 0.70, "off": (0.13, -0.03, -0.28)},
        # rigid alternatives: same pinch, letters upright while the arm hangs / the hand is raised
        "hanging": {"kind": "hand", "bone": "RightHand", "off": (0.33, 0.0, 0.0), "axes": {"z": "-F", "y": "T"}},
        "raised": {"kind": "hand", "bone": "RightHand", "off": (0.33, 0.0, 0.0), "axes": {"z": "F", "y": "T"}},
        # pinched by its side edge, letters upright when the palm faces down (forearm forward)
        "side": {"kind": "hand", "bone": "RightHand", "off": (0.255, 0.0, 0.0), "axes": {"x": "F", "z": "-P"}},
    }}

HAND_BONES = ("LeftHand", "RightHand")

# Other names shot scripts use for the same props.
ALIASES = {"wrench": "pipe_wrench", "drawing": "drawing_crumpled", "crumpled_drawing": "drawing_crumpled",
           "folded_drawing": "drawing_folded", "cup": "thermos_cup", "coffee": "mug", "plane": "paper_plane",
           "tape": "tape_roll", "drawing_b": "drawing_rev_b", "drawing_d": "drawing_rev_d", "drawing_f": "drawing_rev_f",
           "rev_b": "drawing_rev_b", "rev_d": "drawing_rev_d", "rev_f": "drawing_rev_f"}


def prop_name(name):
    """Canonical prop name (resolves ALIASES, e.g. 'wrench' -> 'pipe_wrench')."""
    return ALIASES.get(name, name)


# ----------------------------------------------------------------------------
# Characters
# ----------------------------------------------------------------------------

def character_path(name):
    return common.p("characters", f"{name}.blend")


def append_character(name, location=(0.0, 0.0, 0.0), rotation_z=0.0, collection=None, variant=0):
    """Append characters/<name>.blend into the open scene; returns the armature.

    Works any number of times per scene (every call makes an independent copy:
    own face material, own props). collection: parent collection (default:
    the scene collection). variant: colour variant for crowd characters
    (worker: 0-5, hat/vest colours), ignored by the others.
    """
    path = character_path(name)
    if not path.exists():
        raise FileNotFoundError(f"{path} (run scripts/build/build_cast.py)")
    with bpy.data.libraries.load(str(path), link=False) as (src, dst):
        if name not in src.collections:
            raise KeyError(f"{path} has no collection {name!r}")
        dst.collections = [name]
    col = dst.collections[0]
    (collection or bpy.context.scene.collection).children.link(col)
    arm = next(o for o in col.all_objects if o.type == "ARMATURE")
    arm.location = location
    arm.rotation_euler = (0.0, 0.0, rotation_z)
    if variant:
        _apply_variant(arm, variant)
    return arm


def character_mesh(target):
    """The skinned body mesh (the one carrying the face material) of a rig."""
    if target.type == "MESH":
        return target
    for ob in target.children_recursive:
        if ob.type == "MESH" and any(m.type == "ARMATURE" and m.object == target for m in ob.modifiers):
            try:
                faces.face_material(ob)
                return ob
            except RuntimeError:
                continue
    raise RuntimeError(f"{target.name}: no skinned mesh with a face material")


def _armature_of(target):
    if target.type == "ARMATURE":
        return target
    return target.find_armature() or target.parent


def face_folder(target):
    arm = _armature_of(target)
    return arm.get("psx_faces") or arm.get("psx_character") or arm.name


def expressions(target):
    """Expression names available on this character."""
    return list(faces.face_material(character_mesh(target))["expressions"])


def set_expression(target, name):
    """Show one expression now (no keyframe)."""
    faces.set_expression(character_mesh(target), name)


def set_expressions(target, keys, clear=True):
    """Key expressions on exact frames: keys = [(frame, "proud"), ...].
    target: the armature (or the body mesh). Lists from JSON/YAML are fine."""
    mesh = character_mesh(target)
    keys = [(int(f), str(e)) for f, e in keys]
    return faces.key_expressions(mesh, face_folder(target), keys, clear=clear)


def assign_action(armature, action, slot=None):
    """Play an action on the rig. action: bpy Action, or 'file.blend' (first
    action inside) or 'file.blend:ActionName' (paths relative to the project)."""
    if isinstance(action, str):
        if ".blend:" in action:
            path, want = action.split(".blend:", 1)
            path += ".blend"
        else:
            path, want = action, ""
        with bpy.data.libraries.load(str(common.p(path)), link=False) as (src, dst):
            names = list(src.actions)
            if want and want not in names:
                raise KeyError(f"{path}: no action {want!r} ({names})")
            dst.actions = [want or names[0]]
        action = dst.actions[0]
    ad = armature.animation_data or armature.animation_data_create()
    ad.action = action
    if getattr(action, "slots", None):
        ad.action_slot = slot or action.slots[0]
    return action


# ----------------------------------------------------------------------------
# Props
# ----------------------------------------------------------------------------

def character_props(armature):
    """{prop name: object} of the props parented to this rig."""
    return {o["cast_prop"]: o for o in armature.children if o.get("cast_prop")}


def append_prop(name, location=(0.0, 0.0, 0.0), rotation=(0.0, 0.0, 0.0), collection=None):
    """Free-standing copy of a prop from characters/cast_props.blend (e.g. the
    tablet on Erik's desk, the drawing taped to a column)."""
    name = prop_name(name)
    path = common.p("characters", PROPS_FILE)
    obj_name = f"prop_{name}"
    with bpy.data.libraries.load(str(path), link=False) as (src, dst):
        if obj_name not in src.objects:
            raise KeyError(f"{path} has no {obj_name} (props: {sorted(PROPS)})")
        dst.objects = [obj_name]
    ob = dst.objects[0]
    (collection or bpy.context.scene.collection).objects.link(ob)
    ob.location = location
    ob.rotation_euler = rotation
    return ob


def _find_prop(armature, prop):
    if not isinstance(prop, str):
        return prop
    prop = prop_name(prop)
    ob = character_props(armature).get(prop)
    if ob is None:
        raise KeyError(f"{armature.name} has no prop {prop!r} (has {sorted(character_props(armature))})")
    return ob


def _frame(arm, bone):
    """Rest-pose (head, F, T, P) of a bone in armature space."""
    b = arm.data.bones[bone]
    H = b.head_local.copy()
    F = (b.tail_local - b.head_local).normalized()
    P = Vector((0, 0, -1))
    P = (P - P.dot(F) * F)
    if P.length < 1e-6:          # bone pointing straight down: use forward as the palm direction
        P = Vector((0, -1, 0))
    P.normalize()
    side = 1.0 if bone.startswith("Left") else -1.0
    T = P.cross(F) * side
    return H, F, T, P


def _axis(spec, F, T, P):
    if isinstance(spec, str):
        sign = -1.0 if spec.startswith("-") else 1.0
        return {"F": F, "T": T, "P": P}[spec.lstrip("-+")] * sign
    return Vector(spec).normalized()


def _rotation(axes, F, T, P):
    (a, va), (b, vb) = list(axes.items())
    va, vb = _axis(va, F, T, P), _axis(vb, F, T, P)
    vb = (vb - vb.dot(va) * va).normalized()
    cols = {a: va, b: vb}
    order = ["x", "y", "z"]
    c = next(k for k in order if k not in cols)
    i = order.index(c)
    cols[c] = cols[order[(i + 1) % 3]].cross(cols[order[(i + 2) % 3]])
    return Matrix((cols["x"], cols["y"], cols["z"])).transposed()


def grip_matrix(armature, prop, grip=None, bone=None):
    """(bone name, rest-pose armature-space matrix) of a prop grip."""
    prop = prop_name(prop)
    spec = PROPS[prop]
    grip = grip or spec["default"]
    g = spec["grips"][grip]
    kind = g["kind"]
    if kind == "dangle":
        raise ValueError(f"grip {grip!r} of {prop} is a dangle grip (constraints, no fixed matrix)")
    if kind == "body":
        bone = g["bone"]
        H, F, T, P = _frame(armature, bone)
        pos = Vector(g["loc"])
        R = _rotation(g["axes"], F, T, P)
    else:
        bone = bone or g["bone"]
        if kind == "hand" and bone not in HAND_BONES:
            raise ValueError(f"grip {grip!r} of {prop} needs a hand bone, got {bone}")
        H, F, T, P = _frame(armature, bone)
        origin = H + F * 0.075 if kind == "hand" else H
        f, t, p = g["off"]
        pos = origin + F * f + T * t + P * p
        R = _rotation(g["axes"], F, T, P)
    M = Matrix.Translation(pos) @ R.to_4x4()
    return bone, M


def _clear_dangle(ob):
    for c in list(ob.constraints):
        if c.name.startswith("cast_"):
            ob.constraints.remove(c)


def _dangle(ob, armature, bone, g):
    """Hang a prop from a point on a hand bone, upright and facing the rig's
    front (see kind "dangle"): parented to the rig object, moved by a Copy
    Location constraint evaluated in the rig's space, its own location as offset."""
    _clear_dangle(ob)
    out, fwd, up = g["off"]
    side = 1.0 if bone.startswith("Left") else -1.0      # +X = the character's left
    ob.parent = armature
    ob.parent_type = "OBJECT"
    ob.parent_bone = ""
    ob.matrix_parent_inverse = Matrix.Identity(4)
    ob.matrix_basis = Matrix.Translation((side * out, -fwd, up))
    loc = ob.constraints.new("COPY_LOCATION")
    loc.name = "cast_dangle"
    loc.target = armature
    loc.subtarget = bone
    loc.head_tail = g.get("at", 0.7)
    loc.use_offset = True
    loc.target_space = loc.owner_space = "CUSTOM"
    loc.space_object = armature


def _parent_to_bone(ob, armature, bone, local):
    _clear_dangle(ob)
    b = armature.data.bones[bone]
    ob.parent = armature
    ob.parent_type = "BONE"
    ob.parent_bone = bone
    ob.matrix_parent_inverse = Matrix.Identity(4)
    ob.matrix_basis = Matrix.Translation((0, -b.length, 0)) @ local


def _motion_frames(armature, n=13):
    ad = armature.animation_data
    if not ad:
        return []
    if ad.action:
        f0, f1 = ad.action.frame_range
    else:
        strips = [st for tr in ad.nla_tracks for st in tr.strips]
        if not strips:
            return []
        f0, f1 = min(st.frame_start for st in strips), max(st.frame_end for st in strips)
    sc = bpy.context.scene          # only the part the shot shows (e.g. 8.5 = the start of M18)
    if sc.frame_start <= f1 and sc.frame_end >= f0:
        f0, f1 = max(f0, sc.frame_start), min(f1, sc.frame_end)
    return sorted({int(round(f0 + (f1 - f0) * k / (n - 1))) for k in range(n)})


def _auto_grip(armature, name, bone):
    """Grip for a hand bone chosen from the rig's current motion (None if the
    prop has no choice or the rig no motion):
    - upright grips (cups, the drawing sheet): the one whose +Z points up most;
    - an overhead grip (tablet "show"): used when the hand is above the head
      in at least a third of the motion, else "hand"."""
    grips = PROPS[name]["grips"]
    upright = [k for k, g in grips.items() if g["kind"] == "hand" and g.get("upright")]
    overhead = [k for k, g in grips.items() if g.get("overhead")]
    if len(upright) < 2 and not overhead:
        return None
    frames = _motion_frames(armature)
    if not frames:
        return None
    sc = bpy.context.scene
    keep = sc.frame_current
    rest_inv = armature.data.bones[bone].matrix_local.inverted()
    local = {k: rest_inv @ grip_matrix(armature, name, k, bone)[1] for k in upright}
    score = dict.fromkeys(upright, 0.0)
    raised = 0
    for f in frames:
        sc.frame_set(f)
        pose = armature.matrix_world @ armature.pose.bones[bone].matrix
        for k in upright:
            score[k] += ((pose @ local[k]).to_3x3() @ Vector((0, 0, 1))).normalized().z
        head = armature.matrix_world @ armature.pose.bones["Head"].head
        raised += (armature.matrix_world @ armature.pose.bones[bone].head).z > head.z
    sc.frame_set(keep)
    if overhead:
        return overhead[0] if raised >= len(frames) / 3 else ("hand" if "hand" in grips else None)
    return max(upright, key=lambda k: (score[k], k == "hand"))


def attach_prop(armature, prop, bone=None, grip=None, location=None, rotation=None, scale=None, new=False):
    """Parent a prop to a bone of the rig and return it.

    prop: a prop name (see PROPS) or an object. By name, the rig's own copy is
    used (e.g. Erik's tablet, which then leaves his pocket); with new=True, or
    if the rig has none, a fresh copy is appended from cast_props.blend.
    Aliases work ('wrench', 'drawing' = crumpled, 'drawing_b' = REV B).
    bone/grip: default = the prop's default grip ("hand" props go to
    RightHand); pass bone="LeftHand" for the other hand, grip="pocket" etc.
    for the named body grips. A hand bone without a grip picks from the
    rig's current motion (assign the motion first): cups get the grip that
    keeps them upright, the tablet faces out ("show") when the hand goes
    above the head, else towards the face ("hand"). The REV drawings dangle
    (kind "dangle": upright whatever the hand does).
    location/rotation (Euler XYZ, radians)/scale: an extra nudge in the
    prop's own axes after the grip (not for dangle grips). The prop is made
    visible.
    """
    name = prop_name(prop) if isinstance(prop, str) else prop.get("cast_prop", prop.name)
    if isinstance(prop, str):
        ob = None if new else character_props(armature).get(name)
        if ob is None:
            ob = append_prop(name, collection=armature.users_collection[0])
    else:
        ob = prop
    if grip is None and name in PROPS:
        grips = PROPS[name]["grips"]
        if bone is None:
            grip = PROPS[name]["default"]
        elif bone in HAND_BONES:
            grip = _auto_grip(armature, name, bone) or ("hand" if "hand" in grips else None)
        else:   # a grip that lives on that bone (either side for limb grips), e.g. Chest -> pocket
            plain = bone.replace("Left", "").replace("Right", "")
            grip = next((k for k, g in grips.items() if g["bone"] == bone or
                         (g["kind"] != "body" and g["bone"].replace("Left", "").replace("Right", "") == plain)), None)
    g = PROPS.get(name, {}).get("grips", {}).get(grip) if grip else None
    if g is not None and g["kind"] == "dangle":
        _dangle(ob, armature, bone if bone in HAND_BONES else g["bone"], g)
        ob["cast_grip"] = grip
        if not (ob.animation_data and ob.animation_data.action):
            ob.hide_render = ob.hide_viewport = False
        return ob
    if grip is not None:
        bone, M = grip_matrix(armature, name, grip, bone)
        local = armature.data.bones[bone].matrix_local.inverted() @ M
    else:
        if bone is None:
            raise ValueError(f"{name}: no grip known, pass bone=")
        local = Matrix.Identity(4)
    nudge = Matrix.LocRotScale(Vector(location or (0, 0, 0)), Euler(rotation or (0, 0, 0)),
                               Vector((scale,) * 3) if isinstance(scale, (int, float)) else Vector(scale or (1, 1, 1)))
    _parent_to_bone(ob, armature, bone, local @ nudge)
    ob["cast_grip"] = grip or ""
    if not (ob.animation_data and ob.animation_data.action):
        ob.hide_render = ob.hide_viewport = False
    return ob


def detach_prop(armature, prop, keep_world=True):
    """Unparent a prop (it stays where it is at the current frame), e.g. the
    mug Erik drops or the drawing taped to a column."""
    ob = _find_prop(armature, prop)
    mw = ob.matrix_world.copy()
    _clear_dangle(ob)
    ob.parent = None
    ob.parent_type = "OBJECT"
    ob.parent_bone = ""
    if keep_world:
        ob.matrix_world = mw
    return ob


def _key_visibility(ob, frame, visible):
    sc = bpy.context.scene
    ad = ob.animation_data
    first = not (ad and ad.action)
    if first and frame > sc.frame_start:
        ob.hide_render = ob.hide_viewport = visible      # opposite state until `frame`
        ob.keyframe_insert("hide_render", frame=sc.frame_start)
        ob.keyframe_insert("hide_viewport", frame=sc.frame_start)
    ob.hide_render = ob.hide_viewport = not visible
    ob.keyframe_insert("hide_render", frame=frame)
    ob.keyframe_insert("hide_viewport", frame=frame)
    faces._make_constant(ob)


def hide_prop(armature, prop, frame=None):
    """Hide a prop for the whole shot, or from `frame` on (keyed, so it can
    come back with show_prop(..., frame=))."""
    ob = _find_prop(armature, prop)
    if frame is None:
        ob.hide_render = ob.hide_viewport = True
    else:
        _key_visibility(ob, int(frame), False)
    return ob


def show_prop(armature, prop, frame=None):
    ob = _find_prop(armature, prop)
    if frame is None:
        ob.hide_render = ob.hide_viewport = False
    else:
        _key_visibility(ob, int(frame), True)
    return ob


def key_prop_grips(armature, prop, keys):
    """Animate a prop between grips on the SAME bone, e.g. Erik's glasses
    sliding down: key_prop_grips(erik, "glasses", [(1, "up"), (60, "nose_low")]).
    Linear interpolation between keys. For a switch between bones (pocket ->
    hand) use two copies and hide_prop/show_prop on the same frame."""
    ob = _find_prop(armature, prop)
    name = ob["cast_prop"]
    bone0 = None
    for frame, grip in keys:
        bone, M = grip_matrix(armature, name, grip)
        if bone0 and bone != bone0:
            raise ValueError(f"grips {keys} use different bones ({bone0}, {bone})")
        bone0 = bone
        _parent_to_bone(ob, armature, bone, armature.data.bones[bone].matrix_local.inverted() @ M)
        ob.rotation_mode = "QUATERNION"
        ob.rotation_quaternion = ob.matrix_basis.to_quaternion()
        ob.keyframe_insert("location", frame=int(frame))
        ob.keyframe_insert("rotation_quaternion", frame=int(frame))
    return ob


def screen_material(prop):
    """The emissive screen material of a tablet/phone copy (prop_tablet_screen...)."""
    for slot in prop.material_slots:
        if slot.material and slot.material.node_tree and "SCREEN" in slot.material.node_tree.nodes:
            return slot.material
    raise KeyError(f"{prop.name} has no screen material")


def set_screen(prop, image=None, color=None, strength=1.0):
    """Show an image (bpy Image or file path) or a flat colour on a tablet/phone
    screen. The screen is emissive (it glows in the dark); UVs cover the
    screen exactly, u along the long side for the tablet (landscape) and along
    the short side for the phone (portrait)."""
    mat = screen_material(prop)
    nt = mat.node_tree
    tex, em = nt.nodes["SCREEN"], nt.nodes["SCREEN_EMIT"]
    if isinstance(image, str):
        image = bpy.data.images.load(str(common.p(image)), check_existing=True)
    if image is not None:
        tex.image = image
        tex.interpolation = "Closest"
        if not em.inputs["Color"].is_linked:
            nt.links.new(tex.outputs["Color"], em.inputs["Color"])
    elif color is not None:
        for ln in list(em.inputs["Color"].links):
            nt.links.remove(ln)
        em.inputs["Color"].default_value = (*color[:3], 1.0)
    em.inputs["Strength"].default_value = strength
    return mat


# ----------------------------------------------------------------------------
# Crowd colour variants
# ----------------------------------------------------------------------------

def _apply_variant(arm, variant):
    """Recolour this copy's body texture: arm['psx_variants'] lists
    [{"from": rgb, "to": rgb}, ...] per variant (written by the builder)."""
    import numpy as np
    import characters
    import json
    table = arm.get("psx_variants")
    if not table:
        return
    if isinstance(table, str):
        table = json.loads(table)
    swaps = table[(int(variant) - 1) % len(table)]
    mesh = character_mesh(arm)
    mat = mesh.material_slots[0].material
    tex = next(n for n in mat.node_tree.nodes if n.type == "TEX_IMAGE")
    img = tex.image.copy()          # the appended copy may share nothing, but be safe
    img.pack()
    tex.image = img
    a = characters.image_array(img)
    rgb = a[..., :3].copy()
    for sw in swaps:
        src, dst = np.array(sw["from"]), np.array(sw["to"])
        near = np.linalg.norm(rgb - src, axis=-1) < 0.16
        k = (rgb[near].mean(axis=1) / max(src.mean(), 1e-3))[:, None]
        a[..., :3][near] = np.clip(dst * k, 0, 1)
    characters.write_array(img, a)
    arm["psx_variant"] = int(variant)
