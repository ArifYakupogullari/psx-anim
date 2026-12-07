"""Per-shot staging for "From Hybrid to Hive" (rough cut v0).

One function per shot, s_<scene>_<shot>(sh), called by shot.py after the camera mark is
applied. Positions are site metres (site_layout.py); characters face -Y at rotation 0,
so facing(dx, dy) turns them; Kimodo motions start at the rig's origin and travel along
the rig's local -Y (forward). Motion ids are the ones in gpu/prompts_film.yaml.
"""
import math

import bpy
from mathutils import Vector

import kit as K
import lighting
import site_layout as L
from shot import facing

D = math.radians
OFFICE_Z = L.CABIN_BASE + L.CABIN["H"] + 0.1          # 3.0: office floor
W_ = -math.pi / 2                                     # facing -X (west): screen-right in the side-scroller
SIDE_Y = L.PIT_CY
SIDE_LENS = 100.0                                     # side-scroller: ~21 m wide, ~12 m tall at the steps


# ---- shared helpers -----------------------------------------------------------------------------
def hips_local(sh, arm, f):
    sh.scene.frame_set(int(f))
    return arm.pose.bones["Hips"].head.copy()


def side_cam(sh, x, z=10.0, x1=None, z1=None, lens=None):
    """Side-scroller: the S6_C mark at the given x/z (tracks to x1/z1 if given). The north site
    fence stands between this camera and the pit, so it is hidden in these shots."""
    sh.hide("S3_fence", "S3_turnstile_rotor")
    y = sh.cam.location.y
    keys = [(1, (x, y, z), (x, SIDE_Y, z))]
    if x1 is not None or z1 is not None:
        x1, z1 = x if x1 is None else x1, z if z1 is None else z1
        keys.append((sh.N, (x1, y, z1), (x1, SIDE_Y, z1)))
    sh.cam_keys(keys, lens=[(1, lens)] if lens else None)


def jump(sh, arm, x_from, z_from, x_to, z_to, takeoff=44, land=69, start=1, apex=1.4):
    """Video-game jump between step tops, on top of Kimodo's jump (M12b v01, rig facing -X;
    takeoff ~f44, apex f51-61, landing ~f69 of the motion). x_from / x_to: where the body is at
    takeoff / landing. With the rig turned to -X the body's world x is rig_x + hips_local.y, so the
    rig object is keyed to land the body on x_to; the height arc rides on Kimodo's own hop."""
    t0, t1 = start - 1 + takeoff, start - 1 + land
    y0, y1 = hips_local(sh, arm, t0).y, hips_local(sh, arm, t1).y
    arm.location = (x_from - y0, arm.location.y, z_from)
    sh.key(arm, "location", [(t0, x_from - y0), (t1, x_to - y1)], index=0, interp="LINEAR")
    mid = (t0 + t1) // 2
    sh.key(arm, "location", [(t0, z_from), (mid, max(z_from, z_to) + apex), (t1, z_to)], index=2)
    sh.scene.frame_set(1)


def bee(sh, loc, scale=3.0):
    b = sh.prop("Bee", loc)
    b.scale = (scale,) * 3
    b["flap"] = 1.0
    return b


def follow_bone(sh, ob, arm, bone, offset=(0, 0, 0), f0=1, f1=None):
    """Glue ob to a bone's head (world) from f0 to f1 by baking location keys every frame
    (a per-frame callback would be overwritten by ob's own animation at render time)."""
    off = Vector(offset)
    f0 = max(1, f0)
    for f in range(f0, (f1 or sh.N) + 1):
        sh.scene.frame_set(f)
        ob.location = arm.matrix_world @ arm.pose.bones[bone].head + off
        ob.keyframe_insert("location", frame=f)
    sh.scene.frame_set(1)


def new_cam(sh, name, loc, target, lens=35.0):
    cam = K.camera(name, loc, target, lens=lens)
    cam.data.clip_start = 0.05
    return cam


def shake(sh, f0, f1, amp=0.08, cam=None):
    import random
    cam = cam or sh.cam
    rnd = random.Random(f0)
    base = cam.location.copy()
    for f in range(f0, f1 + 1, 2):
        k = amp * (1 - (f - f0) / max(1, f1 - f0))
        sh.key(cam, "location", [(f, base + Vector((rnd.uniform(-k, k), rnd.uniform(-k, k), rnd.uniform(-k, k))))],
               interp="LINEAR")
    sh.key(cam, "location", [(f1 + 2, base)], interp="LINEAR")


def paper(name, size=(0.42, 0.3)):
    mb = K.MB(name, max_edge=0)
    mb.card((0, 0, 0), size[0], size[1], K.flat("paper_sheet", (0.92, 0.92, 0.86)), double=True)
    return mb.build()


def glow_mat(name, rgb, strength=4.0):
    return K.flat(name, rgb, emit=strength)


# ---- Scene 1 ----------------------------------------------------------------------------------------
def s_1_1(sh):
    sh.dolly(14.0)                                            # slow push-in across the water


def s_1_2(sh):
    erik = sh.char("erik", (-57.8, 16.6, OFFICE_Z), 0.0, "M01_erik_lift", face=[(1, "proud")])
    sh.hold_prop(erik, "tablet", "RightHand")
    c0 = Vector((-57.4, 15.25, 3.86))                 # just above the desk top
    sh.cam_keys([(1, c0, (-57.8, 16.6, 4.15)), (sh.N, c0 + Vector((0, 0.1, 0.0)), (-57.8, 16.6, 4.3))],
                lens=[(1, 14.0)])
    sh.anchor("erik_head", (erik, "Head"))
    sh.anchor("tablet", (erik, "RightHand"))


def s_1_3(sh):
    sofia = sh.char("sofia", (-57.3, 16.25, OFFICE_Z), facing(1, -0.15), "M02_sofia_thumbs", face=[(1, "deadpan")])
    sh.hold_prop(sofia, "laptop", "LeftArm")
    sh.dolly(0.6)
    sh.anchor("sofia_head", (sofia, "Head"))


def s_1_4(sh):
    erik = sh.char("erik", (-57.8, 16.3, OFFICE_Z), 0.0, "X02_idle", face=[(1, "proud")])
    sh.hold_prop(erik, "tablet", "RightHand")
    sh.dolly(0.1)
    sh.anchor("erik_head", (erik, "Head"))


# ---- Scene 2 ----------------------------------------------------------------------------------------
def s_2_1(sh):
    erik = sh.char("erik", (-60.8, 15.1, 1.05), 0.0, "M03_erik_stairs", face=[(1, "proud")])
    sh.hold_prop(erik, "tablet", "RightHand")
    loc = sh.cam.location.copy()
    sh.cam_keys([(1, loc, (-60.8, 13.6, 3.2)), (sh.N, loc + Vector((0, -2.2, -0.6)), (-60.8, 11.8, 1.9))])
    sh.ground(erik, "follow")                 # Kimodo's stair is shallower than the cabin stair: feet on the treads
    sh.ground(erik, "lift")                   # then clear the step nosings the smoothing cut through


def s_2_2(sh):
    loc = sh.cam.location.copy()
    sh.cam_keys([(1, loc + Vector((12, -6, -14)), (-40.0, 0.0, 0.0)), (sh.N, loc, (-12.0, -3.0, 0.0))])


def s_2_3(sh):
    y, z = (L.SCAF_SOUTH_Y[0] + L.SCAF_SOUTH_Y[1]) / 2, 3 * L.SCAF_LIFT + 0.08     # deck boards on top of the lift
    for i, (who, x, d) in enumerate((("rev_b", -4.5, (0.6, -1)), ("rev_d", -3.3, (0.0, -1)), ("rev_f", -2.1, (-0.6, -1)))):
        a = sh.char(who, (x, y, z), facing(*d), "M04_rev_argue", var=i, face=[(1, "angry")])
        sh.hold_prop(a, f"drawing_{who[-1]}", "RightHand")
        sh.anchor(f"{who}_head", (a, "Head"))
    c0 = sh.cam.location.copy()
    tgt = (-3.3, y, z + 0.9)
    keys = []
    for k in range(4):
        ang = D(-25 + 18 * k)
        r = 3.9
        keys.append((1 + k * (sh.N - 1) // 3, (tgt[0] + r * math.sin(ang), y - r * math.cos(ang), c0.z), tgt))
    sh.cam_keys(keys, roll=D(12))


def s_2_4(sh):
    lasse = sh.char("lasse", (-18.55, 0.35, 0.15), W_, "M05_lasse_tape", face=[(1, "sceptical")])
    sheet = paper("S7_lasse_drawing")
    sheet.rotation_euler = (0, 0, D(90))
    sh.key(sheet, "location", [(1, Vector((-19.26, 0.0, 1.45))), (60, Vector((-19.26, 0.0, 1.45))),
                               (sh.N, Vector((-19.26, 0.02, 0.55)))])
    sh.hide("S7_lasse_drawing", frame=1, show_at=38)
    sh.anchor("lasse_head", (lasse, "Head"))


def s_2_5(sh):
    erik = sh.char("erik", (-45.9, -13.3, 0.0), facing(-1.6, -1.2), "X05_erik_look_up",
                   face=[(1, "neutral"), (150, "shocked")])
    tower_top = (-47.5, -14.5, L.PAPER_TOWER_H)
    loc = sh.cam.location.copy()
    # boots, then a slow tilt up the 50 m paper tower, holding on the top for the last second
    sh.cam_keys([(1, loc, (-45.9, -13.3, 0.25)), (45, loc, (-45.9, -13.3, 0.4)),
                 (sh.N - 30, loc, tower_top), (sh.N, loc, tower_top)])


def s_2_6(sh):
    pass                                                       # frozen wide (shots.yaml: freeze)


def s_2_7(sh):
    erik = sh.char("erik", (-46.2, -11.9, 0.0), facing(2.6, 3.0), "M07b_erik_sad_stand", face=[(1, "sad")])
    # Lasse walks in from screen left (M07 covers 4.1 m by f91, then pats), ending beside Erik
    d = Vector((-0.73, 0.68))
    end = Vector((-46.2, -11.9)) - d * 0.6
    st = end - d * 4.1
    lasse = sh.char("lasse", (st.x, st.y, 0.0), facing(d.x, d.y), "M07_lasse_pat")
    sh.hold_prop(erik, "drawing", "RightHand")
    sh.anchor("lasse_head", (lasse, "Head"))
    sh.anchor("erik_head", (erik, "Head"))


# ---- Scene 3 ----------------------------------------------------------------------------------------
SEAT = (-49.64, -5.77, 0.29)       # brick pallet (top 0.74 m, x -50.55..-49.45, y -6.4..-5.6): on its NE corner
SEAT_DIR = (1.0, 0.9)               # facing the S5_D / close-up cameras; feet hang off the corner


def seated_erik(sh, motion="M08_erik_slump", var=1, start=1, face="sad"):
    """Erik on the 0.74 m brick pallet. Kimodo's sitting pose is for a chair, so his feet would
    dangle ~30 cm up: a stack of cement bags in front of the pallet takes them."""
    erik = sh.char("erik", SEAT, facing(*SEAT_DIR), motion, var=var, start=start, face=[(1, face)])
    sh._grounded = getattr(sh, "_grounded", set()) | {erik.name}      # sits on the pallet: no lift pass
    mb = K.MB("S5_footrest", max_edge=0)
    cement = bpy.data.materials.get("cement") or K.flat("cement_bag", (0.72, 0.7, 0.62))
    d = Vector(SEAT_DIR).normalized()
    c = Vector(SEAT[:2]) + d * 0.42                                   # under the feet, just off the corner
    rot = math.atan2(d.y, d.x)
    for k, (dz, h, sx) in enumerate(((0.0, 0.14, 0.62), (0.14, 0.14, 0.56))):
        mb.box((c.x, c.y, dz + h / 2), (0.42, sx, h), cement, rot=rot + 0.08 * k)
    mb.build()
    return erik


def s_3_1(sh):
    erik = seated_erik(sh)
    sh.hold_prop(erik, "drawing", "RightHand")
    sh.hold_prop(erik, "tablet", "LeftHand")
    sh.dolly(2.2)


CLOSE_CAM = (Vector((-47.99, -4.17, 1.25)), Vector((-49.64, -5.77, 1.2)))     # 3.3 / 3.4: Erik + right shoulder


def s_3_2(sh):
    b = bee(sh, (-40.6, -12.9, 0.5), scale=1.6)
    pts = [(1, (-40.8, -13.0, 0.55)), (30, (-40.3, -12.2, 0.42)), (60, (-40.1, -11.6, 0.6)),
           (90, (-41.0, -11.0, 0.7)), (sh.N, (-43.5, -9.0, 1.2))]
    sh.key(b, "location", [(f, Vector(p)) for f, p in pts])
    sh.anchor("bee", b)


def s_3_3(sh):
    erik = seated_erik(sh, "M09_erik_turn_head", var=0, face="curious")
    sh.cam_keys([(1, CLOSE_CAM[0], CLOSE_CAM[1])])
    b = bee(sh, (-48.7, -4.9, 1.75), scale=1.4)
    sh.key(b, "location", [(1, Vector((-48.9, -5.0, 1.8))), (20, Vector((-49.3, -5.4, 1.55))),
                           (38, erik.matrix_world @ erik.pose.bones["RightArm"].head + Vector((0, 0, 0.11)))])
    follow_bone(sh, b, erik, "RightArm", (0.0, 0.0, 0.11), f0=40)
    sh.on(lambda f: b.__setitem__("flap", 0.0 if f >= 40 else 1.0))
    sh.anchor("bee", b)


def s_3_4(sh):
    erik = seated_erik(sh, "M09_erik_turn_head", var=0, start=-70, face="inspired")
    sh.cam_keys([(1, CLOSE_CAM[0], CLOSE_CAM[1]),
                 (sh.N, CLOSE_CAM[0] + (CLOSE_CAM[1] - CLOSE_CAM[0]) * 0.35, CLOSE_CAM[1])])
    b = bee(sh, (0, 0, 0), scale=1.4)
    b["flap"] = 0.0
    follow_bone(sh, b, erik, "RightArm", (0.0, 0.0, 0.11))
    beam = bpy.data.lights.new("SUNBEAM", "SPOT")
    beam.energy, beam.spot_size, beam.color = 0.0, D(14), (1.0, 0.9, 0.6)
    bob = bpy.data.objects.new("SUNBEAM", beam)
    sh.scene.collection.objects.link(bob)
    bob.location = (SEAT[0] + 1.5, SEAT[1] + 1.0, 14.0)
    bob.rotation_euler = (Vector(SEAT) + Vector((0, 0, 1)) - bob.location).to_track_quat("-Z", "Y").to_euler()
    beam.keyframe_insert("energy", frame=40)
    beam.energy = 2500.0
    beam.keyframe_insert("energy", frame=55)


def s_3_5(sh):
    seated_erik(sh, "M09_erik_turn_head", var=0, start=-80, face="inspired")
    b = bee(sh, (-49.6, -5.7, 1.5), scale=3.0)
    sh.key(b, "location", [(1, Vector((-49.75, -5.9, 1.4))), (20, Vector((-47.0, -3.0, 3.0))),
                           (60, Vector((-30.0, 8.5, 5.5))), (sh.N, Vector((-23.5, 12.6, 6.1)))])
    sh.key(b, "scale", [(1, Vector((3.0, 3.0, 3.0))), (sh.N, Vector((5.0, 5.0, 5.0)))])
    shake(sh, 30, sh.N, amp=0.12)
    sh.anchor("bee", b)


# ---- Scene 4 ----------------------------------------------------------------------------------------
STEPS = {3: (39.0, 4.0), 4: (33.0, 8.0), 5: (27.0, 12.0), 6: (21.0, 16.0)}


def s_4_1(sh):
    for i, n in enumerate((3, 4, 5, 6)):
        ob = bpy.data.objects[f"S6_step_{n}"]
        h = STEPS[n][1] + 3.0
        f0 = 15 + i * 25
        sh.key(ob, "location", [(1, Vector((ob.location.x, ob.location.y, -3.0 - h))),
                                (f0, Vector((ob.location.x, ob.location.y, -3.0 - h))),
                                (f0 + 40, Vector((ob.location.x, ob.location.y, -3.0)))])
    for i, (who, x) in enumerate((("rev_b", 43.6), ("rev_d", 42.4), ("rev_f", 41.2))):
        sh.char(who, (x, 7.4, 0.0), facing(0.3, -1), "M10_rev_fall", start=10 + 8 * i, var=i % 3, face=[(1, "angry")])
    b = bee(sh, (40.0, 8.0, 3.0), scale=3.0)
    sh.key(b, "location", [(1, Vector((40.0, 8.0, 3.0))), (130, Vector((30.0, 12.0, 14.0))),
                           (sh.N, Vector(tuple(bpy.data.objects["MARK_bee_land"].location)))])
    shake(sh, 10, 150, amp=0.06)


def s_4_2(sh):
    cam_at, look = Vector((28.6, 0.6, 0.9)), Vector((31.0, 9.0, 4.2))
    sh.cam_keys([(1, cam_at, look), (sh.N, cam_at + Vector((0.3, 0.6, 0.1)), look)])
    # stands up (M11 starts seated, rises by ~f120), then the knuckle crack
    erik = sh.char("erik", (30.0, 3.3, 0.0), facing(-0.35, -1), "M11_erik_knuckles", start=-78, face=[(1, "hyped")])
    sofia = sh.char("sofia", (34.6, 5.0, 0.0), facing(-1, 0), "X03_sofia_walk_laptop", start=40, face=[(1, "deadpan")])
    sh.hold_prop(sofia, "laptop", "LeftArm")
    sh.anchor("erik_head", (erik, "Head"))


def s_4_3(sh):
    side_cam(sh, 43.0, z=4.0, lens=SIDE_LENS)
    erik = sh.char("erik", (47.0, SIDE_Y, 0.0), W_, "M12a_erik_runup", face=[(1, "hyped")])
    sh.anchor("erik_head", (erik, "Head"))


# ---- Scene 5 ----------------------------------------------------------------------------------------
def s_5_1(sh):
    side_cam(sh, 44.0, z=4.0, x1=40.0, z1=6.0, lens=SIDE_LENS)
    erik = sh.char("erik", (46.5, SIDE_Y, 0.0), W_, "M12b_erik_jump", var=1, face=[(1, "hyped")])
    jump(sh, erik, 46.2, 0.0, 40.5, STEPS[3][1])
    sh.anchor("erik_head", (erik, "Head"))


def s_5_2(sh):
    x, z = STEPS[3]
    sh.cam_keys([(1, (39.6, 24.2, 6.3), (39.2, 16.5, 5.7)), (sh.N, (39.6, 23.6, 6.3), (39.2, 16.5, 5.9))])
    erik = sh.char("erik", (x + 1.3, 17.4, z), facing(0, 1), "M13_erik_stamp", face=[(1, "hyped")])
    hx, hy, hz = x - 1.0, 16.2, z + 1.5                  # floating mini building (bottom at hz)
    hologram(sh, (hx, hy, hz))
    stamp = sh.prop("ContractStamp", (hx, hy, z + 9.0))
    decal = bpy.data.objects.get("ContractDecal")        # travels with the stamp prop; readable side -Y
    face_z = hz + 1.45                                   # rubber face lands on the model's roof
    sh.key(stamp, "location", [(1, Vector((hx, hy, z + 9.0))), (30, Vector((hx, hy, z + 8.0))),
                               (66, Vector((hx, hy, z + 9.5))), (76, Vector((hx, hy, face_z))),
                               (90, Vector((hx, hy, face_z))), (110, Vector((hx, hy, z + 9.5)))])
    if decal:
        decal.location = (hx, hy + 1.05, hz + 0.75)
        decal.rotation_euler = (0, 0, math.pi)
        sh.on(lambda f: setattr(decal, "hide_render", f < 77))
    shake(sh, 76, 92, amp=0.18)
    sh.anchor("erik_head", (erik, "Head"))


def hologram(sh, center, scale=0.07):
    """Translucent-looking mini building floating above step 3 (5.2): a glowing wireframe copy."""
    src = bpy.data.objects.get("S7_building")
    ob = src.copy()
    ob.data = src.data.copy()
    sh.scene.collection.objects.link(ob)
    ob.scale = (scale,) * 3
    ob.location = center
    m = K.flat("holo_blue", (0.35, 0.75, 1.0), emit=2.5)
    ob.data.materials.clear()
    ob.data.materials.append(m)
    ob.modifiers.clear()
    w = ob.modifiers.new("holo_wire", "WIREFRAME")
    w.thickness = 0.35
    w.use_replace = True
    ob.name = "HOLOGRAM"
    sh.key(ob, "rotation_euler", [(1, Vector((0, 0, 0))), (sh.N, Vector((0, 0, D(40))))], interp="LINEAR")
    return ob


def s_5_3(sh):
    segs = [bpy.data.objects[f"S5_tower_{i:02d}"] for i in range(24) if f"S5_tower_{i:02d}" in bpy.data.objects]
    base = segs[0]
    sh.key(base, "rotation_euler", [(1, Vector((0, 0, 0))), (25, Vector((0, D(-2), 0))), (95, Vector((0, D(-84), 0)))])
    for s in segs[1:]:
        r0 = Vector(tuple(s.rotation_euler))
        sh.key(s, "rotation_euler", [(25, r0), (95, r0 + Vector((0, D(-0.6), 0)))])
    gull = bpy.data.objects.get("S5_tower_gull")
    if gull:
        sh.on(lambda f: f == 20 and setattr(gull, "parent", None))
        sh.key(gull, "location", [(20, gull.matrix_world.translation.copy()),
                                  (60, gull.matrix_world.translation + Vector((-20, 15, 8)))])
    lid = bpy.data.objects.get("S5_skip_lid")
    if lid:
        sh.key(lid, "rotation_euler", [(98, Vector(tuple(lid.rotation_euler))), (104, Vector((0, 0, 0)))])
    # quick cut to Lasse with his thermos, looking past the camera at the fallen tower
    lasse = sh.char("lasse", (-38.0, -4.0, 0.0), facing(-1, -1), "M14_lasse_sip", start=100, face=[(1, "surprised")])
    sh.hold_prop(lasse, "thermos", "RightHand")
    c2 = new_cam(sh, "CAM_5_3_lasse", (-39.3, -6.1, 1.55), (-38.0, -4.0, 1.55), 35)
    sh.at(108, lambda: setattr(sh.scene, "camera", c2))
    sh.on(lambda f: f >= 108 and sh.scene.camera is not c2 and setattr(sh.scene, "camera", c2))
    sh.anchor("lasse_head", (lasse, "Head"))


# ---- Scene 6 ----------------------------------------------------------------------------------------
def s_6_1(sh):
    side_cam(sh, 38.0, z=7.0, x1=35.0, z1=9.0, lens=SIDE_LENS)
    erik = sh.char("erik", (40.0, SIDE_Y, STEPS[3][1]), W_, "M12b_erik_jump", var=1, start=-15, face=[(1, "hyped")])
    jump(sh, erik, 37.0, STEPS[3][1], 34.5, STEPS[4][1], start=-15)


def s_6_2(sh):
    sh.char("erik", (33.0, SIDE_Y, STEPS[4][1]), facing(0, -1), "M15_erik_tap")
    x0, x1, y, z0, z1 = 6.5, 13.0, L.BLD["y0"] - 0.15, 1 * L.STOREY_H, 2 * L.STOREY_H
    outline(sh, "W204_outline", (x0, y, z0), (x1, y, z1), f_on=95)
    sh.anchor("wall_w204", [(x0, y, z0), (x1, y, z0), (x1, y, z1), (x0, y, z1)])


def outline(sh, name, p0, p1, f_on=1, t=0.12):
    mb = K.MB(name, max_edge=0)
    g = glow_mat("glow_green", (0.2, 1.0, 0.3), 6.0)
    (x0, y, z0), (x1, _, z1) = p0, p1
    for a, b in (((x0, y, z0), (x1, y, z0)), ((x1, y, z0), (x1, y, z1)), ((x1, y, z1), (x0, y, z1)), ((x0, y, z1), (x0, y, z0))):
        c = (Vector(a) + Vector(b)) / 2
        d = Vector(b) - Vector(a)
        mb.box(tuple(c), (abs(d.x) + t, t, abs(d.z) + t), g)
    ob = mb.build()
    sh.on(lambda f: setattr(ob, "hide_render", f < f_on))
    return ob


def s_6_3(sh):
    gl, gr = bpy.data.objects["S3_gate_L"], bpy.data.objects["S3_gate_R"]
    sh.key(gl, "rotation_euler", [(1, Vector((0, 0, 0))), (25, Vector((0, 0, D(-95))))])
    sh.key(gr, "rotation_euler", [(1, Vector((0, 0, 0))), (25, Vector((0, 0, D(95))))])
    paints = ("truck_orange", "truck_blue", "truck_orange")
    for i, (bx0, bx1) in enumerate(L.TRUCK_BAYS):
        bx = (bx0 + bx1) / 2
        tr = truck_ob(f"S3_truck_{i}", paints[i])
        tr.rotation_euler.z = -math.pi / 2                    # cab (local +x) leads, driving south
        f0 = 20 + i * 28
        sh.key(tr, "location", [(1, Vector((-30.0, 46.0, 0.0))), (f0, Vector((-30.0, 46.0, 0.0))),
                                (f0 + 30, Vector((-30.0, 30.0, 0.0))), (f0 + 60, Vector((bx, 19.5, 0.0)))])
    mats = sh.char("mats", (-26.0, 14.0, 0.0), facing(-0.6, 1.0), "X06_mats_thumbs", start=120, face=[(1, "happy")])
    sh.anchor("mats_head", (mats, "Head"))


# ---- Scene 7 ----------------------------------------------------------------------------------------
def truck_ob(name, paint="truck_orange"):
    """A flatbed truck object from the site builder (origin at the rear axle, cab toward local +x)."""
    import sys
    import shot
    sys.path.insert(0, str(shot.ROOT / "scripts" / "build"))
    import build_site as B
    defaults = {"dark": (0.08, 0.08, 0.09), "grey": (0.45, 0.45, 0.47), "glass_dark": (0.1, 0.13, 0.16),
                "rubber": (0.05, 0.05, 0.05), "truck_orange": (0.85, 0.42, 0.1), "truck_blue": (0.15, 0.3, 0.7),
                "timber": (0.55, 0.4, 0.25), "galv": (0.6, 0.62, 0.64)}
    for k, rgb in defaults.items():
        B.M[k] = bpy.data.materials.get(k) or K.flat(k, rgb)
    mb = K.MB(name, max_edge=0)
    B.truck(mb, (0.0, 0.0), 0.0, B.M[paint])
    return mb.build()


def s_7_1(sh):
    side_cam(sh, 32.0, z=11.0, x1=29.0, z1=13.0, lens=SIDE_LENS)
    erik = sh.char("erik", (34.0, SIDE_Y, STEPS[4][1]), W_, "M12b_erik_jump", var=1, start=-15, face=[(1, "hyped")])
    jump(sh, erik, 31.0, STEPS[4][1], 28.5, STEPS[5][1], start=-15)


def s_7_2(sh):
    """Toy takt train (scaled 2x so the wagon labels read) climbing the first floors of the model."""
    path = bpy.data.objects.get("S8_train_path")
    sh.cam.data.ortho_scale = 46.0
    sh.cam.location.x = 0.0
    if not path:
        return
    root = sh.prop("TaktTrain", tuple(path.location))
    S = 2.0
    length = _curve_length(path)
    cars = sorted([o for o in root.children if o.get("train_offset") is not None], key=lambda o: o["train_offset"])
    for ob in cars:
        off = S * float(ob["train_offset"]) / max(length, 1e-6)
        ob.parent = None
        ob.location = (0, 0, 0)
        ob.rotation_euler = (0, 0, 0)
        ob.scale = (S, S, S)
        c = ob.constraints.new("FOLLOW_PATH")
        c.target = path
        c.use_fixed_location = True
        c.use_curve_follow = True
        c.forward_axis = "TRACK_NEGATIVE_Y"
        c.up_axis = "UP_Z"
        for f, v in ((1, 0.08 - off), (sh.N, 0.62 - off)):
            c.offset_factor = min(1.0, max(0.0, v))
            c.keyframe_insert("offset_factor", frame=f)
        if ob.animation_data and ob.animation_data.action:
            for fc in shot_fcurves(ob.animation_data.action):
                for kp in fc.keyframe_points:
                    kp.interpolation = "LINEAR"
    sh.anchor("train", cars[0])


def _curve_length(ob):
    sp = ob.data.splines[0]
    pts = [ob.matrix_world @ Vector(p.co[:3]) for p in (sp.points if len(sp.points) else sp.bezier_points)]
    return sum((pts[i + 1] - pts[i]).length for i in range(len(pts) - 1))


def s_7_3(sh):
    sofia = sh.char("sofia", (-57.0, 15.5, OFFICE_Z), facing(1.0, 0.4), "M16_sofia_wave", start=60,
                    face=[(1, "deadpan"), (70, "small_smile")])
    notes = [o for o in bpy.data.objects if o.name.startswith("S2_note_")]
    for i, n in enumerate(sorted(notes, key=lambda o: o.name)):
        f0 = 5 + i * 3
        p0 = n.location.copy()
        p1 = Vector((-56.0 - (i % 5) * 0.4, 14.9, 4.3 + (i % 3) * 0.2))
        p2 = Vector((-45.0 + (i % 7) * 2.0, -2.0 - (i % 4) * 3.0, 9.0 + (i % 5)))
        sh.key(n, "location", [(1, p0), (f0, p0), (f0 + 25, p1), (f0 + 70, p2)])
        sh.key(n, "rotation_euler", [(f0, Vector(tuple(n.rotation_euler))), (f0 + 70, Vector((D(80), D(i * 37), D(i * 23))))])
    sh.anchor("sofia_head", (sofia, "Head"))


# ---- Scene 8 ----------------------------------------------------------------------------------------
def s_8_1(sh):
    side_cam(sh, 26.0, z=15.0, x1=23.0, z1=17.0, lens=SIDE_LENS)
    erik = sh.char("erik", (28.0, SIDE_Y, STEPS[5][1]), W_, "M12b_erik_jump", var=1, start=-15, face=[(1, "hyped")])
    jump(sh, erik, 25.0, STEPS[5][1], 22.5, STEPS[6][1], start=-15)
    sh.light_at(1, "day", fog=sh.fog)
    sh.light_at(70, "night", fog=(30, 140))
    key = bpy.data.objects.new("NIGHT_key", bpy.data.lights.new("NIGHT_key", "POINT"))
    key.data.energy, key.data.color, key.data.shadow_soft_size = 2500.0, (0.75, 0.82, 1.0), 1.0
    key.location = (23.5, 24.0, 21.0)                     # cold work light on the top step, from the camera side
    sh.scene.collection.objects.link(key)
    sh.on(lambda f: setattr(key, "hide_render", f < 70))
    y = sh.cam.location.y
    sh.cam_keys([(105, (23.4, y, 16.8), (23.4, SIDE_Y, 16.8)), (sh.N, (23.0, y, 17.0), (23.0, SIDE_Y, 30.0))])
    sh.anchor("erik_head", (erik, "Head"))


def s_8_2(sh):
    import props
    spot = sh.prop("Spot", (-15.5, 3.75, 0.15), rot=facing(1, 0))
    speed = props.key_trot(spot, 1, sh.N, period=14, travel=True)
    dist = speed * sh.N
    c0 = sh.cam.location.copy()
    sh.cam_keys([(1, c0, (c0.x + 12, 3.75, 0.55)), (sh.N, c0 + Vector((dist, 0, 0)), (c0.x + dist + 12, 3.75, 0.55))])
    lidar_sweep(sh, 3.75)


def lidar_sweep(sh, y):
    mb = K.MB("LIDAR_band", max_edge=0)
    g = glow_mat("lidar_green", (0.2, 1.0, 0.35), 5.0)
    for x in L.COL_X:
        for yy in L.COL_Y:
            mb.box((x, yy, 0.0), (0.5, 0.5, 0.03), g)
    ob = mb.build()
    sh.key(ob, "location", [(1, Vector((0, 0, 0.2))), (60, Vector((0, 0, 3.0))), (61, Vector((0, 0, 0.2))),
                            (120, Vector((0, 0, 3.0))), (121, Vector((0, 0, 0.2))), (sh.N, Vector((0, 0, 3.0)))],
           interp="LINEAR")


def s_8_3(sh):
    cam = new_cam(sh, "CAM_8_3", (31.4, -8.6, 1.1), (31.0, -14.75, 1.6), 24)
    sh.scene.camera = sh.cam = cam
    door = bpy.data.objects.get("S10_door")
    if door:
        sh.key(door, "location", [(1, door.location.copy()), (12, door.location.copy()), (45, door.location + Vector((0, 0, 2.3)))])
    drones = sorted([o for o in bpy.data.objects if o.name.startswith("S10_drone_")], key=lambda o: o.name)
    for i, d in enumerate(drones):
        d.scale = (1.7,) * 3
        f0 = 45 + i * 6
        p0 = d.location.copy()
        p1 = Vector((31.0 + ((i % 3) - 1) * 0.9, -13.6, 1.4 + (i % 2) * 0.5))             # out through the door
        p2 = Vector((31.0 + ((i % 4) - 1.5) * 3.0, -10.5 + (i // 4) * 1.5, 6.0 + (i % 3) * 1.5))
        p3 = p2 + Vector(((i % 3 - 1) * 5.0, -1.5 - (i % 4) * 1.0, 9.0 + (i % 5) * 2.0))
        sh.key(d, "location", [(1, p0), (f0, p0), (f0 + 14, p1), (f0 + 45, p2), (f0 + 110, p3)])
    sh.cam_keys([(1, cam.location.copy(), (31.0, -14.75, 1.6)), (60, cam.location.copy(), (31.0, -14.5, 2.0)),
                 (sh.N, cam.location.copy(), (31.0, -12.0, 10.0))])


def s_8_4(sh):
    cx, cy, r = -6.0, 2.5, 21.0
    g = glow_mat("hex_glow", (0.3, 1.0, 0.5), 6.0)
    pts = [Vector((cx + r * math.cos(D(60 * k + 30)), cy + r * math.sin(D(60 * k + 30)), 22.0)) for k in range(7)]
    for k in range(6):
        m2 = K.MB(f"HEXSEG_{k}", max_edge=0)
        a, b = pts[k], pts[k + 1]
        c, d = (a + b) / 2, b - a
        m2.box(tuple(c), (d.length, 0.7, 0.3), g, rot=math.atan2(d.y, d.x))
        s = m2.build()
        sh.on(lambda f, s=s, k=k: setattr(s, "hide_render", f < 10 + k * 18))


def move_set_part(obname, lo, hi, offset, name):
    """Split the faces of a merged set mesh that lie inside the box lo..hi (world) into their own
    object and move it by offset (e.g. one chair out of the office props)."""
    import bmesh
    src = bpy.data.objects[obname]
    part = src.copy()
    part.data = src.data.copy()
    part.name = name
    for c in src.users_collection:
        c.objects.link(part)
    mw = src.matrix_world

    def inside(f):
        return all(all(lo[i] <= (mw @ v.co)[i] <= hi[i] for i in range(3)) for v in f.verts)
    for ob, keep_inside in ((src, False), (part, True)):
        bm = bmesh.new()
        bm.from_mesh(ob.data)
        kill = [f for f in bm.faces if inside(f) != keep_inside]
        bmesh.ops.delete(bm, geom=kill, context="FACES")
        bm.to_mesh(ob.data)
        bm.free()
    part.location += Vector(offset)
    return part


def tuck_chair():
    """8.5 / 8.6 (next morning): the desk chair is pushed in, clearing Erik's way from the door; the
    calendar on the (hidden) north wall would float in front of the camera, so it goes too."""
    move_set_part("S2_props", (-57.2, 16.75, 3.6), (-55.4, 17.1, 4.9), (0.0, 0.0, 0.0), "S2_calendar").hide_render = True
    return move_set_part("S2_props", (-58.4, 15.35, 2.98), (-57.1, 16.9, 3.7), (0.0, -0.6, 0.0), "S2_chair_tucked")


OFFICE_MORNING_CAM = ((-56.3, 18.4, 4.45), (-56.5, 15.2, 3.7), 18.0)   # S2_E moved east: Erik's walk and Spot in frame


def s_8_5(sh):
    tuck_chair()
    sh.cam_keys([(1, OFFICE_MORNING_CAM[0], OFFICE_MORNING_CAM[1])], lens=[(1, OFFICE_MORNING_CAM[2])])
    erik = sh.char("erik", (-59.5, 16.4, OFFICE_Z), facing(1, 0), "M18_erik_drop_cheer", face=[(1, "neutral")])   # north of the desk chair
    sh.hold_prop(erik, "mug", "RightHand")
    sh.light_at(1, "sunrise", fog=sh.fog)
    sh.anchor("tablet_screen", (-57.8, 14.95, 3.78))


def s_8_6(sh):
    tuck_chair()
    sh.cam_keys([(1, OFFICE_MORNING_CAM[0], OFFICE_MORNING_CAM[1])], lens=[(1, OFFICE_MORNING_CAM[2])])
    erik = sh.char("erik", (-59.5, 16.4, OFFICE_Z), facing(1, 0), "M18_erik_drop_cheer", start=-110,
                   face=[(1, "shocked"), (60, "delighted")])
    sh.play(erik, "M19_erik_pat_dog", start=110)
    import props
    spot = sh.prop("Spot", (-55.65, 16.15, OFFICE_Z), rot=facing(-1, 0.2))
    props.key_sit(spot, 1, 20)
    props.key_wiggle(spot, 20, sh.N, period=8, amp=0.2)
    sh.anchor("erik_head", (erik, "Head"))


# ---- Scene 9 ----------------------------------------------------------------------------------------
def s_9_1(sh):
    cam = new_cam(sh, "CAM_9_1", (-27.5, 2.3, 1.55), (-27.5, -3.0, 1.2), 28)
    sh.scene.camera = sh.cam = cam
    erik = sh.char("erik", (-25.5, -3.0, 0.0), facing(-1, 0), "X01_erik_walk_phone")
    sh.hold_prop(erik, "phone", "RightHand")
    sh.cam_keys([(1, cam.location.copy(), (-26.5, -3.0, 1.2)), (sh.N, cam.location + Vector((-7.0, 0, 0)), (-34.0, -3.0, 1.2))])
    sh.anchor("phone", (erik, "RightHand"))


def s_9_3(sh):
    m = bpy.data.objects["MARK_S9_pelle"].location
    pelle = sh.char("pelle", (m.x, m.y, m.z), facing(-0.4, -1.25), "M20_pelle_fix", face=[(1, "happy")])
    sh.hold_prop(pelle, "wrench", "RightHand")
    pipe = bpy.data.objects.get("S9_copper_pipe")
    if pipe:
        sh.key(pipe, "location", [(1, pipe.location.copy()), (55, pipe.location.copy()), (62, pipe.location + Vector((0, 0.3, 0)))])
    sh.anchor("pelle_head", (pelle, "Head"))


# ---- Scene 10 ---------------------------------------------------------------------------------------
def s_10_1(sh):
    side_cam(sh, 19.0, z=17.0, lens=SIDE_LENS)
    erik = sh.char("erik", (22.0, SIDE_Y, STEPS[6][1]), W_, "M21_erik_no_step", face=[(1, "confused")])
    sh.anchor("erik_head", (erik, "Head"))


def honeycomb(sh, f0=1, f1=150, r_max=120.0, size=4.0):
    """Amber hex outlines over the site (no fill, so the site shows through), revealed in rings
    spreading from the top of the stairs."""
    cx, cy = STEPS[6][0], L.PIT_CY
    R = size / 2
    rings = {}
    g = glow_mat("hive_amber", (1.0, 0.62, 0.15), 4.0)
    for i in range(-45, 46):
        for j in range(-35, 36):
            x = cx + i * 1.5 * R
            y = cy + j * math.sqrt(3) * R + (math.sqrt(3) * R / 2 if i % 2 else 0)
            d = math.hypot(x - cx, y - cy)
            if d > r_max:
                continue
            rings.setdefault(int(d // 12), []).append((x, y))
    nmax = max(rings) + 1
    for k, cells in rings.items():
        mb = K.MB(f"HIVE_ring_{k:02d}", max_edge=0)
        for x, y in cells:
            pts = [Vector((x + 0.94 * R * math.cos(D(60 * a)), y + 0.94 * R * math.sin(D(60 * a)), 0.2)) for a in range(6)]
            for a in range(6):
                p, q = pts[a], pts[(a + 1) % 6]
                c, dd = (p + q) / 2, q - p
                mb.box(tuple(c), (dd.length, 0.14, 0.05), g, rot=math.atan2(dd.y, dd.x), max_edge=0)
        ob = mb.build()
        fk = f0 + int((f1 - f0) * k / nmax)
        sh.on(lambda f, ob=ob, fk=fk: setattr(ob, "hide_render", f < fk))


def s_10_2(sh):
    x, z = STEPS[6]
    erik = sh.char("erik", (x + 0.5, SIDE_Y, z), facing(0, -1), "X02_idle", face=[(1, "confused")])
    sh.cam_keys([(1, (x + 0.5, SIDE_Y - 4.0, z + 2.2), (x + 0.5, SIDE_Y, z + 1.6)),
                 (sh.N, (x + 0.5, SIDE_Y - 6.0, 120.0), (x + 0.5, SIDE_Y, z))])
    honeycomb(sh, 20, sh.N)


def s_10_3(sh):
    honeycomb(sh, 1, 2)
    tgt = (0.0, 0.0, 0.0)
    r, z = 86.0, 55.0
    keys = []
    for k in range(5):
        a = D(-135 + 20 * k)
        keys.append((1 + k * (sh.N - 1) // 4, (tgt[0] + r * math.cos(a), tgt[1] + r * math.sin(a), z), tgt))
    sh.cam_keys(keys)


def s_10_4(sh):
    honeycomb(sh, 1, 2)
    for i in range(5):
        a = sh.char("worker", (-30.0 + i * 1.2, -2.0, 0.0), facing(0, -1), "X07_crew_ready", start=90 + i * 3)
        if i == 2:
            sh.anchor("crew", (a, "Head"))


def s_10_5(sh):
    cam = new_cam(sh, "CAM_10_5", (-50.0, -9.1, 1.75), (-51.0, -11.0, 1.65), 40)
    sh.scene.camera = sh.cam = cam
    erik = sh.char("erik", (-51.0, -11.0, 0.0), facing(0.5, 1), "X05_erik_look_up", face=[(1, "smug")])
    right, view = Vector((-0.89, 0.46)), Vector((-0.46, -0.89))
    e = Vector((-51.0, -11.0))
    s_end, l_end = e + right * 1.0 + view * 0.3, e - right * 1.0 + view * 0.3
    s_st, l_st = s_end + right * 0.55, l_end - right * 0.55          # X04 steps 0.55 m forward
    sofia = sh.char("sofia", (s_st.x, s_st.y, 0.0), facing(-right.x, -right.y), "X04_step_in", start=40,
                    face=[(1, "small_smile")])
    lasse = sh.char("lasse", (l_st.x, l_st.y, 0.0), facing(right.x, right.y), "X04_step_in", var=1, start=46,
                    face=[(1, "grin")])
    sh.play(lasse, "M22_lasse_plane", start=95)
    b = bee(sh, (-49.0, -8.0, 3.0), scale=1.5)
    sh.key(b, "location", [(1, Vector((-49.0, -8.0, 3.0))), (30, Vector((-50.8, -10.7, 2.1)))])
    follow_bone(sh, b, erik, "Head", (0, 0, 0.32), f0=32)
    sh.on(lambda f: b.__setitem__("flap", 0.0 if f >= 32 else 1.0))
    sh.cam_keys([(1, cam.location.copy(), (-51.0, -11.0, 1.7)), (50, cam.location.copy(), (-51.0, -11.0, 1.7)),
                 (sh.N, Vector((-48.6, -6.6, 2.1)), (-51.0, -11.0, 1.3))], lens=[(1, 40), (sh.N, 26)])
    sh.anchor("sofia_head", (sofia, "Head"))


def s_10_6(sh):
    sh.dolly(-16.0)


def shot_fcurves(action):
    import shot
    return shot._fcurves(action)
