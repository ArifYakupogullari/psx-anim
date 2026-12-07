"""Checks the cast files and the cast API, and renders one test frame.

    scripts/tools/run_blender.sh - scripts/tools/test_cast.py [-- --frame 45]

1. Every characters/<name>.blend has testguy's armature: same bone names,
   parents and rest pose (heads/tails within 0.1 mm).
2. motions/retargeted/test_wave_v00__testguy.blend plays on erik unchanged:
   every F-Curve resolves on erik's rig and the evaluated pose at --frame
   matches testguy's pose with the same action.
3. Tri budget (300-1,200 body tris) and the face atlas of every character.
4. API: append_character several times per scene (workers with colour
   variants, rev_b/d/f), set_expressions keyed independently on two copies,
   hide_prop/show_prop keyed, key_prop_grips (glasses up -> nose_low),
   attach_prop with new=True and with the names staging.py uses, set_screen.
5. Renders erik playing test_wave at --frame -> renders/cast/test_wave_erik.png
   (with the API test state: glasses keyed down to the nose, a second tablet
   with a green screen in the left hand, face "delighted").
Exits 1 if a check fails.
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "lib"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import bpy  # noqa: E402
from mathutils import Vector  # noqa: E402

import cast  # noqa: E402
import common  # noqa: E402
import faces  # noqa: E402
import preview_cast  # noqa: E402
import psx  # noqa: E402

WAVE = "motions/retargeted/test_wave_v00__testguy.blend"
FAILS = []


def check(ok, what):
    common.log(("ok   " if ok else "FAIL ") + what)
    if not ok:
        FAILS.append(what)
    return ok


def append_testguy():
    with bpy.data.libraries.load(str(common.p("characters", "testguy.blend")), link=False) as (src, dst):
        dst.collections = list(src.collections)
    for c in dst.collections:
        if not any(c.name in p.children for p in dst.collections):
            bpy.context.scene.collection.children.link(c)
    return next(o for c in dst.collections for o in c.all_objects if o.type == "ARMATURE")


def rest(arm):
    return {b.name: (b.parent.name if b.parent else None, b.head_local.copy(), b.tail_local.copy())
            for b in arm.data.bones}


def same_rest(a, b, tol=1e-4):
    if set(a) != set(b):
        return False
    return all(a[k][0] == b[k][0] and (a[k][1] - b[k][1]).length < tol and (a[k][2] - b[k][2]).length < tol
               for k in a)


def fcurve_paths(action):
    return {fc.data_path for fc in faces._fcurves(action)}


def mapping_x(arm):
    mat = faces.face_material(cast.character_mesh(arm))
    return round(mat.node_tree.nodes[faces.FACE_MAPPING].inputs["Location"].default_value[0], 4)


def main():
    ap = common.parser(__doc__.splitlines()[0])
    ap.add_argument("--frame", type=int, default=45)
    ap.add_argument("--out", default="renders/cast/test_wave_erik.png")
    args = common.parse(ap)
    common.reset_scene()
    sc = bpy.context.scene

    # 1 + 3: rig, budget, faces
    guy = append_testguy()
    guy.location = (-3, 0, 0)
    ref = rest(guy)
    rigs = {}
    for k, name in enumerate(cast.CAST):
        arm = cast.append_character(name, location=(k * 2.0, 6.0, 0))
        rigs[name] = arm
        check(same_rest(rest(arm), ref), f"{name}: testguy armature ({len(arm.data.bones)} SOMA bones, same rest)")
        tris = arm.get("tris_body", 0)
        check(300 <= tris <= 1200, f"{name}: {tris} body tris")
        names = cast.expressions(arm)
        pngs = sorted(p.stem for p in common.p("faces", cast.face_folder(arm)).glob("*.png"))
        check(names == pngs and "neutral" in names, f"{name}: faces/{cast.face_folder(arm)} {names}")

    # 2: the test action on erik
    erik = rigs["erik"]
    erik.location = (0, 0, 0)
    act = cast.assign_action(erik, WAVE)
    bad = [p for p in fcurve_paths(act) if p.startswith("pose.bones")
           and erik.path_resolve(p.rsplit(".", 1)[0], False) is None]
    check(not bad, f"test_wave: all {len(fcurve_paths(act))} F-Curve paths resolve on erik_rig {bad[:3]}")
    guy.animation_data_create()
    guy.animation_data.action = act
    guy.animation_data.action_slot = act.slots[0]
    sc.frame_set(args.frame)
    err = max((erik.pose.bones[b.name].matrix.to_translation() - guy.pose.bones[b.name].matrix.to_translation()).length
              for b in guy.data.bones)
    check(err < 1e-4, f"test_wave f{args.frame}: erik pose = testguy pose (max bone offset {err * 1000:.3f} mm)")
    hand = erik.matrix_world @ erik.pose.bones["RightHand"].head
    check(hand.z > (erik.matrix_world @ erik.pose.bones["Head"].head).z - 0.3,
          f"test_wave f{args.frame}: right hand raised (z {hand.z:.2f} m)")

    # 4: API
    workers = [cast.append_character("worker", location=(k * 1.2, -6.0, 0), variant=k) for k in range(6)]
    check(len({w.name for w in workers}) == 6 and len({cast.character_mesh(w).name for w in workers}) == 6,
          "append_character x6 (worker): independent copies")
    tex = [next(n for n in cast.character_mesh(w).material_slots[0].material.node_tree.nodes
                if n.type == "TEX_IMAGE").image for w in workers]
    check(len({t.name for t in tex[1:]}) == 5 and tex[1] != tex[0], "worker variants 1-5: own recoloured textures")
    revs = [cast.append_character(n, location=(k * 1.2, -9.0, 0)) for k, n in enumerate(("rev_b", "rev_d", "rev_f"))]
    for r, n in zip(revs, ("rev_b", "rev_d", "rev_f")):
        cast.assign_action(r, "motions/retargeted/M04_rev_argue_v00__testguy.blend")
        ob = cast.attach_prop(r, f"drawing_{n[-1]}", "RightHand")       # as scripts/film/staging.py calls it
        check(ob["cast_prop"] == f"drawing_rev_{n[-1]}" and ob.parent == r and ob["cast_grip"] == "hand",
              f"{n}: attach_prop('drawing_{n[-1]}', 'RightHand') -> own drawing_rev_{n[-1]} (dangle grip)")
    r = revs[0]
    r.rotation_euler.z = 2.0                       # turned after attaching, as staging does
    ob = cast.character_props(r)["drawing_rev_b"]
    ups, dists = [], []
    for f in range(1, 181, 20):
        sc.frame_set(f)
        ups.append(ob.matrix_world.to_3x3().normalized().col[2].z)
        dists.append((ob.matrix_world.translation - r.matrix_world @ r.pose.bones["RightHand"].tail).length)
        front = ob.matrix_world.to_3x3().normalized().col[1].dot(r.matrix_world.to_3x3().normalized().col[1])
    check(min(ups) > 0.999 and max(dists) < 0.45 and front > 0.999,
          f"REV drawing on M04: upright (min z {min(ups):.3f}), facing the rig's front, "
          f"within {max(dists):.2f} m of the fingers")
    cast.set_expressions(revs[0], [(1, "neutral"), (20, "angry")])
    cast.set_expressions(revs[1], [(1, "angry"), (20, "neutral")])
    sc.frame_set(25)
    a, b = mapping_x(revs[0]), mapping_x(revs[1])
    sc.frame_set(5)
    c, d = mapping_x(revs[0]), mapping_x(revs[1])
    check(a == d and b == c and a != b, f"set_expressions on two copies independent (f25: {a}/{b}, f5: {c}/{d})")

    glasses = cast.character_props(erik)["glasses"]
    cast.hide_prop(erik, "glasses", frame=60)
    cast.show_prop(erik, "glasses", frame=90)
    vis = []
    for f in (1, 59, 60, 89, 90):
        sc.frame_set(f)
        vis.append(not glasses.hide_render)
    check(vis == [True, True, False, False, True], f"hide_prop f60 / show_prop f90 keyed: visible {vis}")
    cast.key_prop_grips(erik, "glasses", [(1, "up"), (40, "nose_low")])
    sc.frame_set(1)
    z_up = glasses.matrix_world.translation.z
    sc.frame_set(40)
    z_low = glasses.matrix_world.translation.z
    check(z_up - z_low > 0.1, f"key_prop_grips glasses up -> nose_low (z {z_up:.3f} -> {z_low:.3f})")

    own = cast.character_props(erik)["tablet"]
    t2 = cast.attach_prop(erik, "tablet", "LeftHand", new=True)
    check(t2 != own and t2.parent_bone == "LeftHand" and own.parent_bone == "Chest",
          "attach_prop(new=True): second tablet in LeftHand, own stays in the pocket")
    mat = cast.set_screen(t2, color=(0.1, 0.8, 0.3), strength=2.0)
    check(mat != cast.screen_material(own) and mat.name.startswith("prop_tablet_screen"),
          f"set_screen on the new tablet only ({mat.name})")
    pelle = rigs["pelle"]
    w = cast.attach_prop(pelle, "wrench", "RightHand")
    check(w["cast_prop"] == "pipe_wrench" and len([o for o in pelle.children if o.get("cast_prop")]) == 1,
          "attach_prop('wrench') -> Pelle's own pipe_wrench")
    lasse = rigs["lasse"]
    cast.assign_action(lasse, "motions/retargeted/M14_lasse_sip_v00__testguy.blend")
    th = cast.attach_prop(lasse, "thermos", "RightHand")
    check(th.parent_bone == "RightHand" and th["cast_grip"] in ("hand", "hanging"),
          f"attach_prop(lasse, 'thermos', 'RightHand') appended, grip {th['cast_grip']}")
    sofia = rigs["sofia"]
    lap = cast.attach_prop(sofia, "laptop", "LeftArm")
    check(lap.parent_bone == "LeftArm" and lap["cast_grip"] == "under_arm", "attach_prop(sofia, 'laptop', 'LeftArm')")
    cast.attach_prop(erik, "drawing", "RightHand")
    check("drawing_crumpled" in cast.character_props(erik), "attach_prop('drawing') -> drawing_crumpled")
    cast.detach_prop(erik, "drawing")
    check("drawing_crumpled" not in cast.character_props(erik), "detach_prop")

    # 5: one rendered frame of erik waving (others moved out of the way)
    for ob in list(sc.objects):
        if ob.type == "ARMATURE" and ob not in (erik,):
            ob.location.x += 200
    cam = preview_cast.ground_and_light()
    psx.apply(sc, psx.PSXSettings(fog=False))
    sc.frame_set(args.frame)
    cast.set_expression(erik, "delighted")
    hp = erik.matrix_world @ erik.pose.bones["Hips"].head
    preview_cast.TMP = common.p(args.out)
    preview_cast.TMP.parent.mkdir(parents=True, exist_ok=True)
    preview_cast.render(cam, hp + Vector((1.9, -4.3, 0.45)), hp + Vector((0, 0, 0.15)), 40)
    check(preview_cast.TMP.exists(), f"rendered {args.out} (frame {args.frame})")

    common.log(f"{len(FAILS)} failed" if FAILS else "all cast checks passed")
    if FAILS:
        sys.exit(1)


main()
