"""Build and render one shot of the film inside the shared site scene.

    scripts/tools/run_blender.sh scenes/site.blend scripts/film/shot.py -- --shot 2.4 [--frames 1,30] [--out renders/film]
    scripts/tools/run_blender.sh scenes/site.blend scripts/film/shot.py -- --all [--from 3.1]

Per shot: read scripts/film/shots.yaml, apply the camera mark (its lighting state, fog
and hidden objects), run the shot's staging function from scripts/film/staging.py
(cast with retargeted Kimodo actions, camera moves, animated set pieces), then render
frames 1..N to renders/film/<shot>/####.png at 480x270 plus anchors.json (screen
positions of named things, for the 2D overlays). Card shots (cam: card) render nothing.

Each shot starts from a fresh copy of the site file, so shots never leak into each other.
"""
import json
import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "lib"))
sys.path.insert(0, str(ROOT / "scripts" / "film"))
import bpy  # noqa: E402
from bpy_extras.object_utils import world_to_camera_view  # noqa: E402
from mathutils import Vector  # noqa: E402

import common  # noqa: E402
import lighting  # noqa: E402

FPS = 30
SITE = ROOT / "scenes" / "site.blend"
RETARGETED = ROOT / "motions" / "retargeted"
CHAR_DIR = ROOT / "characters"
RIG = "testguy"                      # every cast member shares this skeleton


def load_shots():
    """shots.yaml is the edited source; Blender's Python has no PyYAML, so it reads the JSON copy:
        ruby -ryaml -rjson -e 'puts JSON.pretty_generate(YAML.load_file(ARGV[0]))' \
            scripts/film/shots.yaml > scripts/film/shots.json"""
    y, j = ROOT / "scripts/film/shots.yaml", ROOT / "scripts/film/shots.json"
    if y.stat().st_mtime > j.stat().st_mtime + 1:
        common.log("WARNING: shots.yaml is newer than shots.json; regenerate the JSON (see load_shots)")
    return json.loads(j.read_text())["shots"]


def facing(dx, dy):
    """rotation_z that turns a character (front = -Y at rest) to face direction (dx, dy)."""
    return math.atan2(dx, -dy)


class Shot:
    def __init__(self, spec):
        self.spec = spec
        self.id = spec["id"]
        self.N = int(round(float(spec["dur"]) * FPS))
        self.scene = bpy.context.scene
        self.cam = bpy.data.objects.get(f"CAM_{spec['cam']}") if spec.get("cam") != "card" else None
        self.callbacks = []          # f(frame) before each frame renders
        self.anchors = {}            # name -> f(frame) -> point or object
        self.chars = {}
        self.light = spec.get("light") or (self.cam.get("light", "day") if self.cam else "day")
        self.fog = tuple(self.cam.get("fog", (25, 120))) if self.cam else (25, 120)
        self._actions = {}

    # ---- setup ---------------------------------------------------------------------------
    def setup(self):
        sc = self.scene
        sc.frame_start, sc.frame_end = 1, self.N
        sc.render.fps = FPS
        if self.cam:
            sc.camera = self.cam
            for n in [n.strip() for n in str(self.cam.get("hide", "")).split(",") if n.strip()]:
                self.hide(n)
        lighting.apply_state(sc, self.light, fog=self.fog)

    def hide(self, *names, frame=None, show_at=None):
        """Hide objects (whole shot, or from `frame` on; show again at `show_at`)."""
        for n in names:
            ob = bpy.data.objects.get(n)
            if ob is None:
                continue
            if frame is None and show_at is None:
                ob.hide_render = True
            else:
                f0 = frame or 1
                self.callbacks.append(lambda f, ob=ob, f0=f0, f1=show_at: setattr(
                    ob, "hide_render", f >= f0 and (f1 is None or f < f1)))

    # ---- cast ------------------------------------------------------------------------------
    def char(self, name, loc=(0, 0, 0), rot=0.0, motion=None, start=1, speed=1.0, var=0, face=None):
        """Put a cast member in the scene (falls back to the placeholder rig until the cast
        file exists) and optionally play a motion. rot: rotation_z (see facing())."""
        arm = _append_character(name)
        arm.location = loc
        arm.rotation_euler = (0, 0, rot)
        _psx_wobble(arm)
        self.chars[name if name not in self.chars else f"{name}.{len(self.chars)}"] = arm
        if motion:
            self.play(arm, motion, start=start, speed=speed, var=var)
        if face:
            self.faces(arm, face)
        return arm

    def action(self, motion, var=0):
        key = f"{motion}_v{var:02d}"
        if key not in self._actions:
            path = RETARGETED / f"{key}__{RIG}.blend"
            if not path.exists():
                raise FileNotFoundError(f"{path} (retarget the run first)")
            with bpy.data.libraries.load(str(path), link=False) as (src, dst):
                dst.actions = list(src.actions)
            self._actions[key] = dst.actions[0]
        return self._actions[key]

    def play(self, arm, motion, start=1, speed=1.0, var=0, blend=6, hold=True, carry=True):
        """Add a motion as an NLA strip from `start`; later calls cross-fade in over `blend` frames.
        Kimodo motions start at the rig's origin, so place the rig where the motion begins.
        carry: a later motion would restart at the rig origin (a visible jump back to where the first
        motion began), so the rig is keyed across the cross-fade to carry the body on from where it
        is (position on the ground, and heading)."""
        act = self.action(motion, var)
        ad = arm.animation_data or arm.animation_data_create()
        first = len(ad.nla_tracks) == 0
        f0, f1 = int(start), int(start) + max(1, int(blend))
        if not first and carry:
            p0, yaw0 = self._hips(arm, f0)
            self.scene.frame_set(f0)
            loc0, rot0 = arm.location.copy(), arm.rotation_euler.z
        tr = ad.nla_tracks.new()
        st = tr.strips.new(act.name, int(start), act)
        if hasattr(st, "action_slot") and act.slots:
            st.action_slot = act.slots[0]
        st.scale = 1.0 / speed
        st.extrapolation = "HOLD" if (first and hold) else "HOLD_FORWARD"
        if not first:
            st.blend_in = blend
        if not first and carry:
            _, yaw1 = self._hips(arm, f1)
            dyaw = (yaw0 - yaw1 + math.pi) % (2 * math.pi) - math.pi
            if abs(dyaw) > math.radians(4):
                self.key(arm, "rotation_euler", [(f0, rot0), (f1, rot0 + dyaw)], index=2, interp="LINEAR")
            p1, _ = self._hips(arm, f1)
            d = p0 - p1
            d.z = 0.0
            if d.length > 0.02:
                self.key(arm, "location", [(f0, loc0), (f1, loc0 + d)], interp="LINEAR")
            self.scene.frame_set(1)
        return st

    def _hips(self, arm, f):
        """World position of the hips and heading (yaw of the hips' side axis) at frame f."""
        self.scene.frame_set(int(f))
        m = arm.matrix_world @ arm.pose.bones["Hips"].matrix
        side = m.to_3x3() @ Vector((1, 0, 0))
        return m.translation.copy(), math.atan2(side.y, side.x)

    def faces(self, arm, keys):
        """keys: [(frame, expression)]; no-op until the cast's faces exist."""
        try:
            import cast
            cast.set_expressions(arm, keys)
        except Exception as e:  # noqa: BLE001
            common.log(f"faces skipped for {arm.name}: {e}")

    def hold_prop(self, arm, prop, bone="RightHand"):
        try:
            import cast
            ob = cast.attach_prop(arm, prop, bone)
            _psx_wobble(arm)
            return ob
        except Exception as e:  # noqa: BLE001
            common.log(f"prop {prop} skipped: {e}")

    # ---- set pieces and props ----------------------------------------------------------------------
    def prop(self, name, loc=(0, 0, 0), rot=0.0):
        import props
        root = props.append_prop(name, location=loc)
        root.rotation_euler.z = rot
        return root

    def key(self, ob, path, frames_values, index=-1, interp="BEZIER"):
        """Keyframe ob.<path> at [(frame, value), ...]."""
        if isinstance(ob, str):
            ob = bpy.data.objects[ob]
        for f, v in frames_values:
            target = ob
            attr = path
            if "." in path:
                head, attr = path.rsplit(".", 1)
                target = ob.path_resolve(head)
            setattr(target, attr, v) if index < 0 else getattr(target, attr).__setitem__(index, v)
            ob.keyframe_insert(path, index=index, frame=f)
        if ob.animation_data and ob.animation_data.action:
            for fc in _fcurves(ob.animation_data.action):
                if fc.data_path == path:
                    for kp in fc.keyframe_points:
                        kp.interpolation = interp
        return ob

    def on(self, fn):
        self.callbacks.append(fn)

    def at(self, frame, fn):
        self.callbacks.append(lambda f, fn=fn, f0=frame: f == f0 and fn())

    def light_at(self, frame, state, fog=None):
        """Switch lighting state from `frame` on (works when rendering starts mid-shot too)."""
        if not hasattr(self, "_light_keys"):
            self._light_keys = []

            def go(f):
                past = [k for k in self._light_keys if k[0] <= f]
                if past:
                    _, st, fg = max(past, key=lambda k: k[0])
                    if (self.scene.get("light_state"), self.scene.get("light_fog")) != (st, str(fg)):
                        lighting.apply_state(self.scene, st, fog=fg)
                        self.scene["light_fog"] = str(fg)
            self.callbacks.append(go)
        self._light_keys.append((frame, state, fog or self.fog))

    # ---- grounding -----------------------------------------------------------------------------------
    FEET = ("LeftFoot", "RightFoot", "LeftToeBase", "RightToeBase")
    EFFECTS = ("HIVE_", "HEXSEG", "LIDAR_band", "W204_outline", "HOLOGRAM", "SUNBEAM", "NIGHT_key",
               "Bee", "Spot", "Drone", "TaktTrain", "ContractStamp", "ContractDecal", "S3_truck_")

    def _ray_hidden(self):
        """Objects the floor rays must ignore: every cast member's meshes and props, flying props, effects."""
        obs = set()
        for arm in self.chars.values():
            obs |= set(arm.children_recursive)
            for c in arm.users_collection:
                if c is not self.scene.collection:
                    obs |= set(c.all_objects)
        obs |= {o for o in bpy.data.objects if o.name.startswith(self.EFFECTS)}
        return [o for o in obs if o.type != "ARMATURE" and not o.hide_viewport]

    def ground(self, arm, mode="lift", f0=1, f1=None, smooth=2):
        """Bake the rig's height so the feet meet the set's floor (ray cast under each foot joint).
        mode 'lift': only raise the rig where a foot sinks into the floor (landings, uneven decks).
        mode 'follow': put the lowest foot on the floor every frame (stairs, slopes).
        Kimodo grounds motions on a flat floor at the rig's origin; this adapts them to the set."""
        f1 = f1 or self.N
        self._grounded = getattr(self, "_grounded", set()) | {arm.name}
        hide = self._ray_hidden()
        for o in hide:
            o.hide_viewport = True
        sole = min([b.head_local.z for b in arm.data.bones if b.name in self.FEET] +
                   [b.tail_local.z for b in arm.data.bones if b.name in self.FEET] or [0.0])
        frames, corr, zs = list(range(f0, f1 + 1)), [], []
        worst = [0.0, 0, "", ""]
        try:
            for f in frames:
                self.scene.frame_set(f)
                dg = bpy.context.evaluated_depsgraph_get()
                gaps = []
                for b in self.FEET:
                    pb = arm.pose.bones.get(b)
                    if not pb:
                        continue
                    for q in (pb.head, pb.tail):
                        w = arm.matrix_world @ q
                        hit, loc, _n, _i, hob, _m = self.scene.ray_cast(dg, w + Vector((0, 0, 0.25)), Vector((0, 0, -1)), distance=6.0)
                        if hit:
                            gaps.append((w.z - sole) - loc.z)
                            if (w.z - sole) - loc.z < worst[0]:
                                worst[:] = [(w.z - sole) - loc.z, f, hob.name, b]
                zs.append(arm.location.z)
                if not gaps:
                    corr.append(0.0)
                elif mode == "follow":
                    corr.append(-min(gaps))
                else:
                    corr.append(max(0.0, -min(gaps)))
        finally:
            for o in hide:
                o.hide_viewport = False
        n = len(corr)
        if mode == "lift":                     # widen each lift a little so it never under-corrects
            corr = [max(corr[max(0, i - smooth):i + smooth + 1]) for i in range(n)]
        corr = [sum(corr[max(0, i - smooth):i + smooth + 1]) / len(corr[max(0, i - smooth):i + smooth + 1]) for i in range(n)]
        if max(abs(c) for c in corr) < 0.01:
            self.scene.frame_set(1)
            return 0.0
        for f, z, c in zip(frames, zs, corr):
            arm.location.z = z + c
            arm.keyframe_insert("location", index=2, frame=f)
        if arm.animation_data and arm.animation_data.action:
            for fc in _fcurves(arm.animation_data.action):
                if fc.data_path == "location" and fc.array_index == 2:
                    for kp in fc.keyframe_points:
                        kp.interpolation = "LINEAR"
        self.scene.frame_set(1)
        common.log(f"shot {self.id}: grounded {arm.name} ({mode}), max {max(corr, key=abs) * 100:+.1f} cm"
                   f" (deepest {-worst[0] * 100:.1f} cm at f{worst[1]}, {worst[3]} over {worst[2]})")
        return max(corr, key=abs)

    def ground_all(self):
        """Lift pass for every cast member the staging did not ground itself."""
        done = getattr(self, "_grounded", set())
        for arm in self.chars.values():
            if arm.name not in done:
                self.ground(arm, "lift")

    # ---- camera --------------------------------------------------------------------------------------
    def cam_keys(self, keys, lens=None, roll=0.0):
        """keys: [(frame, location, target)], absolute; target may be None (keep mark rotation).
        roll: Dutch angle in radians (positive = clockwise on screen)."""
        cam = self.cam
        prev = None
        for f, loc, tgt in keys:
            cam.location = loc
            if tgt is not None:
                d = Vector(tgt) - Vector(loc)
                q = d.to_track_quat("-Z", "Y")
                if roll:
                    from mathutils import Quaternion
                    q = q @ Quaternion((0, 0, 1), -roll)
                e = q.to_euler("XYZ", prev) if prev is not None else q.to_euler()
                cam.rotation_euler = prev = e
            cam.keyframe_insert("location", frame=f)
            cam.keyframe_insert("rotation_euler", frame=f)
        if lens:
            for f, v in lens:
                cam.data.lens = v
                cam.data.keyframe_insert("lens", frame=f)

    def dolly(self, dist, f0=1, f1=None, target=None):
        """Push in (dist > 0) / pull back along the mark's view direction."""
        f1 = f1 or self.N
        loc0 = self.cam.location.copy()
        fwd = self.cam.matrix_world.to_quaternion() @ Vector((0, 0, -1))
        self.cam_keys([(f0, loc0, target), (f1, loc0 + fwd * dist, target)])

    def mark_target(self, dist=10.0):
        return self.cam.location + (self.cam.matrix_world.to_quaternion() @ Vector((0, 0, -dist)))

    # ---- anchors ---------------------------------------------------------------------------------------
    def anchor(self, name, what):
        """what: an object, a (object, bone) pair, a 3D point, or f(frame) -> point."""
        self.anchors[name] = what

    def _screen(self, what):
        if callable(what):
            what = what(self.scene.frame_current)
        if isinstance(what, list):                      # a polygon: one screen point per corner
            return [self._screen(tuple(p)) for p in what]
        if isinstance(what, tuple) and len(what) == 2 and hasattr(what[0], "pose"):
            ob, bone = what
            p = ob.matrix_world @ ob.pose.bones[bone].head
        elif hasattr(what, "matrix_world"):
            p = what.matrix_world.translation
        else:
            p = Vector(what)
        v = world_to_camera_view(self.scene, self.scene.camera, p)
        return [round(v.x * 480, 1), round((1 - v.y) * 270, 1)]

    # ---- render ----------------------------------------------------------------------------------------
    def render(self, out_dir, frames=None):
        out = pathlib.Path(out_dir) / self.id
        out.mkdir(parents=True, exist_ok=True)
        sc = self.scene
        f0, f1 = frames or (1, self.N)
        anchors = {k: [] for k in self.anchors}
        freeze = self.spec.get("freeze")
        for f in range(f0, f1 + 1):
            sc.frame_set(f)
            for cb in self.callbacks:
                cb(f)
            for k, w in self.anchors.items():
                anchors[k].append(self._screen(w))
            path = out / f"{f:04d}.png"
            if freeze and f > f0:
                import shutil
                shutil.copyfile(out / f"{f0:04d}.png", path)
                continue
            sc.render.filepath = str(path)
            bpy.ops.render.render(write_still=True)
        if self.anchors:
            (out / "anchors.json").write_text(json.dumps({"frames": self.N, "first": f0, "anchors": anchors}))
        common.log(f"shot {self.id}: frames {f0}-{f1} -> {out}")


# ---- helpers ----------------------------------------------------------------------------------------------
def _fcurves(action):
    try:
        return list(action.fcurves)
    except AttributeError:          # Blender 5 layered actions
        out = []
        for layer in action.layers:
            for strip in layer.strips:
                for bag in strip.channelbags:
                    out.extend(bag.fcurves)
        return out


_APPENDED = {}


def _psx_wobble(arm):
    """Give a cast member (body + attached props) the same PSX vertex snap as the set, using the
    scene's stored PSX settings. Only the wobble modifier: re-running psx.apply would reset the
    world and compositor that the lighting state has set."""
    import psx
    try:
        st = dict(bpy.context.scene.get("psx_settings", {}))
        fields = set(getattr(psx.PSXSettings, "__dataclass_fields__", {}))
        s = psx.PSXSettings(**{k: (tuple(v) if hasattr(v, "__len__") and not isinstance(v, str) else v)
                               for k, v in st.items() if k in fields})
    except Exception:  # noqa: BLE001
        s = psx.PSXSettings()
    group = bpy.data.node_groups.get(psx.WOBBLE_GROUP)
    for o in [arm] + list(arm.children_recursive):
        if o.type == "MESH" and not o.get("psx_no_wobble"):
            psx.set_flat_shading(o)
            psx.add_wobble(o, s, group)


def _append_character(name):
    """Append characters/<name>.blend (or the placeholder rig) and return its armature."""
    try:
        import cast
        return cast.append_character(name)
    except Exception as e:  # noqa: BLE001
        if name not in _APPENDED:
            common.log(f"cast '{name}' not available ({e}); using placeholder rig")
            _APPENDED[name] = True
    path = CHAR_DIR / f"{RIG}.blend"
    before = set(bpy.data.objects)
    with bpy.data.libraries.load(str(path), link=False) as (src, dst):
        dst.collections = list(src.collections)
    top = [c for c in dst.collections if not any(c in p.children.values() for p in dst.collections)]
    for c in top:
        bpy.context.scene.collection.children.link(c)
    new = [o for o in bpy.data.objects if o not in before]
    arm = next(o for o in new if o.type == "ARMATURE")
    arm.name = f"CAST_{name}"
    return arm


def main():
    ap = common.parser(__doc__.splitlines()[0])
    ap.add_argument("--shot", default="")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--from", dest="from_", default="")
    ap.add_argument("--frames", default="", help="f0,f1 (default: whole shot), or 'mid' for one middle frame")
    ap.add_argument("--out", default="renders/film")
    a = common.parse(ap)
    import staging
    shots = load_shots()
    ids = [s["id"] for s in shots]
    if a.all:
        todo = ids[ids.index(a.from_):] if a.from_ else ids
    else:
        todo = [x.strip() for x in a.shot.split(",") if x.strip()]
    frames = tuple(int(x) for x in a.frames.split(",")) if a.frames and a.frames != "mid" else None
    for sid in todo:
        spec = next(s for s in shots if s["id"] == sid)
        if spec.get("cam") == "card":
            common.log(f"shot {sid}: card (overlay only), nothing to render")
            continue
        bpy.ops.wm.open_mainfile(filepath=str(SITE))
        sh = Shot(spec)
        sh.setup()
        fn = getattr(staging, "s_" + sid.replace(".", "_"), None)
        if fn:
            try:
                fn(sh)
                sh.ground_all()
            except Exception:  # noqa: BLE001
                import traceback
                common.log(f"shot {sid}: STAGING FAILED\n{traceback.format_exc()}")
                if not a.all:
                    raise
        else:
            common.log(f"shot {sid}: no staging yet, camera mark only")
        if a.frames == "mid":
            frames = (sh.N // 2, sh.N // 2)
        try:
            sh.render(common.p(a.out), frames)
        except Exception as e:  # noqa: BLE001
            common.log(f"shot {sid}: RENDER FAILED {e!r}")
            if not a.all:
                raise


if __name__ == "__main__":
    main()
