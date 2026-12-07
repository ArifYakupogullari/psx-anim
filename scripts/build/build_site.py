"""Build the shared site scene: every physical set (S1-S10) plus the S8 dollhouse,
camera marks for every set, light groups and the PSX look -> scenes/site.blend.

    scripts/tools/run_blender.sh - scripts/build/build_site.py -- [--stair-view north|south] [--out scenes/site.blend]
    scripts/tools/run_blender.sh scenes/site.blend scripts/tools/render_marks.py -- [--only S6] [--out renders/sets]

Layout numbers live in scripts/lib/site_layout.py; textures in textures.py;
the mesh kit in kit.py; lighting states in lighting.py. Static geometry is one
object per zone; things that move or hide per shot are separate objects
(doors, gate leaves, skip lid, tower segments, steps, notes, drones, crane).
Camera marks are cameras named CAM_<set>_<mark> with custom properties:
shots, light (state), fog [start, end], hide [object names], note.
"""
import math
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "lib"))
import bpy  # noqa: E402
import numpy as np  # noqa: E402
from mathutils import Matrix, Vector  # noqa: E402

import common  # noqa: E402
import kit as K  # noqa: E402
import lighting  # noqa: E402
import packs  # noqa: E402
import psx  # noqa: E402
import site_layout as L  # noqa: E402
import textures as T  # noqa: E402

M = {}
RAD = math.radians


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------

def rects_minus(r, holes):
    """Split rect (x0, y0, x1, y1) into cells along hole edges; drop cells inside holes."""
    x0, y0, x1, y1 = r
    xs = sorted({x0, x1, *[v for h in holes for v in (h[0], h[2]) if x0 < v < x1]})
    ys = sorted({y0, y1, *[v for h in holes for v in (h[1], h[3]) if y0 < v < y1]})
    out = []
    for i in range(len(xs) - 1):
        for j in range(len(ys) - 1):
            cx, cy = (xs[i] + xs[i + 1]) / 2, (ys[j] + ys[j + 1]) / 2
            if any(h[0] < cx < h[2] and h[1] < cy < h[3] for h in holes):
                continue
            out.append((xs[i], ys[j], xs[i + 1], ys[j + 1]))
    return out


def R(d):
    return (d["x0"], d["y0"], d["x1"], d["y1"])


def floor_quad(mb, r, z, mat, tile=4.0, max_edge=None):
    x0, y0, x1, y1 = r
    mb.quad((x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z), mat, tile=tile, max_edge=max_edge)


def rod(mb, p0, p1, t, mat, t2=None):
    """Thin box from p0 to p1 (t x t2 cross-section)."""
    p0, p1 = Vector(p0), Vector(p1)
    d = p1 - p0
    rot = Vector((0, 1, 0)).rotation_difference(d.normalized()).to_matrix().to_4x4()
    mb.box((0, 0, 0), (t, d.length, t2 or t), mat, matrix=Matrix.Translation((p0 + p1) / 2) @ rot, max_edge=0)


def lbox(mb, W, c, s, mat, **kw):
    mb.box((0, 0, 0), s, mat, matrix=W @ Matrix.Translation(c), **kw)


def lcyl(mb, W, c, r, h, mat, axis="Z", **kw):
    rot = {"Z": Matrix.Identity(4), "X": Matrix.Rotation(RAD(90), 4, "Y"), "Y": Matrix.Rotation(RAD(-90), 4, "X")}[axis]
    mb.cyl(None, r, h, mat, matrix=W @ Matrix.Translation(c) @ rot, **kw)


def light(name, loc, group, energy, color=(1, 1, 1), radius=0.2, cutoff=None, col=None):
    ob = K.point_light(name, loc, energy=energy, color=color, radius=radius, col=col)
    ob["light_group"] = group
    if cutoff:
        ob.data.use_custom_distance = True
        ob.data.cutoff_distance = cutoff
    return ob


def card_facing(pos, target):
    """rot (about Z) so a K.MB.card at pos faces target."""
    d = Vector(target) - Vector(pos)
    return math.atan2(d.x, -d.y)


# ----------------------------------------------------------------------------
# materials
# ----------------------------------------------------------------------------

def materials():
    t = T.get
    F = K.flat
    M.update(
        concrete=K.mat("concrete", t("concrete_board")),
        slab=K.mat("slab", t("concrete_slab")),
        quay=K.mat("quay", t("concrete_quay")),
        mud=K.mat("mud", t("mud")),
        asphalt=K.mat("asphalt", t("asphalt")),
        puddle=K.mat("puddle", t("puddle"), alpha=True),
        water=K.mat("water", t("water"), scroll=(0.0004, 0.00025)),
        cabin=K.mat("cabin", t("cabin_yellow")),
        cont_green=K.mat("cont_green", t("container_green")),
        cont_rust=K.mat("cont_rust", t("container_rust")),
        rollup=K.mat("rollup", t("rollup")),
        timber=K.mat("timber", t("timber")),
        ply=K.mat("ply", t("plywood")),
        galv=K.mat("galv", t("galvanised")),
        rust=K.mat("rust", t("rust_metal")),
        net_green=K.mat("net_green", t("netting_green"), alpha=True),
        net_blue=K.mat("net_blue", t("netting_blue"), alpha=True),
        crane_lat=K.mat("crane_lat", t("crane_lattice"), alpha=True),
        hoist_lat=K.mat("hoist_lat", t("hoist_lattice"), alpha=True),
        starter=K.mat("starter", t("starter_bars"), alpha=True),
        fence=K.mat("fence", t("fence_mesh"), alpha=True),
        tarp=K.mat("tarp", t("tarp_blue")),
        bricks=K.mat("bricks", t("bricks")),
        plaster=K.mat("plaster", t("plasterboard")),
        cement=K.mat("cement", t("cement_bag")),
        binders=K.mat("binders", t("binder_spines")),
        paper=K.mat("paper", t("paper_ribbon"), scroll=(0.0, 0.004)),
        vinyl=K.mat("vinyl", t("vinyl")),
        laminate=K.mat("laminate", t("laminate")),
        hazard=K.mat("hazard", t("hazard")),
        skip=K.mat("skip", t("skip_yellow")),
        rubber=K.mat("rubber", t("rubber")),
        glass=K.mat("glass", t("window_view")),
        sign=K.mat("sign", t("site_sign")),
        banner=K.mat("banner", t("tower_banner")),
        whiteboard=K.mat("whiteboard", t("whiteboard")),
        calendar=K.mat("calendar", t("calendar")),
        office_sign=K.mat("office_sign", T.text_tex("office_sign", "PLATSKONTOR", 64, 12, (1, 1, 1),
                                                     (0.15, 0.25, 0.55, 1.0))),
        bb_crane=K.mat("bb_crane", t("bb_port_crane"), alpha=True),
        bb_ware=K.mat("bb_ware", t("bb_warehouses"), alpha=True),
        bb_city=K.mat("bb_city", t("bb_city"), alpha=True),
        # lamps: lamp_<group>[.variant] (lighting.py switches them)
        lamp_flood=K.mat("lamp_flood", None, color=(1.0, 0.8, 0.5), emit=6.0),
        lamp_door=K.mat("lamp_door", None, color=(0.9, 0.96, 1.0), emit=4.0),
        lamp_work=K.mat("lamp_interior.work", None, color=(1.0, 0.85, 0.6), emit=3.0),
        lamp_tube=K.mat("lamp_interior.tube", None, color=(0.93, 0.97, 1.0), emit=3.0),
        lamp_shaft=K.mat("lamp_interior.shaft", None, color=(1.0, 0.9, 0.7), emit=4.0),
        pad=K.mat("lamp_container.pad", None, color=(0.25, 0.55, 1.0), emit=5.0),
        screen=K.mat("lamp_container.screen", T.screen("drone_screen", "READY\n12/12", w=40, h=24), emit=4.0),
        nav_red=K.mat("lamp_nav.red", None, color=(1.0, 0.12, 0.1), emit=8.0),
        nav_green=K.mat("lamp_nav.green", None, color=(0.15, 1.0, 0.25), emit=8.0),
        copper=K.mat("copper_glow", None, color=(1.0, 0.45, 0.12), emit=2.5),
        # flat colours
        crane_yellow=F("crane_yellow", (0.95, 0.72, 0.08)),
        white=F("white", (0.88, 0.88, 0.86)),
        dark=F("dark", (0.12, 0.12, 0.13)),
        grey=F("grey", (0.45, 0.46, 0.48)),
        inner=F("container_inner", (0.25, 0.27, 0.28)),
        pipe_red=F("pipe_red", (0.75, 0.1, 0.08)),
        tray=F("tray_yellow", (0.9, 0.75, 0.1)),
        desk=F("desk_wood", (0.72, 0.6, 0.42)),
        truck_orange=F("truck_orange", (0.9, 0.42, 0.08)),
        truck_white=F("truck_white", (0.85, 0.86, 0.86)),
        glass_dark=F("glass_dark", (0.12, 0.16, 0.2)),
        boat_hull=F("boat_hull", (0.65, 0.2, 0.1)),
        toilet=F("toilet_blue", (0.2, 0.4, 0.7)),
        mixer=F("mixer_orange", (0.92, 0.45, 0.1)),
        barrow=F("barrow_green", (0.2, 0.45, 0.25)),
        hat_white=F("hat_white", (0.95, 0.95, 0.93)),
        hat_yellow=F("hat_yellow", (0.95, 0.8, 0.1)),
        hat_blue=F("hat_blue", (0.15, 0.35, 0.8)),
        plant=F("plant_green", (0.35, 0.45, 0.2)),
        pot=F("pot_brown", (0.5, 0.3, 0.18)),
        paint_yellow=F("paint_yellow", (0.92, 0.78, 0.12)),
        poche=F("poche", (0.07, 0.07, 0.08)),
        rail=F("rail_grey", (0.35, 0.35, 0.38)),
        gull=F("gull_white", (0.92, 0.92, 0.9)),
        plotter=F("plotter_grey", (0.3, 0.31, 0.33)),
    )
    for i, c in enumerate([(1.0, 0.92, 0.3), (1.0, 0.55, 0.7), (0.55, 0.9, 0.45), (0.45, 0.75, 1.0), (1.0, 0.65, 0.25)]):
        M[f"note{i}"] = F(f"note_{i}", c)
    for i, c in enumerate([(0.95, 0.85, 0.7), (0.75, 0.88, 0.95), (0.85, 0.95, 0.78), (0.95, 0.8, 0.85)]):
        M[f"tint{i}"] = F(f"takt_tint_{i}", c)
    for n, c in L.STEP_COLORS.items():
        M[f"step{n}"] = K.mat(f"step_{n}", T.block_noise(f"block_{n}", c))
        M[f"digit{n}"] = K.mat(f"digit_{n}", T.digit(n), alpha=True, unlit=True, emit=2.0)


# ----------------------------------------------------------------------------
# zones
# ----------------------------------------------------------------------------

def ground(col):
    f = L.FENCE
    mb = K.MB("SITE_ground", max_edge=2.0)
    pit = (L.PIT["x0"], L.PIT["y0"], L.PIT["x1"], L.PIT["y1"])
    for r in rects_minus((f["x0"], f["y0"], f["x1"], f["y1"]), [pit, R(L.BLD)]):
        floor_quad(mb, r, 0.0, M["mud"], tile=4.0)
    qe = L.QUAY_EDGE_Y
    floor_quad(mb, (-140, qe, 140, f["y0"]), 0.0, M["quay"], tile=3.0, max_edge=4)
    mb.quad((-140, qe, L.WATER_Z - 0.4), (140, qe, L.WATER_Z - 0.4), (140, qe, 0), (-140, qe, 0), M["quay"],
            tile=3.0, max_edge=4)
    floor_quad(mb, (-140, f["y0"], f["x0"], f["y1"]), 0.0, M["asphalt"], tile=6.0, max_edge=6)
    floor_quad(mb, (f["x1"], f["y0"], 140, f["y1"]), 0.0, M["asphalt"], tile=6.0, max_edge=6)
    floor_quad(mb, (-140, f["y1"], 140, L.STREET["y0"]), 0.0, M["slab"], tile=2.0, max_edge=4)
    floor_quad(mb, (-140, L.STREET["y0"], 140, L.STREET["y1"]), 0.0, M["asphalt"], tile=4.0, max_edge=4)
    floor_quad(mb, (-140, L.STREET["y1"], 140, 95), 0.0, M["asphalt"], tile=8.0, max_edge=8)
    for x in np.arange(-58, 48, 12.0):      # mooring bollards on our quay
        mb.cyl((x, qe + 0.45, 0), 0.2, 0.5, M["dark"], n=6)
    return mb.build(col)


def gull(name, col, loc, rot=0.0):
    mb = K.MB(name, max_edge=0)
    mb.box((0, 0, 0), (0.42, 0.1, 0.1), M["gull"])
    mb.box((0.25, 0, 0.03), (0.1, 0.08, 0.08), M["gull"])
    for s in (1, -1):
        mb.poly([(-0.08, 0, 0.02), (0.1, 0, 0.02), (-0.02, 0.55 * s, 0.14)], M["gull"])
    mb.poly([(-0.2, 0.05, 0), (-0.2, -0.05, 0), (-0.33, 0, 0.01)], M["dark"])
    ob = mb.build(col)
    ob.location = loc
    ob.rotation_euler.z = rot
    return ob


def harbour(col):
    # water: its own object, slow vertex wave (goes through the PSX snap like everything else)
    w = K.MB("S1_water", max_edge=8.0)
    floor_quad(w, (-300, -260, 300, L.QUAY_EDGE_Y), L.WATER_Z, M["water"], tile=6.0, max_edge=8.0)
    wob = w.build(col)
    wave = wob.modifiers.new("Wave", "WAVE")
    wave.height, wave.width, wave.narrowness, wave.speed = 0.12, 5.0, 1.2, 0.015
    wave.use_normal = False
    wave.use_cyclic = True
    wave.start_position_x, wave.start_position_y = -60.0, -70.0
    wob["psx_static_hint"] = False

    mb = K.MB("S1_harbour", max_edge=6.0)
    oq = L.OPP_QUAY_Y
    floor_quad(mb, (-300, -260, -30, oq), 0.0, M["quay"], tile=3.0, max_edge=8)
    mb.quad((-30, oq, L.WATER_Z - 0.4), (-300, oq, L.WATER_Z - 0.4), (-300, oq, 0), (-30, oq, 0), M["quay"], tile=3.0)
    mb.quad((-30, -260, L.WATER_Z - 0.4), (-30, oq, L.WATER_Z - 0.4), (-30, oq, 0), (-30, -260, 0), M["quay"], tile=3.0)
    for x in np.arange(-130.0, -60.0, 2.0):          # railing posts
        mb.box((x, oq - 0.35, 0.55), (0.06, 0.06, 1.1), M["rust"], max_edge=0)
    for z in (0.55, 1.05):
        mb.box((-95.0, oq - 0.35, z), (70.0, 0.05, 0.05), M["rust"], max_edge=0)
    bx, by = L.S1_CAM[0] + 2.4, oq - 0.9            # bollard, lower right of the S1 frame
    mb.cyl((bx, by, 0), 0.22, 0.55, M["dark"], n=8)
    mb.cyl((bx, by, 0.55), 0.3, 0.1, M["dark"], n=8)
    # workboat moored at the opposite quay
    W = Matrix.Translation((L.WORKBOAT[0], L.WORKBOAT[1], 0))
    hull = [(-4.5, -1.5), (3.0, -1.5), (4.6, 0.0), (3.0, 1.5), (-4.5, 1.5)]
    mb.prism(hull, -2.2, -0.75, M["boat_hull"], matrix=W, tile=2.0)
    lbox(mb, W, (-1.4, 0, -0.1), (2.6, 2.1, 1.3), M["truck_white"])
    lbox(mb, W, (-0.05, 0, 0.1), (0.04, 1.8, 0.45), M["glass_dark"])
    lcyl(mb, W, (-1.8, 0, 0.55), 0.06, 2.4, M["grey"], n=5)
    lbox(mb, W, (2.5, 0, -0.7), (1.6, 2.2, 0.1), M["timber"])
    mb.build(col)
    for i, (cx, cy, cz, r, w_, p) in enumerate([(-62, -78, 14, 16, 0.012, 0.0), (-50, -60, 18, 22, -0.009, 2.0)]):
        g = gull(f"S1_gull_{i}", col, (cx, cy, cz))
        K.driver(g, "location", f"{cx}+{r}*cos(frame*{w_}+{p})", 0)
        K.driver(g, "location", f"{cy}+{r}*sin(frame*{w_}+{p})", 1)
        K.driver(g, "location", f"{cz}+0.6*sin(frame*0.05+{p})", 2)
        sgn = 1 if w_ > 0 else -1
        K.driver(g, "rotation_euler", f"frame*{w_}+{p}+{sgn}*1.5708", 2)
        K.driver(g, "scale", f"0.4+0.6*sin(frame*0.33+{p})", 2)


def billboards(col):
    mb = K.MB("BG_billboards", max_edge=0)
    cam = L.S1_CAM
    for x, y in ((95.0, -48.0), (128.0, -20.0), (-120.0, 60.0)):
        mb.card((x, y, 30.0), 60.0, 60.0, M["bb_crane"], rot=card_facing((x, y), cam[:2]))
    for x in (-160.0, -40.0, 80.0, 200.0):
        mb.card((x, 78.0, 15.0), 120.0, 30.0, M["bb_ware"], rot=0.0)
    for x in (-200.0, 0.0, 200.0):
        mb.card((x, 170.0, 25.0), 200.0, 50.0, M["bb_city"], rot=0.0)
    for y in (-30.0, 60.0):
        mb.card((-165.0, y, 15.0), 120.0, 30.0, M["bb_ware"], rot=RAD(90))
        mb.card((175.0, y + 20, 15.0), 120.0, 30.0, M["bb_ware"], rot=RAD(-90))
    return mb.build(col)


def fence(col):
    f = L.FENCE
    mb = K.MB("S3_fence", max_edge=0)

    def run(x0, y0, x1, y1):
        n = max(1, math.ceil(math.hypot(x1 - x0, y1 - y0) / 3.5))
        rot = math.atan2(y1 - y0, x1 - x0)
        for i in range(n):
            a = Vector((x0, y0, 0)).lerp(Vector((x1, y1, 0)), i / n)
            b = Vector((x0, y0, 0)).lerp(Vector((x1, y1, 0)), (i + 1) / n)
            w = (b - a).length
            c = (a + b) / 2
            mb.card((c.x, c.y, 1.05), w, 2.0, M["fence"], rot=rot, uv_rect=(0, 0, w / 2.0, 1.0))
            nrm = Vector((math.sin(rot), -math.cos(rot), 0)) * 0.03
            mb.card((c.x + nrm.x, c.y + nrm.y, 1.0), w, 1.8, M["net_green"], rot=rot, uv_rect=(0, 0, w / 1.5, 1.2))
            mb.box((a.x, a.y, 1.05), (0.05, 0.05, 2.1), M["galv"], max_edge=0)
            mb.box((a.x, a.y, 0.07), (0.7, 0.22, 0.14), M["concrete"], rot=rot, max_edge=0)

    run(f["x0"], f["y1"], L.GATE["x0"], f["y1"])
    run(L.GATE["x1"], f["y1"], f["x1"], f["y1"])
    run(f["x1"], f["y1"], f["x1"], f["y0"])
    run(f["x1"], f["y0"], f["x0"], f["y0"])
    run(f["x0"], f["y0"], f["x0"], f["y1"])
    y = f["y1"]
    for gx in (L.GATE["x0"], L.GATE["x1"], L.GATE_LEAVES[0], L.GATE_LEAVES[1]):
        mb.box((gx, y, 1.15), (0.14, 0.14, 2.3), M["galv"], max_edge=0)
    sx, sy = L.SITE_SIGN
    mb.card((sx, sy + 0.06, 1.35), 2.4, 1.2, M["sign"], rot=RAD(180))
    mb.card((sx, sy - 0.06, 1.35), 2.4, 1.2, M["sign"], rot=0.0)
    wx, wy = L.WHEEL_WASH
    floor_quad(mb, (wx - 2.2, wy - 1.5, wx + 2.2, wy + 1.5), 0.02, M["puddle"], max_edge=0)
    for dx in (-2.4, 2.4):
        mb.box((wx + dx, wy, 0.08), (0.2, 3.2, 0.16), M["concrete"], max_edge=0)
    # turnstile frame
    tx, ty = L.TURNSTILE
    for dx in (-0.7, 0.7):
        for dy in (-0.7, 0.7):
            mb.box((tx + dx, ty + dy, 1.15), (0.08, 0.08, 2.3), M["galv"], max_edge=0)
    mb.box((tx, ty, 2.33), (1.5, 1.5, 0.06), M["galv"], max_edge=0)
    for z in np.arange(0.2, 2.2, 0.25):
        mb.box((tx + 0.7, ty, z), (0.05, 1.4, 0.04), M["galv"], max_edge=0)
    mb.build(col)
    # rotor and gate leaves: separate, animatable
    rot = K.MB("S3_turnstile_rotor", max_edge=0)
    rot.cyl((0, 0, 0.05), 0.06, 2.1, M["galv"], n=6)
    for z in np.arange(0.3, 2.1, 0.25):
        for a in (0, 120, 240):
            rot.box((0.32 * math.cos(RAD(a)), 0.32 * math.sin(RAD(a)), z), (0.6, 0.04, 0.04), M["galv"],
                    rot=RAD(a), max_edge=0)
    rot.build(col, origin=(0, 0, 0)).location = (tx, ty, 0)
    for name, hinge, other in (("S3_gate_L", L.GATE_LEAVES[0], (L.GATE_LEAVES[0] + L.GATE_LEAVES[1]) / 2),
                               ("S3_gate_R", L.GATE_LEAVES[1], (L.GATE_LEAVES[0] + L.GATE_LEAVES[1]) / 2)):
        g = K.MB(name, max_edge=0)
        w = abs(other - hinge)
        c = (hinge + other) / 2 - hinge
        g.card((c, 0, 1.1), w, 2.0, M["fence"], uv_rect=(0, 0, w / 2.0, 1.0))
        g.card((c, 0.03, 1.05), w, 1.8, M["net_green"], uv_rect=(0, 0, w / 1.5, 1.2))
        for z in (0.12, 2.08):
            g.box((c, 0, z), (w, 0.05, 0.05), M["galv"], max_edge=0)
        g.box((other - hinge, 0, 1.1), (0.05, 0.05, 2.0), M["galv"], max_edge=0)
        ob = g.build(col)
        ob.location = (hinge, y, 0)


def cabin(mb, x0, y0, z0, walls):
    """One site hut (6 x 2.4 x 2.7 m, outer). walls: dict side -> dict(openings=[(a0, a1, z0, z1)], skip=bool)
    a0/a1 run along the wall (x for south/north walls, y for west/east), z relative to the floor."""
    Lc, Wc, Hc = L.CABIN["L"], L.CABIN["W"], L.CABIN["H"]
    t = 0.08
    inner = M["laminate"]
    mb.box((x0 + Lc / 2, y0 + Wc / 2, z0 + 0.05), (Lc, Wc, 0.1), {"+z": M["vinyl"], "all": M["cabin"]})
    mb.box((x0 + Lc / 2, y0 + Wc / 2, z0 + Hc - 0.05), (Lc + 0.1, Wc + 0.1, 0.1), {"-z": inner, "all": M["galv"]})
    zb, zt = z0 + 0.1, z0 + Hc - 0.1
    spec = {
        "south": dict(axis="X", a=(x0, x0 + Lc), off=y0 + t / 2, mats={"-y": M["cabin"], "+y": inner, "all": M["cabin"]}),
        "north": dict(axis="X", a=(x0, x0 + Lc), off=y0 + Wc - t / 2, mats={"+y": M["cabin"], "-y": inner, "all": M["cabin"]}),
        "west": dict(axis="Y", a=(y0 + t, y0 + Wc - t), off=x0 + t / 2, mats={"-x": M["cabin"], "+x": inner, "all": M["cabin"]}),
        "east": dict(axis="Y", a=(y0 + t, y0 + Wc - t), off=x0 + Lc - t / 2, mats={"+x": M["cabin"], "-x": inner, "all": M["cabin"]}),
    }
    for side, sp in spec.items():
        w = walls.get(side, {})
        if w.get("skip"):
            continue
        tgt = w.get("mb", mb)
        ops = sorted(w.get("openings", []))
        a0, a1 = sp["a"]
        # split the wall into vertical strips around each opening
        cur = a0
        for (o0, o1, oz0, oz1) in ops:
            tgt.wall_with_opening(cur, o0, sp["off"], zb, zt, t, None, axis=sp["axis"], mats=sp["mats"])
            tgt.wall_with_opening(o0, o1, sp["off"], zb, zt, t, None, opening=(o0, o1, zb + oz0, zb + oz1),
                                  axis=sp["axis"], mats=sp["mats"])
            cur = o1
        tgt.wall_with_opening(cur, a1, sp["off"], zb, zt, t, None, axis=sp["axis"], mats=sp["mats"])
        for (o0, o1, oz0, oz1) in ops:      # frames
            if w.get("glass", True) and oz0 > 0.3:
                a, b = (o0 + o1) / 2, (o1 - o0)
                if sp["axis"] == "X":
                    tgt.box((a, sp["off"], zb + (oz0 + oz1) / 2), (b, 0.02, oz1 - oz0), M["glass"], uv="unit")
                else:
                    tgt.box((sp["off"], a, zb + (oz0 + oz1) / 2), (0.02, b, oz1 - oz0), M["glass"], uv="unit")


def cabins(col):
    x0, y0 = L.CABINS_X0, L.CABINS_Y0
    Lc, Wc, Hc = L.CABIN["L"], L.CABIN["W"], L.CABIN["H"]
    zg, zu = L.CABIN_BASE, L.CABIN_BASE + Hc
    ext = K.MB("S3_cabins", max_edge=1.5)
    win = (1.0, 0.95)                      # sill / height for small windows
    # ground south: door at the east end of the south wall (Spot's exit), two windows
    cabin(ext, x0, y0, zg, {"south": dict(openings=[(x0 + 0.8, x0 + 2.0, *win_z(win)), (x0 + 2.6, x0 + 3.8, *win_z(win)),
                                                      (x0 + 4.6, x0 + 5.5, 0.0, 2.1)])})
    # ground north: windows on the north side
    cabin(ext, x0, y0 + Wc, zg, {"north": dict(openings=[(x0 + 1.0, x0 + 2.4, *win_z(win)), (x0 + 3.4, x0 + 4.8, *win_z(win))]),
                                 "south": dict(skip=True)})
    # upper north: separate object so S2 cameras can hide it
    un = K.MB("S3_cabin_upper_north", max_edge=1.5)
    cabin(un, x0, y0 + Wc, zu, {"north": dict(openings=[(x0 + 1.0, x0 + 2.4, *win_z(win)), (x0 + 3.4, x0 + 4.8, *win_z(win))]),
                                "west": dict(openings=[(y0 + Wc + 0.9, y0 + Wc + 1.8, 0.0, 2.1)], glass=False),
                                "south": dict(skip=True)})
    un.build(col)
    # office (upper south): north wall separate (hideable)
    nw = K.MB("S2_wall_north", max_edge=1.5)
    off = K.MB("S2_office", max_edge=1.5)
    cabin(off, x0, y0, zu, {"south": dict(openings=[(x0 + 0.8, x0 + 5.0, 0.95, 2.0)], glass=False),
                            "west": dict(openings=[(y0 + 0.4, y0 + 1.3, 0.0, 2.1)], glass=False),
                            "north": dict(mb=nw)})
    # window frame (no glass: the notes fly out of it)
    for a, b in ((x0 + 0.8, x0 + 5.0),):
        off.box(((a + b) / 2, y0 + 0.04, zu + 0.1 + 0.95), (b - a, 0.12, 0.05), M["galv"], max_edge=0)
        off.box(((a + b) / 2, y0 + 0.04, zu + 0.1 + 2.0), (b - a, 0.12, 0.05), M["galv"], max_edge=0)
        for xx in np.linspace(a, b, 4):
            off.box((xx, y0 + 0.04, zu + 0.1 + 1.475), (0.05, 0.12, 1.05), M["galv"], max_edge=0)
    nw.build(col)
    # blocks under the ground cabins
    for xx in (x0 + 0.3, x0 + 3.0, x0 + 5.7):
        for yy in (y0 + 0.3, y0 + Wc, y0 + 2 * Wc - 0.3):
            ext.box((xx, yy, 0.1), (0.3, 0.3, 0.2), M["timber"], max_edge=0)
    # landing + stair (west end, down to the south)
    lx0, lx1 = L.STAIR_LANDING_X
    zl = zu + 0.1
    ext.box(((lx0 + lx1) / 2, y0 + Wc, zl - 0.04), (lx1 - lx0, 2 * Wc, 0.08), M["galv"], max_edge=0)
    for xx in (lx0 + 0.05, lx1 - 0.05):
        for yy in (y0 + 0.05, y0 + 2 * Wc - 0.05):
            ext.box((xx, yy, zl / 2), (0.08, 0.08, zl), M["galv"], max_edge=0)
    ext.box((lx0 + 0.03, y0 + Wc, zl + 0.5), (0.05, 2 * Wc, 0.05), M["galv"], max_edge=0)
    ext.box((lx0 + 0.03, y0 + Wc, zl + 1.0), (0.05, 2 * Wc, 0.05), M["galv"], max_edge=0)
    ext.box(((lx0 + lx1) / 2, y0 + 2 * Wc - 0.03, zl + 1.0), (lx1 - lx0, 0.05, 0.05), M["galv"], max_edge=0)
    sx0, sx1 = lx0 + 0.1, lx1 - 0.2
    rise, run_ = zl / 15, 0.25
    for i in range(14):
        ztop = zl - rise * (i + 1)
        ext.box(((sx0 + sx1) / 2, y0 - run_ * (i + 0.5), ztop - 0.02), (sx1 - sx0, 0.26, 0.04), M["galv"], max_edge=0)
    ybot = y0 - run_ * 15
    for xx in (sx0, sx1):
        rod(ext, (xx, y0, zl), (xx, ybot, 0.0), 0.06, M["galv"], 0.22)
        rod(ext, (xx, y0, zl + 0.95), (xx, ybot, 0.95), 0.05, M["galv"])
        for k in (0.0, 0.5, 1.0):
            p = Vector((xx, y0, zl)).lerp(Vector((xx, ybot, 0)), k)
            ext.box((p.x, p.y, p.z + 0.48), (0.04, 0.04, 0.95), M["galv"], max_edge=0)
    # door tubes + sign
    tubes = [(x0 + 5.05, y0 - 0.05, zg + 2.35, 0.0), (x0 - 0.05, y0 + 0.85, zu + 2.35, RAD(90)),
             (x0 - 0.05, y0 + Wc + 1.35, zu + 2.35, RAD(90))]
    for i, (tx, ty, tz, r) in enumerate(tubes):
        ext.box((tx, ty, tz), (0.6, 0.06, 0.06), M["lamp_door"], rot=r, max_edge=0)
        light(f"LIGHT_door_{i}", (tx + (0.4 if r else 0), ty - (0 if r else 0.4), tz - 0.2), "door", 25.0,
              color=(0.85, 0.92, 1.0), cutoff=6.0, col=col)
    ext.card((x0 - 0.05, y0 + 1.7, zu + 1.75), 0.6, 0.12, M["office_sign"], rot=RAD(-90))
    ext.build(col)
    off.build(col)
    # doors (hinged, animatable)
    d = K.MB("S3_door_ground", max_edge=0)
    d.box((-0.45, 0, 1.05), (0.9, 0.05, 2.1), {"all": M["cabin"]})
    ob = d.build(col)
    ob.location = (x0 + 5.5, y0 + 0.04, zg + 0.1)
    d = K.MB("S2_door", max_edge=0)
    d.box((0, 0.45, 1.05), (0.05, 0.9, 2.1), {"all": M["cabin"]})
    ob = d.build(col)
    ob.location = (x0 + 0.04, y0 + 0.4, zu + 0.1)


def win_z(win):
    return (win[0], win[0] + win[1])


def office_props(col):
    """S2 interior: desk, chair, shelf of binders, coffee corner, calendar, radiator,
    boots, hard hats, plant, whiteboard + 30 sticky notes (separate objects), tube light."""
    x0, y0 = L.CABINS_X0, L.CABINS_Y0
    zf = L.CABIN_BASE + L.CABIN["H"] + 0.1        # office floor
    mb = K.MB("S2_props", max_edge=0)
    # desk under the window
    mb.box((-57.8, y0 + 0.45, zf + 0.73), (1.6, 0.7, 0.04), M["desk"])
    for dx in (-0.75, 0.75):
        mb.box((-57.8 + dx, y0 + 0.45, zf + 0.36), (0.04, 0.66, 0.72), M["desk"])
    mb.box((-57.8, y0 + 0.78, zf + 0.45), (1.5, 0.02, 0.5), M["desk"])
    mb.box((-57.5, y0 + 0.45, zf + 0.8), (0.35, 0.25, 0.1), M["white"])             # tablet box
    mb.box((-58.3, y0 + 0.4, zf + 0.76), (0.4, 0.3, 0.02), M["dark"])               # keyboard-ish
    # chair
    cx, cy = -57.8, y0 + 1.25
    mb.box((cx, cy, zf + 0.47), (0.46, 0.46, 0.07), M["dark"])
    mb.box((cx, cy + 0.22, zf + 0.8), (0.44, 0.05, 0.55), M["dark"])
    mb.cyl((cx, cy, zf + 0.06), 0.03, 0.4, M["grey"], n=5)
    for a in range(5):
        mb.box((cx + 0.2 * math.cos(RAD(72 * a)), cy + 0.2 * math.sin(RAD(72 * a)), zf + 0.04),
               (0.4, 0.04, 0.04), M["grey"], rot=RAD(72 * a))
    # sagging shelf above the window, binders on it
    for xa, xb, tilt in ((-59.2, -57.6, -0.02), (-57.6, -56.0, 0.02)):
        mb.box(((xa + xb) / 2, y0 + 0.2, zf + 2.08), (xb - xa, 0.28, 0.025), M["desk"], matrix=Matrix.Rotation(tilt, 4, "Y"))
    for i, xb in enumerate(np.arange(-59.1, -56.1, 0.42)):
        sag = -0.03 * math.sin(math.pi * (xb + 59.2) / 3.2)
        mb.box((xb + 0.2, y0 + 0.21, zf + 2.25 + sag), (0.4, 0.26, 0.32),
               {"+y": M["binders"], "all": M["dark"]}, uv="unit", matrix=Matrix.Rotation((-1) ** i * 0.04, 4, "Y"))
    # coffee corner on the north wall by the door
    mb.box((-58.4, y0 + 2.0, zf + 0.45), (1.2, 0.55, 0.9), {"+z": M["desk"], "all": M["white"]})
    mb.box((-58.7, y0 + 2.05, zf + 1.13), (0.32, 0.34, 0.46), M["dark"])
    mb.box((-58.7, y0 + 1.86, zf + 1.05), (0.12, 0.04, 0.06), M["lamp_tube"])
    for k, xm in enumerate((-58.2, -58.05, -57.95)):
        mb.cyl((xm, y0 + 1.95 - 0.06 * k, zf + 0.9), 0.04, 0.09, M[("white", "hat_blue", "truck_orange")[k]], n=6)
    mb.card((-56.6, y0 + 2.31, zf + 1.6), 0.32, 0.4, M["calendar"], rot=0.0)      # on the north wall, facing in
    # radiator under the window (east part), boots on a mat by the door, hard-hat rack on the west wall
    mb.box((-55.9, y0 + 0.14, zf + 0.42), (1.3, 0.08, 0.55), M["white"])
    floor_quad(mb, (x0 + 0.15, y0 + 0.4, x0 + 0.85, y0 + 1.1), zf + 0.005, M["dark"], max_edge=0)
    for dy in (0.6, 0.85):
        mb.box((x0 + 0.45, y0 + dy, zf + 0.12), (0.3, 0.12, 0.24), M["rubber"])
    mb.box((x0 + 0.1, y0 + 1.9, zf + 1.7), (0.05, 0.7, 0.05), M["desk"])
    for k, yy in enumerate((y0 + 1.65, y0 + 1.9, y0 + 2.15)):
        mb.cyl((x0 + 0.24, yy, zf + 1.6), 0.15, 0.13, M[("hat_white", "hat_yellow", "hat_blue")[k]], n=8, radius_top=0.09)
    # half-dead plant in the north-east corner
    px, py = x0 + 5.7, y0 + 2.05
    mb.cyl((px, py, zf), 0.15, 0.3, M["pot"], n=6, radius_top=0.18)
    for a in (20, 140, 260, 330):
        mb.poly([(px, py, zf + 0.3), (px + 0.35 * math.cos(RAD(a)), py + 0.35 * math.sin(RAD(a)), zf + 0.25),
                 (px + 0.1 * math.cos(RAD(a)), py + 0.1 * math.sin(RAD(a)), zf + 0.75)], M["plant"])
    # fluorescent tube
    mb.box((-57.0, y0 + 1.2, zf + 2.47), (1.25, 0.12, 0.05), M["lamp_tube"])
    light("LIGHT_office_tube", (-57.0, y0 + 1.2, zf + 2.2), "interior", 40.0, color=(0.92, 0.97, 1.0), radius=0.5,
          cutoff=4.0, col=col)
    # whiteboard on the east wall (inner face at x0 + 6 - 0.08), facing west
    wx = x0 + L.CABIN["L"] - 0.09
    mb.card((wx, y0 + 1.2, zf + 1.45), 1.9, 1.2, M["whiteboard"], rot=RAD(-90))
    mb.build(col)
    notes = K.collection("S2_notes", col)
    rng = np.random.default_rng(73)
    k = 0
    for r in range(5):
        for c in range(6):
            yy = y0 + 0.42 + c * 0.3 + rng.uniform(-0.04, 0.04)
            zz = zf + 1.95 - r * 0.22 + rng.uniform(-0.03, 0.03)
            n = K.MB(f"S2_note_{k:02d}", max_edge=0)
            n.card((0, 0, 0), 0.14, 0.14, M[f"note{rng.integers(5)}"], rot=RAD(-90))
            ob = n.build(notes)
            ob.location = (wx - 0.01, yy, zz)
            ob.rotation_euler.x = rng.uniform(-0.12, 0.12)
            k += 1


def yard(col):
    mb = K.MB("S5_yard", max_edge=1.5)
    # plotter container: open side faces south
    cx, cy = L.PLOTTER_CONTAINER
    x0, x1, y0, y1, H = cx - 3.03, cx + 3.03, cy - 1.22, cy + 1.22, 2.59
    mb.box((cx, y1 - 0.025, H / 2), (6.06, 0.05, H), M["cont_rust"])
    mb.box((x0 + 0.025, cy, H / 2), (0.05, 2.44, H), M["cont_rust"])
    mb.box((x1 - 0.025, cy, H / 2), (0.05, 2.44, H), M["cont_rust"])
    mb.box((cx, cy, H - 0.04), (6.06, 2.44, 0.08), M["cont_rust"])
    mb.box((cx, cy, 0.075), (6.06, 2.44, 0.15), {"+z": M["timber"], "all": M["cont_rust"]})
    for xx in (cx - 0.9, cx + 0.9):
        mb.box((xx, cy - 0.1, 0.6), (0.06, 0.5, 0.9), M["plotter"])
    mb.box((cx, cy - 0.1, 1.15), (2.1, 0.5, 0.35), M["plotter"])
    mb.cyl((cx - 0.95, cy + 0.1, 1.2), 0.09, 1.9, M["white"], axis="X", n=6)
    mb.box((cx + 0.8, cy - 0.37, 1.25), (0.25, 0.02, 0.12), M["lamp_tube"])
    # endless paper ribbon: ramp out of the plotter, then south across the mud and under the truck
    rx = cx
    mb.quad((rx - 0.45, cy - 1.4, 0.012), (rx + 0.45, cy - 1.4, 0.012), (rx + 0.45, cy - 0.35, 1.0),
            (rx - 0.45, cy - 0.35, 1.0), M["paper"], tile=(0.9, 0.9), max_edge=0.6)
    ys = np.linspace(cy - 1.4, L.PARKED_TRUCK[1] - 3.0, 9)
    for i in range(len(ys) - 1):
        a, b = ys[i], ys[i + 1]
        oa, ob_ = 0.25 * math.sin(i * 0.9), 0.25 * math.sin((i + 1) * 0.9)
        mb.quad((rx - 0.45 + ob_, b, 0.012), (rx + 0.45 + ob_, b, 0.012), (rx + 0.45 + oa, a, 0.012),
                (rx - 0.45 + oa, a, 0.012), M["paper"], tile=(0.9, 0.9), max_edge=1.0)
    truck(mb, (L.PARKED_TRUCK[0] - 0.4 + 0.25 * math.sin(6.5), L.PARKED_TRUCK[1]), 0.0, M["truck_orange"])
    # pallet of bricks + cement mixer (Erik's slump, 3.1)
    px, py = L.PALLET
    mb.box((px, py, 0.07), (1.2, 0.8, 0.14), M["timber"])
    mb.box((px, py, 0.44), (1.1, 0.76, 0.6), M["bricks"], tile=1.0)
    mx, my = L.MIXER
    W = Matrix.Translation((mx, my, 0))
    lbox(mb, W, (0, 0, 0.45), (0.12, 0.9, 0.9), M["mixer"])
    for s in (-1, 1):
        lcyl(mb, W, (0, s * 0.5, 0.25), 0.25, 0.08, M["rubber"], axis="Y", n=8)
        lbox(mb, W, (0.35, s * 0.3, 0.3), (0.06, 0.06, 0.6), M["grey"])
    mb.cyl(None, 0.48, 0.85, M["mixer"], n=8, radius_top=0.26,
           matrix=W @ Matrix.Translation((0.05, 0, 0.75)) @ Matrix.Rotation(RAD(55), 4, "Y"))
    # skip (half full) + its hinged lid
    sx, sy = L.SKIP
    b0, b1, t0, t1, H = 1.5, 0.8, 1.9, 0.95, 1.3
    bot = [(sx - b0, sy - b1, 0), (sx + b0, sy - b1, 0), (sx + b0, sy + b1, 0), (sx - b0, sy + b1, 0)]
    top = [(sx - t0, sy - t1, H), (sx + t0, sy - t1, H), (sx + t0, sy + t1, H), (sx - t0, sy + t1, H)]
    mb.poly([(x, y, 0.06) for x, y, _ in bot], M["rust"])
    # inner skin 4 cm inside the outer one: coincident back-to-back quads z-fight into a checkerboard
    ib = [(sx + (x - sx) * 0.97, sy + (y - sy) * 0.95, 0.06) for x, y, _ in bot]
    it = [(sx + (x - sx) * 0.98, sy + (y - sy) * 0.97, H) for x, y, _ in top]
    for i in range(4):
        j = (i + 1) % 4
        mb.quad(bot[i], bot[j], top[j], top[i], M["skip"], tile=1.5, max_edge=0.8)
        mb.quad(ib[j], ib[i], it[i], it[j], M["rust"], tile=1.5, max_edge=0.8)
        a_, b_ = Vector(top[i]), Vector(top[j])
        rod(mb, a_, b_, 0.1, M["dark"])                  # rim
    rng = np.random.default_rng(11)
    for _ in range(9):
        mb.box((sx + rng.uniform(-1.2, 1.2), sy + rng.uniform(-0.5, 0.5), rng.uniform(0.2, 0.6)),
               (rng.uniform(0.3, 1.0), rng.uniform(0.2, 0.6), rng.uniform(0.1, 0.4)),
               M[("timber", "plaster", "binders", "tarp")[rng.integers(4)]], rot=rng.uniform(0, 3), max_edge=0)
    lid = K.MB("S5_skip_lid", max_edge=0)
    lid.box((0, -t1, 0.03), (2 * t0 + 0.1, 2 * t1, 0.06), M["skip"], tile=1.5)
    ob = lid.build(col)
    ob.location = (sx, sy + t1, H)
    ob.rotation_euler.x = -RAD(100)
    # rebar, plasterboard, cable drums, bags under tarp, toilet, wheelbarrow, pallets
    for k in range(2):                       # two bundles of loose bars (S5 mark E flies through them)
        mb.box((-40.0, -12.0 + k * 0.5, 0.1), (0.15, 0.4, 0.2), M["timber"], max_edge=0)
        for lvl in range(3):
            for j in range(7 - lvl):
                y_ = -12.0 + k * 0.5 - 0.15 + j * 0.05 + lvl * 0.025
                mb.box((-40.0 + k * 0.2 + 0.03 * ((j + lvl) % 3), y_, 0.215 + lvl * 0.03),
                       (6.0, 0.022, 0.022), M["rust"], tile=1.0, max_edge=0)
    for xx in (-43.0, -37.0):
        mb.box((xx, -11.75, 0.1), (0.15, 1.2, 0.2), M["timber"], max_edge=0)
    mb.box((-38.0, -3.0, 0.07), (2.4, 1.2, 0.14), M["timber"])
    mb.box((-38.0, -3.0, 0.42), (2.4, 1.2, 0.56), M["plaster"], tile=1.0)
    for x_, y_ in ((-26.5, -12.0), (-25.0, -13.6)):
        mb.cyl((x_, y_ - 0.35, 0.6), 0.6, 0.7, M["timber"], axis="Y", n=10)
        mb.cyl((x_, y_ - 0.36, 0.6), 0.45, 0.72, M["dark"], axis="Y", n=10)
    mb.box((-42.0, 2.5, 0.07), (2.0, 1.4, 0.14), M["timber"])
    mb.box((-42.0, 2.5, 0.5), (1.9, 1.3, 0.72), M["tarp"])
    mb.box((-41.6, 2.7, 0.95), (1.0, 0.8, 0.25), M["tarp"], rot=0.2)
    tx, ty = L.TOILET
    mb.box((tx, ty, 1.15), (1.15, 1.15, 2.3), {"-y": M["toilet"], "all": M["toilet"]})
    mb.box((tx, ty, 2.35), (1.25, 1.25, 0.1), M["white"])
    mb.box((tx, ty - 0.58, 1.05), (0.7, 0.02, 1.9), M["white"])
    W = Matrix.Translation((-44.0, -8.5, 0)) @ Matrix.Rotation(0.6, 4, "Z")
    lbox(mb, W, (0, 0, 0.55), (0.9, 0.62, 0.28), M["barrow"])
    lcyl(mb, W, (0.55, -0.04, 0.2), 0.2, 0.08, M["rubber"], axis="Y", n=8)
    for s in (-1, 1):
        rod(mb, W @ Vector((0.5, s * 0.25, 0.25)), W @ Vector((-0.9, s * 0.3, 0.6)), 0.04, M["grey"])
    for x_, y_, n in ((-36.0, -15.5, 4), (-55.0, -3.0, 2), (-29.0, 1.5, 3)):
        for k in range(n):
            mb.box((x_, y_, 0.07 + 0.15 * k), (1.2, 0.8, 0.14), M["timber"], rot=0.05 * k, max_edge=0)
    for x_, y_, w_, h_ in ((-40.0, -5.0, 2.5, 1.6), (-28.0, 1.0, 3.0, 2.0), (-52.0, 0.0, 2.0, 1.5), (-35.0, -10.0, 2.0, 1.4)):
        floor_quad(mb, (x_ - w_ / 2, y_ - h_ / 2, x_ + w_ / 2, y_ + h_ / 2), 0.01, M["puddle"], max_edge=0)
    mb.build(col)
    paper_tower(col)


def truck(mb, rear_axle, heading, paint):
    """Flatbed truck; origin at the rear axle on the ground, cab toward local +x."""
    W = Matrix.Translation((rear_axle[0], rear_axle[1], 0)) @ Matrix.Rotation(heading, 4, "Z")
    lbox(mb, W, (1.6, 0, 0.75), (7.8, 1.0, 0.25), M["dark"])
    lbox(mb, W, (0.6, 0, 1.0), (6.2, 2.45, 0.15), {"+z": M["timber"], "all": M["grey"]})
    for s in (-1, 1):
        lbox(mb, W, (0.6, s * 1.2, 1.25), (6.2, 0.05, 0.35), M["galv"])
    lbox(mb, W, (5.0, 0, 2.0), (2.2, 2.45, 2.4), {"all": paint})
    lbox(mb, W, (6.11, 0, 2.55), (0.02, 2.2, 0.9), M["glass_dark"])
    for s in (-1, 1):
        lbox(mb, W, (5.3, s * 1.235, 2.6), (1.0, 0.02, 0.7), M["glass_dark"])
    lbox(mb, W, (6.15, 0, 0.95), (0.15, 2.45, 0.3), M["dark"])
    for ax in (0.0, -1.3, 4.6):
        for s in (-1, 1):
            lcyl(mb, W, (ax, s * 1.05 - 0.15, 0.5), 0.5, 0.3, M["rubber"], axis="Y", n=8)


def paper_tower(col):
    """LEGALLY BINDING binder tower: a parented chain of 24 segments (keyframe the topple)."""
    n = 24
    seg_h = L.PAPER_TOWER_H / n
    rng = np.random.default_rng(5)
    parent = None
    for k in range(n):
        mb = K.MB(f"S5_tower_{k:02d}", max_edge=0)
        mb.box((0, 0, seg_h / 2), (1.5, 1.1, seg_h), M["binders"], tile=(1.28, 0.32))
        if k == 1:
            mb.card((0.77, 0, 1.0), 1.3, 0.32, M["banner"], rot=RAD(90))
            mb.card((0, -0.57, 1.0), 1.3, 0.32, M["banner"], rot=0.0)
        ob = mb.build(col)
        if parent is None:
            ob.location = (*L.PAPER_TOWER, 0.0)
        else:
            ob.parent = parent
            ob.location = (rng.uniform(-0.08, 0.08), rng.uniform(-0.06, 0.06), seg_h)
            ob.rotation_euler = (rng.uniform(-0.025, 0.025), rng.uniform(-0.025, 0.025), rng.uniform(-0.08, 0.08))
        parent = ob
    g = gull("S5_tower_gull", col, (0, 0, seg_h + 0.05), rot=0.8)
    g.parent = parent


def building(col, prefix="S7", clip_y=None, origin=(0.0, 0.0, 0.0)):
    """Six-storey concrete frame: ground floor open, storeys 2-4 with façade panels,
    top two open with formwork and starter bars, east core with stair, lift and Shaft B.
    clip_y: keep only y >= clip_y (dollhouse section), cut faces in poché."""
    B, H, S = L.BLD, L.STOREY_H, L.SLAB_T

    class Clip(K.MB):
        def box(self, center, size, material, rot=0.0, matrix=None, **kw):
            if clip_y is None:
                return super().box(center, size, material, rot=rot, matrix=matrix, **kw)
            cx, cy, cz = center
            if matrix is not None or rot:
                yc = (matrix.translation.y if matrix is not None else cy)
                if yc < clip_y:
                    return
                return super().box(center, size, material, rot=rot, matrix=matrix, **kw)
            y0, y1 = cy - size[1] / 2, cy + size[1] / 2
            if y1 <= clip_y:
                return
            if y0 < clip_y:
                y0 = clip_y
                mats = dict(material) if isinstance(material, dict) else {"all": material}
                mats["-y"] = M["poche"]
                material = mats
                center, size = (cx, (y0 + y1) / 2, cz), (size[0], y1 - y0, size[2])
            return super().box(center, size, material, **kw)

        def card(self, center, *a, **kw):
            if clip_y is not None and center[1] < clip_y:
                return
            return super().card(center, *a, **kw)

    mb = Clip(f"{prefix}_building", max_edge=3.25)
    conc = M["concrete"]
    slabm = {"+z": M["slab"], "all": conc}
    mb.box((0, 0, 0.075), (B["x1"] - B["x0"], B["y1"] - B["y0"], 0.15), slabm)
    holes = [R(L.SHAFT_B), R(L.LIFT), R(L.STAIR)]
    for k in range(1, L.STOREYS):
        zt = k * H
        for r in rects_minus(R(B), holes):
            mb.box(((r[0] + r[2]) / 2, (r[1] + r[3]) / 2, zt - S / 2), (r[2] - r[0], r[3] - r[1], S), slabm, tile=3.0)

    def zf(s):
        return 0.15 if s == 1 else (s - 1) * H

    core = L.CORE
    in_core = lambda x, y: core["x0"] < x < core["x1"] + 0.01 and core["y0"] < y < core["y1"]  # noqa: E731
    cols = [(x, y) for x in L.COL_X for y in L.COL_Y if not in_core(x, y)]
    for s in range(1, L.STOREYS):
        z0, z1 = zf(s), s * H - S
        for x, y in cols:
            mb.box((x, y, (z0 + z1) / 2), (L.COL, L.COL, z1 - z0), conc, tile=2.0)
    # storey 6: half the columns cast (in formwork), half stubs with starter bars
    z0 = zf(6)
    for i, (x, y) in enumerate(cols):
        if i % 2 == 0:
            mb.box((x, y, z0 + H / 2), (0.65, 0.65, H), M["ply"], tile=2.0)
        else:
            mb.box((x, y, z0 + 0.45), (L.COL, L.COL, 0.9), conc)
            for r_ in (0.0, RAD(90)):
                mb.card((x, y, z0 + 1.4), 0.45, 1.0, M["starter"], rot=r_)
    # core walls (to the top) with doors on the west side, Shaft B and lift walls
    top = L.STOREYS * H
    t = 0.25
    for s in range(1, L.STOREYS + 1):
        a, b = (s - 1) * H, s * H
        cw = dict(axis="Y", tile=2.0)
        # west core wall, three openings: stair, Shaft B corridor, lift
        y = core["y0"]
        for o0, o1 in ((-4.6, -3.6), (-0.6, 0.6), (3.0, 4.2)):
            mb.wall_with_opening(y, o0, core["x0"], a, b, t, conc, **cw)
            mb.wall_with_opening(o0, o1, core["x0"], a, b, t, conc, opening=(o0, o1, a, a + 2.2), **cw)
            y = o1
        mb.wall_with_opening(y, core["y1"], core["x0"], a, b, t, conc, **cw)
        mb.wall_with_opening(core["y0"], core["y1"], core["x1"], a, b, t, conc, **cw)
        mb.wall_with_opening(core["x0"], core["x1"], core["y0"], a, b, t, conc, tile=2.0)
        mb.wall_with_opening(core["x0"], core["x1"], core["y1"], a, b, t, conc, tile=2.0)
        sb = L.SHAFT_B
        door = (sb["y0"] + 1.0, sb["y0"] + 2.0, a, a + 2.2) if s == 1 else None
        mb.wall_with_opening(sb["y0"], sb["y1"], sb["x0"], a, b, 0.2, conc, opening=door, **cw)
        mb.wall_with_opening(sb["y0"], sb["y1"], sb["x1"], a, b, 0.2, conc, **cw)
        mb.wall_with_opening(sb["x0"], sb["x1"], sb["y0"], a, b, 0.2, conc, tile=2.0)
        mb.wall_with_opening(sb["x0"], sb["x1"], sb["y1"], a, b, 0.2, conc, tile=2.0)
        lf = L.LIFT
        mb.wall_with_opening(lf["y0"], lf["y1"], lf["x1"], a, b, 0.2, conc, **cw)
        mb.wall_with_opening(lf["x0"], lf["x1"], lf["y0"], a, b, 0.2, conc, tile=2.0)
        mb.wall_with_opening(lf["x0"], lf["x1"], lf["y1"], a, b, 0.2, conc, tile=2.0)
        # stair flights (scissor) inside the stair box
        st = L.STAIR
        fz = zf(s)
        for (fy0, fy1, fz0, fz1, fx0, fx1) in ((st["y0"] + 0.2, st["y0"] + 1.6, fz, fz + H / 2, st["x0"] + 1.0, st["x1"] - 1.0),
                                               (st["y1"] - 1.6, st["y1"] - 0.2, fz + H / 2, fz + H, st["x1"] - 1.0, st["x0"] + 1.0)):
            p0, p1 = Vector((fx0, (fy0 + fy1) / 2, fz0)), Vector((fx1, (fy0 + fy1) / 2, fz1))
            d = p1 - p0
            rot = Vector((1, 0, 0)).rotation_difference(d.normalized()).to_matrix().to_4x4()
            mb.box((0, 0, 0), (d.length, fy1 - fy0, 0.2), conc, matrix=Matrix.Translation((p0 + p1) / 2) @ rot)
        mb.box((st["x1"] - 0.5, (st["y0"] + st["y1"]) / 2, fz + H / 2 - 0.1), (1.0, st["y1"] - st["y0"], 0.2), conc)
    # façade panels on storeys 2-4 (south/north 6 bays, west/east 2 bays) with window openings
    xb = [-20.0, -13.0, -6.5, 0.0, 6.5, 13.0, 20.0]
    yb = [-8.0, 0.0, 8.0]
    missing = {("S", 4, 2), ("S", 4, 3), ("S", 4, 4), ("N", 4, 0), ("N", 4, 1), ("E", 4, 1)}
    pt = 0.25
    for s in (2, 3, 4):
        a, b = (s - 1) * H, s * H
        for face, bays, off, axis in (("S", xb, B["y0"] - pt / 2, "X"), ("N", xb, B["y1"] + pt / 2, "X"),
                                      ("W", yb, B["x0"] - pt / 2, "Y"), ("E", yb, B["x1"] + pt / 2, "Y")):
            for i in range(len(bays) - 1):
                if (face, s, i) in missing:
                    continue
                c0, c1 = bays[i], bays[i + 1]
                mid, half = (c0 + c1) / 2, min(1.2, (c1 - c0) * 0.2)
                if face == "S" and s == 3 and (c0, c1) == L.ARGUE_BAY:
                    hb = a + 2.6           # S4: half-built wall with one window opening
                    mb.wall_with_opening(c0, c1, off, a, hb, pt, conc, opening=(mid - 1.1, mid + 1.1, a + 0.9, a + 2.2),
                                         axis=axis, tile=2.0)
                    mb.card((mid, off, hb + 0.45), c1 - c0, 0.9, M["starter"], uv_rect=(0, 0, (c1 - c0) / 1.0, 1))
                    continue
                mb.wall_with_opening(c0, c1, off, a, b, pt, conc, opening=(mid - half, mid + half, a + 0.9, a + 2.3),
                                     axis=axis, tile=2.0)
    # starter bars around the top deck edge and along the ground slab's north edge, formwork panels on top
    zt = (L.STOREYS - 1) * H
    lx, ly = B["x1"] - B["x0"], B["y1"] - B["y0"]
    for c, ln, rot in (((0, B["y0"] + 0.15), lx, 0.0), ((0, B["y1"] - 0.15), lx, 0.0),
                       ((B["x0"] + 0.15, 0), ly, RAD(90)), ((B["x1"] - 0.15, 0), ly, RAD(90))):
        mb.card((c[0], c[1], zt + 0.45), ln, 0.9, M["starter"], rot=rot, uv_rect=(0, 0, ln, 1))
    mb.card((0, B["y1"] - 0.15, 0.6), 30.0, 0.9, M["starter"], uv_rect=(0, 0, 30, 1))
    for x_ in (-10.0, -7.4):
        mb.box((x_, B["y1"] - 1.2, zt + 1.5), (2.4, 0.12, 3.0), M["ply"])
    ob = mb.build(col)
    ob.location = origin

    def shade(w):
        x, y, z = w[:, 0] - origin[0], w[:, 1] - origin[1], w[:, 2] - origin[2]
        inside = (x > B["x0"]) & (x < B["x1"]) & (y > B["y0"]) & (y < B["y1"])
        d = np.minimum.reduce([x - B["x0"], B["x1"] - x, y - B["y0"], B["y1"] - y])
        s = np.ones_like(x)
        g = inside & (z < 3.25)
        s[g] = 1 - 0.65 * np.clip((d[g] - 0.3) / 6.0, 0, 1)
        g = inside & (z >= 3.25) & (z < 13.15)
        s[g] = 1 - 0.7 * np.clip((d[g] - 0.3) / 3.0, 0, 1)
        g = inside & (z >= 13.15) & (z < 16.25)
        s[g] = 1 - 0.4 * np.clip(d[g] / 6.0, 0, 1)
        sb = L.SHAFT_B
        g = (x > sb["x0"] - 0.11) & (x < sb["x1"] + 0.11) & (y > sb["y0"] - 0.11) & (y < sb["y1"] + 0.11)
        s[g] = 0.3 + 0.7 * np.clip(1 - z[g] / 7.0, 0, 1)
        return s
    K.shade_by(ob, shade)
    return ob, shade


def interior_props(col, shade):
    """S7 ground floor: work-light string, cables, formwork stack, work lamp, puddles."""
    mb = K.MB("S7_props", max_edge=0)
    rod(mb, (-19.0, 0.4, 2.75), (13.0, 0.4, 2.75), 0.03, M["dark"])
    for i, x in enumerate(np.arange(-17.0, 13.0, 4.0)):
        mb.box((x, 0.4, 2.65), (0.18, 0.12, 0.12), M["lamp_work"])
        if i % 2 == 0:
            light(f"LIGHT_work_{i}", (x, 0.4, 2.4), "interior", 60.0, color=(1.0, 0.85, 0.6), cutoff=7.0, col=col)
    for x_, y_ in ((-13.0, 7.0), (-6.5, -7.0), (0.0, 7.0)):
        for k in range(3):
            mb.cyl((x_ + 0.6, y_ - 0.4 * (1 if y_ > 0 else -1), 0.16 + 0.04 * k), 0.4 - 0.05 * k, 0.04, M["dark"], n=8)
    for k in range(5):
        mb.box((-8.0, 4.0, 0.2 + 0.08 * k), (2.4, 1.2, 0.07), M["ply"], rot=0.03 * k)
    W = Matrix.Translation((-14.0, -3.0, 0.15))
    for a in (0, 120, 240):
        rod(mb, W @ Vector((0, 0, 1.4)), W @ Vector((0.5 * math.cos(RAD(a)), 0.5 * math.sin(RAD(a)), 0)), 0.03, M["galv"])
    lbox(mb, W, (0, 0, 1.55), (0.35, 0.15, 0.28), M["lamp_work"])
    light("LIGHT_worklamp", (-14.0, -3.3, 1.6), "interior", 80.0, color=(1.0, 0.85, 0.6), cutoff=8.0, col=col)
    for x_, y_, w_, h_ in ((-11.0, -2.0, 2.4, 1.4), (4.0, 3.0, 3.0, 1.6), (-3.0, -5.0, 1.8, 1.2)):
        floor_quad(mb, (x_ - w_ / 2, y_ - h_ / 2, x_ + w_ / 2, y_ + h_ / 2), 0.16, M["puddle"], max_edge=0)
    ob = mb.build(col)
    K.shade_by(ob, shade)
    K.empty("MARK_S7_lasse_column", (L.LASSE_COLUMN[0] + 0.5, L.LASSE_COLUMN[1], 0.15), col)


# --- stored materials on the floors (uses the CC0 Anker's construction pack) ---------------------
STORE_PACK = "ankers_construction_pack"
STORE_MIX = {   # storey -> (count, kinds); weights by repetition
    1: (6, ["Brick B", "Cement Bag B", "Spool A", "Barrel B", "Wheelbarrow", "Box B", "Gas Tanks B"]),
    2: (10, ["Brick B", "Brick B", "Cement Bag B", "Pipe Holder A", "Plank Holder", "Box B", "Spool B",
             "Ladder A", "Work Light B", "Scaffolding A", "Steel Holder "]),
    3: (10, ["Brick B", "Cement Bag B", "Pipe Holder B", "Plank Holder", "Box C", "Barrel B", "Spool A",
             "Wheelbarrow", "Work Light B", "Steel Holder "]),
    4: (10, ["Brick B", "Brick B", "Cement Bag B", "Pipe Holder A", "Plank Holder", "Box B", "Ladder A",
             "Scaffolding A", "Gas Tanks B", "Steel Holder "]),
    5: (5, ["Brick B", "Cement Bag B", "Plank Holder", "Steel Holder "]),
}
SMALL = ["Cone B", "Bucket", "Paint Bucket", "Toolbox", "Cinderblock", "Pallet"]


def building_materials(col):
    """Materials stored on storeys 1-5 plus back-propping under the top slab, so the open frame
    reads as a working building, not an empty glass box (S3_B, S5_A). Keeps the shot areas clear:
    S7 (west ground floor, Spot's corridor), the S4 bay on storey 3, the core and Shaft B."""
    B, H = L.BLD, L.STOREY_H
    columns = [(x, y) for x in L.COL_X for y in L.COL_Y]
    keep = {1: [(-21, -9, -9, 9), (-21, 2.3, 14, 5.3),                         # S7 Lasse zone, Spot's corridor
                (-13.2, 5.8, -11.6, 7.4), (-6.7, -7.4, -5.1, -5.8), (-0.2, 5.8, 1.4, 7.4),   # cable drums
                (-9.4, 3.2, -6.6, 4.8)],                                       # plywood stack
            3: [(-10.5, -8.5, -2.5, -3.5)]}                                    # S4 argue bay, seen from the scaffold

    def hits(r, q, gap=0.0):
        return r[0] - gap < q[2] and q[0] < r[2] + gap and r[1] - gap < q[3] and q[1] < r[3] + gap

    def fits(r, placed, storey):
        if r[0] < B["x0"] + 0.6 or r[2] > L.CORE["x0"] - 0.6 or r[1] < B["y0"] + 0.6 or r[3] > B["y1"] - 0.6:
            return False
        if any(hits(r, (cx - 0.5, cy - 0.5, cx + 0.5, cy + 0.5), 0.15) for cx, cy in columns):
            return False
        if any(hits(r, q) for q in keep.get(storey, [])):
            return False
        return not any(hits(r, q, 0.45) for q in placed)

    mb = K.MB("S7_backprops", max_edge=0)
    z0, z1 = 4 * H, 5 * H - L.SLAB_T                         # storey 5 floor -> underside of the top slab
    for x in np.arange(-18.75, 12.6, 1.5):
        for y in np.arange(-6.75, 6.8, 1.5):
            if any(abs(x - cx) < 0.6 and abs(y - cy) < 0.6 for cx, cy in columns):
                continue
            mb.box((x, y, (z0 + z1) / 2), (0.06, 0.06, z1 - z0), M["galv"], max_edge=0)
            mb.box((x, y, z1 - 0.04), (0.18, 0.18, 0.08), M["galv"], max_edge=0)
            mb.box((x, y, z0 + 0.01), (0.15, 0.15, 0.02), M["dark"], max_edge=0)
    mb.build(col)

    if not packs.available(STORE_PACK):
        common.log(f"stored materials skipped: assets/library/{STORE_PACK}.blend not imported")
        return
    kinds = sorted({k for _, ks in STORE_MIX.values() for k in ks} | set(SMALL))
    C = packs.load(STORE_PACK, kinds)
    scol = K.collection("S7_materials", col)
    n = 0
    for storey, (count, mix) in STORE_MIX.items():
        rng = np.random.default_rng(700 + storey)
        zf = 0.15 if storey == 1 else (storey - 1) * H
        placed = []
        todo = [mix[i % len(mix)] for i in rng.permutation(count)] + list(rng.choice(SMALL, 3))
        for kind in todo:
            c = C[kind]
            for _ in range(300):
                rot = float(rng.choice([0.0, math.pi / 2])) + float(rng.uniform(-0.07, 0.07))
                fx, fy = packs.footprint(c, rot)
                x = float(rng.uniform(B["x0"] + 1.0, L.CORE["x0"] - 1.0))
                y = float(rng.uniform(B["y0"] + 1.0, B["y1"] - 1.0))
                r = (x - fx / 2, y - fy / 2, x + fx / 2, y + fy / 2)
                if fits(r, placed, storey):
                    placed.append(r)
                    packs.instance(c, f"S7_mat_{storey}_{len(placed):02d}", (x, y, zf), rot, scol)
                    n += 1
                    break
    common.log(f"stored materials: {n} pack instances on storeys 1-5")


def scaffold(col):
    mb = K.MB("S4_scaffold", max_edge=0)
    top = L.SCAF_LIFT * L.SCAF_LIFTS + 2.7
    nets = []

    def run(a0, a1, inner, outer, axis, nstd, net_splits):
        mid = (inner + outer) / 2
        width = abs(outer - inner)

        def P(a, o, z):
            return (a, o, z) if axis == "X" else (o, a, z)

        def S(la, lo, lz):
            return (la, lo, lz) if axis == "X" else (lo, la, lz)

        ln = a1 - a0
        for a in np.linspace(a0, a1, nstd):
            for o in (inner, outer):
                mb.box(P(a, o, top / 2), (0.06, 0.06, top), M["galv"])
        for k in range(1, L.SCAF_LIFTS + 1):
            z = k * L.SCAF_LIFT
            for o in (inner, outer):
                mb.box(P((a0 + a1) / 2, o, z), S(ln, 0.05, 0.05), M["galv"])
            for a in np.linspace(a0, a1, nstd):
                mb.box(P(a, mid, z), S(0.05, width + 0.1, 0.05), M["galv"])
            mb.box(P((a0 + a1) / 2, mid, z + 0.05), S(ln, width - 0.05, 0.05), {"+z": M["timber"], "all": M["timber"]},
                   max_edge=3.0)
            mb.box(P((a0 + a1) / 2, outer, z + 0.15), S(ln, 0.03, 0.15), M["timber"], max_edge=3.0)
            for dz in (0.55, 1.0):
                mb.box(P((a0 + a1) / 2, outer, z + dz), S(ln, 0.05, 0.05), M["galv"])
            for a in np.arange(a0 + 5.0, a1, 10.0):
                mb.box(P(a, mid, z + 0.081), S(0.6, 0.6, 0.01), M["dark"])
        cuts = [a0, *net_splits, a1]
        for i in range(len(cuts) - 1):
            nets.append((cuts[i], cuts[i + 1], outer + (-0.05 if outer < inner else 0.05), axis))

    sy_in, sy_out = L.SCAF_SOUTH_Y
    run(-20.6, 20.6, sy_in, sy_out, "X", 17, [-8.0, 2.0, 12.0])
    ex_in, ex_out = L.SCAF_EAST_X
    run(sy_out, 8.6, ex_in, ex_out, "Y", 8, [])
    mb.build(col)
    for i, (c0, c1, o, axis) in enumerate(nets):
        name = "S4_netting_argue" if (axis == "X" and c0 == -8.0) else f"S4_netting_{i}"
        n = K.MB(name, max_edge=0)
        w = c1 - c0
        rot = 0.0 if axis == "X" else (RAD(90) if o > 0 else RAD(-90))
        c = ((c0 + c1) / 2, o, top / 2) if axis == "X" else (o, (c0 + c1) / 2, top / 2)
        n.card(c, w, top, M["net_blue"], rot=rot, uv_rect=(0, 0, w / 2.0, top / 2.0))
        n.build(col)
    # goods hoist
    hx, hy = L.HOIST
    h = K.MB("S4_hoist", max_edge=0)
    h.box((hx, hy, 11.5), (0.8, 0.8, 23.0), M["hoist_lat"], tile=1.0)
    for dx, dy, r_ in ((-1.8, -0.6, RAD(90)), (1.8, -0.6, RAD(90)), (0.0, -2.4, 0.0)):
        h.card((hx + dx, hy + dy, 1.0), 3.6, 2.0, M["fence"], rot=r_, uv_rect=(0, 0, 1.8, 1.0))
    h.build(col)
    car = K.MB("S4_hoist_car", max_edge=0)
    car.box((0, -1.0, 1.1), (1.5, 1.6, 2.2), {"-y": M["hazard"], "all": M["galv"]}, uv="unit")
    car.build(col).location = (hx, hy, 0.1)


def crane(col):
    cx, cy = L.CRANE
    base = K.MB("CRANE_base", max_edge=0)
    base.box((cx, cy, 0.3), (6.0, 6.0, 0.6), M["concrete"])
    base.box((cx, cy, (0.6 + L.CRANE_H) / 2), (2.0, 2.0, L.CRANE_H - 0.6), M["crane_lat"], tile=2.0)
    base.build(col)
    s = K.MB("CRANE_slew", max_edge=0)
    J, C = L.CRANE_JIB, L.CRANE_COUNTER
    s.box((0, 0, 0.6), (2.6, 2.6, 1.2), M["crane_yellow"])
    s.box((0.7, -1.9, 0.9), (1.8, 1.3, 1.9), {"+x": M["glass_dark"], "all": M["crane_yellow"]})
    s.box((0, 0, 1.2 + 3.5), (1.2, 1.2, 7.0), M["crane_lat"], tile=2.0)
    s.box((1.3 + J / 2, 0, 2.0), (J, 1.4, 1.6), M["crane_lat"], tile=2.0)
    s.box((-(1.3 + C / 2), 0, 1.6), (C, 1.6, 0.8), M["crane_lat"], tile=2.0)
    s.box((-(1.3 + C / 2), 0, 1.22), (C, 1.2, 0.04), M["galv"])
    for k in range(3):
        s.box((-(1.3 + C - 1.0 - 0.75 * k), 0, 0.4), (0.7, 2.0, 2.2), M["concrete"])
    rod(s, (0, 0, 8.2), (30.0, 0, 2.8), 0.08, M["dark"])
    rod(s, (0, 0, 8.2), (-(1.3 + C), 0, 2.0), 0.08, M["dark"])
    s.box((30.0, 0, 1.0), (1.2, 1.6, 0.5), M["dark"])
    s.box((1.3 + J, 0, 2.9), (0.2, 0.2, 0.2), M["nav_red"])
    s.box((0, 0, 8.3), (0.2, 0.2, 0.2), M["nav_red"])
    slew = s.build(col)
    slew.location = (cx, cy, L.CRANE_H)
    K.driver(slew, "rotation_euler", f"{RAD(L.CRANE_START_DEG):.5f}+frame*{RAD(L.CRANE_DEG_PER_FRAME):.7f}", 2)
    h = K.MB("CRANE_hook", max_edge=0)
    drop = L.CRANE_H + 0.8 - 24.5
    h.box((0, 0, -drop / 2), (0.05, 0.05, drop), M["dark"])
    h.box((0, 0, -drop - 0.3), (0.4, 0.3, 0.6), M["crane_yellow"])
    for dx, dy in ((-1.1, -0.5), (1.1, -0.5), (1.1, 0.5), (-1.1, 0.5)):
        rod(h, (0, 0, -drop - 0.6), (dx, dy, -drop - 2.2), 0.03, M["dark"])
    h.box((0, 0, -drop - 2.5), (2.4, 1.2, 0.6), M["plaster"], tile=1.0)
    h.box((0, 0, -drop - 2.88), (2.4, 1.2, 0.14), M["timber"])
    hook = h.build(col)
    hook.parent = slew
    hook.location = (30.0, 0.0, 0.8)
    K.driver(hook, "rotation_euler", "0.035*sin(frame*0.045)", 0)
    K.driver(hook, "rotation_euler", "0.02*sin(frame*0.031)", 1)


def pit(col):
    P = L.PIT
    d, sl = P["depth"], P["slope"]
    T_ = (P["x0"], P["y0"], P["x1"], P["y1"])
    B_ = (P["x0"] + sl, P["y0"] + sl, P["x1"] - sl, P["y1"] - sl)
    mb = K.MB("S6_pit", max_edge=2.0)
    floor_quad(mb, B_, -d, M["mud"], tile=4.0)
    tx0, ty0, tx1, ty1 = T_
    bx0, by0, bx1, by1 = B_
    mb.quad((tx0, ty0, 0), (tx1, ty0, 0), (bx1, by0, -d), (bx0, by0, -d), M["mud"], tile=4.0)
    mb.quad((tx1, ty1, 0), (tx0, ty1, 0), (bx0, by1, -d), (bx1, by1, -d), M["mud"], tile=4.0)
    mb.quad((tx0, ty1, 0), (tx0, ty0, 0), (bx0, by0, -d), (bx0, by1, -d), M["mud"], tile=4.0)
    mb.quad((tx1, ty0, 0), (tx1, ty1, 0), (bx1, by1, -d), (bx1, by0, -d), M["mud"], tile=4.0)
    ang = math.atan2(sl, d)
    for x_ in (19.0, 27.0, 35.0, 41.0):
        mb.box((x_, ty1 - sl / 2 - 0.06, -d / 2), (4.0, 0.08, d * 1.06), M["timber"], tile=(2.0, 2.0),
               matrix=Matrix.Rotation(-ang, 4, "X"))
    for x_ in (24.0, 38.0):
        mb.box((x_, ty0 + sl / 2 + 0.06, -d / 2), (4.0, 0.08, d * 1.06), M["timber"], tile=(2.0, 2.0),
               matrix=Matrix.Rotation(ang, 4, "X"))
    for k, x_ in enumerate((16.6, 17.2)):     # access ladder on the south slope
        rod(mb, (x_, ty0 - 0.3, 0.9), (x_, by0 + 0.4, -d), 0.05, M["galv"])
    for t_ in np.linspace(0.1, 0.9, 9):
        p = Vector((16.6, ty0 - 0.3, 0.9)).lerp(Vector((16.6, by0 + 0.4, -d)), t_)
        mb.box((16.9, p.y, p.z), (0.6, 0.04, 0.04), M["galv"], max_edge=0)
    for x_, y_, w_, h_ in ((17.5, 12.0, 2.0, 1.2), (43.0, 20.5, 1.6, 1.0), (30.0, 11.0, 3.0, 1.0)):
        floor_quad(mb, (x_ - w_ / 2, y_ - h_ / 2, x_ + w_ / 2, y_ + h_ / 2), -d + 0.01, M["puddle"], max_edge=0)
    mb.build(col)
    # the staircase: one object per step, origin at its bottom centre (rise = move up from below)
    face_y = L.PIT_CY - L.STEP_W / 2 - 0.03 if L.STAIR_VIEW == "north" else L.PIT_CY + L.STEP_W / 2 + 0.03
    face_rot = 0.0 if L.STAIR_VIEW == "north" else RAD(180)
    for n, cx in L.step_centres().items():
        top = L.STEP_RISE * (n - 2)
        s = K.MB(f"S6_step_{n}", max_edge=3.0)
        s.box((cx, L.PIT_CY, (top - d) / 2), (L.STEP_W, L.STEP_W, top + d), M[f"step{n}"], tile=3.0)
        s.card((cx, face_y, top - 2.0), 2.6, 2.6, M[f"digit{n}"], rot=face_rot)
        ob = s.build(col, origin=(cx, L.PIT_CY, -d))
        ob["step"] = n
        if n == 6:
            K.empty("MARK_bee_land", (cx, L.PIT_CY, top + 0.05), col)
        K.empty(f"MARK_step_{n}_top", (cx, L.PIT_CY, top), col)


def shaft_b(col):
    sb = L.SHAFT_B
    mb = K.MB("S9_services", max_edge=2.0)
    top = L.STOREYS * L.STOREY_H
    xi0, xi1, yi0, yi1 = sb["x0"] + 0.1, sb["x1"] - 0.1, sb["y0"] + 0.1, sb["y1"] - 0.1
    mb.box((xi0 + 0.4, yi1 - 0.25, top / 2), (0.6, 0.4, top), M["galv"], tile=1.0)
    mb.box((xi0 + 1.35, yi1 - 0.2, top / 2), (0.45, 0.3, top), M["galv"], tile=1.0)
    for y_ in (yi0 + 0.15, yi0 + 0.45):
        mb.cyl((xi1 - 0.15, y_, 0.15), 0.055, top, M["pipe_red"], n=6)
    mb.cyl((xi0 + 0.2, yi0 + 0.2, 0.15), 0.08, top, M["grey"], n=6)
    mb.box((xi1 - 0.03, -0.3, top / 2), (0.06, 0.4, top), M["tray"])
    mb.box((xi1 - 0.08, -0.3, top / 2), (0.05, 0.3, top), M["dark"])
    for z in np.arange(1.2, top, 1.5):
        mb.box(((xi0 + xi1) / 2, yi1 - 0.02, z), (xi1 - xi0, 0.05, 0.05), M["galv"])
        mb.box((xi1 - 0.02, 0.0, z), (0.05, yi1 - yi0, 0.05), M["galv"])
        mb.box((17.3, 0.6, z), (0.05, 0.6, 0.05), M["galv"])     # copper-pipe brackets at the correct line
    mb.box((xi0 + 0.3, yi0 + 0.5, 0.3), (0.3, 0.2, 0.25), M["lamp_shaft"])
    ob = mb.build(col)
    K.shade_by(ob, lambda w: 0.3 + 0.7 * np.clip(1 - w[:, 2] / 7.0, 0, 1))
    light("LIGHT_shaft_lamp", (xi0 + 0.3, yi0 + 0.6, 0.6), "interior", 70.0, color=(1.0, 0.9, 0.7), cutoff=5.0, col=col)
    cp = K.MB("S9_copper_pipe", max_edge=2.0)
    cp.cyl((0, 0, 0.15), 0.045, top, M["copper"], n=6)
    cp.build(col).location = (17.3, 0.3, 0.0)         # 30 cm off its brackets (exaggerated 5 cm)
    K.empty("S9_copper_correct", (17.3, 0.6, 0.0), col)
    K.empty("MARK_S9_pelle", (17.0, 0.0, 0.15), col)


def drone_container(col):
    cx, cy = L.DRONE_CONTAINER
    Lc, Wc, Hc = 6.06, 2.44, 2.59
    x0, y0 = cx - Lc / 2, cy - Wc / 2
    mb = K.MB("S10_container", max_edge=1.5)
    g, i_ = M["cont_green"], M["inner"]
    mb.box((cx, y0 + 0.025, Hc / 2), (Lc, 0.05, Hc), {"-y": g, "+y": i_, "all": g})
    mb.box((x0 + 0.025, cy, Hc / 2), (0.05, Wc, Hc), {"-x": g, "+x": i_, "all": g})
    mb.box((x0 + Lc - 0.025, cy, Hc / 2), (0.05, Wc, Hc), {"+x": g, "-x": i_, "all": g})
    mb.box((cx, cy, Hc - 0.04), (Lc, Wc, 0.08), {"-z": i_, "all": g})
    mb.box((cx, cy, 0.075), (Lc, Wc, 0.15), {"+z": i_, "all": g})
    mb.box((cx, y0 + Wc - 0.025, Hc - 0.07), (Lc, 0.05, 0.14), g)
    for xx in (x0 + 0.08, x0 + Lc - 0.08):
        mb.box((xx, y0 + Wc - 0.08, Hc / 2), (0.16, 0.16, Hc), g)
    mb.box((cx, y0 + Wc - 0.12, Hc - 0.3), (Lc - 0.3, 0.3, 0.3), M["rollup"])   # the door's roll box
    for row, yy in enumerate((y0 + 0.65, y0 + 1.55)):
        mb.box((cx, yy, 0.31), (5.6, 0.7, 0.32), M["inner"])
        for k in range(6):
            mb.box((x0 + 0.6 + 0.97 * k, yy, 0.49), (0.5, 0.5, 0.04), M["pad"])
    mb.cyl((x0 + 0.2, y0 + 0.15, 0.25), 0.08, Lc - 0.4, M["dark"], axis="X", n=6)
    mb.card((x0 + Lc - 0.08, cy, 1.6), 0.5, 0.3, M["screen"], rot=RAD(-90))
    mb.build(col)
    door = K.MB("S10_door", max_edge=0)
    door.box((0, 0, -1.17), (Lc - 0.3, 0.05, 2.34), M["rollup"], tile=1.0)
    door.build(col).location = (cx, y0 + Wc + 0.03, Hc - 0.15)
    light("LIGHT_container", (cx, cy, 2.1), "container", 160.0, color=(0.3, 0.55, 1.0), radius=0.8, cutoff=8.0, col=col)
    # bulkhead lamp over the roll-up door, so the door reads at night (S10 mark A)
    mb2 = K.MB("S10_door_lamp", max_edge=0)
    mb2.box((cx, y0 + Wc + 0.1, Hc + 0.12), (0.5, 0.14, 0.12), M["dark"])
    mb2.box((cx, y0 + Wc + 0.1, Hc + 0.04), (0.42, 0.1, 0.04), M["lamp_door"])
    mb2.build(col)
    light("LIGHT_container_door", (cx, y0 + Wc + 0.5, Hc - 0.1), "door", 60.0, color=(0.9, 0.95, 1.0),
          radius=0.2, cutoff=9.0, col=col)
    dcol = K.collection("S10_drones", col)
    k = 0
    for row, yy in enumerate((y0 + 0.65, y0 + 1.55)):
        for j in range(6):
            d = K.MB(f"S10_drone_{k:02d}", max_edge=0)
            d.box((0, 0, 0.04), (0.2, 0.2, 0.07), M["dark"])
            for a in (45, 135, 225, 315):
                ax, ay = 0.17 * math.cos(RAD(a)), 0.17 * math.sin(RAD(a))
                rod(d, (0, 0, 0.05), (ax, ay, 0.05), 0.025, M["dark"])
                d.cyl((ax, ay, 0.07), 0.08, 0.01, M["grey"], n=6)
            d.box((0.0, 0.11, 0.04), (0.04, 0.03, 0.03), M["nav_green"])
            d.box((0.0, -0.11, 0.04), (0.04, 0.03, 0.03), M["nav_red"])
            d.build(dcol).location = (x0 + 0.6 + 0.97 * j, yy, 0.51)
            k += 1


def floodlights(col):
    mb = K.MB("SITE_floodlights", max_edge=0)
    for i, (x, y) in enumerate((L.FLOOD_MAST, (6.0, 23.5), (47.0, -6.0), (-12.0, -20.0))):
        mb.cyl((x, y, 0), 0.12, 12.0, M["galv"], n=6)
        mb.box((x, y, 12.0), (2.0, 0.12, 0.12), M["galv"])
        for dx in (-0.8, -0.3, 0.3, 0.8):
            mb.box((x + dx, y, 12.1), (0.4, 0.25, 0.3), {"-z": M["lamp_flood"], "all": M["dark"]})
        light(f"LIGHT_flood_{i}", (x, y, 11.6), "flood", 2500.0, color=(1.0, 0.78, 0.48), radius=0.5, col=col)
    # bike rack + abandoned bike, truck-bay markings
    bx, by = L.BIKE_RACK
    for k in range(4):
        mb.box((bx + 0.6 * k, by, 0.4), (0.05, 0.6, 0.05), M["galv"])
        for s in (-0.3, 0.3):
            mb.box((bx + 0.6 * k, by + s, 0.2), (0.05, 0.05, 0.4), M["galv"])
    for wx in (bx + 0.2, bx + 1.25):
        mb.cyl((wx, by + 0.45, 0.33), 0.33, 0.04, M["dark"], axis="Y", n=10)
    rod(mb, (bx + 0.2, by + 0.47, 0.33), (bx + 0.7, by + 0.47, 0.75), 0.04, M["truck_orange"])
    rod(mb, (bx + 0.7, by + 0.47, 0.75), (bx + 1.25, by + 0.47, 0.33), 0.04, M["truck_orange"])
    y0, y1 = L.TRUCK_BAY_Y
    xs = sorted({v for b in L.TRUCK_BAYS for v in b})
    for x in xs:
        mb.box((x, (y0 + y1) / 2, 0.005), (0.15, y1 - y0, 0.01), M["paint_yellow"])
    for a, b in L.TRUCK_BAYS:
        mb.box(((a + b) / 2, y0, 0.005), (b - a, 0.25, 0.01), M["paint_yellow"])
    mb.build(col)


def dollhouse(col):
    """S8: the building cut lengthwise (keep y >= 0, poché cut faces), takt-zone tints,
    toy rail along every floor zig-zagging up at alternate ends, and the train path curve."""
    o = Vector(L.DOLLHOUSE_ORIGIN)
    building(col, prefix="S8", clip_y=0.0, origin=tuple(o))
    mb = K.MB("S8_takt", max_edge=0)
    floor_quad(mb, (-35, -10, 35, 30), -0.01, M["slab"], tile=4.0, max_edge=5)
    H = L.STOREY_H

    def zf(s):
        return 0.15 if s == 1 else (s - 1) * H

    for s in range(1, L.STOREYS + 1):
        for i, (a, b) in enumerate(((-20, -10), (-10, 0), (0, 10), (10, 20))):
            floor_quad(mb, (a + 0.2, 0.2, b - 0.2, 7.8), zf(s) + 0.012, M[f"tint{i}"], max_edge=0)
    pts = []
    for s in range(1, L.STOREYS + 1):
        z = zf(s) + 0.02
        east = (s % 2 == 1)
        xa, xb = (-19.0, 20.0) if east else (19.0, -20.0)
        pts += [(xa, 4.0, z), (xb, 4.0, z)]
        for y_ in (3.75, 4.25):
            rod(mb, (xa, y_, z + 0.03), (xb, y_, z + 0.03), 0.05, M["rail"])
        for x_ in np.arange(min(xa, xb), max(xa, xb), 1.0):
            mb.box((x_, 4.0, z), (0.12, 0.8, 0.04), M["timber"])
        if s < L.STOREYS:
            z2 = zf(s + 1) + 0.02
            xr = 26.0 if east else -26.0
            for y_ in (3.75, 4.25):
                rod(mb, (xb, y_, z + 0.03), (xr, y_, z2 + 0.03), 0.05, M["rail"])
            pts.append((xr, 4.0, z2))
    ob = mb.build(col)
    ob.location = tuple(o)
    cu = bpy.data.curves.new("S8_train_path", "CURVE")
    cu.dimensions = "3D"
    sp = cu.splines.new("POLY")
    sp.points.add(len(pts) - 1)
    for p, q in zip(sp.points, pts):
        p.co = (q[0], q[1], q[2], 1.0)
    path = bpy.data.objects.new("S8_train_path", cu)
    path.location = tuple(o)
    col.objects.link(path)


# ----------------------------------------------------------------------------
# camera marks
# ----------------------------------------------------------------------------

def cameras(col):
    C = K.camera
    zo = L.CABIN_BASE + L.CABIN["H"] + 0.1          # office floor
    y0 = L.CABINS_Y0
    sc = L.step_centres()
    cxs = (min(sc.values()) + max(sc.values())) / 2
    hide_office = ["S2_wall_north", "S3_cabin_upper_north"]
    C("CAM_S1_A", L.S1_CAM, (0, 0, 9), 35, col, shots="1.1, 10.6", light="dawn", fog=[25, 330],
      note="slow push-in from the railing; 10.6 = same mark reversed, night")
    C("CAM_S2_A", (-57.4, y0 + 0.65, zo + 0.78), (-57.8, y0 + 1.8, zo + 1.55), 18, col, shots="1.2",
      fog=[10, 60], note="low hero from desk height, tilting up at Erik")
    C("CAM_S2_B", (-55.4, y0 + 1.25, zo + 1.25), (-60.0, y0 + 0.85, zo + 1.05), 24, col, shots="1.3", fog=[10, 60],
      note="static medium on the doorway")
    C("CAM_S2_C", (-57.6, y0 + 0.75, zo + 1.55), (-57.8, y0 + 1.6, zo + 1.62), 35, col, shots="1.4", fog=[10, 60],
      note="close-up from the desk")
    C("CAM_S2_D", (-54.35, y0 + 1.9, zo + 1.45), (-57.5, y0, zo + 1.4), 20, col, shots="7.3", fog=[10, 60],
      note="from the whiteboard toward the window as the notes fly out")
    C("CAM_S2_E", (-57.5, y0 + 3.8, zo + 1.5), (-57.8, y0 + 0.6, zo + 0.7), 20, col, shots="8.5, 8.6", light="sunrise",
      fog=[10, 60], hide=",".join(hide_office), note="medium two-shot of the desk with Spot beside it")
    C("CAM_S3_A", (-60.8, 8.4, 1.7), (-60.8, 13.6, 2.5), 28, col, shots="2.1", fog=[15, 80],
      note="reverse tracking down the stairs in front of Erik")
    C("CAM_S3_B", (-44.0, 34.0, 15.0), (-24.0, 6.0, 1.0), 24, col, shots="6.3", fog=[35, 170],
      note="high wide over the gate, delivery time-lapse")
    C("CAM_S3_C", (-24.2, 21.0, 1.6), (-25.8, 27.0, 1.3), 28, col, shots="8.1", light="night", fog=[10, 70],
      note="medium on the turnstile as workers leave")
    C("CAM_S3_D", (-54.95, y0 + 1.7, 0.75), (-54.95, y0 - 3.0, 0.55), 24, col, shots="8.2", light="night",
      fog=[8, 60], note="knee height behind the ground-floor cabin door as Spot trots out")
    C("CAM_S4_A", (-1.2, -12.6, 9.7), (-3.25, -8.95, 9.0), 24, col, shots="2.3", fog=[15, 90],
      hide="S4_netting_argue", note="Dutch-angle orbit at deck height (roll 12 deg)")
    K.look_at(bpy.data.objects["CAM_S4_A"], (-3.25, -8.95, 9.0), roll=RAD(12))
    C("CAM_S5_A", (-72.0, 10.0, 26.0), (-12.0, -3.0, 0.0), 24, col, shots="2.2", fog=[40, 190],
      note="the high wide reveal")
    C("CAM_S5_B", (-45.0, -12.6, 0.3), (-47.5, -14.5, 3.5), 18, col, shots="2.5", fog=[20, 120],
      note="from Erik's boots, tilt up the paper tower")
    C("CAM_S5_C", (-43.6, -9.2, 1.6), (-46.4, -12.2, 1.3), 32, col, shots="2.7", fog=[15, 90],
      note="medium two-shot with Lasse")
    C("CAM_S5_D", (-45.6, -1.6, 3.2), (-50.0, -6.0, 0.7), 28, col, shots="3.1", fog=[15, 90],
      note="slightly high static wide of Erik on the pallet")
    C("CAM_S5_E", (-41.8, -10.6, 0.6), (-40.0, -12.0, 0.4), 35, col, shots="3.2", fog=[10, 70],
      note="the bee's macro path through the rebar")
    C("CAM_S5_F", (-49.3, -5.3, 1.4), (-50.1, -6.0, 1.25), 35, col, shots="3.3, 3.4", fog=[10, 70],
      note="over-the-shoulder / extreme close-up on Erik's shoulder")
    C("CAM_S5_G", (-22.0, 14.0, 6.0), (-49.0, -14.5, 21.0), 14, col, shots="5.3", fog=[30, 150],
      note="wide on the tower fall (cutaway to Lasse)")
    away = 1.0 if sc[3] > sc[6] else -1.0       # beyond the step-3 end of the pit, looking up the rise
    C("CAM_S6_A", (sc[3] + away * 6.0, L.PIT["y0"] - 4.0, 0.5), (sc[6], L.PIT_CY, 8.0), 16, col, shots="4.1", fog=[25, 120],
      note="low-angle wide from the pit edge for the rise")
    C("CAM_S6_B", (30.0, 1.6, 1.6), (30.0, 8.2, 2.4), 28, col, shots="4.2", fog=[20, 110],
      note="medium on Erik at the pit edge, Sofia enters")
    if L.STAIR_VIEW == "north":
        C("CAM_S6_C", (cxs, -42.0, 10.0), (cxs, L.PIT_CY, 10.0), 60, col, shots="4.3, 5.1, 6.1, 7.1, 8.1, 10.1",
          fog=[45, 150], note="side-scroller: long lens looking north, locked height, track sideways only")
    else:
        C("CAM_S6_C", (cxs, 74.0, 10.0), (cxs, L.PIT_CY, 10.0), 60, col, shots="4.3, 5.1, 6.1, 7.1, 8.1, 10.1",
          fog=[45, 170], note="side-scroller: long lens looking south, locked height, track sideways only")
    s3 = sc[3]
    fy = -1.0 if L.STAIR_VIEW == "north" else 25.5
    C("CAM_S6_D", (s3, fy, 4.5), (s3, L.PIT_CY, 3.0), 20, col, shots="5.2", fog=[25, 120],
      note="front-on wide for the stamp")
    C("CAM_S7_A", (-15.6, 1.6, 1.6), (-19.5, 0.0, 1.4), 30, col, shots="2.4", fog=[15, 80],
      note="static medium on Lasse at the west-edge column")
    C("CAM_S7_B", (-17.0, 3.75, 0.5), (-5.0, 3.75, 0.55), 24, col, shots="8.2", light="night", fog=[6, 45],
      note="knee-height tracking behind Spot, east between the column rows")
    K.ortho_camera("CAM_S8_A", (L.DOLLHOUSE_ORIGIN[0] + 3.0, L.DOLLHOUSE_ORIGIN[1] - 80.0, 28.0),
                   (L.DOLLHOUSE_ORIGIN[0] + 3.0, L.DOLLHOUSE_ORIGIN[1] + 4.0, 9.0), 58.0, col, shots="7.2",
                   fog=[120, 400], note="side-on orthographic section")
    C("CAM_S9_A", (16.6, -1.25, 1.1), (17.15, 0.7, 1.75), 12, col, shots="9.3", fog=[10, 60],
      note="cramped wide-angle from inside the shaft facing Pelle")
    C("CAM_S10_A", (31.0, -11.6, 1.4), (31.0, -14.8, 1.3), 35, col, shots="8.3", light="night", fog=[8, 70],
      note="insert: the roll-up door rises")
    C("CAM_S10_B", (36.5, -9.5, 0.4), (22.0, 1.0, 30.0), 18, col, shots="8.3", light="night", fog=[20, 140],
      note="low wide looking up past the crane jib as the drones rise")
    K.ortho_camera("CAM_S11_A", (-60.0, -62.0, 85.0), (-4.0, -2.0, 0.0), 125.0, col, shots="6.2, 10.4",
                   fog=[120, 400], note="isometric RTS view (orthographic, 45 deg)")
    K.ortho_camera("CAM_S11_B", (-6.0, 2.5, 200.0), (-6.0, 2.6, 0.0), 125.0, col, shots="8.4", light="night",
                   fog=[160, 420], note="high top-down for the drone hexagon")
    C("CAM_S11_C", (sc[6], L.PIT_CY - 6.0, 120.0), (sc[6], L.PIT_CY, 16.0), 35, col, shots="10.2", fog=[90, 320],
      note="end of the crane-up from Erik's head (~120 m)")
    C("CAM_S11_D", (-70.0, -52.0, 55.0), (0.0, 0.0, 0.0), 28, col, shots="10.3", fog=[60, 260],
      note="slow orbit over the honeycomb (hive tiles not built yet)")


# ----------------------------------------------------------------------------

def main():
    ap = common.parser("Build the shared site scene")
    ap.add_argument("--stair-view", choices=("north", "south"), default=None)
    ap.add_argument("--out", default="scenes/site.blend")
    ap.add_argument("--no-psx", action="store_true", help="skip the PSX look (faster to inspect)")
    a = common.parse(ap)
    if a.stair_view:
        L.STAIR_VIEW = a.stair_view
    common.reset_scene()
    scene = bpy.context.scene
    materials()
    root = scene.collection
    cols = {k: K.collection(k, root) for k in (
        "SITE", "BG", "S1_harbour", "S2_office", "S3_cabins_gate", "S4_scaffold", "S5_yard", "S6_pit",
        "S7_building", "S8_dollhouse", "S9_shaft_b", "S10_drones", "CRANE", "LIGHTS", "MARKS", "CAMERAS")}
    ground(cols["SITE"])
    floodlights(cols["SITE"])
    harbour(cols["S1_harbour"])
    billboards(cols["BG"])
    fence(cols["S3_cabins_gate"])
    cabins(cols["S3_cabins_gate"])
    office_props(cols["S2_office"])
    yard(cols["S5_yard"])
    _, shade = building(cols["S7_building"])
    interior_props(cols["S7_building"], shade)
    building_materials(cols["S7_building"])
    scaffold(cols["S4_scaffold"])
    crane(cols["CRANE"])
    pit(cols["S6_pit"])
    shaft_b(cols["S9_shaft_b"])
    drone_container(cols["S10_drones"])
    dollhouse(cols["S8_dollhouse"])
    cameras(cols["CAMERAS"])
    for ob in list(scene.objects):        # tidy: lights and marks into their collections
        if ob.type == "LIGHT" and ob.name != "SUN":
            for c in ob.users_collection:
                c.objects.unlink(ob)
            cols["LIGHTS"].objects.link(ob)
        elif ob.type == "EMPTY" and ob.name.startswith(("MARK_", "S9_copper_correct")):
            for c in ob.users_collection:
                c.objects.unlink(ob)
            cols["MARKS"].objects.link(ob)
    scene.frame_start, scene.frame_end = 1, 120
    scene.camera = bpy.data.objects["CAM_S5_A"]
    lighting.sun(scene)
    meshes = [o for o in scene.objects if o.type == "MESH"]
    tris = sum(sum(len(p.vertices) - 2 for p in o.data.polygons) for o in meshes)
    common.log(f"objects: {len(meshes)} meshes, {tris:,} triangles, {len([o for o in scene.objects if o.type == 'CAMERA'])} cameras")
    s = psx.PSXSettings(texture_max_px=256, wobble_px=1.5, fog_start=25, fog_end=120,
                        fog_color=lighting.STATES["day"]["fog"])
    if a.no_psx:
        s.wobble = s.affine = False
    psx.apply(scene, s, objects=meshes)
    lighting.apply_state(scene, "day", fog=(25, 120))
    scene["stair_view"] = L.STAIR_VIEW
    out = common.p(a.out)
    common.save_blend(out)
    common.log(f"saved {out} (stair view: {L.STAIR_VIEW})")


if __name__ == "__main__":
    main()
