#!/usr/bin/env python3
"""Render every 2D screen overlay of the film (shooting script S12) as RGBA PNG frames.

    scripts/tools/render_overlays.py --all                 # every shot + subtitles.json + events.json + contact.png
    scripts/tools/render_overlays.py --shot 2.6 [--shot 5.4 ...] [--frames 1-30]
    scripts/tools/render_overlays.py --contact             # only the contact sheet
    options: --out renders/overlays  --anchors renders/film  --tex-size 64  --no-contact

Per shot with anything on screen: renders/overlays/<shot>/0001.png ... (480x270 RGBA,
frame 1 = first frame of the shot, transparent where empty; card shots are opaque).
Also written every run (cheap, from the shot list alone):
  renders/overlays/subtitles.json   narration chunks and their frames (for placing the voice)
  renders/overlays/events.json      frames where something pops/clicks/chimes (for SFX)
  renders/overlays/textures/<tablet_model|tablet_report>/0001.png ...  square tablet screens
Positions come from renders/film/<shot>/anchors.json when it exists (written by
scripts/film/shot.py), otherwise from the defaults below. The shot list is
scripts/film/shots.json (JSON copy of shots.yaml).

Per-shot timing overrides (optional keys in the shot list, 0-based frames of the shot): bubble_t
(one frame per bubble, instead of BUBBLE_T), bubble_life (frames each bubble stays; default: to the
end of the shot), cap_t (caption banner), banner_t (result banner). The
short cut (scripts/tools/cut_short.py) uses them to pin bubbles to the voiced lines.

    scripts/tools/render_overlays.py --subs-track subs.json --out DIR
writes one 480x270 subtitle PNG per chunk of subs.json ({"chunks": [{"text": ...}, ...]}) as
DIR/sub_001.png ... plus DIR/blank.png, for subtitles timed on a cut (cut_short.py). A chunk may set
"scale" (2 = big captions) and "y_bottom".

Needs numpy only. If this python3 has no numpy, the script re-runs itself with
Blender's bundled Python ($BLENDER, `blender` on PATH, or /Applications/Blender.app).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from pathlib import Path

try:
    import numpy as np
except ImportError:  # re-exec under Blender's own Python, which ships numpy
    if os.environ.get("_OVERLAYS_REEXEC"):
        sys.exit("ERROR: numpy not available (also not in Blender's Python)")
    import shutil
    cands = []
    blender = os.environ.get("BLENDER") or shutil.which("blender")   # Linux: blender on PATH
    if blender:
        b = Path(blender).resolve()
        cands += glob.glob(str(b.parent.parent / "Resources" / "*" / "python" / "bin" / "python3*"))
        cands += glob.glob(str(b.parent / "*" / "python" / "bin" / "python3*"))
    cands += sorted(glob.glob("/Applications/Blender.app/Contents/Resources/*/python/bin/python3*"), reverse=True)
    cands = [c for c in cands if os.access(c, os.X_OK) and not c.endswith("-config")]
    if not cands:
        sys.exit("ERROR: needs numpy; install it or set BLENDER=/path/to/blender")
    os.environ["_OVERLAYS_REEXEC"] = "1"
    os.execv(cands[0], [cands[0], os.path.abspath(__file__)] + sys.argv[1:])

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "lib"))
import overlays as O  # noqa: E402

# ---- subtitle rules -------------------------------------------------------------------------
WORDS_PER_S = 2.5        # reading speed
MIN_CHUNK_S = 1.2        # shortest time a chunk stays up
MAX_WORDS = 10           # longest chunk ...
MAX_CHARS = 52           # ... and its length in characters (one line at 1x)
LEAD = 6                 # frames after the cut before the first chunk of a shot
GAP = 6                  # blank frames between two shots' narrations
TAIL = 6                 # frames left at the end of the own shot when a line fits

# ---- defaults when anchors.json is missing (480x270 pixels, origin top-left) -----------------
DEFAULT_RECT = {
    "1.2": {"tablet_screen": (196, 60, 284, 115)},
    "6.2": {"wall_w204": (200, 110, 280, 150)},
    "8.5": {"tablet_screen": (300, 176, 332, 194)},
}
DEFAULT_POINT = {
    "2.3": {"rev_b_head": (150, 156), "rev_d_head": (244, 146), "rev_f_head": (334, 158)},
    "2.7": {"lasse_head": (310, 100)},
    "5.1": {"erik_head": (240, 100)},
    "5.3": {"lasse_head": (300, 110)},
    "6.3": {"mats_head": (330, 132)},
    "9.1": {"erik_head": (250, 96)},
    "10.3": {"sig_safety": (130, 92), "sig_bcf": (350, 92), "sig_truck": (96, 168), "sig_scan": (240, 128),
             "sig_progress": (240, 56), "sig_receipt": (384, 170)},
    "10.4": {"crew_1_head": (300, 150), "crew_2_head": (186, 122), "crew_3_head": (372, 100),
             "flow_concrete": (150, 120), "flow_rebar": (232, 176), "flow_plasterboard": (396, 146)},
}
BUBBLE_T = {"2.3": [12, 36, 60], "2.7": [30], "5.3": [100], "6.3": [120], "10.4": [98]}
BUBBLE_DX = {"2.3": [-6, 0, 8]}
BUBBLE_PLACE = {"5.3": "left"}     # close-up on Lasse: bubble beside the head, not over the face
WHO_ANCHOR = {"crew": "crew_1_head"}
SIGNALS = ["safety", "bcf", "truck", "scan", "progress", "receipt"]
RESULT_ICON = {"result_card_handshake": ("handshake", 3), "result_card_bars": ("bars", 4),
               "result_card_team": ("team", 5), "result_banner_target": ("target", 6)}
WALL_ROWS = ["12.4 M³ CONCRETE", "48,000 KR", "POUR TUE WEEK 12"]
# short cut (Arif 2026-12-06): level 4 shows the material knowing where it goes, not cost and schedule
ROUTE_TITLE, ROUTE_ROWS = "WALL W-204", ["ON TRUCK 3 · 07:40", "TO LEVEL 2 · GRID C4", "CRANE SLOT 08:15",
                                         "IFC RECIPE · PC-WALL 200"]
# (piece of material on the ground, its spot on the building, tag, tag position, tag anchor), 480x270,
# picked from the static 6.2 camera
INVENTORY_ROUTES = [((102, 112), (236, 82), "TO L4 · EAST", (102, 104), "bc"),
                    ((141, 167), (230, 146), "TO L1 · CORE", (133, 163), "br"),
                    ((189, 180), (252, 110), "TO L3 · RISER", (196, 188), "tl"),
                    ((121, 195), (242, 126), "TO L2 · B1", (113, 199), "tr")]
MISSING = object()


# ---- shot list / timeline -------------------------------------------------------------------
def load_shots(path):
    d = json.loads(Path(path).read_text())
    fps = int(d.get("fps", 30))
    shots = d["shots"]
    start = 0
    for s in shots:
        s["n"] = int(round(float(s["dur"]) * fps))
        s["start"] = start                       # 0-based film frame of the shot's first frame
        start += s["n"]
    return fps, shots, start


# ---- narration chunking + scheduling -----------------------------------------------------------
def nwords(s):
    return len(s.split())


_WEAK_END = {"a", "an", "the", "of", "to", "for", "in", "on", "at", "and", "but", "is", "his", "its"}


def _too_long(s):
    return nwords(s) > MAX_WORDS or len(s) > MAX_CHARS


def _split_balanced(s):
    """Split a long sentence in two: at the comma that balances the halves best, else at the
    word boundary that balances them best without ending a chunk on 'a', 'the', 'of', ..."""
    parts = re.split(r"(?<=,)\s+", s)
    if len(parts) > 1:
        cands = [(" ".join(parts[:k]), " ".join(parts[k:])) for k in range(1, len(parts))]
        a, b = min(cands, key=lambda ab: max(len(ab[0]), len(ab[1])))
    else:
        w = s.split()
        cands = [(" ".join(w[:k]), " ".join(w[k:])) for k in range(1, len(w))]
        a, b = min(cands, key=lambda ab: abs(len(ab[0]) - len(ab[1]))
                   + (12 if ab[0].split()[-1].lower() in _WEAK_END else 0))
    out = []
    for h in (a, b):
        out += _split_balanced(h) if _too_long(h) else [h]
    return out


def chunk_narration(text):
    sents = [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]
    merged = []
    for s in sents:     # "Well. Sort of." -> one chunk; tiny sentences only
        if merged and nwords(merged[-1]) <= 2 and nwords(s) <= 2 and nwords(merged[-1]) + nwords(s) <= 4:
            merged[-1] += " " + s
        else:
            merged.append(s)
    out = []
    for s in merged:
        out += _split_balanced(s) if _too_long(s) else [s]
    return out


def _fit(need, window, min_f):
    if sum(need) <= window:
        return list(need)
    n = len(need)
    if window < n * min_f:
        base = [window // n] * n
        for i in range(window - sum(base)):
            base[i] += 1
        return base
    fixed = [False] * n
    out = list(need)
    for _ in range(n):
        free = window - sum(min_f for i in range(n) if fixed[i])
        tot = sum(need[i] for i in range(n) if not fixed[i])
        changed = False
        for i in range(n):
            if not fixed[i]:
                out[i] = need[i] * free / tot
                if out[i] < min_f:
                    fixed[i], out[i], changed = True, min_f, True
        if not changed:
            break
    res = [int(v) for v in out]
    for i in sorted(range(n), key=lambda i: -(out[i] - int(out[i])))[:window - sum(res)]:
        res[i] += 1
    return res


def schedule_subtitles(shots, fps, film_end):
    min_f = int(round(MIN_CHUNK_S * fps))
    items = []
    for s in shots:
        if s.get("narr"):
            chunks = chunk_narration(s["narr"])
            need = [int(round(max(nwords(c) / WORDS_PER_S, MIN_CHUNK_S) * fps)) for c in chunks]
            items.append(dict(shot=s, chunks=chunks, need=need, D=sum(need)))
    nxt = film_end
    for it in reversed(items):          # latest start that still lets each line play out
        S, n = it["shot"]["start"], it["shot"]["n"]
        max_delay = max(LEAD, n - it["D"] - TAIL)
        it["latest"] = max(S + LEAD, min(S + max_delay, nxt - it["D"]))
        nxt = it["latest"] - GAP
    prev_end = -10 ** 9
    chunks_out, report = [], {}
    for k, it in enumerate(items):
        s = it["shot"]
        S, n = s["start"], s["n"]
        start = min(max(S + LEAD, prev_end + GAP), it["latest"])
        limit = items[k + 1]["latest"] - GAP if k + 1 < len(items) else film_end
        window = limit - start
        frames = _fit(it["need"], window, min_f)
        t = start
        for i, (c, nf) in enumerate(zip(it["chunks"], frames)):
            shown = [x["id"] for x in shots if x["start"] < t + nf and x["start"] + x["n"] > t]
            chunks_out.append(dict(
                shot=s["id"], index=i + 1, text=c, words=nwords(c),
                start_frame=t - S + 1, end_frame=t + nf - S,          # 1-based, inclusive, in the owner shot
                film_start_frame=t + 1, film_end_frame=t + nf,         # 1-based, inclusive, whole film
                seconds=round(nf / fps, 2), needed_seconds=round(it["need"][i] / fps, 2),
                shown_in=shown))
            t += nf
        words = nwords(s["narr"])
        used = t - start
        report[s["id"]] = dict(
            words=words, chunks=len(it["chunks"]), needed_s=round(it["D"] / fps, 2),
            available_s=round(window / fps, 2), used_s=round(used / fps, 2),
            fits=it["D"] <= window, words_per_s=round(words / (used / fps), 2),
            spills_into=[x["id"] for x in shots if x["start"] >= S + n and x["start"] < t])
        prev_end = t
    return chunks_out, report


# ---- anchors --------------------------------------------------------------------------------------
class Anchors:
    """renders/film/<shot>/anchors.json: {"frames": N, "first": F, "anchors": {name: [one value per frame]}}.

    A value is [x, y] (point), [x0, y0, x1, y1] (rect), [[x, y], [x, y], ...] (polygon, e.g. the
    four corners of a wall) or null (not visible this frame). Corner points may also come as
    separate anchors <name>.0, <name>.1, ... Names in ALIASES are tried when a name is absent."""
    ALIASES = {"tablet_screen": ["tablet"], "crew_1_head": ["crew"], "ping": ["phone", "erik_head"]}

    def __init__(self, path, n):
        self.d, self.first, self.found, self.n = {}, 1, False, n
        self.requested = set()
        if path.exists():
            j = json.loads(path.read_text())
            self.d = j.get("anchors", {})
            self.first = int(j.get("first", 1))
            self.found = True
            if int(j.get("frames", n)) != n:
                print(f"[overlays] WARNING {path}: frames {j.get('frames')} != shot length {n}")

    def _val(self, seq, f):
        if not seq:
            return MISSING
        i = min(max(f + 1 - self.first, 0), len(seq) - 1)
        return seq[i]

    def _name(self, name):
        for nm in [name] + self.ALIASES.get(name, []):
            if nm in self.d or f"{nm}.0" in self.d:
                return nm
        return name

    def raw(self, name, f):
        """Value at frame f as a list of points, or None (hidden), or MISSING (no such anchor)."""
        self.requested.add(name)
        nm = self._name(name)
        if nm in self.d:
            v = self._val(self.d[nm], f)
            if v is MISSING or v is None:
                return v
            if v and isinstance(v[0], (list, tuple)):
                return [tuple(p[:2]) for p in v]
            if len(v) >= 4:
                return [(v[0], v[1]), (v[2], v[1]), (v[2], v[3]), (v[0], v[3])]
            return [tuple(v[:2])]
        pts, k = [], 0
        while f"{nm}.{k}" in self.d:
            v = self._val(self.d[f"{nm}.{k}"], f)
            if v is None:
                return None
            pts.append(tuple(v[:2]))
            k += 1
        return pts if pts else MISSING

    def point(self, name, f, default, smooth=0):
        """Centre of the anchor at frame f; smooth=k averages frames f-k..f+k (same camera only)."""
        v = self.raw(name, f)
        if v is MISSING:
            return default
        if v is None:
            return None
        c = (sum(p[0] for p in v) / len(v), sum(p[1] for p in v) / len(v))
        if smooth:
            acc = []
            for g in range(max(0, f - smooth), min(self.n, f + smooth + 1)):
                w = self.raw(name, g)
                if w and w is not MISSING:
                    q = (sum(p[0] for p in w) / len(w), sum(p[1] for p in w) / len(w))
                    if abs(q[0] - c[0]) + abs(q[1] - c[1]) < 40:
                        acc.append(q)
            if acc:
                c = (sum(q[0] for q in acc) / len(acc), sum(q[1] for q in acc) / len(acc))
        return c

    def poly(self, name, f):
        v = self.raw(name, f)
        return v if (v is not MISSING and v is not None and len(v) >= 3) else None

    def rect(self, name, f, default, size=(40, 24)):
        """Bounding box; a single point becomes a box of `size` around it."""
        v = self.raw(name, f)
        if v is MISSING:
            return default
        if v is None:
            return None
        if len(v) == 1:
            (x, y), = v
            return (x - size[0] / 2, y - size[1] / 2, x + size[0] / 2, y + size[1] / 2)
        xs, ys = [p[0] for p in v], [p[1] for p in v]
        return (min(xs), min(ys), max(xs), max(ys))

    def on_screen_from(self, name, t_min, margin=12):
        """First frame >= t_min where the anchor is on screen and no camera cut (jump > 60 px)
        follows within 30 frames; None if the shot has no such anchor."""
        if self._name(name) not in self.d and f"{self._name(name)}.0" not in self.d:
            return None
        pts = [self.point(name, f, None) for f in range(self.n)]
        cuts = [f for f in range(1, self.n) if pts[f] and pts[f - 1]
                and abs(pts[f][0] - pts[f - 1][0]) + abs(pts[f][1] - pts[f - 1][1]) > 60]
        t = t_min
        for c in cuts:
            if t <= c <= t + 30:
                t = c + 2
        for f in range(t, self.n):
            p = pts[f]
            if p and margin <= p[0] <= 480 - margin and margin <= p[1] <= 270 - margin:
                return f
        return self.n


# ---- per-shot plan ---------------------------------------------------------------------------------
class Plan:
    def __init__(self, shot, anchors, subs, tex_size):
        self.s, self.id, self.n, self.A = shot, shot["id"], shot["n"], anchors
        self.layers = []          # (z, fn(img, f))
        self.events = []          # (frame 0-based, text)
        self.textures = {}        # kind -> fn(f) -> (s, s, 4)
        self.subs = subs          # [(local_start0, local_end0_excl, text)]
        self.tex = tex_size
        self.opaque = False

    def add(self, z, fn):
        self.layers.append((z, fn))

    def event(self, f, text):
        if 0 <= f < self.n:
            self.events.append((int(f), text))

    def dp(self, name):
        return DEFAULT_POINT.get(self.id, {}).get(name, (240, 120))

    def opt(self, name):
        """Default for a secondary item: used only when the shot has no anchors.json at all."""
        return None if self.A.found else self.dp(name)

    def dr(self, name):
        return DEFAULT_RECT.get(self.id, {}).get(name, (200, 110, 280, 150))

    def render(self, f):
        img = O.canvas()
        for _, fn in sorted(self.layers, key=lambda zl: zl[0]):
            fn(img, f)
        return img

    @property
    def empty(self):
        return not self.layers


def _narr_end_local(plan):
    ends = [e for (s, e, _, owner) in plan.subs if owner == plan.id]
    return max(ends) if ends else None


TABLET_MODE = "both"     # overlay | texture | both (set by --tablet)


def p_tablet_model(P):
    t_on = 18
    if TABLET_MODE != "texture":
        P.add(10, lambda img, f: O.tablet_model(
            img, P.A.rect("tablet_screen", f, P.dr("tablet_screen"), size=(48, 30)), f - t_on, f))
    P.event(t_on, "tablet screen powers on (glow, spinning model)")
    if TABLET_MODE == "overlay":
        return

    def tex(f):
        if f < t_on:
            return O.canvas(P.tex, P.tex, O.rgb(4, 6, 10))
        return O.tablet_texture("tablet_model", P.tex, f)
    P.textures["tablet_model"] = tex


def p_tablet_report(P):
    t_on = int(round(0.45 * P.n))
    scr = TABLET_MODE != "texture"
    P.add(10, lambda img, f: O.tablet_report(
        img, P.A.rect("tablet_screen", f, P.dr("tablet_screen"), size=(30, 18)), f - t_on, f, screen=scr))
    P.event(t_on, "tablet glows")
    P.event(t_on + 10, "progress report pops up")
    if TABLET_MODE == "overlay":
        return

    def tex(f):
        if f < t_on:
            return O.canvas(P.tex, P.tex, O.rgb(4, 6, 10))
        return O.tablet_texture("tablet_report", P.tex, f - t_on)
    P.textures["tablet_report"] = tex


def p_level_card(P):
    cap = P.s.get("cap", "")
    P.add(30, lambda img, f: O.level_card(img, f, cap, f))
    for i in range(3):
        P.event(10 + 12 * i, f"block {i} lands and cracks")
    P.event(46, "caption types in")
    return True


def p_label_total_bim(P):
    t_in = int(0.56 * P.n)          # Erik lands on the navy block
    P.add(20, lambda img, f: O.floating_label(
        img, "TOTAL BIM", P.A.point("erik_head", f, P.dp("erik_head"), smooth=6), f - t_in))
    P.event(t_in, "TOTAL BIM label pops (pickup chime)")


def p_result_card(P, name):
    ic, lvl = RESULT_ICON[name]
    cap = P.s.get("cap", "")
    P.opaque = True
    P.add(0, lambda img, f: O.result_card(img, f, cap, ic, O.LEVEL[lvl], f))
    P.event(6, "result icon pops")
    return True


def p_result_banner(P, name):
    ic, lvl = RESULT_ICON[name]
    cap = P.s.get("cap", "")
    end = _narr_end_local(P)
    t_in = P.s["banner_t"] if "banner_t" in P.s else max(int(0.5 * P.n), (end or 0) + 6)
    P.add(30, lambda img, f: O.result_banner(img, f - t_in, cap, ic, O.LEVEL[lvl], f))
    P.event(t_in, "result banner slides in")
    return True


def p_inventory_routes(P, t0=66, step=6):
    for i, (src, dst, label, at, anc) in enumerate(INVENTORY_ROUTES):
        ti = t0 + step * i
        P.add(14, lambda img, f, src=src, dst=dst, label=label, at=at, anc=anc, ti=ti:
              O.route_tag(img, src, dst, label, f - ti, f, label_at=at, anchor=anc))
    P.event(t0, "material routes pop")


def p_rts_wall(P, cursor=True, panel=True, route=False):
    t_move0, t_arrive, t_click = 8, 44, 54

    def wall(f):
        return P.A.rect("wall_w204", f, P.dr("wall_w204"))

    def draw(img, f):
        r = wall(f)
        if panel and r is not None:
            quad = P.A.poly("wall_w204", f)
            if quad and len(quad) != 4 or quad and not _axis_aligned(quad):
                O.selection_poly(img, quad, f - (t_click + 1), f=f)
            else:
                O.selection_rect(img, r, f - (t_click + 1), f=f)
            if route:
                O.info_panel(img, r, f - (t_click + 6), ROUTE_TITLE, ROUTE_ROWS, f=f)
            else:
                O.info_panel(img, r, f - (t_click + 6), "WALL W-204", WALL_ROWS, f=f)
        if not cursor or f < t_move0 or r is None:
            return
        cx, cy = (r[0] + r[2]) / 2, (r[1] + r[3]) / 2
        if f < t_arrive:
            k = O.ease_io((f - t_move0) / (t_arrive - t_move0))
            x, y = O.lerp(440, cx, k), O.lerp(252, cy, k)
        elif f < t_click + 8:
            x, y = cx, cy
        else:
            k = O.ease_io((f - t_click - 8) / 20)
            x, y = O.lerp(cx, cx + 16, k), O.lerp(cy, cy + 14, k)
        O.click_burst(img, cx, cy, f - t_click)
        O.rts_cursor(img, x, y, pressed=t_click <= f < t_click + 4)
    P.add(15, draw)
    if cursor:
        P.event(t_move0, "cursor appears")
        P.event(t_click, "RTS selection click")
    if panel:
        P.event(t_click + 6, "info panel pops")


def _axis_aligned(q):
    xs, ys = sorted({round(p[0], 1) for p in q}), sorted({round(p[1], 1) for p in q})
    return len(xs) == 2 and len(ys) == 2


def p_phone_clash(P):
    t_on = int(round(0.4 * P.n))
    t_ping = max(0, t_on - 24)
    P.opaque = False
    P.add(12, lambda img, f: O.ping(img, P.A.point("ping", f, P.dp("erik_head"), smooth=3), f - t_ping) if f < t_on else None)
    P.add(25, lambda img, f: O.phone_clash(img, f - t_on, f))
    P.event(t_ping, "phone pings (icon above Erik)")
    P.event(t_on, "full-screen cut to the phone (overlay opaque from here)")
    P.event(t_on + 14, "clash banner drops in (navigation chime)")


def p_phone_cost_bars(P):
    P.opaque = True
    P.add(0, lambda img, f: O.phone_cost_bars(img, f, f, P.n))
    P.event(14, "FIX NOW sliver appears")
    P.event(30, "85,000 kr bar starts growing")
    P.event(74, "bar breaks out of the phone")


def p_signal_icons(P):
    for i, name in enumerate(SIGNALS):
        t_in = 24 + 24 * i
        P.add(10, lambda img, f, name=name, t_in=t_in, i=i: O.signal_icon(
            img, name, P.A.point(f"sig_{name}", f, P.dp(f"sig_{name}")), f - t_in, f, phase=i * 1.1))
        P.event(t_in, f"signal icon pops: {name}")


def p_rts_hud(P):
    sel_t0 = 56

    def crews(f):
        return [P.A.point(f"crew_{k}_head", f, P.dp(f"crew_{k}_head") if k == 1 else P.opt(f"crew_{k}_head"))
                for k in (1, 2, 3)]

    def sel(f):
        hx, hy = P.A.point("crew_1_head", f, P.dp("crew_1_head")) or (300, 150)
        return P.A.rect("crew_select", f, (hx - 16, hy - 6, hx + 16, hy + 24))

    def flows(f):
        return [P.A.point(f"flow_{k}", f, P.opt(f"flow_{k}")) for k in ("concrete", "rebar", "plasterboard")]
    P.add(10, lambda img, f: O.rts_hud(img, f, f, crews(f), sel(f), flows(f), sel_t0))
    P.event(0, "HUD slides in")
    P.event(sel_t0 + 12, "drag-select starts")
    P.event(sel_t0 + 36, "crew selected (click)")


OVERLAY_PLANS = {
    "tablet_model": p_tablet_model,
    "tablet_report": p_tablet_report,
    "level_card_hybrid": p_level_card,
    "label_total_bim": p_label_total_bim,
    "result_card_handshake": lambda P: p_result_card(P, "result_card_handshake"),
    "result_card_bars": lambda P: p_result_card(P, "result_card_bars"),
    "result_card_team": lambda P: p_result_card(P, "result_card_team"),
    "result_banner_target": lambda P: p_result_banner(P, "result_banner_target"),
    "phone_clash": p_phone_clash,
    "phone_cost_bars": p_phone_cost_bars,
    "signal_icons": p_signal_icons,
    "rts_hud": p_rts_hud,
}
CAPTION_OWNERS = {"level_card_hybrid", "result_card_handshake", "result_card_bars", "result_card_team",
                  "result_banner_target"}


def build_plan(shot, anchors, subs, tex_size):
    P = Plan(shot, anchors, subs, tex_size)
    ov = list(shot.get("overlay", []))
    if "rts_cursor" in ov or "wall_panel_w204" in ov or "wall_panel_route" in ov:
        p_rts_wall(P, cursor="rts_cursor" in ov, panel="wall_panel_w204" in ov or "wall_panel_route" in ov,
                   route="wall_panel_route" in ov)
    if "inventory_routes" in ov:
        p_inventory_routes(P)
    for name in ov:
        if name in ("rts_cursor", "wall_panel_w204", "wall_panel_route", "inventory_routes"):
            continue
        if name not in OVERLAY_PLANS:
            print(f"[overlays] WARNING shot {P.id}: unknown overlay '{name}' (skipped)")
            continue
        OVERLAY_PLANS[name](P)
    cap = shot.get("cap")
    if cap and not (set(ov) & CAPTION_OWNERS):          # plain caption banner (1.2)
        last = [e for (s_, e, _, owner) in subs if owner == P.id]
        t_in = shot["cap_t"] if "cap_t" in shot else max(int(0.45 * P.n), (max(last) if last else 0) - 20)
        P.add(30, lambda img, f, t_in=t_in: O.caption_banner(img, cap, f - t_in))   # bind now: t_in is reused below
        P.event(t_in, "caption banner wipes in")
    bubbles = []
    for k, b in enumerate(shot.get("bubbles", [])):
        who = b["who"]
        an = WHO_ANCHOR.get(who, f"{who}_head")
        ts = shot.get("bubble_t") or BUBBLE_T.get(P.id, [])
        t_in = ts[k] if k < len(ts) else int(0.3 * P.n)
        fv = anchors.on_screen_from(an, t_in)
        if fv is not None:
            t_in = max(t_in, fv + 4)
        dx = (BUBBLE_DX.get(P.id) or [0] * 9)[k]
        life = (shot.get("bubble_life") or [None] * 9)[k]
        bubbles.append((an, t_in, dx, b["text"], BUBBLE_PLACE.get(P.id, "above"), life))
        P.event(t_in, f"speech bubble pops ({who}): {b['text']}")
    if bubbles:
        jig = len(bubbles) > 1           # several speakers = an argument: bubbles jostle

        def draw_bubbles(img, f):
            # laid out in order (each avoids the earlier ones), composited in reverse so a
            # later bubble's tail slides under an earlier bubble instead of across its text
            boxes, layers = [], []
            for an, t_in, dx, text, place, life in bubbles:
                if life is not None and f - t_in > life:
                    continue
                c = O.canvas()
                bx = O.speech_bubble(c, text, P.A.point(an, f, P.dp(an), smooth=4), f - t_in, dx=dx,
                                     jiggle=jig, f=f, avoid=boxes, place=place)
                if bx:
                    boxes.append(bx)
                    layers.append(c)
            for c in reversed(layers):
                O.over_into(img, c)
        P.add(20, draw_bubbles)
    if shot.get("cam") == "card" and not P.opaque:
        P.opaque = True
        P.add(-1, lambda img, f: O.rect(img, 0, 0, O.W, O.H, O.P["K"]))
    if subs:
        def draw_subs(img, f):
            for s_, e_, text, _ in subs:
                if s_ <= f < e_:
                    O.subtitle(img, text)
        P.add(40, draw_subs)
    return P


def local_subs(shot, chunks):
    S = shot["start"]
    out = []
    for c in chunks:
        a, b = c["film_start_frame"] - 1 - S, c["film_end_frame"] - S       # 0-based, end exclusive
        if b > 0 and a < shot["n"]:
            out.append((a, b, c["text"], c["shot"]))
    return out


# ---- contact sheet ---------------------------------------------------------------------------------
CONTACT = [
    ("1.2", 200, "1.2 TABLET + CAPTION BANNER + SUBTITLE"),
    ("TEX", 0, "TABLET TEXTURES 64X64 (SHOWN 3X)"),
    ("2.3", 100, "2.3 THREE SPEECH BUBBLES"),
    ("2.5", 60, "2.5 SUBTITLE (FAST: SEE REPORT)"),
    ("2.6", 116, "2.6 LEVEL CARD (OVER FROZEN FRAME)"),
    ("2.7", 80, "2.7 SPEECH BUBBLE"),
    ("5.1", 80, "5.1 FLOATING LABEL"),
    ("5.3", 130, "5.3 SPEECH BUBBLE + SUBTITLE"),
    ("5.4", 90, "5.4 RESULT CARD (OPAQUE)"),
    ("6.2", 120, "6.2 RTS CURSOR + WALL PANEL"),
    ("6.3", 150, "6.3 SPEECH BUBBLE + SUBTITLE"),
    ("6.4", 70, "6.4 RESULT CARD (OPAQUE)"),
    ("7.4", 70, "7.4 RESULT CARD (OPAQUE)"),
    ("8.5", 100, "8.5 TABLET REPORT"),
    ("8.6", 160, "8.6 RESULT BANNER"),
    ("9.1", 44, "9.1 PING BEFORE THE PHONE CUT"),
    ("9.1", 120, "9.1 PHONE + CLASH BANNER (OPAQUE)"),
    ("9.2", 60, "9.2 COST BARS"),
    ("9.2", 112, "9.2 BAR OFF THE FRAME"),
    ("10.3", 200, "10.3 SIGNAL ICONS"),
    ("10.4", 150, "10.4 RTS HUD + READY"),
]


def checker(w, h, k=8):
    ys, xs = np.mgrid[0:h, 0:w]
    c = ((xs // k + ys // k) % 2).astype(np.float32)[..., None]
    img = np.zeros((h, w, 4), np.float32)
    img[..., :3] = O.rgb(112, 112, 116) * (1 - c) + O.rgb(136, 136, 140) * c
    img[..., 3] = 1
    return img


def contact_sheet(plans, out_path, cols=3):
    tiles = []
    for sid, f, label in CONTACT:
        bg = checker(O.W, O.H)
        if sid == "TEX":
            for j, (kind, sh, ff) in enumerate((("tablet_model", "1.2", 150), ("tablet_report", "8.5", 110))):
                P = plans.get(sh)
                if P and kind in P.textures:
                    tex = P.textures[kind](ff)
                    O.blit(bg, tex, 32 + j * 224, 39, 3)
        else:
            P = plans.get(sid)
            if P is None:
                continue
            O.over_into(bg, P.render(min(f, P.n - 1)))
        tile = np.zeros((O.H + 12, O.W, 4), np.float32)
        tile[..., 3] = 1
        tile[12:] = bg
        O.draw_text(tile, f"{label}   F{f + 1}" if sid != "TEX" else label, 3, 2, O.P["sub"])
        tiles.append(tile)
    rows = (len(tiles) + cols - 1) // cols
    th, tw = tiles[0].shape[:2]
    gap = 4
    sheet = np.zeros((rows * (th + gap) + gap, cols * (tw + gap) + gap, 4), np.float32)
    sheet[..., :3] = O.rgb(20, 20, 24)
    sheet[..., 3] = 1
    for i, t in enumerate(tiles):
        r, c = divmod(i, cols)
        y, x = gap + r * (th + gap), gap + c * (tw + gap)
        sheet[y:y + th, x:x + tw] = t
    sheet = np.repeat(np.repeat(sheet, 2, 0), 2, 1)
    O.write_png(out_path, O.to_rgba8(sheet)[..., :3].copy())
    return sheet.shape[1], sheet.shape[0]


# ---- main -----------------------------------------------------------------------------------------
def parse_frames(s, n):
    if not s:
        return range(n)
    a, _, b = s.partition("-")
    a, b = int(a), int(b or a)
    return range(max(a, 1) - 1, min(b, n))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--shot", action="append", default=[], help="shot id, repeatable (e.g. --shot 2.6)")
    ap.add_argument("--all", action="store_true", help="every shot (+ contact sheet)")
    ap.add_argument("--contact", action="store_true", help="write the contact sheet")
    ap.add_argument("--no-contact", action="store_true")
    ap.add_argument("--frames", default="", help="frame range of the shot(s), e.g. 1-30 (1-based)")
    ap.add_argument("--out", default=str(ROOT / "renders" / "overlays"))
    ap.add_argument("--anchors", default=str(ROOT / "renders" / "film"), help="root of <shot>/anchors.json")
    ap.add_argument("--shots-json", default=str(ROOT / "scripts" / "film" / "shots.json"))
    ap.add_argument("--tex-size", type=int, default=64)
    ap.add_argument("--tablet", choices=["both", "overlay", "texture"], default="both",
                    help="tablet screens (1.2, 8.5): draw them in the overlay, only write the square "
                         "textures (the 3D tablet shows them; 8.5 keeps its pop-up), or both (default)")
    ap.add_argument("--subs-track", default="", help="JSON of subtitle chunks to draw as one PNG each (see top)")
    args = ap.parse_args()
    if args.subs_track:
        chunks = json.loads(Path(args.subs_track).read_text())["chunks"]
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        for p in out.glob("sub_*.png"):
            p.unlink()
        O.write_png(out / "blank.png", O.canvas())
        for k, c in enumerate(chunks, 1):
            img = O.canvas()
            O.subtitle(img, c["text"], y_bottom=c.get("y_bottom", 260), scale=c.get("scale", 1))
            O.write_png(out / f"sub_{k:03d}.png", img)
        print(f"[overlays] {len(chunks)} subtitle chunks -> {out}")
        return 0
    if not (args.all or args.shot or args.contact):
        ap.print_help()
        return 1

    global TABLET_MODE
    TABLET_MODE = args.tablet
    fps, shots, film_end = load_shots(args.shots_json)
    by_id = {s["id"]: s for s in shots}
    for sid in args.shot:
        if sid not in by_id:
            sys.exit(f"ERROR: no shot {sid} in {args.shots_json}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    chunks, sub_report = schedule_subtitles(shots, fps, film_end)
    plans = {}
    for s in shots:
        A = Anchors(Path(args.anchors) / s["id"] / "anchors.json", s["n"])
        plans[s["id"]] = build_plan(s, A, local_subs(s, chunks), args.tex_size)

    (out / "subtitles.json").write_text(json.dumps(dict(
        fps=fps, words_per_second=WORDS_PER_S, min_chunk_seconds=MIN_CHUNK_S, max_words=MAX_WORDS,
        max_chars=MAX_CHARS, lead_frames=LEAD, gap_frames=GAP,
        frames_note="start_frame/end_frame: 1-based, inclusive, counted from the owner shot's first frame "
                    "(end_frame > shot length = spills into the next shot(s)); film_*: whole-film frames",
        chunks=chunks, shots=sub_report), indent=1, ensure_ascii=False))
    events = {sid: [dict(frame=f + 1, event=e) for f, e in sorted(P.events)] for sid, P in plans.items() if P.events}
    (out / "events.json").write_text(json.dumps(events, indent=1, ensure_ascii=False))

    todo = [s["id"] for s in shots] if args.all else args.shot
    for sid in todo:
        P = plans[sid]
        d = out / sid
        frames = parse_frames(args.frames, P.n)
        if P.empty:
            if d.exists() and not args.frames:
                for p in d.glob("*.png"):
                    p.unlink()
                d.rmdir() if not any(d.iterdir()) else None
            continue
        d.mkdir(parents=True, exist_ok=True)
        if not args.frames:
            for p in d.glob("*.png"):
                p.unlink()
        for f in frames:
            O.write_png(d / f"{f + 1:04d}.png", P.render(f))
        for kind, fn in P.textures.items():
            td = out / "textures" / kind
            td.mkdir(parents=True, exist_ok=True)
            for f in frames:
                O.write_png(td / f"{f + 1:04d}.png", fn(f))
        used = sorted(P.A.requested)
        src = "anchors.json" if P.A.found else "defaults"
        print(f"[overlays] {sid}: {len(frames)} frames -> {d}" + (f"  anchors ({src}): {', '.join(used)}" if used else "")
              + ("  [opaque card]" if P.opaque else ""))

    for sid, r in sub_report.items():
        if not r["fits"]:
            print(f"[overlays] SUBTITLE {sid}: {r['words']} words need {r['needed_s']} s, only {r['available_s']} s "
                  f"available -> shown at {r['words_per_s']} words/s")
    if (args.all or args.contact) and not args.no_contact:
        w, h = contact_sheet(plans, out / "contact.png")
        print(f"[overlays] contact sheet {w}x{h} -> {out / 'contact.png'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
