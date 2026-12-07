#!/usr/bin/env python3
"""Sound mix for the film: narrator + retro sound effects + ambience (+ an optional music track),
written as stems and one stereo mix, then muxed into the cut.

    python3 scripts/audio/mix_film.py [--video renders/film_v1.mp4] [--out renders/film_v1_sound.mp4]
                                      [--music track.wav] [--no-stingers] [--lufs -16]
    python3 scripts/audio/mix_film.py --short --video renders/short_v2.mp4      # the short cut

--short mixes the short cut (scripts/tools/cut_short.py) instead of the long film: every cue below is
moved through renders/short/timeline.json (a cue on a frame the short does not use is dropped; a long
sound that started earlier plays from the cut; long effects stop at the cut), the edit's own `cues`
replace CUES for its shots, bubbles come from renders/short/overlays/events.json, and the voices are
audio/voices/placed.json: the narrator on the narration bus, everyone else on the dialogue bus (their
voiced lines replace the garble). Stems go to audio/mix_short/.

Inputs (all optional except shots.json; a missing one is skipped with a note):
  scripts/film/shots.json            shot order and lengths -> film time of every shot frame
  audio/narration/narration.json     scripts/audio/narrate.py: one clip per subtitle sentence
  renders/overlays/events.json       overlay events (bubbles, chimes, panels); mapped to effects by
                                     their wording, see EVENT_MAP
  audio/cues/footsteps.json          scripts/tools/foot_contacts.py: steps and body thuds
  CUES below                         the hand-placed effects from the shooting script's Sound lines
  BEDS below                         ambience per shot (site, office, night, wind, hive)
Effects come from scripts/audio/synth.py (made in code, no samples).

Outputs: audio/mix/{narration,sfx,ambience,stingers,music,mix}.wav (22050 Hz stereo, 16-bit), and,
with --video, the video with the mix as AAC, loudness-normalised (two-pass ffmpeg loudnorm).
The stems are there so a music track can be laid under the mix later in any editor.

--music: a track (any format ffmpeg reads; converted to 22050 Hz) played from 0:00 with the shooting script's music
cues as gain automation (MUSIC_KEYS: record-scratch stop in 2.4/2.5, silence through the bee,
theme at the run-up, cut-out at 10.1, back in 10.3, fade at the end), ducked under the narrator.
"Stingers" are the few musical moments the script gives to the score (the sustained synth note in
3.1, the arpeggio in 3.4, the final chord); --no-stingers leaves them out once real music is in.
"""
import argparse
import array
import json
import math
import pathlib
import random
import re
import subprocess
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import synth  # noqa: E402
from synth import SFX, SR  # noqa: E402
from timeline import Timeline  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
FPS = 30
CTRL = 100                      # gain-automation rate (Hz)

# ---- hand-placed cues: shot -> [(frame, effect, options)] ------------------------------------------
# options: g gain (1 = the effect at the standard level), pan -1..1, bus (sfx | stingers), kw (synth args)
CUES = {
    "1.1": [(20, "gull", dict(g=0.5, pan=0.4)), (55, "horn", dict(g=0.35, pan=-0.3))],
    "1.3": [(40, "garble", dict(g=0.5, kw=dict(dur=0.35, pitch=57, seed=3)))],            # Sofia: "hm."
    "1.4": [(30, "shimmer", dict(g=0.4))],                                                  # grin glint
    "2.2": [(1, "printer", dict(g=0.45, pan=-0.3, kw=dict(dur=5.0))), (40, "reverse_beep", dict(g=0.3, pan=0.5))],
    "2.3": [(1, "garble", dict(g=0.35, pan=0.0, kw=dict(dur=1.2, pitch=63, seed=11))),     # three arguing at once
            (28, "garble", dict(g=0.35, pan=0.5, kw=dict(dur=1.3, pitch=70, seed=12))),
            (52, "garble", dict(g=0.35, pan=-0.5, kw=dict(dur=1.4, pitch=67, seed=13)))],
    "2.4": [(34, "tape", dict(g=0.5)), (60, "slide_down", dict(g=0.4, kw=dict(dur=1.5))),      # taped at f38, slides f60-120
            (106, "record_scratch", dict(g=0.8))],                                          # music stop on the cut to 2.5
    "2.5": [(150, "uhoh", dict(g=0.45))],                                                   # Erik shocked
    "3.1": [(1, "synth_note", dict(bus="stingers", g=0.5, kw=dict(dur=8.5))), (25, "sad_trombone", dict(g=0.4))],
    "3.2": [(1, "bee", dict(g=0.7, pan=-0.6, kw=dict(dur=4.0, seed=1)))],
    "3.3": [(1, "bee", dict(g=0.35, pan=0.35, kw=dict(dur=1.4, seed=2)))],                  # lands on the shoulder
    "3.4": [(8, "shimmer", dict(g=0.5)), (30, "arp_rise", dict(bus="stingers", g=0.45, kw=dict(dur=6.0)))],
    "3.5": [(1, "bee", dict(g=0.6, pan=0.6, kw=dict(dur=2.0, seed=3))), (30, "rumble", dict(g=0.6, kw=dict(dur=2.5)))],
    "4.1": [(1, "rumble", dict(g=0.9, kw=dict(dur=6.0))), (20, "grind", dict(g=0.6, kw=dict(dur=4.5))),
            (150, "unlock", dict(g=0.8))],
    "4.2": [(12, "knuckles", dict(g=0.6, pan=-0.2)), (125, "power_on", dict(g=0.4, pan=-0.2))],
    "5.1": [(44, "jump", dict(g=0.7)), (69, "land", dict(g=0.7))],
    "5.2": [(52, "stamp_lift", dict(g=0.6)), (76, "thud_big", dict(g=1.0)), (78, "crack", dict(g=0.4))],
    "5.3": [(1, "creak", dict(g=0.45, kw=dict(dur=1.5))), (20, "gull", dict(g=0.5, pan=-0.5)),
            (88, "crash", dict(g=0.7)), (92, "flutter", dict(g=0.5, kw=dict(dur=0.8))), (103, "slam", dict(g=0.8)),
            (122, "sip", dict(g=0.5))],
    "6.1": [(28, "jump", dict(g=0.7)), (53, "land", dict(g=0.7))],
    "6.2": [(95, "select", dict(g=0.5))],
    "6.3": [(1, "gate", dict(g=0.5, pan=-0.4)), (10, "engine", dict(g=0.35, kw=dict(dur=5.5))),
            (60, "reverse_beep", dict(g=0.35, pan=0.3)), (122, "cheer", dict(g=0.4, pan=0.3))],
    "7.1": [(28, "jump", dict(g=0.7)), (53, "land", dict(g=0.7))],
    "7.2": [(4, "whistle", dict(g=0.6)), (1, "chug", dict(g=0.6, kw=dict(dur=7.0, rate=4.0)))],
    "7.3": [(18, "flutter", dict(g=0.55, kw=dict(dur=3.5)))],
    "8.1": [(28, "jump", dict(g=0.7)), (53, "land", dict(g=0.7)), (62, "power_down", dict(g=0.5)),
            (80, "clunk", dict(g=0.5, pan=-0.5)), (88, "clunk", dict(g=0.5, pan=-0.1)),
            (96, "clunk", dict(g=0.5, pan=0.3)), (104, "clunk", dict(g=0.5, pan=0.6))],
    "8.2": [(1, "scanner", dict(g=0.5, kw=dict(dur=6.0)))] + [(f, "sweep", dict(g=0.35)) for f in (1, 61, 121)]
           + [(f, "step", dict(g=0.35, kw=dict(surface="robot", seed=f))) for f in range(4, 181, 7)],
    "8.3": [(12, "rollup", dict(g=0.6)), (45, "drone", dict(g=0.6, kw=dict(dur=4.5))),
            (125, "bee", dict(g=0.5, kw=dict(dur=1.9, seed=4)))],                           # drone whine -> bee buzz
    "8.4": [(10 + 18 * k, "hex_blip", dict(g=0.45, pan=(k - 2.5) / 3, kw=dict(step=k))) for k in range(6)],
    "8.5": [(5, "chirp", dict(g=0.35, pan=0.6)), (70, "chirp", dict(g=0.3, pan=0.7, kw=dict(seed=9)))],
    "8.6": [(2, "clatter", dict(g=0.6)), (6, "splash", dict(g=0.5)), (20, "happy_beeps", dict(g=0.45, pan=0.4)),
            (62, "cheer", dict(g=0.5)), (118, "pat", dict(g=0.6, pan=0.3)), (128, "pat", dict(g=0.6, pan=0.3)),
            (138, "happy_beeps", dict(g=0.4, pan=0.4, kw=dict(seed=7)))],
    "9.2": [(95, "knock", dict(g=0.6, pan=0.4))],                                           # the bar knocks a cone over
    "9.3": [(50, "wrench", dict(g=0.6)), (62, "ding", dict(g=0.7))],
    "10.1": [(40, "whoosh", dict(g=0.25, kw=dict(dur=0.3))), (70, "whoosh", dict(g=0.25, kw=dict(dur=0.3)))],  # foot waves in the air
    "10.2": [(20 + int(190 * k / 11), "hex_blip", dict(g=0.3, kw=dict(step=k))) for k in range(11)],
    "10.5": [(1, "bee", dict(g=0.5, kw=dict(dur=1.0, seed=5))), (130, "whoosh", dict(g=0.4))],
    "10.6": [(10 + 12 * k, "hex_blip", dict(g=0.4, pan=(k - 2.5) / 3, kw=dict(step=k))) for k in range(6)]
            + [(30, "chord_final", dict(bus="stingers", g=0.6, kw=dict(dur=3.5)))],
}

# overlay events (renders/overlays/events.json): first matching pattern wins
VOICE = {"rev_b": 67, "rev_d": 63, "rev_f": 70, "lasse": 55, "mats": 60, "crew": 72, "erik": 62, "sofia": 69}
EVENT_MAP = [
    (r"speech bubble pops \((\w+)\): (.*)", "bubble"),
    (r"powers on", "power_on"), (r"wipes in|slides in|drops in \(navigation", None),   # handled below
    (r"lands and cracks", "crack"), (r"types in", "typing"), (r"pickup chime", "pickup"),
    (r"result icon", "result"), (r"cursor appears|drag-select", "cursor"), (r"selection click|selected \(click\)", "click"),
    (r"info panel|report pops|HUD", "panel"), (r"tablet glows", "shimmer"), (r"phone pings", "ping"),
    (r"FIX NOW sliver", "tick"), (r"bar starts growing", "counter"), (r"breaks out", "bar_break"),
    (r"signal icon pops", "signal"),
]

# ambience: shot -> [(frame, {bed: gain}, fade seconds)]; a bed not named goes to 0
SIDE = {"site": 0.35}
BEDS = {
    "1.1": [(1, {"site": 0.8}, 1.5)], "1.2": [(1, {"office": 0.6}, 0.1)], "1.3": [(1, {"office": 0.6}, 0.1)],
    "1.4": [(1, {"office": 0.6}, 0.1)], "2.1": [(1, {"site": 0.7}, 0.15)], "2.2": [(1, {"site": 1.0}, 0.15)],
    "2.3": [(1, {"site": 0.7}, 0.15)], "2.4": [(1, {"site": 0.7}, 0.15)], "2.5": [(1, {"site": 0.45}, 0.15)],
    "2.6": [(1, {"site": 0.2}, 0.3)], "2.7": [(1, {"site": 0.55}, 0.3)],
    "3.1": [(1, {"site": 0.0}, 3.0)],                                     # site noise fades out for the bee
    "3.2": [(1, {}, 0.1)], "3.3": [(1, {}, 0.1)], "3.4": [(1, {}, 0.1)], "3.5": [(1, {}, 0.1)],
    "4.1": [(1, {"site": 0.3}, 1.0)], "4.2": [(1, {"site": 0.6}, 0.2)], "4.3": [(1, SIDE, 0.2)],
    "5.1": [(1, SIDE, 0.2)], "5.2": [(1, {"site": 0.6}, 0.2)], "5.3": [(1, {"site": 0.6}, 0.2)],
    "5.4": [(1, {"site": 0.2}, 0.3)], "6.1": [(1, SIDE, 0.2)], "6.2": [(1, SIDE, 0.2)],
    "6.3": [(1, {"site": 0.8}, 0.2)], "6.4": [(1, {"site": 0.2}, 0.3)], "7.1": [(1, SIDE, 0.2)],
    "7.2": [(1, {"site": 0.45}, 0.2)], "7.3": [(1, {"office": 0.6}, 0.2)], "7.4": [(1, {"site": 0.2}, 0.3)],
    "8.1": [(1, SIDE, 0.2), (70, {"night": 0.6}, 1.2)],
    "8.2": [(1, {"night": 0.6}, 0.2)], "8.3": [(1, {"night": 0.6}, 0.2)], "8.4": [(1, {"night": 0.5}, 0.2)],
    "8.5": [(1, {"office": 0.5}, 0.4)], "8.6": [(1, {"office": 0.5}, 0.2)],
    "9.1": [(1, {"site": 0.7}, 0.3)], "9.2": [(1, {"site": 0.35}, 0.2)], "9.3": [(1, {"site": 0.6}, 0.2)],
    "10.1": [(1, {"wind": 0.8}, 0.08)],                                   # everything cuts; only wind
    "10.2": [(1, {"wind": 0.5}, 0.5), (20, {"wind": 0.4, "hive": 0.7}, 6.0)],
    "10.3": [(1, {"wind": 0.25, "hive": 0.75}, 0.5)], "10.4": [(1, {"wind": 0.2, "hive": 0.7}, 0.3)],
    "10.5": [(1, {"wind": 0.2, "hive": 0.6}, 0.3)], "10.6": [(1, {"wind": 0.2, "hive": 0.6}, 0.3), (90, {}, 1.0)],
}

# music automation (only with --music): (shot, frame, gain, fade seconds)
MUSIC_KEYS = [("1.1", 1, 0.55, 2.0), ("1.4", 1, 0.75, 0.2), ("2.4", 106, 0.0, 0.25), ("4.3", 1, 0.8, 0.1),
              ("8.1", 70, 0.5, 1.0), ("10.1", 1, 0.0, 0.08), ("10.3", 1, 0.75, 1.5), ("10.6", 90, 0.0, 1.0)]

STEP_SURFACE = [(r"stair|scaff|deck|cabins|S4_", "metal"), (r"S2_|office|floor|desk", "wood")]
DUCK = {"ambience": 0.4, "sfx": 0.6, "stingers": 0.6, "music": 0.32}      # gain while someone talks (music -10 dB: a song with a melody fights the voice)
LEVEL = 0.16                                                                  # every effect is set to this RMS first
GAIN = {"narration": 1.0, "dialogue": 1.12, "sfx": 0.55, "ambience": 0.4, "stingers": 0.45, "music": 0.5}
LONG_FX = 1.5                   # short cut: effects longer than this (s) stop at the end of their shot


# ---- buses ------------------------------------------------------------------------------------------
class Bus:
    def __init__(self, n):
        self.L = array.array("f", bytes(4 * n))
        self.R = array.array("f", bytes(4 * n))
        self.n = n

    def add(self, x, t, g=1.0, pan=0.0, env=None):
        """x mono; pan -1..1 (constant power); env: optional per-sample gain f(sample index in film)."""
        a = (max(-1.0, min(1.0, pan)) + 1) * math.pi / 4
        gl, gr = g * math.cos(a) * math.sqrt(2), g * math.sin(a) * math.sqrt(2)
        s0 = int(round(t * SR))
        L, R = self.L, self.R
        for i, v in enumerate(x):
            j = s0 + i
            if j < 0:
                continue
            if j >= self.n:
                break
            if env is not None:
                v *= env(j)
            L[j] += v * gl
            R[j] += v * gr

    def apply(self, ctrl):
        """in place: multiply by a CTRL-rate gain curve (linear between points; blocks at 1 skipped)"""
        L, R, n = self.L, self.R, self.n
        for k in range(len(ctrl) - 1):
            g0, g1 = ctrl[k], ctrl[k + 1]
            if g0 == 1.0 and g1 == 1.0:
                continue
            j0, j1 = int(k * SR / CTRL), min(n, int((k + 1) * SR / CTRL))
            if j0 >= n:
                break
            dg = (g1 - g0) / max(1, j1 - j0)
            for j in range(j0, j1):
                g = g0 + dg * (j - j0)
                L[j] *= g
                R[j] *= g
        return self

    def empty(self):
        return not any(self.L) and not any(self.R)


def write_bus(path, bus, g=1.0):
    synth.write_wav(path, [v * g for v in bus.L], [v * g for v in bus.R])


# ---- helpers ----------------------------------------------------------------------------------------
def level(x, rms=LEVEL, peak=0.95):
    if not x:
        return x
    r = math.sqrt(sum(v * v for v in x) / len(x))
    m = max(abs(v) for v in x)
    if r < 1e-9:
        return x
    g = min(rms / r, peak / m)
    return [v * g for v in x]


_cache = {}


def fx(name, **kw):
    key = (name, tuple(sorted(kw.items())))
    if key not in _cache:
        _cache[key] = level(SFX[name](**kw))
    return _cache[key]


def automation(points, total):
    """points: [(t, target, fade)] -> CTRL-rate list. Each key ramps from the current value to target."""
    n = int((total + 2) * CTRL)
    curve = [0.0] * n
    segs = []                                           # (t0, t1, v0, v1)
    cur_t, cur_v = 0.0, 0.0
    for t, tgt, fade in sorted(points, key=lambda p: p[0]):
        # value at t given the last segment
        if segs:
            t0, t1, v0, v1 = segs[-1]
            vt = v1 if t >= t1 else v0 + (v1 - v0) * (t - t0) / max(t1 - t0, 1e-9)
            segs[-1] = (t0, min(t1, t), v0, vt) if t < t1 else segs[-1]
        else:
            vt = cur_v
        segs.append((t, t + max(fade, 1e-3), vt, tgt))
    for i in range(n):
        t = i / CTRL
        v = 0.0
        for t0, t1, v0, v1 in segs:
            if t < t0:
                break
            v = v1 if t >= t1 else v0 + (v1 - v0) * (t - t0) / (t1 - t0)
        curve[i] = v
    return curve


def tile(loop, n):
    out = array.array("f", bytes(4 * n))
    m = len(loop)
    for j in range(n):
        out[j] = loop[j % m]
    return out


def seamless(x, xf=0.5):
    """loop-friendly: crossfade the tail into the head"""
    k = synth.n_of(xf)
    body = x[k:]
    for i in range(k):
        w = i / k
        body[len(body) - k + i] = body[len(body) - k + i] * (1 - w) + x[i] * w
    return body


# ---- ambience beds ------------------------------------------------------------------------------------
def bed_audio(name, dur=16.0):
    S = synth
    if name == "site":
        hum = S.lowpass(S.osc(55, dur, "square", 0.5, 0.25), 220)
        air = S.lowpass(S.osc(6000, dur, "noise", vol=0.5, seed=101), 380)
        x = S.mix(hum, S.gain(air, 0.8))
    elif name == "office":
        x = S.mix(S.lowpass(S.osc(55, dur, "square", 0.5, 0.12), 150), S.gain(S.lowpass(S.osc(5000, dur, "noise", vol=0.4, seed=102), 900), 0.25))
    elif name == "night":
        x = S.mix(S.lowpass(S.osc(50, dur, "square", 0.5, 0.15), 160),
                  S.tremolo(S.lowpass(S.osc(7000, dur, "noise", vol=0.5, seed=103), 300), 0.15, 0.6))
    elif name == "wind":
        x = S.sfx_wind(dur)
    elif name == "hive":
        x = S.sfx_hive(dur)
    else:
        raise KeyError(name)
    return seamless(level(x, 0.15))


def ambience(bus, tl, total, log):
    names = ("site", "office", "night", "wind", "hive")
    keys = {b: [] for b in names}
    for seg in tl.segs:                                  # in cut order: a key before the used part applies from its start
        for f, tg, fade in BEDS.get(seg["id"], []):
            t = tl.key_t(seg["id"], f)
            if t is None:
                continue
            if f < seg["in"]:
                fade = min(fade, 0.15)
            for b in names:
                keys[b].append((t, tg.get(b, 0.0), fade))
    n = bus.n
    curves = {}
    for b in names:
        if not any(v > 0 for _, v, _ in keys[b]):
            continue
        curve = automation(keys[b], total)
        curves[b] = curve
        loop = tile(bed_audio(b), n)
        step = SR / CTRL
        L, R = bus.L, bus.R
        for j in range(n):
            g = curve[int(j / step)]
            if g:
                v = loop[j] * g
                L[j] += v
                R[j] += v
        log(f"bed {b}: {sum(1 for v in curve if v > 0.01) / CTRL:.0f} s audible")
    # site one-shots: gulls, a far harbour horn, reversing trucks, crane whine
    if "site" in curves:
        rnd = random.Random(7)
        site = curves["site"]
        for name, every, g, kw in (("gull", (6, 13), 0.35, {}), ("horn", (35, 55), 0.25, {}),
                                   ("reverse_beep", (18, 30), 0.18, {}), ("creak", (25, 40), 0.15, dict(dur=1.6))):
            t = rnd.uniform(*every) * 0.4
            while t < total:
                lvl = site[min(len(site) - 1, int(t * CTRL))]
                if lvl > 0.3:
                    bus.add(fx(name, **kw), t, g * lvl, rnd.uniform(-0.8, 0.8))
                t += rnd.uniform(*every)


# ---- main -------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--video", default="", help="cut to put the sound on (e.g. renders/film_v1.mp4)")
    ap.add_argument("--out", default="", help="output MP4 (default: <video>_sound.mp4)")
    ap.add_argument("--music", default="")
    ap.add_argument("--no-stingers", action="store_true")
    ap.add_argument("--lufs", type=float, default=-16.0)
    ap.add_argument("--stems", default="")
    ap.add_argument("--short", action="store_true", help="mix the short cut (see top)")
    a = ap.parse_args()
    log = lambda m: print(f"[mix] {m}", flush=True)  # noqa: E731

    music_sync = None
    if a.short:
        tj = json.loads((ROOT / "renders/short/timeline.json").read_text())
        a.music = a.music or (str(ROOT / tj["music_track"]) if tj.get("music_track") else "")
        music_sync = tj.get("music_sync")
        tl = Timeline(tj["segments"], tj["name"])
        cues = dict(CUES, **{sid: [tuple(c) for c in cs] for sid, cs in tj.get("cues", {}).items()})
        music_keys = [tuple(k) for k in tj.get("music", [])]
        events_path, stems_dir = ROOT / "renders/short/overlays/events.json", a.stems or "audio/mix_short"
    else:
        tl, cues, music_keys = Timeline.long(), CUES, MUSIC_KEYS
        events_path, stems_dir = ROOT / "renders/overlays/events.json", a.stems or "audio/mix"
    total = tl.total
    n = int(total * SR) + SR
    T = tl.t
    bus = {k: Bus(n) for k in ("narration", "dialogue", "sfx", "ambience", "stingers", "music")}

    def put(b, x, sid, f, g=1.0, pan=0.0):
        """an effect at frame f of shot sid, through the timeline (see --short above)"""
        pl = tl.place(sid, f, len(x) / SR)
        if not pl:
            return False
        t, skip, t1 = pl
        if skip:
            x = x[int(skip * SR):]
        if a.short and b != "stingers" and len(x) / SR > LONG_FX:
            keep = int((t1 - t + 0.05) * SR)
            if keep < len(x):
                x = list(x[:keep])
                k = min(len(x), int(0.12 * SR))
                for i in range(k):
                    x[len(x) - k + i] *= 1 - i / k
        bus[b].add(x, t, g, pan)
        return True

    # narration
    nj = ROOT / "audio/narration/narration.json"
    pj = ROOT / "audio/voices/placed.json"
    talk = []
    if a.short:
        pl = json.loads(pj.read_text())
        for c in pl["clips"]:
            x = synth.read_wav_mono(ROOT / c["file"])
            bus[c["bus"]].add(x, c["start"], c.get("gain", 1.0), c.get("pan", 0.0))
            talk.append((c["start"], c["start"] + len(x) / SR))
        nn = sum(1 for c in pl["clips"] if c["bus"] == "narration")
        log(f"voices ({pl['run']}): {nn} narrator lines, {len(pl['clips']) - nn} character lines, "
            f"{sum(e - s for s, e in talk):.0f} s of voice")
    elif nj.exists():
        nar = json.loads(nj.read_text())
        for c in nar["clips"]:
            x = synth.read_wav_mono(ROOT / "audio/narration" / c["file"])
            bus["narration"].add(x, c["start"], 1.0)
            talk.append((c["start"], c["start"] + len(x) / SR))
        log(f"narration: {len(nar['clips'])} clips, {sum(e - s for s, e in talk):.0f} s of voice")
    else:
        log("no narration (run scripts/audio/narrate.py)")

    # hand cues
    ncue = 0
    for sid, cl in cues.items():
        if sid not in tl:
            continue
        for f, name, o in cl:
            b = "stingers" if o.get("bus") == "stingers" else "sfx"
            if b == "stingers" and a.no_stingers:
                continue
            ncue += put(b, fx(name, **o.get("kw", {})), sid, f, o.get("g", 1.0), o.get("pan", 0.0))
    log(f"hand cues: {ncue}")

    # overlay events
    ej = events_path
    if ej.exists():
        nev, miss = 0, []
        for sid, evs in json.loads(ej.read_text()).items():
            if sid not in tl:
                continue
            for e in evs:
                t, txt = T(sid, e["frame"]), e["event"]
                if t is None:
                    continue
                if re.search(r"wipes in|slides in", txt):
                    bus["sfx"].add(fx("whoosh"), t, 0.5)
                elif "navigation chime" in txt:
                    bus["sfx"].add(fx("nav_chime"), t, 0.8)
                else:
                    for pat, name in EVENT_MAP:
                        m = re.search(pat, txt)
                        if not m or name is None:
                            continue
                        if name == "bubble":
                            who, words = m.group(1), m.group(2)
                            bus["sfx"].add(fx("pop"), t, 0.6)
                            if a.short:                     # the line is voiced: no garble
                                nev += 1
                                break
                            dur = min(1.4, 0.35 + 0.045 * len(words))
                            voices = 3 if who == "crew" else 1
                            for k in range(voices):
                                bus["sfx"].add(fx("garble", dur=round(dur, 2), pitch=VOICE.get(who, 64) - 3 * k, seed=hash(who) % 97 + k),
                                               t + 0.07 + 0.05 * k, 0.6 / math.sqrt(voices), (k - (voices - 1) / 2) * 0.5)
                        elif name == "signal":
                            kidx = len([1 for x in evs if x["frame"] < e["frame"] and "signal" in x["event"]])
                            bus["sfx"].add(fx("signal", step=kidx), t, 0.7, (kidx - 2.5) / 3)
                        elif name == "counter":
                            bus["sfx"].add(fx("counter", dur=1.45), t, 0.6)
                        else:
                            bus["sfx"].add(fx(name), t, 0.7)
                        break
                    else:
                        if "cut to the phone" not in txt:
                            miss.append(f"{sid} f{e['frame']} {txt}")
                        continue
                nev += 1
        log(f"overlay events: {nev}" + (f"; no sound for {miss}" if miss else ""))
    else:
        log("no overlay events (run scripts/tools/render_overlays.py)")

    # footsteps and body thuds
    fj = ROOT / "audio/cues/footsteps.json"
    if fj.exists():
        nst = 0
        for sid, steps in json.loads(fj.read_text()).items():
            if sid not in tl:
                continue
            for s in steps:
                if T(sid, s["frame"]) is None:
                    continue
                g = max(0.3, min(1.0, 0.3 + 5.0 * s.get("scale", 0.05))) * (1.0 if s.get("in_view", True) else 0.5)
                if s.get("kind") == "thud":
                    bus["sfx"].add(fx("land"), T(sid, s["frame"]), 0.6 * g * min(1.0, s.get("speed", 1.5) / 2.0), s["pan"] * 0.8)
                else:
                    surf = next((v for pat, v in STEP_SURFACE if re.search(pat, s["surface"], re.I)), "default")
                    bus["sfx"].add(fx("step", surface=surf, seed=s["frame"] % 5), T(sid, s["frame"]), 0.45 * g, s["pan"] * 0.8)
                nst += 1
        log(f"footsteps + thuds: {nst}")
    else:
        log("no footsteps (run scripts/tools/foot_contacts.py)")

    # ambience
    ambience(bus["ambience"], tl, total, log)

    # music
    if a.music:
        with tempfile.TemporaryDirectory() as td:
            wav = pathlib.Path(td) / "m.wav"
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", a.music, "-ac", "1", "-ar", str(SR), "-c:a", "pcm_s16le", str(wav)], check=True)
            m = synth.read_wav_mono(wav)
        mc = automation([(tl.key_t(sid, f), g, fade) for sid, f, g, fade in music_keys if tl.key_t(sid, f) is not None], total)
        m = level(m, 0.2)
        start = 0.0
        if music_sync:                                   # [shot, frame, song s]: that frame plays that second
            sid, f, song_t = music_sync
            t_sync = tl.key_t(sid, f)
            if t_sync is None:
                raise SystemExit(f"music_sync: shot {sid} frame {f} is not in this cut")
            off = song_t - t_sync                        # song second at video 0:00
            if off >= 0:
                m = m[int(off * SR):]
            else:
                start = -off
            log(f"music sync: song {song_t:.2f} s on {sid} f{f} ({t_sync:.2f} s): video 0:00 = song {off:.2f} s")
        bus["music"].add(m, start, 1.0)
        bus["music"].apply(mc)
        log(f"music: {len(m) / SR:.0f} s from {a.music}")

    # duck everything but the narrator while it talks
    duck_curve = [0.0] * int((total + 2) * CTRL)
    for s, e in talk:
        for i in range(max(0, int((s - 0.12) * CTRL)), min(len(duck_curve), int((e + 0.25) * CTRL))):
            duck_curve[i] = 1.0
    sm = [0.0] * len(duck_curve)                         # smooth: 80 ms attack-ish, 250 ms release
    v = 0.0
    for i, d in enumerate(duck_curve):
        v += (d - v) * (0.12 if d > v else 0.04)
        sm[i] = v
    stems = ROOT / stems_dir
    stems.mkdir(parents=True, exist_ok=True)
    final = Bus(n)
    for k, b in bus.items():
        if b.empty():
            (stems / f"{k}.wav").unlink(missing_ok=True)      # no stale stem from an earlier mix
            continue
        if k in DUCK:
            b.apply([1 - (1 - DUCK[k]) * d for d in sm])
        g = GAIN[k]
        write_bus(stems / f"{k}.wav", b, g)
        FL, FR, BL, BR = final.L, final.R, b.L, b.R
        for j in range(n):
            FL[j] += BL[j] * g
            FR[j] += BR[j] * g
    # soft limiter above 0.8
    pk = 0.0
    for ch in (final.L, final.R):
        for j in range(n):
            x = ch[j]
            ax = abs(x)
            pk = max(pk, ax)
            if ax > 0.8:
                ch[j] = math.copysign(0.8 + 0.19 * math.tanh((ax - 0.8) / 0.19), x)
    mixwav = stems / "mix.wav"
    write_bus(mixwav, final)
    log(f"mix: {total:.0f} s, raw peak {pk:.2f} -> {mixwav}")

    if a.video:
        video = ROOT / a.video
        out = ROOT / (a.out or str(pathlib.Path(a.video).with_name(pathlib.Path(a.video).stem + "_sound.mp4")))
        r = subprocess.run(["ffmpeg", "-hide_banner", "-i", str(mixwav), "-af",
                            f"loudnorm=I={a.lufs}:TP=-1.5:LRA=11:print_format=json", "-f", "null", "-"],
                           capture_output=True, text=True)
        meas = json.loads(r.stderr[r.stderr.rindex("{"):r.stderr.rindex("}") + 1])
        af = (f"loudnorm=I={a.lufs}:TP=-1.5:LRA=11:measured_I={meas['input_i']}:measured_TP={meas['input_tp']}:"
              f"measured_LRA={meas['input_lra']}:measured_thresh={meas['input_thresh']}:offset={meas['target_offset']}:linear=true,"
              f"aresample=48000")
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(video), "-i", str(mixwav), "-map", "0:v", "-map", "1:a",
                        "-c:v", "copy", "-af", af, "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", str(out)],
                       check=True)
        log(f"loudness {meas['input_i']} LUFS -> {a.lufs}; {out}")


if __name__ == "__main__":
    main()
