"""Film timelines: where a frame of a rendered shot lands in a cut.

Two cuts use the same rendered shots (renders/film/<shot>/0001.png ...):
  the long film   every shot whole, in scripts/film/shots.json order
  the short cut   scripts/film/short.yaml: a part of each shot (in..out), maybe faster, maybe reordered
A Timeline answers "at what second of this cut does frame f of shot s play?", so the mixer, the
voice placement and the subtitles all work on either cut. Frames are 1-based as everywhere else.
"""
import json
import math
import pathlib
import subprocess

ROOT = pathlib.Path(__file__).resolve().parents[2]
FPS = 30


def load_yaml(path):
    """YAML -> Python via the system ruby (this python has no PyYAML; same as the README's shots.yaml step)."""
    try:
        r = subprocess.run(["ruby", "-ryaml", "-rjson", "-e", "puts JSON.generate(YAML.load_file(ARGV[0]))", str(path)],
                           capture_output=True, text=True)
    except FileNotFoundError:
        raise SystemExit("needs ruby to read YAML (macOS has it; on Linux: sudo apt install ruby)")
    if r.returncode:
        raise SystemExit(f"cannot read {path}:\n{r.stderr[-1500:]}")
    return json.loads(r.stdout)


def line_ids(lines):
    """Stable id per line: <shot>_<voice>, with _2, _3 ... when a voice speaks twice in a shot."""
    seen, out = {}, []
    for ln in lines:
        base = f"{ln['shot']}_{ln['voice']}"
        seen[base] = seen.get(base, 0) + 1
        out.append(base if seen[base] == 1 else f"{base}_{seen[base]}")
    return out


class Timeline:
    def __init__(self, segs, name):
        self.name, self.segs, t = name, [], 0.0
        for s in segs:
            speed = float(s.get("speed", 1.0))
            n = int(math.floor((s["out"] - s["in"]) / speed)) + 1
            seg = dict(id=s["id"], **{"in": int(s["in"]), "out": int(s["out"])}, speed=speed, n=n, t0=round(t, 4),
                       tail=float(s.get("tail", 0.0)))
            seg["t1"] = round(t + n / FPS, 4)
            self.segs.append(seg)
            t = seg["t1"] + seg["tail"]
        self.total = round(t, 4)
        self.by_id = {s["id"]: s for s in self.segs}

    # -- constructors --
    @classmethod
    def long(cls):
        shots = json.loads((ROOT / "scripts/film/shots.json").read_text())["shots"]
        return cls([{"id": s["id"], "in": 1, "out": int(round(float(s["dur"]) * FPS))} for s in shots], "film")

    @classmethod
    def from_edit(cls, edit):
        return cls(edit["shots"], edit.get("name", "short"))

    @classmethod
    def load(cls, path):
        d = json.loads(pathlib.Path(path).read_text())
        return cls(d["segments"], d["name"])

    def to_json(self):
        return dict(name=self.name, fps=FPS, total=self.total, segments=self.segs)

    # -- queries --
    def __contains__(self, sid):
        return sid in self.by_id

    def source_frames(self, sid):
        """the rendered frame shown at each output frame of the segment"""
        s = self.by_id[sid]
        return [min(s["out"], s["in"] + int(round(k * s["speed"]))) for k in range(s["n"])]

    def t(self, sid, f):
        """film seconds of frame f of shot sid, or None if the cut does not use that frame"""
        s = self.by_id.get(sid)
        if not s or not (s["in"] <= f <= s["out"]):
            return None
        return s["t0"] + (f - s["in"]) / (s["speed"] * FPS)

    def place(self, sid, f, dur):
        """a sound that starts at frame f and lasts dur seconds -> (film start, seconds skipped at its head,
        end of the segment) or None. A sound that starts before the used part but is still sounding
        there plays from the cut, its head skipped."""
        s = self.by_id.get(sid)
        if not s or f > s["out"]:
            return None
        if f >= s["in"]:
            return self.t(sid, f), 0.0, s["t1"]
        skip = (s["in"] - f) / FPS
        return (s["t0"], skip, s["t1"]) if skip < dur else None

    def key_t(self, sid, f):
        """automation key (ambience, music): a key before the used part applies from the segment start"""
        s = self.by_id.get(sid)
        if not s or f > s["out"]:
            return None
        return s["t0"] if f < s["in"] else self.t(sid, f)
