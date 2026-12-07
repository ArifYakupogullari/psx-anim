#!/usr/bin/env python3
"""Checks for the short cut without listening: run them after every cut/mix and look at the sheets.

    python3 scripts/tools/check_short.py mix [--worst 5]
        per voiced line: how far the voice sits over effects, ambience and music (dB); narrator lines that
        overlap a character line; the music sync point; the video's length, loudness and peak
    python3 scripts/tools/check_short.py frames 6.2:80 8.6:120 74.5 [--cols 2] [--out renders/check/frames.png]
        grabs frames of renders/short_v2_sound.mp4 and tiles them into one sheet, left to right, top to
        bottom. A spec is <shot>:<frame> (frame numbered as in renders/film/<shot>/, as short.yaml's `f`)
        or seconds of the cut
    python3 scripts/tools/check_short.py takes RUN [ID ...] [--sheet renders/check/takes.png]
        per take of a voice run (audio/voices/raw/RUN): length, words/s, pauses over 0.45 s, suspect
        (voices.suspect) and length far off the line's median; with IDs, a spectrogram sheet of their takes

Standard library + ffmpeg only (like the rest of scripts/audio). Written for this project.
"""
import argparse
import array
import json
import math
import pathlib
import re
import statistics
import subprocess
import sys
import tempfile
import wave

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "audio"))
from timeline import ROOT, Timeline  # noqa: E402
from voices import suspect  # noqa: E402

VIDEO = ROOT / "renders/short_v2_sound.mp4"
STEMS = ROOT / "audio/mix_short"
VOICE_BUSES, BED_BUSES = ("narration", "dialogue"), ("sfx", "ambience", "stingers", "music")


def ff(args):
    return subprocess.run(["ffmpeg", "-hide_banner", *args], capture_output=True, text=True)


def load_stem(name):
    p = STEMS / f"{name}.wav"
    if not p.exists():
        return None                               # the mixer deletes the stem of an empty bus
    with wave.open(str(p), "rb") as w:
        sw = w.getsampwidth()
        x = array.array("h" if sw == 2 else "i", w.readframes(w.getnframes()))
        return x, w.getnchannels(), w.getframerate(), 32768 if sw == 2 else 2 ** 31


def rms(stem, t0, t1):
    if stem is None:
        return 0.0
    x, n, sr, sc = stem
    seg = x[int(t0 * sr) * n:int(t1 * sr) * n:7 * n]   # every 7th frame, first channel: plenty for a level
    return math.sqrt(sum(v * v for v in seg) / max(len(seg), 1)) / sc


def cmd_mix(a):
    placed = json.loads((ROOT / "audio/voices/placed.json").read_text())
    st = {k: load_stem(k) for k in VOICE_BUSES + BED_BUSES}
    rows = []
    for c in placed["clips"]:
        t0, t1 = c["start"], c["start"] + c["dur"]
        v = sum(rms(st[k], t0, t1) for k in VOICE_BUSES)
        bed = math.sqrt(sum(rms(st[k], t0, t1) ** 2 for k in BED_BUSES))
        rows.append((20 * math.log10(max(v, 1e-6) / max(bed, 1e-6)), t0, c["id"], c["text"]))
    rows.sort()
    print(f"voices ({placed['run']}): {len(rows)} lines, voice over the rest median "
          f"{statistics.median(r[0] for r in rows):.1f} dB; lowest:")
    for db, t0, i, text in rows[:a.worst]:
        print(f"  {db:5.1f} dB  {t0:6.2f} s  {i:14s} {text[:60]}")
    low = [r for r in rows if r[0] < 6]
    if low:
        print(f"  CHECK {len(low)} line(s) under 6 dB: likely hard to hear")

    nar = [c for c in placed["clips"] if c["bus"] == "narration"]
    dia = [c for c in placed["clips"] if c["bus"] != "narration"]
    over = [(n, d, min(n["start"] + n["dur"], d["start"] + d["dur"]) - max(n["start"], d["start"]))
            for n in nar for d in dia]
    over = [o for o in over if o[2] > 0.05]
    for n, d, s in over:
        print(f"  CHECK overlap {s:.2f} s: {n['id']} ({n['start']:.2f} s) with {d['id']} ({d['start']:.2f} s)")
    if not over:
        print("  no narrator/character overlaps")

    tl_path = ROOT / "renders/short/timeline.json"
    tj = json.loads(tl_path.read_text())
    if tj.get("music_sync"):
        sid, f, song = tj["music_sync"]
        t = Timeline.load(tl_path).key_t(sid, f)
        print(f"music: {pathlib.Path(tj.get('music_track', '?')).name}, song {song:.2f} s at {sid} f{f} = "
              f"{t:.2f} s of the cut" if t is not None else f"music: CHECK sync frame {sid} f{f} is not in the cut")

    video = pathlib.Path(a.video)
    dur = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                          str(video)], capture_output=True, text=True).stdout.strip()
    e = ff(["-nostats", "-i", str(video), "-map", "0:a", "-af", "ebur128=peak=true", "-f", "null", "-"]).stderr
    summ = e[e.rfind("Summary:"):]
    i = re.search(r"I:\s+(-?[\d.]+) LUFS", summ)
    pk = re.search(r"Peak:\s+(-?[\d.]+) dBFS", summ)
    print(f"video {video.relative_to(ROOT) if video.is_relative_to(ROOT) else video}: {float(dur):.1f} s, "
          f"{i.group(1) if i else '?'} LUFS, true peak {pk.group(1) if pk else '?'} dBFS")


def cmd_frames(a):
    tl = Timeline.load(ROOT / "renders/short/timeline.json")
    times = []
    for s in a.specs:
        if ":" in s:
            sid, f = s.split(":")
            t = tl.t(sid, int(f))
            if t is None:
                seg = tl.by_id.get(sid)
                raise SystemExit(f"{s}: not in the cut" + (f" (uses frames {seg['in']}-{seg['out']})" if seg else ""))
            times.append((s, t + 0.5 / 30))           # middle of the frame, so the seek lands on it
        else:
            times.append((s, float(s)))
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        for k, (_, t) in enumerate(times, 1):
            r = ff(["-loglevel", "error", "-y", "-ss", f"{t:.3f}", "-i", str(a.video), "-frames:v", "1",
                    "-vf", "scale=480:-1", f"{tmp}/f{k}.png"])
            if r.returncode:
                raise SystemExit(r.stderr[-800:])
        cols = min(a.cols, len(times))
        rows = math.ceil(len(times) / cols)
        r = ff(["-loglevel", "error", "-y", "-i", f"{tmp}/f%d.png", "-filter_complex",
                f"tile={cols}x{rows}:padding=4", "-frames:v", "1", str(out)])
        if r.returncode:
            raise SystemExit(r.stderr[-800:])
    for k, (s, t) in enumerate(times, 1):
        print(f"  {k:2d}  {s:>8s}  {t:6.2f} s")
    print(f"-> {out}  ({cols} across, left to right, top to bottom; open it and look)")


def pauses(path):
    e = ff(["-i", str(path), "-af", "silencedetect=n=-40dB:d=0.45", "-f", "null", "-"]).stderr
    starts = [float(x) for x in re.findall(r"silence_start: (-?[\d.]+)", e)]
    ends = [float(x) for x in re.findall(r"silence_end: ([\d.]+)", e)]
    # silence at the head or tail of the take is trimming, not a pause in the line
    return [(s, e2) for s, e2 in zip(starts, ends) if s > 0.15]


def cmd_takes(a):
    src = ROOT / "audio/voices/raw" / a.run
    takes = json.loads((src / "manifest.json").read_text())["takes"]
    if a.ids:   # narrator takes are named <line id>@<voice> (one per auditioned narrator): match either
        takes = [t for t in takes if t["id"] in a.ids or t["id"].split("@")[0] in a.ids]
        missing = set(a.ids) - {t["id"] for t in takes} - {t["id"].split("@")[0] for t in takes}
        if missing:
            raise SystemExit(f"not in {a.run}: {', '.join(sorted(missing))}")
    by = {}
    for t in takes:
        by.setdefault(t["id"], []).append(t)
    flagged = 0
    for i, ts in by.items():
        med = statistics.median(t["dur"] for t in ts)
        for t in ts:
            n = len(t["text"].split())
            p = pauses(src / t["file"])
            flags = (["SUSPECT"] if suspect(t) else []) + (["LONG"] if t["dur"] > 1.6 * med and len(ts) > 1 else []) \
                + ([f"{len(p)} pause(s) {max(e - s for s, e in p):.1f} s max"] if p else [])
            flagged += bool(flags)
            if flags or a.ids:
                print(f"  {i:22s} t{t['take']}  {t['dur']:5.2f} s  {n / max(t['dur'], 0.1):4.1f} w/s  "
                      f"{' '.join(flags) or 'ok'}  {t['text'][:50]}")
    print(f"{a.run}: {len(takes)} takes of {len(by)} lines, {flagged} flagged "
          f"(pauses can be acting: listen or look at the spectrogram before dropping a take)")
    if a.ids:
        out = pathlib.Path(a.sheet)
        out.parent.mkdir(parents=True, exist_ok=True)
        longest = max(t["dur"] for t in takes)
        with tempfile.TemporaryDirectory() as tmp:
            for k, t in enumerate(takes, 1):
                ff(["-loglevel", "error", "-y", "-i", str(src / t["file"]), "-lavfi",
                    f"apad=whole_dur={longest:.2f},showspectrumpic=s=700x90:legend=0:stop=5000:color=intensity",
                    f"{tmp}/s{k}.png"])
            r = ff(["-loglevel", "error", "-y", "-i", f"{tmp}/s%d.png", "-filter_complex",
                    f"tile=1x{len(takes)}:padding=3", "-frames:v", "1", str(out)])
            if r.returncode:
                raise SystemExit(r.stderr[-800:])
        print(f"-> {out}  (one row per take in the order above, same time scale; gaps = pauses, "
              f"a smear before the words = noise)")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("mix")
    m.add_argument("--worst", type=int, default=5)
    m.add_argument("--video", default=str(VIDEO))
    f = sub.add_parser("frames")
    f.add_argument("specs", nargs="+")
    f.add_argument("--video", default=str(VIDEO))
    f.add_argument("--cols", type=int, default=2)
    f.add_argument("--out", default=str(ROOT / "renders/check/frames.png"))
    t = sub.add_parser("takes")
    t.add_argument("run")
    t.add_argument("ids", nargs="*")
    t.add_argument("--sheet", default=str(ROOT / "renders/check/takes.png"))
    a = p.parse_args()
    {"mix": cmd_mix, "frames": cmd_frames, "takes": cmd_takes}[a.cmd](a)


if __name__ == "__main__":
    main()
