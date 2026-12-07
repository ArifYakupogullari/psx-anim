#!/usr/bin/env python3
"""Cut the short version of the film (scripts/film/short.yaml) from the rendered shots - no re-render.

    python3 scripts/tools/cut_short.py [--edit scripts/film/short.yaml] [--out renders/short_v2.mp4]
                                       [--voices audio/voices/current.json]
then:
    python3 scripts/audio/mix_film.py --short --video renders/short_v2.mp4

Steps (each re-done only when its inputs changed):
 1. timeline: where every used frame lands -> renders/short/timeline.json
 2. overlays of the used shots with the short's own timings: speech bubbles from the voiced lines,
    caption/banner times, no old subtitles -> renders/short/overlays/<shot>/ + events.json
 3. one lossless 480x270 segment per shot (the used frames, 3D + overlay) -> renders/short/seg/
 4. voice placement: each line at its frame, later if the same voice is still talking
    -> audio/voices/placed.json; big captions (a few words at a time) timed to the narrator
    -> renders/short/subs/
 5. segments joined, captions laid over at 480x270, 4x nearest-neighbour, H.264 -> --out (silent)
Prints every line's slip and any narrator/character overlap, so the edit can be tuned.
"""
import argparse
import hashlib
import json
import math
import os
import pathlib
import re
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "audio"))
from timeline import FPS, Timeline, line_ids, load_yaml  # noqa: E402

SHORT = ROOT / "renders/short"
GAP = 0.12                   # seconds between two lines of the same voice
CAP_CHARS = 28               # longest caption chunk (big 2x captions)
CAP_HOLD = 0.3               # a caption stays this long after its words, if nothing follows
BUBBLE_LIFE = 36             # a speech bubble stays this many frames + 2 per character, then goes


def run(cmd, **kw):
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if r.returncode:
        sys.stderr.write(r.stdout[-2000:] + r.stderr[-2000:])
        raise SystemExit(f"failed: {' '.join(map(str, cmd))}")
    return r


def who_of(voice):
    return "crew" if voice.startswith("crew") else voice


# ---- 2. overlays --------------------------------------------------------------------------------
def overlays(edit, lines):
    long = {s["id"]: s for s in json.loads((ROOT / "scripts/film/shots.json").read_text())["shots"]}
    shots = []
    for seg in edit["shots"]:
        s = dict(long[seg["id"]])
        s.pop("narr", None)                                   # captions come from the voice (step 4)
        for k in ("cap_t", "banner_t", "overlay"):          # overlay: replaces the long film's list
            if k in seg:
                s[k] = seg[k]
        voiced = [ln for ln in lines if ln["shot"] == seg["id"] and ln["voice"] != "narrator" and ln.get("bubble", True) is not False]
        if voiced:
            s["bubbles"] = [dict(who=who_of(ln["voice"]), text=(ln["bubble"] if isinstance(ln.get("bubble"), str) else ln["text"]).upper())
                            for ln in voiced]
            s["bubble_t"] = [max(0, ln["f"] - 3) for ln in voiced]      # pops 2 frames before the voice (0-based)
            s["bubble_life"] = [BUBBLE_LIFE + 2 * len(b["text"]) for b in s["bubbles"]]
        shots.append(s)
    SHORT.mkdir(parents=True, exist_ok=True)
    sj = SHORT / "shots.json"
    body = json.dumps(dict(fps=FPS, shots=shots), indent=1, ensure_ascii=False)
    code = [ROOT / "scripts/tools/render_overlays.py", ROOT / "scripts/lib/overlays.py"]
    key = hashlib.sha1((body + "".join(str(p.stat().st_mtime) for p in code)).encode()).hexdigest()
    stamp = SHORT / "overlays" / ".key"
    if stamp.exists() and stamp.read_text() == key:
        print("overlays: up to date")
        return
    sj.write_text(body)
    print("overlays: rendering ...", flush=True)
    run([sys.executable, str(ROOT / "scripts/tools/render_overlays.py"), "--all", "--no-contact", "--shots-json", str(sj),
         "--out", str(SHORT / "overlays"), "--anchors", str(ROOT / "renders/film")])
    stamp.write_text(key)


# ---- 3. segments --------------------------------------------------------------------------------
def segment(tl, seg):
    sid = seg["id"]
    frames, ov = ROOT / "renders/film" / sid, SHORT / "overlays" / sid
    src = tl.source_frames(sid)
    out = SHORT / "seg" / f"{sid}.mkv"
    has3d = frames.exists() and any(frames.glob("*.png"))
    hasov = ov.exists() and any(ov.glob("*.png"))
    key = json.dumps(dict(src=src, has3d=has3d, hasov=hasov))
    side = out.with_suffix(".json")
    newest = max([p.stat().st_mtime for d in (frames, ov) if d.exists() for p in d.glob("*.png")] or [0])
    if out.exists() and side.exists() and side.read_text() == key and out.stat().st_mtime > newest:
        return out, False
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        td = pathlib.Path(td)
        cmd = ["ffmpeg", "-loglevel", "error", "-y"]
        if has3d:
            (td / "b").mkdir()
            for k, f in enumerate(src, 1):
                os.symlink(frames / f"{f:04d}.png", td / "b" / f"{k:05d}.png")
            cmd += ["-framerate", str(FPS), "-i", str(td / "b" / "%05d.png")]
        else:
            cmd += ["-f", "lavfi", "-i", f"color=c=black:s=480x270:r={FPS}"]
        if hasov:
            (td / "o").mkdir()
            for k, f in enumerate(src, 1):
                p = ov / f"{f:04d}.png"
                if p.exists():
                    os.symlink(p, td / "o" / f"{k:05d}.png")
            cmd += ["-framerate", str(FPS), "-i", str(td / "o" / "%05d.png")]
            fc = "[0:v]format=rgb24[b];[1:v]format=rgba[o];[b][o]overlay=0:0:format=rgb:eof_action=pass[v]"
        else:
            fc = "[0:v]format=rgb24[v]"
        cmd += ["-filter_complex", fc, "-map", "[v]", "-frames:v", str(len(src)), "-c:v", "ffv1", "-pix_fmt", "bgr0", str(out)]
        run(cmd)
    side.write_text(key)
    return out, True


def black(n, name):
    out = SHORT / "seg" / f"{name}.mkv"
    if not out.exists():
        run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", f"color=c=black:s=480x270:r={FPS}", "-frames:v", str(n),
             "-c:v", "ffv1", "-pix_fmt", "bgr0", str(out)])
    return out


# ---- 4. voices and captions ---------------------------------------------------------------------
def place(tl, lines, voices):
    clips, ends, notes = [], {}, []
    for ln in sorted(lines, key=lambda x: (tl.t(x["shot"], x["f"]) or tl.by_id[x["shot"]]["t0"], x["_k"])):
        seg = tl.by_id[ln["shot"]]
        ta = tl.t(ln["shot"], ln["f"])
        if ta is None:
            ta = seg["t0"] if ln["f"] < seg["in"] else seg["t1"] - 0.1
            notes.append(f"{ln['id']}: frame {ln['f']} is outside the used part {seg['in']}-{seg['out']} (clamped)")
        c = voices["clips"].get(ln["id"])
        if not c:
            notes.append(f"{ln['id']}: no voice clip (voices.py pick)")
            continue
        start = max(ta, ends.get(ln["voice"], -9) + GAP)
        ends[ln["voice"]] = start + c["dur"]
        clips.append(dict(id=ln["id"], voice=ln["voice"], text=ln["text"], file=c["file"], start=round(start, 3),
                          dur=c["dur"], slip=round(start - ta, 3), gain=c.get("gain", 1.0), pan=c.get("pan", 0.0),
                          bus="narration" if ln["voice"] == "narrator" else "dialogue"))
    nar = [c for c in clips if c["bus"] == "narration"]
    for c in clips:
        if c["bus"] == "dialogue":
            for n in nar:
                ov = min(c["start"] + c["dur"], n["start"] + n["dur"]) - max(c["start"], n["start"])
                if ov > 0.05:
                    notes.append(f"OVERLAP {ov:.2f}s: {c['id']} '{c['text']}' with {n['id']} '{n['text']}'")
        if c["start"] + c["dur"] > tl.total:
            notes.append(f"{c['id']} ends at {c['start'] + c['dur']:.2f}s, after the cut ({tl.total:.2f}s)")
    return clips, notes


def split_caption(text, maxc=CAP_CHARS):
    """sentences, then balanced pieces of at most maxc characters (prefer breaking after a comma)"""
    out = []
    for sent in re.findall(r"[^.!?]+[.!?]*", text):
        words = sent.split()
        if not words:
            continue
        s = " ".join(words)
        k = math.ceil(len(s) / maxc)
        while True:
            parts, cur, target = [], [], len(s) / k
            for w in words:
                trial = " ".join(cur + [w])
                if cur and (len(trial) > maxc or (len(" ".join(cur)) >= target * 0.8 and cur[-1].endswith(",")) or
                            (len(trial) > target * 1.15 and len(parts) < k - 1)):
                    parts.append(" ".join(cur))
                    cur = [w]
                else:
                    cur.append(w)
            parts.append(" ".join(cur))
            if all(len(p) <= maxc for p in parts) or k > 6:
                break
            k += 1
        out += parts
    return out


def captions(clips):
    chunks = []
    nar = [c for c in clips if c["bus"] == "narration"]
    for c in nar:
        pieces = split_caption(c["text"])
        w = [len(p) + 4 for p in pieces]
        t = c["start"]
        for p, wi in zip(pieces, w):
            d = c["dur"] * wi / sum(w)
            chunks.append(dict(text=p, a=t, b=t + d, scale=2, y_bottom=258))
            t += d
    for i, ch in enumerate(chunks):           # hold a little after the words, up to the next caption
        nxt = chunks[i + 1]["a"] if i + 1 < len(chunks) else ch["b"] + CAP_HOLD
        ch["b"] = min(ch["b"] + CAP_HOLD, nxt)
    return chunks


def subs_stream(chunks, total):
    d = SHORT / "subs"
    d.mkdir(parents=True, exist_ok=True)
    (d / "subs.json").write_text(json.dumps(dict(chunks=chunks), indent=1, ensure_ascii=False))
    run([sys.executable, str(ROOT / "scripts/tools/render_overlays.py"), "--subs-track", str(d / "subs.json"), "--out", str(d)])
    lines, fcur = ["ffconcat version 1.0"], 0
    nframes = int(round(total * FPS))
    for k, ch in enumerate(chunks, 1):
        fa, fb = int(round(ch["a"] * FPS)), int(round(ch["b"] * FPS))
        fa, fb = max(fa, fcur), min(max(fb, fa + 1), nframes)
        if fa > fcur:
            lines += [f"file '{d / 'blank.png'}'", f"duration {(fa - fcur) / FPS:.6f}"]
        if fb > fa:
            lines += [f"file '{d / f'sub_{k:03d}.png'}'", f"duration {(fb - fa) / FPS:.6f}"]
        fcur = max(fcur, fb)
    lines += [f"file '{d / 'blank.png'}'", f"duration {max(1, nframes - fcur) / FPS:.6f}", f"file '{d / 'blank.png'}'"]
    (d / "subs.ffconcat").write_text("\n".join(lines) + "\n")
    return d / "subs.ffconcat"


# ---- main ---------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--edit", default="scripts/film/short.yaml")
    ap.add_argument("--out", default="")
    ap.add_argument("--voices", default="audio/voices/current.json")
    a = ap.parse_args()
    edit = load_yaml(ROOT / a.edit)
    lines = edit["lines"]
    for k, (ln, i) in enumerate(zip(lines, line_ids(lines))):
        ln["id"], ln["_k"] = i, k
    tl = Timeline.from_edit(edit)
    SHORT.mkdir(parents=True, exist_ok=True)
    tj = tl.to_json()
    tj["edit"] = a.edit
    tj["cues"] = edit.get("cues", {})
    tj["music"] = edit.get("music", [])
    tj["music_track"] = edit.get("music_track", "")
    tj["music_sync"] = edit.get("music_sync")
    (SHORT / "timeline.json").write_text(json.dumps(tj, indent=1))
    print(f"timeline: {len(tl.segs)} shots, {tl.total:.1f} s")

    overlays(edit, lines)

    segs, made = [], 0
    for seg in tl.segs:
        p, new = segment(tl, seg)
        segs.append(p)
        made += new
        if seg["tail"]:
            segs.append(black(int(round(seg["tail"] * FPS)), f"{seg['id']}_tail"))
    print(f"segments: {len(segs)} ({made} re-made)")

    voices = json.loads((ROOT / a.voices).read_text())
    clips, notes = place(tl, lines, voices)
    (ROOT / "audio/voices/placed.json").write_text(json.dumps(dict(run=voices["run"], timeline=str(SHORT / "timeline.json"),
                                                                   total=tl.total, clips=clips), indent=1, ensure_ascii=False))
    for c in clips:
        print(f"  {c['start']:6.2f}-{c['start'] + c['dur']:6.2f}s  {'+%.2f' % c['slip'] if c['slip'] > 0.005 else '     '}  "
              f"{c['voice']:>8}: {c['text']}")
    for n in notes:
        print("  NOTE", n)
    chunks = captions(clips)
    subs = subs_stream(chunks, tl.total)

    lst = SHORT / "seg" / "list.txt"
    lst.write_text("".join(f"file '{p}'\n" for p in segs))
    out = ROOT / (a.out or f"renders/{edit.get('name', 'short')}.mp4")
    up = "scale=iw*4:ih*4:flags=neighbor:out_color_matrix=bt709:out_range=tv,format=yuv420p"
    run(["ffmpeg", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst),
         "-f", "concat", "-safe", "0", "-i", str(subs),
         "-filter_complex", f"sws_flags=neighbor;[0:v]format=rgb24[b];[1:v]fps={FPS},format=rgba[s];"
                            f"[b][s]overlay=0:0:format=rgb:eof_action=pass,{up}[v]",
         "-map", "[v]", "-frames:v", str(int(round(tl.total * FPS))), "-c:v", "libx264", "-preset", "slow", "-tune", "animation",
         "-crf", "16", "-r", str(FPS), "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
         "-color_range", "tv", "-movflags", "+faststart", str(out)])
    print(f"{len(chunks)} captions; {tl.total:.1f} s -> {out}")


if __name__ == "__main__":
    main()
