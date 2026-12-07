#!/usr/bin/env python3
"""Voices for the short cut: the narrator and everyone on site.

    python3 scripts/audio/voices.py lines             # -> gpu/tts/lines.json (then run it on Vera, README "Voices")
    python3 scripts/audio/voices.py scratch           # temp voices from macOS `say`, for timing the edit now
    python3 scripts/audio/voices.py pick [RUN ...]    # choose + clean one take per line from audio/voices/raw/RUN
                                                      #   (latest run by default; "scratch" for the temp voices;
                                                      #   several runs: a later run's lines replace earlier ones)
    python3 scripts/audio/voices.py audition [RUN]    # one file per voice with all its takes, to listen and choose
                                                      #   -> audio/voices/audition/RUN/<voice>.wav + index.txt
Reads scripts/audio/voices.yaml (the cast) and the lines of scripts/film/short.yaml.

pick: per line, the take named in voices.yaml `takes_pick`, else the one Whisper heard best (lowest word
error rate, then closest to the median length), else the first take that is not suspect (see suspect()). Narrator lines come from the voice named
by voices.yaml `narrator_use`. Each is trimmed of silence, run through the voice filter
(voices.yaml `filter`: retro = the PS1 voice-over chain, or clean)
and levelled, as audio/voices/<RUN>/<id>.wav (22050 Hz mono). audio/voices/current.json then points
the cut (scripts/tools/cut_short.py) and the mixer at that set.
"""
import argparse
import array
import json
import math
import pathlib
import shutil
import statistics
import subprocess
import sys
import tempfile
import wave

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from timeline import ROOT, line_ids, load_yaml  # noqa: E402

SR = 22050
RMS = 0.11                       # every clip levelled to this RMS (peak cap 0.89); voice gain on top
FILTERS = {
    # the PS1 voice-over: band-limited, squashed, 11 kHz with a little bit-crush (same chain as narrate.py)
    "retro": ("highpass=f=110,lowpass=f=4600,"
              "acompressor=threshold=-20dB:ratio=3:attack=5:release=90:makeup=2,"
              "aresample=11025,acrusher=bits=9:mode=log:mix=0.3:aa=1,aresample=22050,alimiter=limit=0.89"),
    "clean": "highpass=f=90,lowpass=f=9500,acompressor=threshold=-22dB:ratio=2.5:attack=8:release=120:makeup=1.5",
}
TRIM = ("silenceremove=start_periods=1:start_threshold=-45dB:start_silence=0.02,areverse,"
        "silenceremove=start_periods=1:start_threshold=-45dB:start_silence=0.06,areverse")


def suspect(t):
    """A broken generation: four or more words at under 1.3 words/s (e.g. seconds of breathy noise before the
    line). Without Whisper this is the only check; pick skips such takes unless every take of the line is one."""
    n = len(t["text"].split())
    return n >= 4 and n / max(t["dur"], 0.1) < 1.3


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"failed: {' '.join(map(str, cmd))}\n{r.stderr[-1500:]}")
    return r


def load():
    cast = load_yaml(ROOT / "scripts/audio/voices.yaml")
    edit = load_yaml(ROOT / "scripts/film/short.yaml")
    lines = edit["lines"]
    for ln, i in zip(lines, line_ids(lines)):
        ln["id"] = i
        if ln["voice"] not in cast["voices"]:
            raise SystemExit(f"line {i}: voice {ln['voice']} is not in voices.yaml")
    return cast, edit, lines


def wav_len(p):
    with wave.open(str(p), "rb") as w:
        return w.getnframes() / w.getframerate()


def level_wav(p, rms=RMS, peak=0.89):
    with wave.open(str(p), "rb") as w:
        assert w.getsampwidth() == 2 and w.getnchannels() == 1
        x = array.array("h", w.readframes(w.getnframes()))
    if not x:
        return
    r = math.sqrt(sum(v * v for v in x) / len(x)) / 32768
    m = max(abs(v) for v in x) / 32768
    g = min(rms / max(r, 1e-6), peak / max(m, 1e-6))
    y = array.array("h", (max(-32767, min(32767, int(v * g))) for v in x))
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(y.tobytes())


def cmd_lines(a):
    cast, edit, lines = load()
    voices = {}
    aud = cast.get("narrator_audition") or ["narrator"]
    todo = []                                          # narrator lines once per audition voice: <id>@<voice>
    for ln in lines:
        if ln["voice"] == "narrator":
            todo += [dict(ln, id=f"{ln['id']}@{v}", voice=v) for v in aud]
        else:
            todo.append(ln)
    for v in sorted({ln["voice"] for ln in todo}):
        c = cast["voices"][v]
        voices[v] = {k: c[k] for k in ("mode", "instruct", "ref_text", "candidates", "pick", "ref_run", "speaker") if k in c}
    out = dict(language=cast.get("language", "English"), takes=int(cast.get("takes", 3)), voices=voices,
               lines=[dict(id=ln["id"], voice=ln["voice"], text=ln.get("say", ln["text"]),
                           **({"act": ln["act"]} if ln.get("act") and cast["voices"][ln["voice"]]["mode"] in ("design", "custom") else {}))
                      for ln in todo])
    p = ROOT / "gpu/tts/lines.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    nw = sum(len(ln["text"].split()) for ln in lines if ln["voice"] == "narrator")
    print(f"{len(lines)} lines ({nw} narrator words, voiced by {', '.join(aud)}), {len(out['lines'])} to voice, "
          f"{len(voices)} voices -> {p}")


def cmd_scratch(a):
    if not shutil.which("say"):
        raise SystemExit("scratch voices use the macOS `say` command; elsewhere voice with Qwen3-TTS (README \"Voices\")")
    cast, edit, lines = load()
    out = ROOT / "audio/voices/raw/scratch"
    (out / "lines").mkdir(parents=True, exist_ok=True)
    takes = []
    for ln in lines:
        c = cast["voices"][ln["voice"]]
        f = out / "lines" / f"{ln['id']}_t1.wav"
        rate = 180 if ln["voice"] == "narrator" else 190
        with tempfile.TemporaryDirectory() as td:
            raw = pathlib.Path(td) / "r.aiff"
            run(["say", "-v", c.get("scratch", "Daniel"), "-r", str(rate), "-o", str(raw), ln.get("say", ln["text"])])
            run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(raw), "-ac", "1", "-ar", "24000", "-c:a", "pcm_s16le", str(f)])
        takes.append(dict(id=ln["id"], voice=ln["voice"], text=ln.get("say", ln["text"]), take=1, file=f"lines/{f.name}",
                          dur=round(wav_len(f), 3), sr=24000))
    (out / "manifest.json").write_text(json.dumps(dict(scratch=True, takes=takes), indent=1, ensure_ascii=False))
    print(f"{len(takes)} scratch takes (macOS say) -> {out}")


def run_dir(name):
    raw_root = ROOT / "audio/voices/raw"
    name = name or max((p for p in raw_root.iterdir() if p.is_dir() and p.name != "scratch"),
                       key=lambda p: p.stat().st_mtime, default=pathlib.Path("scratch")).name
    return raw_root / name, name


def cmd_audition(a):
    """All takes of each voice back to back (retro-filtered like the cut), with an index of what is where."""
    cast, edit, lines = load()
    src, run_name = run_dir(a.run)
    man = json.loads((src / "manifest.json").read_text())
    filt = FILTERS[cast.get("filter", "retro")]
    out = ROOT / "audio/voices/audition" / run_name
    out.mkdir(parents=True, exist_ok=True)
    clips = {}                                    # voice -> [(label, file)]
    for v, info in man.get("voices", {}).items():
        for c in info.get("cast", []):
            clips.setdefault(v, []).append((f"candidate {c['file'].split('_')[-1][:-4]} (reference read)", c["file"]))
    for t in man["takes"]:
        bad = "   [BROKEN TAKE: noise before the line, skip it]" if suspect(t) else ""
        clips.setdefault(t["voice"], []).append((f"{t['id'].split('@')[0]} take {t['take']}: {t['text']}{bad}", t["file"]))
    chars = [v for v in clips if not v.startswith("narrator")]
    groups = {v: clips[v] for v in clips if v.startswith("narrator")}
    if chars:
        groups["characters"] = [(f"{v}: {lab}", f) for v in chars for lab, f in clips[v]]
    index = []
    with tempfile.TemporaryDirectory() as td:
        td = pathlib.Path(td)
        sil = td / "gap.wav"
        run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", f"anullsrc=r={SR}:cl=mono", "-t", "0.7",
             "-c:a", "pcm_s16le", str(sil)])
        for g, items in groups.items():
            lst, t = [], 0.0
            for i, (lab, f) in enumerate(items):
                w = td / f"{g}_{i}.wav"
                run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(src / f), "-af", f"{TRIM},{filt}",
                     "-ac", "1", "-ar", str(SR), "-c:a", "pcm_s16le", str(w)])
                level_wav(w)
                index.append(f"{g}.wav  {int(t // 60)}:{t % 60:05.2f}  {lab}")
                t += wav_len(w) + 0.7
                lst += [f"file '{w}'", f"file '{sil}'"]
            (td / f"{g}.txt").write_text("\n".join(lst) + "\n")
            run(["ffmpeg", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(td / f"{g}.txt"),
                 "-c:a", "pcm_s16le", str(out / f"{g}.wav")])
            index.append("")
            print(f"  {g}.wav  {len(items)} clips, {t:.0f} s")
    (out / "index.txt").write_text("\n".join(index))
    print(f"-> {out} (index.txt says what is where)")


def cmd_pick(a):
    cast, edit, lines = load()
    runs = a.runs or [""]
    by_id, names = {}, []
    for r in runs:                                     # a later run replaces earlier takes of the same line
        src, name = run_dir(r)
        names.append(name)
        got = {}
        for t in json.loads((src / "manifest.json").read_text())["takes"]:
            got.setdefault(t["id"], []).append(dict(t, src=str(src)))
        by_id.update(got)
    run_name = "+".join(names)
    fixed = cast.get("takes_pick", {}) or {}
    use = cast.get("narrator_use", "narrator")
    filt = FILTERS[cast.get("filter", "retro")]
    out = ROOT / "audio/voices" / run_name
    out.mkdir(parents=True, exist_ok=True)
    clips, missing = {}, []
    for ln in lines:
        ts = by_id.get(f"{ln['id']}@{use}") if ln["voice"] == "narrator" else None
        ts = ts or by_id.get(ln["id"])
        if not ts:
            missing.append(ln["id"])
            continue
        if ln["id"] in fixed:
            t = next(x for x in ts if x["take"] == int(fixed[ln["id"]]))
        elif all("wer" in x for x in ts):
            med = statistics.median(x["dur"] for x in ts)
            t = min(ts, key=lambda x: (x["wer"], abs(x["dur"] - med)))
        else:
            t = min(ts, key=lambda x: (suspect(x), x["take"]))
        dst = out / f"{ln['id']}.wav"
        run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(pathlib.Path(t["src"]) / t["file"]), "-af", f"{TRIM},{filt}",
             "-ac", "1", "-ar", str(SR), "-c:a", "pcm_s16le", str(dst)])
        level_wav(dst)
        c = cast["voices"][use if ln["voice"] == "narrator" else ln["voice"]]
        clips[ln["id"]] = dict(file=str(dst.relative_to(ROOT)), voice=ln["voice"], text=ln["text"], take=t["take"],
                               dur=round(wav_len(dst), 3), wer=t.get("wer"), heard=t.get("heard"),
                               gain=float(c.get("gain", 1.0)), pan=float(c.get("pan", 0.0)))
        flag = "" if t.get("wer") in (None, 0, 0.0) else f"  WER {t['wer']}: heard '{t.get('heard')}'"
        print(f"  {ln['id']:>16}  take {t['take']}  {clips[ln['id']]['dur']:4.2f}s  {ln['text']}{flag}")
    cur = dict(run=run_name, narrator=use, filter=cast.get("filter", "retro"), clips=clips)
    (ROOT / "audio/voices/current.json").write_text(json.dumps(cur, indent=1, ensure_ascii=False))
    print(f"{len(clips)} lines from {', '.join(names)} -> {out}; audio/voices/current.json" + (f"; MISSING {missing}" if missing else ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("lines")
    sub.add_parser("scratch")
    p = sub.add_parser("pick")
    p.add_argument("runs", nargs="*")
    for name in ("audition",):
        p = sub.add_parser(name)
        p.add_argument("run", nargs="?", default="")
    a = ap.parse_args()
    {"lines": cmd_lines, "scratch": cmd_scratch, "pick": cmd_pick, "audition": cmd_audition}[a.cmd](a)


if __name__ == "__main__":
    main()
