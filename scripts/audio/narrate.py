#!/usr/bin/env python3
"""Narrator track: one voice clip per subtitle chunk, spoken by the macOS `say` voice and run
through a lo-fi filter so it sits with the PS1 picture.

    python3 scripts/audio/narrate.py [--voice Daniel] [--rate 165] [--subs renders/overlays/subtitles.json]

Reads the subtitle chunks written by scripts/tools/render_overlays.py (text + whole-film frames).
Each chunk becomes audio/narration/<shot>_<n>.wav (22050 Hz mono); a sentence that runs over two
chunks (the first ends without . ! ?) is spoken as one clip, named after its first chunk. A clip must end before the
next chunk's subtitle starts plus --max-slip (a long clip pushes the next one back by at most
that much); if it does not, it is re-spoken faster, up to --max-rate words per minute. Writes audio/narration/narration.json: per clip the film start time in seconds,
its length and the rate used. Clips are re-made only when the text, voice, rate or filter change.

Licence: the macOS system voices are licensed by Apple for personal, non-commercial use. For a
public or commercial release, replace the voice (see README, Audio).
"""
import argparse
import hashlib
import json
import pathlib
import shutil
import subprocess
import tempfile
import wave

ROOT = pathlib.Path(__file__).resolve().parents[2]
SR = 22050
FPS = 30
# band-limit, squash, 11 kHz + a little bit-crush: "voice-over on a PS1 disc", still intelligible
FILTER = ("highpass=f=110,lowpass=f=4600,"
          "acompressor=threshold=-20dB:ratio=3:attack=5:release=90:makeup=2,"
          "aresample=11025,acrusher=bits=9:mode=log:mix=0.3:aa=1,aresample=22050,"
          "alimiter=limit=0.89")


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"failed: {' '.join(map(str, cmd))}\n{r.stderr[-1500:]}")


def length(path):
    with wave.open(str(path), "rb") as w:
        return w.getnframes() / w.getframerate()


def speak(text, voice, rate, out):
    if not shutil.which("say"):
        raise SystemExit("narrate.py speaks with the macOS `say` command (long film only). Elsewhere, voice the "
                         "lines with Qwen3-TTS instead (README \"Voices\").")
    with tempfile.TemporaryDirectory() as td:
        raw = pathlib.Path(td) / "raw.aiff"
        run(["say", "-v", voice, "-r", str(rate), "-o", str(raw), text])
        # trim the silence `say` leaves at both ends, then the retro filter
        trim = ("silenceremove=start_periods=1:start_threshold=-50dB,areverse,"
                "silenceremove=start_periods=1:start_threshold=-50dB,areverse")
        run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(raw), "-af", f"{trim},{FILTER}",
             "-ac", "1", "-ar", str(SR), "-c:a", "pcm_s16le", str(out)])
    return length(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--voice", default="Daniel")
    ap.add_argument("--rate", type=int, default=165, help="words per minute to start from")
    ap.add_argument("--max-rate", type=int, default=195)
    ap.add_argument("--max-slip", type=float, default=0.35, help="seconds a clip may start after its subtitle")
    ap.add_argument("--gap", type=float, default=0.12, help="seconds of air before the next chunk")
    ap.add_argument("--subs", default="renders/overlays/subtitles.json")
    ap.add_argument("--out", default="audio/narration")
    a = ap.parse_args()
    subs = json.loads((ROOT / a.subs).read_text())
    chunks = []                                       # a sentence split over two subtitles is one clip
    for c in sorted(subs["chunks"], key=lambda c: c["film_start_frame"]):
        if chunks and chunks[-1]["shot"] == c["shot"] and not chunks[-1]["text"].rstrip().endswith((".", "!", "?")):
            chunks[-1] = dict(chunks[-1], text=chunks[-1]["text"] + " " + c["text"])
        else:
            chunks.append(dict(c))
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    old = {}
    if (out / "narration.json").exists():
        old = {c["file"]: c for c in json.loads((out / "narration.json").read_text())["clips"]}
    clips, prev_end = [], -1.0
    for i, c in enumerate(chunks):
        t0 = (c["film_start_frame"] - 1) / FPS
        start = max(t0, prev_end + a.gap)            # a long clip pushes the next one back a little
        nxt = (chunks[i + 1]["film_start_frame"] - 1) / FPS if i + 1 < len(chunks) else t0 + 30
        room = nxt + a.max_slip - start - a.gap
        name = f"{c['shot']}_{c['index']}.wav"
        key = hashlib.sha1(f"{c['text']}|{a.voice}|{a.rate}|{a.max_rate}|{room:.2f}|{FILTER}".encode()).hexdigest()[:12]
        prev = old.get(name)
        if prev and prev.get("key") == key and (out / name).exists():
            clips.append(dict(prev, start=round(start, 3), slip=round(start - t0, 3)))
            prev_end = start + prev["dur"]
            continue
        rate = a.rate
        dur = speak(c["text"], a.voice, rate, out / name)
        while dur > room and rate < a.max_rate:
            rate = min(a.max_rate, rate + 10)
            dur = speak(c["text"], a.voice, rate, out / name)
        fits = dur <= room
        prev_end = start + dur
        clips.append(dict(file=name, shot=c["shot"], text=c["text"], start=round(start, 3), slip=round(start - t0, 3),
                          dur=round(dur, 3), room=round(room, 3), rate=rate, fits=fits, key=key))
        print(f"{c['shot']:>5}_{c['index']}  {start:6.1f}s (+{start - t0:.2f})  {dur:4.1f}/{room:4.1f}s  {rate} wpm"
              f"{'' if fits else '  TOO LONG'}  {c['text']}")
    (out / "narration.json").write_text(json.dumps(dict(voice=a.voice, sr=SR, filter=FILTER, clips=clips), indent=1))
    bad = [c for c in clips if not c["fits"]]
    print(f"{len(clips)} clips -> {out}" + (f"; {len(bad)} still too long" if bad else ""))


if __name__ == "__main__":
    main()
