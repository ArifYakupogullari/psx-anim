#!/usr/bin/env python3
"""Cut the film: one 1080p segment per shot, in shots.json order, joined into one MP4.

    python3 scripts/tools/cut_film.py [--out renders/film_v0.mp4] [--frames renders/film]
                                      [--overlays renders/overlays] [--shots 2.1,2.3] [--raw]

Per shot: if renders/overlays/<shot>/ exists (scripts/tools/render_overlays.py) and --raw is
not given, the segment is scripts/tools/composite.sh <frames> <overlays> <seg.mp4> (3D frames +
2D overlay, nearest-neighbour 4x). Otherwise it is the 3D frames alone (scripts/tools/encode.sh).
A card shot without overlays becomes black. Segments go to renders/cut/seg/<shot>.mp4 and are
re-made only when their inputs are newer. The cut is silent; scripts/audio/mix_film.py --video adds the sound.
"""
import argparse
import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
FPS = 30


def newest(d: pathlib.Path) -> float:
    files = list(d.glob("*")) if d.exists() else []
    return max((f.stat().st_mtime for f in files), default=0.0)


def run(cmd):
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if r.returncode:
        sys.stderr.write(r.stdout[-2000:] + r.stderr[-2000:])
        raise SystemExit(f"failed: {' '.join(map(str, cmd))}")


def black(seg: pathlib.Path, dur: float):
    run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", f"color=c=black:s=1920x1080:r={FPS}:d={dur}",
         "-c:v", "libx264", "-crf", "14", "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709",
         "-color_trc", "bt709", str(seg)])


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="renders/film_v0.mp4")
    ap.add_argument("--frames", default="renders/film")
    ap.add_argument("--overlays", default="renders/overlays")
    ap.add_argument("--shots", default="")
    ap.add_argument("--raw", action="store_true", help="ignore overlays")
    a = ap.parse_args()
    shots = json.loads((ROOT / "scripts/film/shots.json").read_text())["shots"]
    want = [s.strip() for s in a.shots.split(",") if s.strip()]
    segdir = ROOT / "renders/cut/seg"
    segdir.mkdir(parents=True, exist_ok=True)
    composite = ROOT / "scripts/tools/composite.sh"
    segs = []
    for s in shots:
        sid = s["id"]
        if want and sid not in want:
            continue
        frames, ov = ROOT / a.frames / sid, ROOT / a.overlays / sid
        seg = segdir / f"{sid}.mp4"
        use_ov = (not a.raw) and ov.exists() and composite.exists()
        src_time = max(newest(frames), newest(ov) if use_ov else 0.0)
        if not seg.exists() or seg.stat().st_mtime < src_time or (use_ov and seg.stat().st_mtime < composite.stat().st_mtime):
            if use_ov:
                run(["bash", str(composite), str(frames), str(ov), str(seg)])
                how = "frames + overlays" if frames.exists() else "overlays (card)"
            elif frames.exists() and any(frames.glob("*.png")):
                run(["bash", "scripts/tools/encode.sh", str(frames), str(seg)])
                how = "frames"
            else:
                black(seg, float(s["dur"]))
                how = "black (card, no overlay yet)"
            print(f"{sid:>5}  {s['dur']:>4}s  {how}")
        segs.append(seg)
    lst = segdir / "list.txt"
    lst.write_text("".join(f"file '{p}'\n" for p in segs))
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    run(["ffmpeg", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst),
         "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", "-r", str(FPS),
         "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-movflags", "+faststart", str(out)])
    print(f"{len(segs)} shots -> {out}")


if __name__ == "__main__":
    main()
