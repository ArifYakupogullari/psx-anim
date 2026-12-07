"""Labelled contact sheet of rendered film shots: one frame per shot, in film order.

    scripts/tools/run_blender.sh - scripts/tools/film_sheet.py -- [--dir renders/film_check] [--pick mid|first|last|N]
                                  [--shots 2.1,2.3] [--cols 6] [--out contact.png]

Takes <dir>/<shot>/####.png (the middle one by default, or frame N) and writes <dir>/<out>.
"""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "lib"))
import bpy  # noqa: E402
import numpy as np  # noqa: E402

import common  # noqa: E402
import pixfont  # noqa: E402


def _order(name):
    try:
        a, b = name.split(".")
        return (int(a), int(b))
    except ValueError:
        return (999, 0)


def main():
    ap = common.parser(__doc__.splitlines()[0])
    ap.add_argument("--dir", default="renders/film_check")
    ap.add_argument("--pick", default="mid")
    ap.add_argument("--shots", default="")
    ap.add_argument("--cols", type=int, default=6)
    ap.add_argument("--out", default="contact.png")
    a = common.parse(ap)
    base = common.p(a.dir)
    want = [s.strip() for s in a.shots.split(",") if s.strip()]
    shots = sorted([d for d in base.iterdir() if d.is_dir() and (not want or d.name in want)], key=lambda d: _order(d.name))
    done = []
    for d in shots:
        frames = sorted(d.glob("[0-9][0-9][0-9][0-9].png"))
        if not frames:
            continue
        if a.pick == "first":
            f = frames[0]
        elif a.pick == "last":
            f = frames[-1]
        elif a.pick.isdigit():
            f = d / f"{int(a.pick):04d}.png"
            if not f.exists():
                continue
        else:
            f = frames[len(frames) // 2]
        done.append((f"{d.name}  f{int(f.stem)}", f))
    W, H, lab = 480, 270, 12
    cols = min(a.cols, max(1, len(done)))
    rows = (len(done) + cols - 1) // cols
    big = np.zeros((rows * (H + lab), cols * W, 4), np.float32)
    big[..., 3] = 1.0
    for i, (label, p) in enumerate(done):
        img = bpy.data.images.load(str(p), check_existing=False)
        px = np.empty(img.size[0] * img.size[1] * 4, np.float32)
        img.pixels.foreach_get(px)
        px = px.reshape(img.size[1], img.size[0], 4)[::-1]
        bpy.data.images.remove(img)
        r, c = divmod(i, cols)
        y, x = r * (H + lab), c * W
        big[y:y + H, x:x + W] = px[:H, :W]
        pixfont.draw_text(big, label, x + 3, y + H + 3, (1.0, 0.85, 0.2))
    out = bpy.data.images.new("contact", big.shape[1], big.shape[0], alpha=False)
    out.pixels.foreach_set(np.ascontiguousarray(big[::-1]).ravel())
    out.filepath_raw = str(base / a.out)
    out.file_format = "PNG"
    out.save()
    common.log(f"contact sheet ({len(done)} shots) -> {base / a.out}")


if __name__ == "__main__":
    main()
