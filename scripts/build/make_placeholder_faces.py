"""Draw placeholder 64x64 expression PNGs into faces/<character>/.

    scripts/tools/run_blender.sh - scripts/build/make_placeholder_faces.py -- --character testguy

Real faces will replace these; they only exist to test the pipeline.
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "lib"))
import bpy  # noqa: E402
import numpy as np  # noqa: E402

import common  # noqa: E402

S = 64
SKIN = (0.93, 0.74, 0.58)
DARK = (0.12, 0.08, 0.07)
WHITE = (0.97, 0.97, 0.95)
MOUTH = (0.55, 0.16, 0.16)
BLUSH = (0.95, 0.55, 0.50)


class Canvas:
    def __init__(self):
        self.a = np.ones((S, S, 4), dtype=np.float32)
        self.a[..., :3] = SKIN

    def rect(self, x0, y0, x1, y1, c):          # top-left origin, inclusive
        self.a[y0:y1 + 1, x0:x1 + 1, :3] = c

    def ellipse(self, cx, cy, rx, ry, c):
        yy, xx = np.mgrid[0:S, 0:S]
        m = ((xx + 0.5 - cx) / rx) ** 2 + ((yy + 0.5 - cy) / ry) ** 2 <= 1.0
        self.a[m, :3] = c

    def line(self, x0, y0, x1, y1, c, t=1):
        n = int(max(abs(x1 - x0), abs(y1 - y0)) * 2) + 1
        for k in range(n + 1):
            x = round(x0 + (x1 - x0) * k / n)
            y = round(y0 + (y1 - y0) * k / n)
            self.rect(x - t // 2, y - t // 2, x + (t - 1) // 2, y + (t - 1) // 2, c)

    def save(self, path):
        img = bpy.data.images.new(path.stem, S, S, alpha=True)
        img.pixels.foreach_set(np.flipud(self.a).ravel())   # Blender rows start at the bottom
        img.filepath_raw = str(path)
        img.file_format = "PNG"
        img.save()
        bpy.data.images.remove(img)


def eyes(c, open_=True, pupil_dy=0, big=False):
    for cx in (20, 44):
        if open_:
            r = 7 if big else 6
            c.ellipse(cx, 26, r, r + 1, WHITE)
            c.ellipse(cx, 27 + pupil_dy, 3, 3 if not big else 2, DARK)
        else:
            c.line(cx - 6, 27, cx + 6, 27, DARK, 2)


def face(kind):
    c = Canvas()
    if kind == "neutral":
        eyes(c)
        c.line(14, 15, 25, 15, DARK, 2); c.line(39, 15, 50, 15, DARK, 2)
        c.line(24, 46, 40, 46, DARK, 2)
    elif kind == "happy":
        for cx in (20, 44):   # ^ ^ eyes
            c.line(cx - 6, 29, cx, 23, DARK, 2); c.line(cx, 23, cx + 6, 29, DARK, 2)
        c.ellipse(12, 38, 4, 2, BLUSH); c.ellipse(52, 38, 4, 2, BLUSH)
        c.ellipse(32, 44, 11, 7, MOUTH); c.rect(20, 37, 44, 43, SKIN)
        c.rect(25, 44, 39, 45, WHITE)
    elif kind == "surprised":
        eyes(c, big=True)
        c.line(13, 12, 26, 10, DARK, 2); c.line(38, 10, 51, 12, DARK, 2)
        c.ellipse(32, 48, 5, 7, MOUTH); c.ellipse(32, 48, 3, 5, DARK)
    elif kind == "worried":
        eyes(c, pupil_dy=1)
        c.line(14, 17, 25, 13, DARK, 2); c.line(39, 13, 50, 17, DARK, 2)
        for k, x in enumerate(range(22, 43, 4)):   # wavy mouth
            c.line(x, 47 + (k % 2) * 2, x + 4, 47 + ((k + 1) % 2) * 2, DARK, 2)
        c.ellipse(55, 20, 2, 4, (0.6, 0.8, 1.0))   # sweat drop
    elif kind == "angry":
        eyes(c)
        c.line(13, 14, 26, 20, DARK, 3); c.line(38, 20, 51, 14, DARK, 3)
        c.rect(23, 45, 41, 50, MOUTH); c.rect(24, 46, 40, 47, WHITE); c.rect(24, 49, 40, 49, WHITE)
    elif kind == "blink":
        eyes(c, open_=False)
        c.line(14, 17, 25, 17, DARK, 2); c.line(39, 17, 50, 17, DARK, 2)
        c.line(24, 46, 40, 46, DARK, 2)
    return c


def main():
    ap = common.parser(__doc__)
    ap.add_argument("--character", default="testguy")
    args = common.parse(ap)
    out = common.p("faces", args.character)
    out.mkdir(parents=True, exist_ok=True)
    for kind in ("neutral", "happy", "surprised", "worried", "angry", "blink"):
        face(kind).save(out / f"{kind}.png")
        common.log("wrote", out / f"{kind}.png")


main()
