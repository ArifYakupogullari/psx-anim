"""Procedural 64x64 PS1-style expression faces for the cast.

    import cast_faces
    cast_faces.write_faces(["erik", "sofia"])      # -> faces/<folder>/<expression>.png

Everything is drawn here with a few chunky primitives (capsule lines, filled
ellipses and polygons); no third-party art. The face image covers the front
quad of the head (about 0.20 x 0.21 m); on screen a head is often only ~20 px
tall, so brows and mouths are 3-5 px strokes and eyes are big white blocks
with a dark pupil. Layout (top-left origin): brows y~20, eyes y~31 (x 20/44),
nose y~38, mouth y~49; the top rows sit just under the hat brim.

SKIN[folder] is shared with the body texture so the head sides match.
"""
from __future__ import annotations

import math

import numpy as np

S = 64

# skin, brow/hair colours per face folder (sRGB 0..1)
SKIN = {
    "erik": (0.93, 0.74, 0.60),
    "sofia": (0.96, 0.80, 0.69),
    "lasse": (0.87, 0.64, 0.52),
    "revisions": (0.92, 0.72, 0.58),
    "mats": (0.95, 0.77, 0.65),
    "pelle": (0.80, 0.60, 0.45),
    "worker": (0.70, 0.50, 0.36),
}
HAIR = {
    "erik": (0.36, 0.23, 0.13),
    "sofia": (0.38, 0.20, 0.11),
    "lasse": (0.80, 0.80, 0.77),
    "revisions": (0.30, 0.20, 0.11),
    "mats": (0.62, 0.32, 0.12),
    "pelle": (0.15, 0.11, 0.09),
    "worker": (0.12, 0.09, 0.07),
}

# which character uses which face folder
FOLDER = {"erik": "erik", "sofia": "sofia", "lasse": "lasse", "rev_b": "revisions", "rev_d": "revisions",
          "rev_f": "revisions", "mats": "mats", "pelle": "pelle", "worker": "worker"}

EXPRESSIONS = {
    "erik": ["neutral", "proud", "shocked", "sad", "curious", "inspired", "hyped", "confused", "delighted", "smug"],
    "sofia": ["neutral", "deadpan", "small_smile"],
    "lasse": ["neutral", "sceptical", "surprised", "grin"],
    "revisions": ["neutral", "angry"],
    "mats": ["neutral", "happy"],
    "pelle": ["neutral", "happy"],
    "worker": ["neutral"],
}

INK = (0.10, 0.07, 0.07)       # outlines, pupils
WHITE = (0.98, 0.97, 0.94)
MOUTH = (0.38, 0.09, 0.09)
TONGUE = (0.86, 0.40, 0.42)
TEETH = (0.98, 0.97, 0.92)
BLUSH = (0.96, 0.52, 0.48)
WATER = (0.55, 0.80, 1.00)


def _mul(c, k):
    return tuple(min(1.0, max(0.0, x * k)) for x in c)


class Canvas:
    """64x64 RGB(A) float image, row 0 = top."""

    def __init__(self, bg):
        self.a = np.ones((S, S, 4), dtype=np.float32)
        self.a[..., :3] = bg
        yy, xx = np.mgrid[0:S, 0:S]
        self.x = xx + 0.5          # pixel centres
        self.y = yy + 0.5

    def mask(self, m, c):
        self.a[m, :3] = c

    def rect(self, x0, y0, x1, y1, c):          # inclusive pixel coords
        x0, x1 = sorted((int(x0), int(x1)))
        y0, y1 = sorted((int(y0), int(y1)))
        self.a[max(y0, 0):min(y1, S - 1) + 1, max(x0, 0):min(x1, S - 1) + 1, :3] = c

    def ellipse(self, cx, cy, rx, ry, c, clip=None):
        m = ((self.x - cx) / rx) ** 2 + ((self.y - cy) / ry) ** 2 <= 1.0
        if clip is not None:
            m &= clip
        self.mask(m, c)
        return m

    def emask(self, cx, cy, rx, ry):
        return ((self.x - cx) / rx) ** 2 + ((self.y - cy) / ry) ** 2 <= 1.0

    def seg_mask(self, x0, y0, x1, y1, t):
        """Pixels whose centre is within t/2 of the segment (a capsule)."""
        px, py = self.x - x0, self.y - y0
        dx, dy = x1 - x0, y1 - y0
        L2 = dx * dx + dy * dy
        u = np.clip((px * dx + py * dy) / L2, 0, 1) if L2 > 0 else np.zeros_like(px)
        d2 = (px - u * dx) ** 2 + (py - u * dy) ** 2
        return d2 <= (t / 2.0) ** 2

    def line(self, x0, y0, x1, y1, c, t=3):
        self.mask(self.seg_mask(x0, y0, x1, y1, t), c)

    def polyline(self, pts, c, t=3):
        m = np.zeros((S, S), dtype=bool)
        for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
            m |= self.seg_mask(x0, y0, x1, y1, t)
        self.mask(m, c)
        return m

    def curve(self, p0, p1, p2, c, t=3, n=16):
        """Quadratic Bezier stroke (p1 = control point)."""
        pts = []
        for k in range(n + 1):
            s = k / n
            pts.append(((1 - s) ** 2 * p0[0] + 2 * s * (1 - s) * p1[0] + s * s * p2[0],
                        (1 - s) ** 2 * p0[1] + 2 * s * (1 - s) * p1[1] + s * s * p2[1]))
        return self.polyline(pts, c, t)

    def poly_mask(self, pts):
        """Even-odd fill of a polygon given in pixel coordinates."""
        m = np.zeros((S, S), dtype=bool)
        n = len(pts)
        for i in range(n):
            x0, y0 = pts[i]
            x1, y1 = pts[(i + 1) % n]
            if y0 == y1:
                continue
            cond = (self.y >= min(y0, y1)) & (self.y < max(y0, y1))
            xc = x0 + (self.y - y0) * (x1 - x0) / (y1 - y0)
            m ^= cond & (self.x < xc)
        return m

    def poly(self, pts, c):
        m = self.poly_mask(pts)
        self.mask(m, c)
        return m

    def outline(self, m, c):
        """Draw a 1 px outline just outside mask m."""
        g = np.zeros_like(m)
        g[1:, :] |= m[:-1, :]
        g[:-1, :] |= m[1:, :]
        g[:, 1:] |= m[:, :-1]
        g[:, :-1] |= m[:, 1:]
        self.mask(g & ~m, c)

    def dots(self, m, c, step=3, phase=0):
        """Sparse dot pattern (stubble, beard texture) inside mask m."""
        yy, xx = np.mgrid[0:S, 0:S]
        d = ((xx + phase + (yy // step) % 2 * (step // 2 + 1)) % step == 0) & (yy % 2 == 0)
        self.mask(m & d, c)

    def rgba(self):
        return self.a


# ----------------------------------------------------------------------------
# Face parts
# ----------------------------------------------------------------------------

EYE_X = (20, 44)     # image-left eye (character's right), image-right eye
EYE_Y = 31


class Face:
    def __init__(self, folder, brow_t=5, brow_c=None, lash=False, lip=None):
        self.folder = folder
        self.skin = SKIN[folder]
        self.shadow = _mul(self.skin, 0.80)
        self.c = Canvas(self.skin)
        self.brow_t = brow_t
        self.brow_c = brow_c or _mul(HAIR[folder], 0.75)
        self.lash = lash
        self.lip = lip or MOUTH

    # --- base ----------------------------------------------------------------
    def base(self, sideburns=True, nose=True, chin=True):
        c = self.c
        if chin:     # soft jaw shading in the bottom corners and under the chin
            c.poly([(0, 50), (7, 64), (0, 64)], self.shadow)
            c.poly([(64, 50), (57, 64), (64, 64)], self.shadow)
        if sideburns:
            hair = HAIR[self.folder]
            c.rect(0, 0, 3, 30, hair)
            c.rect(60, 0, 63, 30, hair)
            c.rect(0, 0, 63, 2, hair)
        if nose:
            c.poly([(32, 33), (36, 41), (31, 42), (29, 41)], self.shadow)
            c.rect(30, 42, 35, 42, _mul(self.skin, 0.65))

    # --- brows ---------------------------------------------------------------
    def brows(self, l_in, l_out, r_in=None, r_out=None, arch=0.0, t=None, x_in=27, x_out=11):
        """Heights of the inner/outer ends (y, top-left origin) of both brows.
        arch > 0 bows them upward in the middle."""
        r_in = l_in if r_in is None else r_in
        r_out = l_out if r_out is None else r_out
        t = t or self.brow_t
        c = self.c
        for (xi, xo, yi, yo) in ((x_in, x_out, l_in, l_out), (S - x_in, S - x_out, r_in, r_out)):
            mid = ((xi + xo) / 2, (yi + yo) / 2 - arch * 2)
            c.curve((xo, yo), mid, (xi, yi), self.brow_c, t)

    # --- eyes ----------------------------------------------------------------
    def eyes(self, look=(0, 0), lid=0.0, low=0.0, rx=6.0, ry=6.5, pupil=3.0, glint=True,
             which=(0, 1), lid_tilt=0.0, y=EYE_Y, sparkle=False):
        """Open eyes. lid: 0 open .. 1 shut (top lid comes down, thick lid line);
        low: lower lid comes up (squint/smile); lid_tilt tilts the lid line
        (+ = outer end lower, sleepy/sad; - = outer end higher, angry)."""
        c = self.c
        for k in which:
            cx = EYE_X[k]
            side = -1 if k == 0 else 1          # outer direction in x
            white = c.emask(cx, y, rx, ry)
            # lid cut: pixels above the lid line are skin
            top = y - ry + 2 * ry * lid
            lid_line = top + lid_tilt * side * (c.x - cx) / rx
            bottom = y + ry - 2 * ry * low
            vis = white & (c.y >= lid_line) & (c.y <= bottom)
            c.outline(vis, INK)
            c.mask(vis, WHITE)
            px, py = cx + look[0] * (rx - pupil) * 0.9, y + 0.5 + look[1] * (ry - pupil) * 0.8
            pm = c.emask(px, py, pupil, pupil + 0.6) & vis
            c.mask(pm, INK)
            if glint and pupil >= 2.5:
                gx, gy = int(px - pupil * 0.45), int(py - pupil * 0.55)
                g = np.zeros((S, S), dtype=bool)
                g[gy:gy + 2, gx:gx + 2] = True
                c.mask(g & pm, WHITE)
            if sparkle:
                g = np.zeros((S, S), dtype=bool)
                sx, sy = int(px + pupil * 0.2), int(py + pupil * 0.2)
                g[sy, sx - 1:sx + 2] = True
                g[sy - 1:sy + 2, sx] = True
                c.mask(g & pm, WHITE)
            # thick upper lid line where the lid cuts the eye
            band = white & (c.y >= lid_line - 1.0) & (c.y < lid_line + 1.6)
            if lid > 0.05:
                c.mask(band, INK)
            else:
                c.mask(white & (c.y < y - ry + 1.6), INK)
            if self.lash:   # small flick at the outer top corner
                ox = cx + side * (rx + 0.5)
                ly = top + lid_tilt
                c.line(ox - side * 2, ly + 1.5, ox + side * 1.5, ly - 1.5, INK, 2)

    def happy_eyes(self, y=EYE_Y + 1, w=6.5, h=5.0, t=3.2):
        """^ ^ closed, smiling eyes."""
        for cx in EYE_X:
            self.c.curve((cx - w, y + h * 0.5), (cx, y - h * 1.5), (cx + w, y + h * 0.5), INK, t)

    def closed_eyes(self, y=EYE_Y + 1, w=6.0, t=3.0, sag=2.5):
        """Relaxed closed eyes (U-shaped)."""
        for cx in EYE_X:
            self.c.curve((cx - w, y - sag * 0.4), (cx, y + sag * 1.4), (cx + w, y - sag * 0.4), INK, t)

    # --- mouths --------------------------------------------------------------
    def mouth_line(self, w=14, y=49, t=3.6, dx=0, tilt=0.0):
        self.c.line(32 + dx - w / 2, y + tilt, 32 + dx + w / 2, y - tilt, INK, t)

    def mouth_smile(self, w=22, y=47, depth=6, t=3.6, dx=0):
        cx = 32 + dx
        self.c.curve((cx - w / 2, y), (cx, y + depth * 2), (cx + w / 2, y), INK, t)

    def mouth_frown(self, w=18, y=52, depth=5, t=3.6):
        self.c.curve((32 - w / 2, y), (32, y - depth * 2), (32 + w / 2, y), INK, t)

    def mouth_open_smile(self, w=26, top=45, depth=11, teeth=True, tongue=True, dx=0):
        """D-shaped laughing mouth."""
        c = self.c
        cx = 32 + dx
        m = c.emask(cx, top, w / 2, depth) & (c.y >= top)
        c.outline(m, INK)
        c.mask(m, self.lip)
        if teeth:
            c.mask(m & (c.y < top + 3), TEETH)
        if tongue:
            c.mask(m & c.emask(cx + 1, top + depth, w * 0.28, depth * 0.45), TONGUE)

    def mouth_o(self, rx=5, ry=7, y=49, dx=0):
        c = self.c
        m = c.emask(32 + dx, y, rx, ry)
        c.outline(m, INK)
        c.mask(m, self.lip)
        c.mask(c.emask(32 + dx, y + ry * 0.35, rx * 0.6, ry * 0.45) & m, _mul(self.lip, 0.55))

    def mouth_teeth(self, w=26, y0=44, y1=53, grit=False, curve=3, dx=0):
        """Wide toothy grin (curve > 0: corners up) or gritted teeth (grit)."""
        c = self.c
        cx = 32 + dx
        if grit:
            pts = [(cx - w / 2, y0), (cx + w / 2, y0), (cx + w / 2, y1), (cx - w / 2, y1)]
        else:
            pts = [(cx - w / 2, y0 - curve), (cx + w / 2, y0 - curve), (cx + w / 2 - 3, y0 + 2),
                   (cx + w / 4, y1), (cx - w / 4, y1), (cx - w / 2 + 3, y0 + 2)]
        m = c.poly_mask(pts)
        c.outline(m, INK)
        c.mask(m, TEETH)
        mid = (y0 + y1) / 2 - (0 if grit else curve * 0.3)
        c.mask(m & (np.abs(c.y - mid) < 0.75), _mul(INK, 1.5))
        for k in range(-2, 3):          # tooth gaps
            x = cx + k * w / 6
            c.mask(m & (np.abs(c.x - x) < 0.5), (0.70, 0.66, 0.62))

    def mouth_wavy(self, w=22, y=49, amp=2.0, t=3.4):
        pts = [(32 - w / 2 + w * k / 6, y + (amp if k % 2 else -amp)) for k in range(7)]
        self.c.polyline(pts, INK, t)

    def mouth_smirk(self, w=18, y=49, lift=5, t=3.6, side=1):
        """Lopsided smile; side=+1 lifts the image-right corner."""
        x0, x1 = 32 - side * w / 2, 32 + side * w / 2
        self.c.curve((x0, y), (32 + side * w * 0.15, y + 1.5), (x1, y - lift), INK, t)

    # --- extras --------------------------------------------------------------
    def blush(self, y=41, a=(10, 54)):
        for x in a:
            self.c.ellipse(x, y, 4.5, 2.2, BLUSH)

    def sweat(self, x=55, y=12):
        c = self.c
        m = c.emask(x, y + 3, 2.6, 3.2) | c.poly_mask([(x - 2, y + 2), (x + 2, y + 2), (x, y - 3)])
        c.outline(m, _mul(WATER, 0.6))
        c.mask(m, WATER)

    def tear(self, k=0, y=EYE_Y + 6):
        x = EYE_X[k] + (-3 if k == 0 else 3)
        m = self.c.seg_mask(x, y, x - 0.5, y + 9, 3)
        self.c.mask(m, WATER)

    def sparkles(self):
        for (x, y) in ((8, 14), (57, 20)):
            self.c.line(x - 3, y, x + 3, y, WHITE, 1.6)
            self.c.line(x, y - 3, x, y + 3, WHITE, 1.6)

    def wrinkles(self):
        c = self.c
        for k, cx in enumerate(EYE_X):
            s = -1 if k == 0 else 1
            ox = cx + s * 8
            c.line(ox, EYE_Y - 2, ox + s * 3, EYE_Y - 4, self.shadow, 1.5)
            c.line(ox, EYE_Y + 1, ox + s * 3, EYE_Y + 2, self.shadow, 1.5)
        c.line(20, 9, 44, 9, self.shadow, 1.5)
        c.line(23, 12, 41, 12, self.shadow, 1.5)

    def stubble(self, y0=44):
        c = self.c
        m = (c.y > y0) & ~c.emask(32, 49, 11, 4)
        c.dots(m, _mul(self.skin, 0.72), step=3)

    def short_beard(self, color, y0=50, moustache=True, droop=3):
        """Lasse: short white beard around the chin plus a moustache."""
        c = self.c
        m = c.poly_mask([(2, 34), (8, 44), (20, 52), (44, 52), (56, 44), (62, 34), (64, 34), (64, 64),
                         (0, 64), (0, 34)])
        m &= (c.y > y0 - 6) | (c.x < 9) | (c.x > 55)
        c.mask(m, color)
        c.dots(m, _mul(color, 0.82), step=3, phase=1)
        if moustache:
            mm = c.poly_mask([(20, 46 + droop), (24, 42), (32, 41), (40, 42), (44, 46 + droop), (40, 45),
                              (32, 44.5), (24, 45)])
            c.outline(mm, _mul(color, 0.6))
            c.mask(mm, color)
        return m

    def big_beard(self, color, y0=40):
        """Mats: big full beard from the cheekbones down."""
        c = self.c
        m = c.poly_mask([(0, 22), (5, 22), (9, 38), (18, 42), (46, 42), (55, 38), (59, 22), (64, 22), (64, 64),
                         (0, 64)])
        c.mask(m, color)
        c.dots(m, _mul(color, 0.78), step=3)
        c.dots(m, _mul(color, 1.18), step=4, phase=2)
        mm = c.poly_mask([(17, 47), (22, 41), (32, 40), (42, 41), (47, 47), (40, 45), (32, 44), (24, 45)])
        c.outline(mm, _mul(color, 0.55))
        c.mask(mm, _mul(color, 1.1))
        return m

    def fringe(self, color):
        """Sofia: side-swept fringe under the hat brim."""
        c = self.c
        m = c.poly_mask([(0, 0), (64, 0), (64, 6), (52, 5), (40, 7), (28, 9), (16, 12), (6, 14), (0, 16)])
        c.mask(m, color)
        c.rect(0, 0, 3, 34, color)
        c.rect(60, 0, 63, 34, color)
        c.mask(m & (np.abs((c.x - c.y * 2.2) % 11 - 5) < 0.6), _mul(color, 0.7))


# ----------------------------------------------------------------------------
# Expressions
# ----------------------------------------------------------------------------

def erik(expr):
    f = Face("erik")
    f.base()
    if expr == "neutral":
        f.brows(19, 20)
        f.eyes()
        f.mouth_line(w=14)
    elif expr == "proud":           # chin-up beaming: happy eyes, raised brows, closed grin
        f.brows(15, 17, arch=1.0)
        f.happy_eyes()
        f.mouth_smile(w=26, y=45, depth=6, t=3.5)
        f.blush()
    elif expr == "shocked":         # brows way up, pinprick pupils, tall O
        f.brows(12, 13, arch=1.5)
        f.eyes(rx=7.0, ry=8.0, pupil=2.0, glint=False)
        f.mouth_o(rx=6, ry=8, y=50)
        f.sweat()
    elif expr == "sad":             # inner brows up, looking down, frown, tear
        f.brows(14, 22)
        f.eyes(look=(0, 0.8), lid=0.35, lid_tilt=0.35)
        f.mouth_frown(w=16, y=53, depth=4)
        f.tear(0)
    elif expr == "curious":         # one brow up, glance sideways, small o
        f.brows(19, 20, r_in=13, r_out=14, arch=0.5)
        f.eyes(look=(0.9, -0.3))
        f.mouth_o(rx=3, ry=3.5, y=49, dx=3)
    elif expr == "inspired":        # wide sparkling eyes looking up, open smile
        f.brows(14, 15, arch=1.5)
        f.eyes(look=(0.2, -0.9), rx=6.5, ry=7.0, pupil=3.5, sparkle=True)
        f.mouth_open_smile(w=18, top=46, depth=8, tongue=False)
        f.sparkles()
    elif expr == "hyped":           # determined brows, intense eyes, big toothy grin
        f.brows(23, 16, t=5)
        f.eyes(pupil=2.6, low=0.15)
        f.mouth_teeth(w=30, y0=44, y1=54, curve=3)
        f.blush()
    elif expr == "confused":        # crooked brows, mismatched eyes, wavy mouth
        f.brows(23, 20, r_in=14, r_out=17)
        f.eyes(look=(-0.5, 0), which=(0,), low=0.25)
        f.eyes(look=(0.5, -0.4), which=(1,), rx=6.5, ry=7.5)
        f.mouth_wavy(w=20, y=50)
        f.sweat(x=8, y=12)
    elif expr == "delighted":       # happy eyes, huge laughing mouth
        f.brows(14, 16, arch=1.5)
        f.happy_eyes()
        f.mouth_open_smile(w=28, top=44, depth=12)
        f.blush()
    elif expr == "smug":            # half-lidded side glance, one brow up, smirk
        f.brows(20, 21, r_in=16, r_out=14)
        f.eyes(look=(0.8, 0.2), lid=0.5, lid_tilt=-0.15)
        f.mouth_smirk(w=18, y=49, lift=5)
    else:
        raise KeyError(expr)
    return f.c


def sofia(expr):
    f = Face("sofia", brow_t=4, lash=True, lip=(0.62, 0.20, 0.22))
    f.base(sideburns=False)
    f.fringe(HAIR["sofia"])
    if expr == "neutral":
        f.brows(20, 20)
        f.eyes()
        f.mouth_line(w=10)
    elif expr == "deadpan":         # heavy lids, flat brows, flat line
        f.brows(21, 21)
        f.eyes(lid=0.5, look=(0, 0.2))
        f.mouth_line(w=12, t=2.5)
    elif expr == "small_smile":     # still heavy-lidded, one corner up
        f.brows(20, 21)
        f.eyes(lid=0.4, low=0.12, look=(0, 0.1))
        f.mouth_smirk(w=12, y=49, lift=3, t=2.5)
    else:
        raise KeyError(expr)
    return f.c


def lasse(expr):
    grey = HAIR["lasse"]
    f = Face("lasse", brow_t=5, brow_c=grey)
    f.base(sideburns=False)
    f.wrinkles()
    beard = (0.84, 0.84, 0.81)
    if expr == "neutral":
        f.eyes(lid=0.25, low=0.1)
        f.brows(20, 21)
        f.short_beard(beard)
        f.mouth_line(w=10, y=49)
    elif expr == "sceptical":       # one brow crushed down, one up, squint, mouth to the side
        f.eyes(lid=0.45, low=0.2, which=(0,), lid_tilt=-0.2)
        f.eyes(lid=0.1, which=(1,))
        f.brows(24, 22, r_in=15, r_out=14)
        f.short_beard(beard)
        f.mouth_line(w=9, y=49, dx=4, tilt=1)
    elif expr == "surprised":       # brows up, round eyes, small o under the moustache
        f.eyes(rx=6.5, ry=7.5, pupil=2.2, glint=False)
        f.brows(13, 14, arch=1.5)
        f.short_beard(beard, droop=1)
        f.mouth_o(rx=4, ry=4.5, y=50)
    elif expr == "grin":            # crinkled eyes, teeth under the moustache
        f.happy_eyes()
        f.brows(17, 18, arch=1.0)
        f.short_beard(beard, droop=0)
        f.mouth_teeth(w=22, y0=47, y1=54, curve=2)
    else:
        raise KeyError(expr)
    return f.c


def revisions(expr):
    f = Face("revisions")
    f.base()
    f.stubble()
    if expr == "neutral":
        f.brows(20, 20)
        f.eyes()
        f.mouth_line(w=14)
    elif expr == "angry":           # steep V brows, small pupils, gritted teeth
        f.brows(26, 15, t=5)
        f.eyes(lid=0.3, lid_tilt=-0.5, pupil=2.4)
        f.mouth_teeth(w=22, y0=45, y1=53, grit=True)
        f.c.ellipse(9, 42, 4.5, 2.2, (0.90, 0.40, 0.36))
        f.c.ellipse(55, 42, 4.5, 2.2, (0.90, 0.40, 0.36))
    else:
        raise KeyError(expr)
    return f.c


def mats(expr):
    f = Face("mats", brow_t=5)
    f.base(sideburns=False, chin=False)
    beard = HAIR["mats"]
    if expr == "neutral":
        f.brows(19, 20)
        f.eyes()
        f.big_beard(beard)
        f.c.rect(27, 48, 37, 50, _mul(beard, 0.45))
    elif expr == "happy":
        f.brows(15, 17, arch=1.0)
        f.happy_eyes()
        f.big_beard(beard)
        f.mouth_open_smile(w=20, top=47, depth=8)
        f.blush(y=36, a=(12, 52))
    else:
        raise KeyError(expr)
    return f.c


def pelle(expr):
    f = Face("pelle", brow_t=5)
    f.base()
    f.stubble(y0=40)
    if expr == "neutral":
        f.brows(19, 20)
        f.eyes()
        f.mouth_line(w=14)
    elif expr == "happy":
        f.brows(16, 17, arch=1.0)
        f.happy_eyes()
        f.mouth_teeth(w=26, y0=44, y1=53, curve=3)
    else:
        raise KeyError(expr)
    return f.c


def worker(expr):
    f = Face("worker")
    f.base()
    if expr == "neutral":
        f.brows(20, 20)
        f.eyes(lid=0.15)
        f.mouth_line(w=12)
    else:
        raise KeyError(expr)
    return f.c


DRAW = {"erik": erik, "sofia": sofia, "lasse": lasse, "revisions": revisions, "mats": mats, "pelle": pelle,
        "worker": worker}


def draw(folder, expr) -> np.ndarray:
    """RGBA float array (64, 64, 4), row 0 = top."""
    return DRAW[folder](expr).rgba()


def save_png(arr, path):
    import bpy
    img = bpy.data.images.new(path.stem, arr.shape[1], arr.shape[0], alpha=True)
    img.pixels.foreach_set(np.ascontiguousarray(np.flipud(arr)).ravel())
    img.filepath_raw = str(path)
    img.file_format = "PNG"
    img.save()
    bpy.data.images.remove(img)


def write_faces(characters=None):
    """Write faces/<folder>/<expression>.png for the given characters (default: all).
    Returns {folder: [paths]}."""
    import common
    folders = sorted({FOLDER[c] for c in (characters or FOLDER)})
    out = {}
    for folder in folders:
        d = common.p("faces", folder)
        d.mkdir(parents=True, exist_ok=True)
        keep = set(EXPRESSIONS[folder])
        for old in d.glob("*.png"):            # stale expressions would sneak into the atlas
            if old.stem not in keep:
                old.unlink()
        out[folder] = []
        for expr in EXPRESSIONS[folder]:
            path = d / f"{expr}.png"
            save_png(draw(folder, expr), path)
            out[folder].append(path)
    return out


def sheet(folders=None, zoom=4, small=16):
    """Debug sheet: each face at 64 px x zoom, and nearest-sampled to `small` px
    (what a ~20 px tall head shows) x zoom. Row 0 = top."""
    folders = folders or list(EXPRESSIONS)
    rows = []
    for folder in folders:
        tiles = []
        for expr in EXPRESSIONS[folder]:
            a = draw(folder, expr)
            big = np.kron(a, np.ones((zoom, zoom, 1)))
            idx = (np.arange(small) * S / small + S / small / 2).astype(int)
            sm = a[idx][:, idx]
            sm = np.kron(sm, np.ones((zoom * S // small // 2, zoom * S // small // 2, 1)))
            col = np.ones((S * zoom + sm.shape[0] + 4, S * zoom + 4, 4), dtype=np.float32) * 0.2
            col[:S * zoom, :S * zoom] = big
            col[S * zoom + 4:S * zoom + 4 + sm.shape[0], :sm.shape[1]] = sm
            tiles.append(col)
        rows.append(np.concatenate(tiles, axis=1))
    w = max(r.shape[1] for r in rows)
    rows = [np.pad(r, ((0, 4), (0, w - r.shape[1]), (0, 0)), constant_values=0.2) for r in rows]
    return np.concatenate(rows, axis=0)
