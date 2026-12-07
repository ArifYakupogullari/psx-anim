"""PS1 game-menu style 2D screen overlays for "From Hybrid to Hive" (shooting script S12).

Everything is drawn at the render size (480x270) into float32 RGBA arrays (H, W, 4),
straight (not premultiplied) alpha, row 0 = top, so one overlay pixel = one render pixel.
Text uses the project's 5x7 font (pixfont.py) at integer scales; colours sit on the 32
levels per channel of the dithered render (15-bit colour), gradients and glows use the
PS1 4x4 ordered-dither table. Pure numpy: no bpy, no Pillow (write_png() uses zlib).

Layers of this module:
  palette, easing, PNG writer
  primitives: rect, line, polygon / circle / rounded-rect masks, bevelled box, glow, sprites
  text: proportional pixel text with lower case and descenders, wrapping, typewriter
  icons: 16x16 sprites (character art or drawn procedurally, auto-outlined)
  elements: one function per S12 element; each takes the canvas, the element's own
            frame counter t (0 = first frame it is on screen, < 0 = not yet) and positions.

Written for this project (no third-party code, glyph or icon data).
"""
from __future__ import annotations

import math
import struct
import zlib

import numpy as np

import pixfont

W, H = 480, 270

# ----------------------------------------------------------------------------------------
# palette (sRGB, snapped to the render's 32 levels per channel)
# ----------------------------------------------------------------------------------------


def q5(v):
    """0..255 -> the nearest of the 32 PS1 15-bit levels."""
    return int(round(round(v * 31 / 255) * 255 / 31))


def rgb(r, g, b):
    return np.array([q5(r), q5(g), q5(b)], np.float32) / 255.0


def frgb(c):
    return rgb(*(c_ * 255 for c_ in c[:3]))


try:  # ladder colours shared with the 3D blocks (site_layout.py is plain data, no bpy)
    import site_layout as _L
    _STEP = dict(_L.STEP_COLORS)
    _HYB = tuple(_L.HYBRID_GREY)
except Exception:  # pragma: no cover - fallback copy of the same values
    _STEP = {3: (0.12, 0.2, 0.42), 4: (0.18, 0.42, 0.78), 5: (0.1, 0.55, 0.56), 6: (0.32, 0.64, 0.28)}
    _HYB = (0.55, 0.56, 0.58)

P = dict(
    K=rgb(10, 10, 18),          # outlines, shadows
    ink=rgb(22, 26, 52),        # dark text on paper
    panel=rgb(30, 38, 74),      # box gradient top
    panel2=rgb(6, 8, 22),       # box gradient bottom
    hi=rgb(206, 210, 230),      # bevel light edge
    lo=rgb(64, 68, 100),        # bevel dark edge
    W=rgb(248, 248, 248),
    paper=rgb(250, 248, 236),   # speech bubbles
    g1=rgb(200, 200, 208), g2=rgb(140, 142, 150), g3=rgb(86, 88, 98), g4=rgb(44, 46, 58),
    sub=rgb(255, 222, 66),      # subtitle yellow
    Y=rgb(255, 214, 48), Yd=rgb(196, 140, 20),
    O=rgb(255, 124, 24), Od=rgb(180, 74, 12),
    R=rgb(230, 52, 40), Rd=rgb(140, 24, 22),
    GN=rgb(72, 238, 84), GNd=rgb(28, 128, 40),
    CY=rgb(100, 226, 255), CYd=rgb(24, 96, 140), CYk=rgb(8, 26, 48),
    A=rgb(255, 178, 36), Ad=rgb(168, 92, 10),
    B=rgb(70, 140, 255), Bl=rgb(150, 196, 255),
    skin=rgb(236, 182, 134), skin2=rgb(186, 124, 84),
    brown=rgb(112, 76, 46),
    L0=frgb(_HYB), L3=frgb(_STEP[3]), L4=frgb(_STEP[4]), L5=frgb(_STEP[5]), L6=frgb(_STEP[6]),
)
LEVEL = {0: P["L0"], 3: P["L3"], 4: P["L4"], 5: P["L5"], 6: P["L6"]}


def mix(a, b, t):
    return np.asarray(a, np.float32) * (1 - t) + np.asarray(b, np.float32) * t


def shade(c, k):
    return np.clip(np.asarray(c, np.float32) * k, 0, 1)


# PS1 ordered-dither table (8-bit units, added before truncating to 5 bits); same table
# as psx.py's compositor. BAYER is the classic 4x4 threshold matrix for alpha stipple.
PS1_DITHER = np.array([[-4, 0, -3, 1], [2, -2, 3, -1], [-3, 1, -4, 0], [3, -1, 2, -2]], np.float32)
BAYER = (np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]], np.float32) + 0.5) / 16


def dither_rgb(arr, x0=0, y0=0):
    """Quantise an (h, w, 3) 0..1 array to 5 bits with the PS1 dither (screen-locked)."""
    h, w = arr.shape[:2]
    d = np.roll(np.roll(PS1_DITHER, -(y0 % 4), 0), -(x0 % 4), 1)
    d = np.tile(d, (h // 4 + 1, w // 4 + 1))[:h, :w, None]
    v = np.clip(np.floor((arr * 255 + d + 4) / 8), 0, 31)   # +4: round instead of truncate
    return (v * 255 / 31 / 255).astype(np.float32)


def dither_alpha(a, x0=0, y0=0, levels=4):
    """Stipple a smooth alpha ramp into a few levels with the Bayer matrix (PS1 has no smooth alpha)."""
    h, w = a.shape
    b = np.roll(np.roll(BAYER, -(y0 % 4), 0), -(x0 % 4), 1)
    b = np.tile(b, (h // 4 + 1, w // 4 + 1))[:h, :w]
    return np.clip(np.floor(a * levels + b) / levels, 0, 1).astype(np.float32)


# ----------------------------------------------------------------------------------------
# easing / timing
# ----------------------------------------------------------------------------------------

def clamp01(x):
    return max(0.0, min(1.0, float(x)))


def ease_out(t):
    t = clamp01(t)
    return 1 - (1 - t) ** 2


def ease_in(t):
    t = clamp01(t)
    return t * t


def ease_io(t):
    t = clamp01(t)
    return t * t * (3 - 2 * t)


def pop_scale(t):
    """Scale of a popping element: small, overshoot, settle (stepped, PS1 style)."""
    return {0: 0.45, 1: 1.14, 2: 0.96}.get(int(t), 1.0) if t >= 0 else 0.0


def lerp(a, b, t):
    return a + (b - a) * t


# ----------------------------------------------------------------------------------------
# canvas + PNG
# ----------------------------------------------------------------------------------------

def canvas(w=W, h=H, color=None):
    img = np.zeros((h, w, 4), np.float32)
    if color is not None:
        img[..., :3] = color
        img[..., 3] = 1.0
    return img


def to_rgba8(img):
    """Float canvas -> uint8 RGBA, colour snapped to 5-bit levels; empty pixels are (0,0,0,0)."""
    a = np.clip(img[..., 3], 0, 1)
    c = np.round(np.round(np.clip(img[..., :3], 0, 1) * 31) * 255 / 31)
    out = np.zeros(img.shape[:2] + (4,), np.uint8)
    out[..., :3] = c.astype(np.uint8)
    out[..., 3] = np.round(a * 255).astype(np.uint8)
    out[out[..., 3] == 0] = 0
    return out


def write_png(path, img, level=6):
    """Write an RGBA image (float canvas or uint8 (h, w, 4) / (h, w, 3)) as PNG (zlib, no deps)."""
    a = img if img.dtype == np.uint8 else to_rgba8(img)
    h, w, ch = a.shape
    color_type = {3: 2, 4: 6}[ch]
    raw = np.zeros((h, w * ch + 1), np.uint8)
    raw[:, 1:] = a.reshape(h, w * ch)

    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, color_type, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw.tobytes(), level)) + chunk(b"IEND", b"")
    with open(path, "wb") as fh:
        fh.write(png)


def over_into(dst, src):
    """Composite canvas src over canvas dst (same size), in place on dst."""
    _over(dst, src[..., :3], src[..., 3])
    return dst


def _over(dst, col, a):
    """In place: paint colour col ((3,) or (h, w, 3)) with alpha a (h, w) over dst (h, w, 4)."""
    if not np.any(a > 0):
        return
    da = dst[..., 3]
    oa = a + da * (1 - a)
    safe = np.where(oa > 0, oa, 1.0)
    col = np.asarray(col, np.float32)
    if col.ndim == 1:
        col = col[None, None, :]
    dst[..., :3] = (col * a[..., None] + dst[..., :3] * (da * (1 - a))[..., None]) / safe[..., None]
    dst[..., 3] = oa


def blend(img, x, y, alpha, color, a=1.0):
    """Paint color through the local alpha mask `alpha` (h, w) placed with its top-left at (x, y)."""
    alpha = np.asarray(alpha, np.float32)
    h, w = alpha.shape
    x, y = int(x), int(y)
    X0, Y0, X1, Y1 = max(x, 0), max(y, 0), min(x + w, img.shape[1]), min(y + h, img.shape[0])
    if X1 <= X0 or Y1 <= Y0:
        return
    al = alpha[Y0 - y:Y1 - y, X0 - x:X1 - x] * a
    col = np.asarray(color, np.float32)
    if col.ndim == 3:
        col = col[Y0 - y:Y1 - y, X0 - x:X1 - x]
    _over(img[Y0:Y1, X0:X1], col, al)


# ----------------------------------------------------------------------------------------
# primitives
# ----------------------------------------------------------------------------------------

def rect(img, x0, y0, x1, y1, color, a=1.0):
    """Filled rectangle, x1/y1 exclusive."""
    x0, y0, x1, y1 = int(x0), int(y0), int(x1), int(y1)
    if x1 > x0 and y1 > y0:
        blend(img, x0, y0, np.ones((y1 - y0, x1 - x0), np.float32), color, a)


def frame(img, x0, y0, x1, y1, color, a=1.0, t=1):
    rect(img, x0, y0, x1, y0 + t, color, a)
    rect(img, x0, y1 - t, x1, y1, color, a)
    rect(img, x0, y0 + t, x0 + t, y1 - t, color, a)
    rect(img, x1 - t, y0 + t, x1, y1 - t, color, a)


def line_points(x0, y0, x1, y1):
    n = int(max(abs(x1 - x0), abs(y1 - y0))) + 1
    xs = np.round(np.linspace(x0, x1, n)).astype(int)
    ys = np.round(np.linspace(y0, y1, n)).astype(int)
    return xs, ys


def line(img, x0, y0, x1, y1, color, a=1.0, w=1, dash=None, phase=0):
    """Pixel line (DDA). dash=(on, off) in pixels, phase shifts the pattern (marching ants)."""
    xs, ys = line_points(x0, y0, x1, y1)
    if dash:
        on, off = dash
        keep = ((np.arange(len(xs)) + phase) % (on + off)) < on
        xs, ys = xs[keep], ys[keep]
    if len(xs) == 0:
        return
    bx0, by0 = xs.min() - w, ys.min() - w
    m = np.zeros((ys.max() - by0 + w + 1, xs.max() - bx0 + w + 1), np.float32)
    o = -(w // 2)
    for dy in range(w):
        for dx in range(w):
            m[ys - by0 + o + dy, xs - bx0 + o + dx] = 1
    blend(img, bx0, by0, m, color, a)


def polyline(img, pts, color, a=1.0, w=1, dash=None, phase=0):
    for (xa, ya), (xb, yb) in zip(pts[:-1], pts[1:]):
        line(img, xa, ya, xb, yb, color, a, w, dash, phase)


def _grid(x0, y0, x1, y1):
    ys, xs = np.mgrid[y0:y1, x0:x1]
    return xs + 0.5, ys + 0.5


def poly_mask(pts):
    """Even-odd filled polygon -> (x0, y0, mask) tested at pixel centres."""
    pts = [(float(x), float(y)) for x, y in pts]
    x0 = int(math.floor(min(p[0] for p in pts))) - 1
    y0 = int(math.floor(min(p[1] for p in pts))) - 1
    x1 = int(math.ceil(max(p[0] for p in pts))) + 2
    y1 = int(math.ceil(max(p[1] for p in pts))) + 2
    px, py = _grid(x0, y0, x1, y1)
    inside = np.zeros(px.shape, bool)
    for (xi, yi), (xj, yj) in zip(pts, pts[1:] + pts[:1]):
        if yi == yj:
            continue
        cond = (yi > py) != (yj > py)
        xc = (xj - xi) * (py - yi) / (yj - yi) + xi
        inside ^= cond & (px < xc)
    return x0, y0, inside.astype(np.float32)


def poly(img, pts, color, a=1.0):
    x0, y0, m = poly_mask(pts)
    blend(img, x0, y0, m, color, a)


def circle_mask(cx, cy, r, ring=None):
    x0, y0 = int(math.floor(cx - r)) - 1, int(math.floor(cy - r)) - 1
    x1, y1 = int(math.ceil(cx + r)) + 2, int(math.ceil(cy + r)) + 2
    px, py = _grid(x0, y0, x1, y1)
    d = np.hypot(px - cx, py - cy)
    m = d <= r
    if ring is not None:
        m &= d > r - ring
    return x0, y0, m.astype(np.float32)


def circle(img, cx, cy, r, color, a=1.0, ring=None):
    x0, y0, m = circle_mask(cx, cy, r, ring)
    blend(img, x0, y0, m, color, a)


def rrect_mask(w, h, r):
    """Rounded rectangle mask of size (h, w) with pixel-art corners of radius r."""
    m = np.ones((h, w), np.float32)
    if r <= 0:
        return m
    r = min(r, w // 2, h // 2)
    yy, xx = np.mgrid[0:r, 0:r]
    corner = (np.hypot(r - xx - 0.5, r - yy - 0.5) <= r + 0.15).astype(np.float32)
    m[:r, :r] = corner
    m[:r, w - r:] = corner[:, ::-1]
    m[h - r:, :r] = corner[::-1, :]
    m[h - r:, w - r:] = corner[::-1, ::-1]
    return m


def dilate(m, k=1):
    """Square dilation of a 0/1 mask by k pixels (array grows by k on every side)."""
    h, w = m.shape
    out = np.zeros((h + 2 * k, w + 2 * k), np.float32)
    for dy in range(2 * k + 1):
        for dx in range(2 * k + 1):
            out[dy:dy + h, dx:dx + w] = np.maximum(out[dy:dy + h, dx:dx + w], m)
    return out


def dilate_plus(m):
    """4-neighbour (plus-shaped) dilation by 1 px; array grows by 1 on every side."""
    h, w = m.shape
    out = np.zeros((h + 2, w + 2), np.float32)
    out[1:-1, 1:-1] = m
    out[:-2, 1:-1] = np.maximum(out[:-2, 1:-1], m)
    out[2:, 1:-1] = np.maximum(out[2:, 1:-1], m)
    out[1:-1, :-2] = np.maximum(out[1:-1, :-2], m)
    out[1:-1, 2:] = np.maximum(out[1:-1, 2:], m)
    return out


def gradient(w, h, c_top, c_bot, x0=0, y0=0):
    """Vertical gradient (h, w, 3), PS1-dithered to 5 bits."""
    t = np.linspace(0, 1, max(h, 1), dtype=np.float32)[:, None, None]
    g = np.asarray(c_top, np.float32)[None, None] * (1 - t) + np.asarray(c_bot, np.float32)[None, None] * t
    return dither_rgb(np.broadcast_to(g, (h, w, 3)).copy(), x0, y0)


def box(img, x0, y0, x1, y1, a=0.78, top=None, bot=None, bevel=True, edge_hi=None, edge_lo=None):
    """PS1 menu panel: dithered gradient fill (translucent), black outline, light/dark bevel."""
    x0, y0, x1, y1 = int(x0), int(y0), int(x1), int(y1)
    w, h = x1 - x0, y1 - y0
    if w < 3 or h < 3:
        return
    top = P["panel"] if top is None else top
    bot = P["panel2"] if bot is None else bot
    m = rrect_mask(w, h, 2)
    blend(img, x0, y0, m, gradient(w, h, top, bot, x0, y0), a)
    if not bevel:
        return
    hi = P["hi"] if edge_hi is None else edge_hi
    lo = P["lo"] if edge_lo is None else edge_lo
    # outline: the rounded mask minus its 1 px erosion
    inner = np.zeros_like(m)
    inner[1:-1, 1:-1] = rrect_mask(w - 2, h - 2, 1)
    blend(img, x0, y0, m - inner * m, P["K"], 1.0)
    rect(img, x0 + 2, y0 + 1, x1 - 2, y0 + 2, hi, 0.9)
    rect(img, x0 + 1, y0 + 2, x0 + 2, y1 - 2, hi, 0.9)
    rect(img, x0 + 2, y1 - 2, x1 - 2, y1 - 1, lo, 0.9)
    rect(img, x1 - 2, y0 + 2, x1 - 1, y1 - 2, lo, 0.9)


def glow_rect(img, x0, y0, x1, y1, radius, color, a=0.7, inside=False):
    """Stippled halo around a rectangle (alpha falls off over `radius` px)."""
    gx0, gy0 = int(x0 - radius), int(y0 - radius)
    gx1, gy1 = int(x1 + radius), int(y1 + radius)
    px, py = _grid(gx0, gy0, gx1, gy1)
    dx = np.maximum(np.maximum(x0 - px, px - x1), 0)
    dy = np.maximum(np.maximum(y0 - py, py - y1), 0)
    d = np.hypot(dx, dy)
    al = a * np.clip(1 - d / max(radius, 1), 0, 1) ** 2
    if not inside:
        al[d == 0] = 0
    blend(img, gx0, gy0, dither_alpha(al, gx0, gy0), color)


def glow_circle(img, cx, cy, r0, r1, color, a=0.7):
    """Stippled radial glow from radius r0 (full) to r1 (zero)."""
    gx0, gy0 = int(cx - r1) - 1, int(cy - r1) - 1
    px, py = _grid(gx0, gy0, int(cx + r1) + 2, int(cy + r1) + 2)
    d = np.hypot(px - cx, py - cy)
    al = a * np.clip(1 - (d - r0) / max(r1 - r0, 1), 0, 1) ** 2
    blend(img, gx0, gy0, dither_alpha(al, gx0, gy0), color)


def veil(img, color, a):
    """Full-frame translucent tint (pause-menu dim), stippled when a is not a quarter step."""
    rect(img, 0, 0, img.shape[1], img.shape[0], color, a)


# ----------------------------------------------------------------------------------------
# text
# ----------------------------------------------------------------------------------------

def _rows(v):
    return np.array([[c == "#" for c in row] for row in v.split("|")], dtype=bool)


# Overlay-only variants: the shared comma sits above the baseline and reads as a full stop
# once a drop shadow is added, so overlays draw ',' and ';' with a tail under the baseline.
_LOCAL_GLYPHS = {",": _rows(".....|.....|.....|.....|.....|.##..|.##.."),
                 ";": _rows(".....|.##..|.##..|.....|.....|.##..|.##..")}
DESC = dict(getattr(pixfont, "DESCENDERS", {}))
DESC.update({",": _rows("..#..|.#..."), ";": _rows("..#..|.#...")})
SPACE_W = 3
_gcache: dict = {}


def _glyph(ch, prop=True):
    key = (ch, prop)
    if key in _gcache:
        return _gcache[key]
    g = _LOCAL_GLYPHS.get(ch, pixfont.GLYPHS.get(ch))
    if g is None:
        g = pixfont.GLYPHS.get(ch.upper(), pixfont.GLYPHS["?"])
    full = np.zeros((9, g.shape[1]), bool)
    full[:7] = g
    if ch in DESC:
        full[7:] = DESC[ch]
    if prop:
        if ch == " ":
            full = full[:, :SPACE_W]
        else:
            cols = np.where(full.any(axis=0))[0]
            full = full[:, cols[0]:cols[-1] + 1] if len(cols) else full[:, :1]
    _gcache[key] = full
    return full


def _line_glyphs(line, prop, spacing):
    gl, x = [], 0
    for ch in line:
        g = _glyph(ch, prop)
        gl.append((x, g))
        x += g.shape[1] + spacing
    return gl, max(x - spacing, 0)


def text_mask(text, scale=1, prop=True, spacing=1, line_gap=2, desc="auto", align="l", upto=None):
    """Boolean mask (top-down) of text in the 5x7 font. Mixed case; '\\n' = new line.

    prop: proportional widths (glyphs trimmed, space = 3 px); desc: reserve 2 rows under
    each line for descenders (True / False / 'auto' = if the text has any); align l/c/r per
    line; upto: draw only the first n characters (typewriter) but keep the full layout."""
    lines = text.split("\n")
    has_desc = desc is True or (desc == "auto" and any(c in DESC for c in text))
    lh = 9 if has_desc else 7
    laid = [_line_glyphs(ln, prop, spacing) for ln in lines]
    width = max([w for _, w in laid] + [1])
    height = len(lines) * (lh + line_gap) - line_gap
    m = np.zeros((height, width), bool)
    count = 0
    for li, (gl, lw) in enumerate(laid):
        ox = {"l": 0, "c": (width - lw) // 2, "r": width - lw}[align]
        y = li * (lh + line_gap)
        for x, g in gl:
            if upto is not None and count >= upto:
                break
            count += 1
            hh = min(g.shape[0], lh)
            m[y:y + hh, ox + x:ox + x + g.shape[1]] |= g[:hh]
    if scale > 1:
        m = np.kron(m, np.ones((scale, scale), bool))
    return m


def text_size(text, scale=1, **kw):
    m = text_mask(text, scale, **kw)
    return m.shape[1], m.shape[0]


def draw_text(img, text, x, y, color, scale=1, anchor="tl", shadow=None, outline=None, a=1.0,
              upto=None, **kw):
    """Draw text; anchor = t/c/b (vertical) + l/c/r (horizontal), e.g. 'tl', 'tc', 'cc', 'br'.

    shadow: colour of a 1-font-pixel drop shadow (down-right); outline: colour of a
    1-font-pixel outline. Returns the (x0, y0, x1, y1) box of the full text."""
    full = text_mask(text, scale, **kw)
    m = full if upto is None else text_mask(text, scale, upto=upto, **kw)
    h, w = full.shape
    x, y = int(round(x)), int(round(y))
    if anchor[1] == "c":
        x -= w // 2
    elif anchor[1] == "r":
        x -= w
    if anchor[0] == "c":
        y -= h // 2
    elif anchor[0] == "b":
        y -= h
    mf = m.astype(np.float32)
    if outline is not None:
        o = mf
        for _ in range(scale):
            o = dilate(o, 1)
        blend(img, x - scale, y - scale, o, outline, a)
    if shadow is not None:
        blend(img, x + scale, y + scale, mf, shadow, a)
    blend(img, x, y, mf, color, a)
    return x, y, x + w, y + h


def wrap(text, max_w, scale=1, **kw):
    """Greedy word wrap to max_w pixels; keeps explicit newlines."""
    out = []
    for para in text.split("\n"):
        cur = ""
        for word in para.split(" "):
            cand = (cur + " " + word).strip()
            if not cur or text_size(cand, scale, **kw)[0] <= max_w:
                cur = cand
            else:
                out.append(cur)
                cur = word
        out.append(cur)
    return "\n".join(out)


# ----------------------------------------------------------------------------------------
# sprites / icons
# ----------------------------------------------------------------------------------------

ART = {
    "K": P["K"], "W": P["W"], "w": P["g1"], "g": P["g2"], "G": P["g3"], "D": P["g4"],
    "Y": P["Y"], "y": P["Yd"], "O": P["O"], "o": P["Od"], "R": P["R"], "r": P["Rd"],
    "N": P["L3"], "B": P["L4"], "b": P["Bl"], "T": P["L5"], "E": P["L6"], "e": P["GN"],
    "S": P["skin"], "s": P["skin2"], "C": P["CY"], "c": P["CYd"], "A": P["A"], "M": P["brown"],
}


def sprite(rows):
    """Character art (list of equal-length strings, '.' = clear) -> (h, w, 4) RGBA."""
    h, w = len(rows), len(rows[0])
    s = np.zeros((h, w, 4), np.float32)
    for y, row in enumerate(rows):
        for x, ch in enumerate(row):
            if ch != ".":
                s[y, x, :3] = ART[ch]
                s[y, x, 3] = 1
    return s


def outline_sprite(s, color=None):
    """Add a 1 px (4-neighbour) outline around the opaque pixels, inside the same bounds."""
    color = P["K"] if color is None else color
    m = (s[..., 3] > 0).astype(np.float32)
    d = dilate_plus(m)[1:-1, 1:-1]
    ring = (d > 0) & (m == 0)
    out = s.copy()
    out[ring, :3] = color
    out[ring, 3] = 1
    return out


def blit(img, spr, x, y, scale=1, anchor="tl", a=1.0):
    """Draw a sprite at integer scale; anchor like draw_text ('cc' = centred on x, y)."""
    if scale != 1:
        spr = np.repeat(np.repeat(spr, scale, 0), scale, 1)
    h, w = spr.shape[:2]
    x, y = int(round(x)), int(round(y))
    if anchor[1] == "c":
        x -= w // 2
    elif anchor[1] == "r":
        x -= w
    if anchor[0] == "c":
        y -= h // 2
    elif anchor[0] == "b":
        y -= h
    blend(img, x, y, spr[..., 3], spr[..., :3], a)
    return x, y, x + w, y + h


def _icon_canvas(n=16):
    return canvas(n, n)


def _icon_handshake():
    s = _icon_canvas()
    poly(s, [(0, 8), (3, 6), (6, 10), (3, 13), (0, 13)], P["O"])              # left sleeve (hi-vis)
    poly(s, [(16, 3), (16, 9), (13, 10), (10, 6), (13, 3)], P["L3"])          # right sleeve (navy)
    poly(s, [(3, 6), (8, 4), (12, 7), (10, 12), (5, 12)], P["skin2"])         # lower hand
    poly(s, [(11, 5), (13, 8), (9, 11), (4, 11), (3, 8), (7, 5)], P["skin"])  # upper hand
    for x in (5, 7, 9):                                                        # finger gaps
        line(s, x, 8, x, 10, P["skin2"])
    rect(s, 7, 3, 10, 5, P["skin"])                                           # thumb on top
    rect(s, 0, 8, 3, 9, mix(P["O"], P["W"], 0.45))                            # reflective cuff
    return outline_sprite(s)


def _icon_bars():
    s = _icon_canvas()
    cols = [P["L3"], P["L4"], P["L5"], P["L6"]]
    for i, (hgt, c) in enumerate(zip([4, 6, 9, 12], cols)):
        x = 1 + i * 4
        rect(s, x, 15 - hgt, x + 3, 15, c)
        rect(s, x, 15 - hgt, x + 3, 16 - hgt, shade(c, 1.5))
    rect(s, 0, 15, 16, 16, P["W"])
    line(s, 1, 10, 11, 2, P["Y"], w=2)
    poly(s, [(9, 0), (15, 0), (15, 6)], P["Y"])
    return outline_sprite(s)


def _icon_team():
    s = _icon_canvas()
    for cx, top, hat, body in ((3.5, 1, P["Y"], P["O"]), (12.5, 1, P["W"], P["L5"]), (8, 4, P["L4"], P["L3"])):
        rect(s, int(cx - 3.5), top + 8, int(cx + 4.5), 16, body)       # shoulders
        circle(s, cx, top + 5.5, 2.6, P["skin"])                        # face
        rect(s, int(cx - 3), top + 2, int(cx + 4), top + 4, hat)        # hat
        rect(s, int(cx - 2), top + 1, int(cx + 3), top + 2, hat)
        rect(s, int(cx - 4), top + 4, int(cx + 5), top + 5, hat)        # brim
    return outline_sprite(s)


def _icon_target():
    s = _icon_canvas()
    for r, c in ((7.2, P["R"]), (5.4, P["W"]), (3.6, P["R"]), (1.8, P["W"])):
        circle(s, 7.5, 8.5, r, c)
    line(s, 8, 8, 14, 2, P["g4"], w=1)
    poly(s, [(12, 1), (15, 1), (15, 4), (14, 4), (14, 2), (12, 2)], P["Y"])
    return outline_sprite(s)


def _icon_safety():
    s = _icon_canvas()
    poly(s, [(8, 0.5), (15.6, 14.5), (0.4, 14.5)], P["Y"])
    rect(s, 7, 5, 9, 10, P["K"])
    rect(s, 7, 11, 9, 13, P["K"])
    return outline_sprite(s)


def _icon_bcf():
    s = _icon_canvas()
    circle(s, 8, 6, 5.6, P["O"])
    poly(s, [(3.2, 8), (12.8, 8), (8, 15.5)], P["O"])
    circle(s, 8, 6, 2.4, P["W"])
    return outline_sprite(s)


def _icon_truck():
    s = _icon_canvas()
    rect(s, 1, 3, 10, 12, P["W"])
    rect(s, 1, 3, 10, 4, P["g1"])
    rect(s, 10, 6, 15, 12, P["O"])
    rect(s, 11, 7, 14, 9, P["Bl"])
    circle(s, 4, 12.5, 2.2, P["K"])
    circle(s, 12, 12.5, 2.2, P["K"])
    rect(s, 4, 12, 5, 13, P["g2"])
    rect(s, 12, 12, 13, 13, P["g2"])
    return outline_sprite(s)


def _icon_scan():
    s = _icon_canvas()
    ox, oy = 2.5, 13.5
    for r in (5, 9, 13):
        x0, y0, m = circle_mask(ox, oy, r, ring=1.3)
        px, py = _grid(x0, y0, x0 + m.shape[1], y0 + m.shape[0])
        m = m * ((px >= ox) & (py <= oy))
        blend(s, x0, y0, m, P["GN"])
    for x, y in ((7, 4), (11, 9), (5, 8), (13, 5), (9, 12)):
        rect(s, x, y, x + 1, y + 1, P["W"])
    rect(s, 1, 12, 5, 15, P["Y"])
    return outline_sprite(s)


def _icon_progress(frac=0.75):
    s = _icon_canvas()
    circle(s, 7.5, 7.5, 7, P["g3"], ring=3)
    x0, y0, m = circle_mask(7.5, 7.5, 7, ring=3)
    px, py = _grid(x0, y0, x0 + m.shape[1], y0 + m.shape[0])
    ang = (np.degrees(np.arctan2(px - 7.5, -(py - 7.5))) + 360) % 360
    blend(s, x0, y0, m * (ang <= frac * 360), P["GN"])
    rect(s, 7, 6, 9, 10, P["W"])
    rect(s, 6, 7, 10, 9, P["W"])
    return outline_sprite(s)


def _icon_receipt():
    s = _icon_canvas()
    rect(s, 3, 1, 13, 13, P["paper"])
    for x in range(3, 13):
        if (x - 3) % 3 != 2:
            rect(s, x, 13, x + 1, 15 if (x - 3) % 3 == 1 else 14, P["paper"])
    for y in (3, 5, 7):
        rect(s, 5, y, 11 if y != 5 else 9, y + 1, P["g2"])
    rect(s, 5, 10, 11, 12, P["K"])
    return outline_sprite(s)


def _icon_check():
    s = _icon_canvas()
    line(s, 2, 8, 6, 12, P["GN"], w=3)
    line(s, 6, 12, 14, 3, P["GN"], w=3)
    return outline_sprite(s)


def _icon_hardhat():
    return sprite([
        "....KKKK....",
        "..KKYYYYKK..",
        ".KYWYYYYYYK.",
        ".KWYYYKYYYK.",
        ".KYYYYKYYYK.",
        "KKKKKKKKKKKK",
        "KYYYYYYYYYYK",
        "KKKKKKKKKKKK",
    ])


def _icon_spot():
    return sprite([
        "........KKK.",
        ".KKKKKKKYYYK",
        "KYYYYYYYYKYK",
        "KYYYYYYYYYYK",
        ".KKYKKKKYKK.",
        "..KYK..KYK..",
        "..KYK..KYK..",
        "..KK...KK...",
    ])


def _icon_warn_small():
    return sprite([
        "....K....",
        "...KYK...",
        "...KYK...",
        "..KYKYK..",
        "..KYKYK..",
        ".KYYKYYK.",
        ".KYYYYYK.",
        "KYYYKYYYK",
        "KKKKKKKKK",
    ])


def _icon_concrete():
    return sprite([
        "..KKKK..",
        "KKwwwwKK",
        "KwwwwwwK",
        "KKKwwKKK",
        "KgggGGGK",
        "KgggGGGK",
        "KgggGGGK",
        ".KKKKKK.",
    ])


def _icon_rebar():
    return sprite([
        "......KK",
        ".....KoK",
        "..KKKoKK",
        ".KoKoKoK",
        "KoKoKoK.",
        "KKoKoK..",
        "KoKKK...",
        "KK......",
    ])


def _icon_board():
    return sprite([
        "........",
        ".KKKKKKK",
        "KWWWWWWK",
        "KKKKKKKK",
        "KwwwwwwK",
        "KKKKKKKK",
        "KgggggwK",
        "KKKKKKKK",
    ])


CURSOR = sprite([
    "K...........",
    "KK..........",
    "KWK.........",
    "KWWK........",
    "KWWWK.......",
    "KWWWWK......",
    "KWWWWWK.....",
    "KWWWWWWK....",
    "KWWWWWWWK...",
    "KWWWWWWWWK..",
    "KWWWWWKKKKK.",
    "KWWKWWK.....",
    "KWK.KWWK....",
    "KK..KWWK....",
    "K....KWWK...",
    ".....KWWK...",
    "......KK....",
])

_ICONS = {}


def icon(name):
    """16x16 (or smaller) RGBA icon by name; cached."""
    if name not in _ICONS:
        _ICONS[name] = {
            "handshake": _icon_handshake, "bars": _icon_bars, "team": _icon_team, "target": _icon_target,
            "safety": _icon_safety, "bcf": _icon_bcf, "truck": _icon_truck, "scan": _icon_scan,
            "progress": _icon_progress, "receipt": _icon_receipt, "check": _icon_check,
            "hardhat": _icon_hardhat, "spot": _icon_spot, "warn": _icon_warn_small,
            "concrete": _icon_concrete, "rebar": _icon_rebar, "board": _icon_board,
        }[name]()
    return _ICONS[name]


ICON_NAMES = ["handshake", "bars", "team", "target", "safety", "bcf", "truck", "scan", "progress",
              "receipt", "check", "hardhat", "spot", "warn", "concrete", "rebar", "board"]


def sparkle(img, x, y, t, color=None, size=2):
    """Small plus-shaped twinkle; size shrinks with t (0..3), gone after."""
    color = P["W"] if color is None else color
    s = {0: size, 1: size + 1, 2: size, 3: 1}.get(int(t), 0)
    if s <= 0:
        return
    rect(img, x - s, y, x + s + 1, y + 1, color)
    rect(img, x, y - s, x + 1, y + s + 1, color)


# ----------------------------------------------------------------------------------------
# elements
# ----------------------------------------------------------------------------------------
SAFE_X, SAFE_Y = 8, 8


def subtitle(img, text, y_bottom=260, scale=1):
    """Narrator subtitle: yellow mixed-case text on a dark translucent strip, bottom centre.
    scale 2: the short cut's big phone-readable captions (a few words at a time)."""
    tw, th = text_size(text, scale, desc=True)
    px, py = 6 * scale, 3 * scale
    bw, bh = tw + 2 * px, th + 2 * py - 1
    x0, y0 = (W - bw) // 2, y_bottom - bh
    m = rrect_mask(bw, bh, 2)
    blend(img, x0, y0, m, gradient(bw, bh, rgb(20, 22, 40), rgb(4, 4, 12), x0, y0), 0.84)
    rect(img, x0 + 2, y0, x0 + bw - 2, y0 + 1, P["sub"], 0.35)
    draw_text(img, text, x0 + px, y0 + py, P["sub"], scale=scale, shadow=P["K"], desc=True)


def caption_banner(img, text, t, y=22, accent=None):
    """Large white caption on a full-width translucent band that wipes in from the centre."""
    if t < 0:
        return
    accent = P["Y"] if accent is None else accent
    th = text_size(text, 2)[1]
    bh = th + 14
    grow = ease_out(t / 6)
    half = int(W / 2 * grow)
    if half < 2:
        return
    x0, x1 = W // 2 - half, W // 2 + half
    blend(img, x0, y, np.ones((bh, x1 - x0), np.float32), gradient(x1 - x0, bh, rgb(30, 34, 70), rgb(6, 6, 20), x0, y), 0.74)
    rect(img, x0, y, x1, y + 1, P["K"])
    rect(img, x0, y + 1, x1, y + 2, accent, 0.9)
    rect(img, x0, y + bh - 2, x1, y + bh - 1, P["lo"], 0.9)
    rect(img, x0, y + bh - 1, x1, y + bh, P["K"])
    if t >= 5:
        n = len(text.replace("\n", ""))
        upto = min(n, int((t - 5) * 2) + 1)
        box_ = draw_text(img, text, W // 2, y + 7, P["W"], 2, "tc", shadow=P["K"], upto=upto)
        if upto >= n:   # twinkles either side once the text is complete
            k = (t - 5 - n // 2) % 24
            sparkle(img, box_[0] - 12, y + bh // 2, k // 2, accent)
            sparkle(img, box_[2] + 11, y + bh // 2, ((k + 12) % 24) // 2, accent)


# ---- tablet screens (1.2 model, 8.5 report) ---------------------------------------------

def _wire_segments():
    """Building (40 x 16 m, 6 storeys of 3.3 m) + ground grid + crane, as 3D segments (x, y, z)."""
    segs = []
    hw, hd = 20.0, 8.0
    zs = [i * 3.3 for i in range(7)]
    c = [(-hw, -hd), (hw, -hd), (hw, hd), (-hw, hd)]
    for z in zs:
        for i in range(4):
            segs.append(((c[i][0], c[i][1], z), (c[(i + 1) % 4][0], c[(i + 1) % 4][1], z), "b"))
    for x, y in c + [(0, -hd), (0, hd), (-10, -hd), (10, -hd), (-10, hd), (10, hd)]:
        segs.append(((x, y, 0), (x, y, zs[-1]), "b"))
    for g in range(-24, 25, 8):
        segs.append(((g, -24, 0), (g, 24, 0), "g"))
        segs.append(((-24, g, 0), (24, g, 0), "g"))
    segs += [((25, 0, 0), (25, 0, 24), "c"), ((19, 0, 23), (36, 0, 23), "c"), ((25, 0, 24), (33, 0, 23), "c"),
             ((25, 0, 24), (20, 0, 23), "c")]
    return segs


_WIRE = _wire_segments()


def tablet_model_screen(w, h, f, period=180, header=True):
    """Opaque screen content (h, w, 4): dark blue screen, slowly spinning wireframe building."""
    s = canvas(w, h, P["CYk"])
    s[::2, :, :3] *= 0.8                                   # scanlines
    yaw = 2 * math.pi * f / period + 0.6
    el = math.radians(24)
    cy_, sy_ = math.cos(yaw), math.sin(yaw)
    ce, se = math.cos(el), math.sin(el)
    top = 9 if (header and h >= 40) else 0
    k = min(w / 64.0, (h - top) / 32.0)
    ox, oy = w / 2, top + (h - top) * 0.74

    def proj(p):
        x, y, z = p
        xr = x * cy_ - y * sy_
        yr = x * sy_ + y * cy_
        return ox + k * xr, oy - k * (z * ce + yr * se), yr

    for a3, b3, kind in _WIRE:
        ax, ay, ad = proj(a3)
        bx, by, bd = proj(b3)
        if kind == "g":
            col, al = P["CYd"], 0.8
        elif kind == "c":
            col, al = P["Y"], 1.0
        else:
            col, al = (P["CY"], 1.0) if (ad + bd) < 0 else (mix(P["CY"], P["CYd"], 0.6), 1.0)
        line(s, ax, ay, bx, by, col, al)
    if top:
        rect(s, 0, 0, w, top, P["CYd"])
        draw_text(s, "BIM", 3, 1, P["W"])
        for i in range(3):
            rect(s, w - 6 - i * 5, 3, w - 3 - i * 5, 6, P["CY"])
    s[..., 3] = 1
    return s


def tablet_model(img, rect_, t, f):
    """1.2: the tablet screen at rect_ (x0, y0, x1, y1): CRT power-on, spinning model, glow + rays."""
    if t < 0 or rect_ is None:
        return
    x0, y0, x1, y1 = [int(round(v)) for v in rect_]
    w, h = x1 - x0, y1 - y0
    if w < 4 or h < 4:
        return
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    if t < 8:   # CRT power-on: a bright line that opens vertically
        hh = max(1, int(h * ease_out(t / 8) / 2))
        glow_rect(img, x0, cy - hh, x1, cy + hh, 6, P["CY"], 0.6)
        rect(img, x0, int(cy - hh), x1, int(cy + hh), P["W"])
        return
    # god-rays: three thin stippled wedges fanning up from the screen
    for i, ang in enumerate((-28, 0, 26)):
        a = math.radians(ang + 3 * math.sin((f + i * 20) / 25))
        L = 60 + 10 * i
        tipx, tipy = cx + L * math.sin(a), y0 - L * math.cos(a)
        spread = 0.18
        p1 = (cx + w * 0.3 * math.sin(a - 1.4), y0 + 2)
        p2 = (cx + w * 0.3 * math.sin(a + 1.4), y0 + 2)
        p3 = (tipx + L * spread, tipy)
        p4 = (tipx - L * spread, tipy)
        gx0, gy0, m = poly_mask([p1, p2, p3, p4])
        px, py = _grid(gx0, gy0, gx0 + m.shape[1], gy0 + m.shape[0])
        fade = np.clip((py - tipy) / max(y0 - tipy, 1), 0, 1) * 0.45
        blend(img, gx0, gy0, dither_alpha(m * fade, gx0, gy0), P["CY"])
    pulse = 0.55 + 0.1 * math.sin(f / 9)
    glow_rect(img, x0, y0, x1, y1, max(8, w // 6), P["CY"], pulse)
    scr = tablet_model_screen(w, h, f)
    blend(img, x0, y0, np.ones((h, w), np.float32), scr[..., :3])


def tablet_report_screen(w, h, t):
    """Opaque 8.5 screen content: PROGRESS REPORT / DONE + check / four zone chips (3 ahead, 1 behind)."""
    s = canvas(w, h, rgb(10, 30, 26))
    s[::2, :, :3] *= 0.82
    if t < 0:
        return s
    big = w >= 100
    sc = 2 if big else 1
    y = 3 * sc
    draw_text(s, "PROGRESS", w // 2, y, P["W"], sc, "tc")
    y += 9 * sc
    draw_text(s, "REPORT:", w // 2, y, P["W"], sc, "tc")
    y += 10 * sc
    dw = text_size("DONE", sc)[0]
    gx = (w - (16 * sc + 2 * sc + dw)) // 2
    blit(s, icon("check"), gx, y - 2 * sc, sc)
    draw_text(s, "DONE", gx + 18 * sc, y + 3 * sc, P["GN"], sc, shadow=P["K"])
    y += 17 * sc
    cw = (w - 8 * sc) // 4 - 2 * sc
    for i in range(4):
        x = 4 * sc + i * (cw + 2 * sc) + sc
        ok = i < 3
        if t < 6 + i * 3:
            continue
        rect(s, x, y, x + cw, y + 10 * sc, P["GNd"] if ok else P["Rd"])
        frame(s, x, y, x + cw, y + 10 * sc, P["GN"] if ok else P["R"])
        mx = x + cw / 2
        if ok:
            poly(s, [(mx, y + 2 * sc), (mx + 3 * sc, y + 7 * sc), (mx - 3 * sc, y + 7 * sc)], P["W"])
        else:
            poly(s, [(mx, y + 8 * sc), (mx + 3 * sc, y + 3 * sc), (mx - 3 * sc, y + 3 * sc)], P["W"])
    y += 12 * sc
    for txt in ("3 ZONES AHEAD, 1 BEHIND", "3 AHEAD, 1 BEHIND"):
        if y + 7 <= h and text_size(txt)[0] <= w - 4:
            draw_text(s, txt, w // 2, y, P["g1"], 1, "tc")
            break
    s[..., 3] = 1
    return s


def tablet_report(img, rect_, t, f, screen=True):
    """8.5: tablet glows on the desk, then a readable pop-up report with a leader line.
    screen=False: leave the tablet itself to the 3D texture, draw only the pop-up."""
    if t < 0 or rect_ is None:
        return
    x0, y0, x1, y1 = [int(round(v)) for v in rect_]
    w, h = max(x1 - x0, 2), max(y1 - y0, 2)
    if screen:
        glow_rect(img, x0, y0, x1, y1, max(8, w // 3), P["GN"], 0.5 + 0.08 * math.sin(f / 7))
        if w >= 120:   # big enough: draw the screen itself
            scr = tablet_report_screen(w, h, t)
            blend(img, x0, y0, np.ones((h, w), np.float32), scr[..., :3])
            return
        rect(img, x0, y0, x0 + w, y0 + h, rgb(40, 120, 90), 0.85)
        blit(img, icon("check"), (x0 + x1) / 2, (y0 + y1) / 2, 1, "cc", a=1.0 if h >= 12 else 0.0)
    tp = t - 10
    if tp < 0:
        return
    pw, ph = 206, 62
    px0 = int(np.clip((x0 + x1) / 2 - pw / 2, SAFE_X, W - SAFE_X - pw))
    py0 = y0 - ph - 18
    if py0 < SAFE_Y:
        py0 = min(y1 + 18, H - 40 - ph)
    leader_y = py0 + ph if py0 < y0 else py0
    line(img, (x0 + x1) / 2, y0 if py0 < y0 else y1, (x0 + x1) / 2, leader_y, P["GN"], 0.9, dash=(2, 1), phase=-f)
    _window(img, px0, py0, px0 + pw, py0 + ph, tp, accent=P["GN"])
    if tp < 5:
        return
    draw_text(img, "PROGRESS REPORT:", px0 + 8, py0 + 7, P["W"], 1, shadow=P["K"])
    blit(img, icon("check"), px0 + 8, py0 + 18, 1)
    draw_text(img, "DONE", px0 + 28, py0 + 19, P["GN"], 2, shadow=P["K"])
    if tp >= 9:
        for i in range(4):
            if tp < 9 + 2 * i:
                continue
            cx0 = px0 + 8 + i * 13
            ok = i < 3
            rect(img, cx0, py0 + 42, cx0 + 11, py0 + 53, P["GNd"] if ok else P["Rd"])
            frame(img, cx0, py0 + 42, cx0 + 11, py0 + 53, P["GN"] if ok else P["R"])
            mx = cx0 + 5.5
            if ok:
                poly(img, [(mx, py0 + 44), (mx + 3.5, py0 + 50), (mx - 3.5, py0 + 50)], P["W"])
            else:
                poly(img, [(mx, py0 + 51), (mx + 3.5, py0 + 45), (mx - 3.5, py0 + 45)], P["W"])
        draw_text(img, "3 ZONES AHEAD, 1 BEHIND", px0 + 64, py0 + 44, P["g1"], 1, shadow=P["K"],
                  upto=int((tp - 15) * 2) if tp >= 15 else 0)


def _window(img, x0, y0, x1, y1, t, accent=None, opening=5):
    """A menu box that opens from its centre line over `opening` frames."""
    if t < 0:
        return
    k = ease_out((t + 1) / opening)
    cy = (y0 + y1) / 2
    hh = max(2, (y1 - y0) * k / 2)
    box(img, x0, int(cy - hh), x1, int(cy + hh))
    if accent is not None and k >= 1:
        rect(img, x0 + 3, y0 + 3, x0 + 5, y1 - 3, accent, 0.9)


def tablet_texture(kind, size, f):
    """Square texture for the 3D tablet screen (opaque)."""
    if kind == "tablet_model":
        return tablet_model_screen(size, size, f, header=True)
    return tablet_report_screen(size, size, f)


# ---- 2.6 level card ---------------------------------------------------------------------

def _block(img, x, base, w, h, num, cracked, crack_k, seed):
    """One grey ladder block: front face, top and side in perspective, number, crack."""
    d = 7
    g = P["L0"]
    ytop = base - h
    poly(img, [(x, ytop), (x + d, ytop - d), (x + w + d, ytop - d), (x + w, ytop)], shade(g, 1.25))
    poly(img, [(x + w, ytop), (x + w + d, ytop - d), (x + w + d, base - d), (x + w, base)], shade(g, 0.62))
    blend(img, x, ytop, np.ones((h, w), np.float32), gradient(w, h, shade(g, 1.05), shade(g, 0.85), x, ytop))
    # outline
    for (ax, ay), (bx, by) in [((x, ytop), (x + d, ytop - d)), ((x + d, ytop - d), (x + w + d, ytop - d)),
                               ((x + w + d, ytop - d), (x + w + d, base - d)), ((x + w + d, base - d), (x + w, base)),
                               ((x + w, ytop), (x + w + d, ytop - d))]:
        line(img, ax, ay, bx, by, P["K"])
    frame(img, x, ytop, x + w + 1, base + 1, P["K"])
    draw_text(img, str(num), x + w // 2 - 3, ytop + h // 2 + 1, P["W"], 3, "cc", shadow=P["g4"])
    if cracked and crack_k > 0:
        rng = np.random.default_rng(seed)
        pts, cx_, cy_ = [], x + w * (0.70 + 0.12 * rng.random()), ytop
        pts.append((cx_, cy_))
        while cy_ < base - 2:
            cy_ += 3 + rng.integers(0, 4)
            cx_ += rng.integers(-3, 4)
            cx_ = float(np.clip(cx_, x + w * 0.62, x + w - 3))
            pts.append((cx_, min(cy_, base - 1)))
        nseg = max(1, int(round(len(pts) * crack_k)))
        sub = pts[:nseg + 1]
        polyline(img, [(px + 1, py) for px, py in sub], shade(g, 1.35))
        polyline(img, sub, P["K"])
        if crack_k >= 1 and len(pts) > 3:   # one branch
            bx_, by_ = pts[2]
            polyline(img, [(bx_, by_), (bx_ - 5, by_ + 3), (bx_ - 7, by_ + 7)], P["K"])


def level_card(img, t, caption, f=0):
    """2.6: dimmed frozen frame, three cracked grey blocks 0 1 2 drop in, then the caption."""
    if t < 0:
        return
    veil(img, rgb(6, 8, 18), 0.25 if t < 3 else 0.5)
    widths, heights = 46, [28, 40, 52]
    gap = 10
    total = 3 * widths + 2 * gap + 7
    x_start = (W - total) // 2
    base = 160
    for i in range(3):
        t_land = 10 + 12 * i
        tt = t - (t_land - 9)
        if tt < 0:
            continue
        if tt < 9:
            off = -(base + 20) * (1 - ease_in(tt / 9))
        else:
            off = {9: 0, 10: -4, 11: -2, 12: -1}.get(tt, 0)
        x = x_start + i * (widths + gap)
        _block(img, x, int(base + off), widths, heights[i], i, tt >= 9, clamp01((tt - 9) / 4 + 0.25), seed=7 + i)
        if 9 <= tt < 20:   # dust puff on landing
            k = tt - 9
            for j, (vx, vy) in enumerate(((-2.2, -0.9), (-1.4, -1.6), (2.4, -0.8), (1.6, -1.5), (-3.0, -0.3), (3.1, -0.4))):
                px_ = x + (0 if vx < 0 else widths) + vx * k
                py_ = base - 1 + vy * k + 0.12 * k * k
                if k < 8 or (k + j) % 2:
                    rect(img, px_, py_, px_ + 2, py_ + 2, P["g1"], 0.9)
    t_cap = 10 + 24 + 12
    if t >= t_cap:
        n = len(caption)
        draw_text(img, caption, W // 2, base + 14, P["W"], 2, "tc", outline=P["K"], upto=min(n, (t - t_cap) * 2 + 1))


# ---- 5.1 floating label ---------------------------------------------------------------------

def floating_label(img, text, pt, t, color=None):
    """'TOTAL BIM': a level-coloured tag that pops in above a point and bobs."""
    if t < 0 or pt is None:
        return
    color = P["L3"] if color is None else color
    tw, th = text_size(text, 2)
    bw, bh = tw + 12, th + 10
    s = pop_scale(t)
    cx = float(np.clip(pt[0], SAFE_X + bw / 2, W - SAFE_X - bw / 2))
    bob = -1 if (t // 12) % 2 else 0
    by1 = int(max(pt[1] - 10, SAFE_Y + bh + 1)) + bob
    w_, h_ = max(4, int(bw * s)), max(4, int(bh * s))
    x0, y0 = int(cx - w_ / 2), by1 - h_
    poly(img, [(cx - 7, by1 - 2), (cx + 7, by1 - 2), (cx, by1 + 8)], P["K"])
    poly(img, [(cx - 5, by1 - 2), (cx + 5, by1 - 2), (cx, by1 + 5)], color)
    box(img, x0, y0, x0 + w_, y0 + h_, a=0.95, top=shade(color, 1.3), bot=shade(color, 0.8),
        edge_hi=mix(color, P["W"], 0.6), edge_lo=shade(color, 0.45))
    if s == 1.0:
        draw_text(img, text, cx, y0 + 5, P["W"], 2, "tc", shadow=P["K"])
    if t < 14:
        for j, (dx, dy) in enumerate(((-1, -1), (1, -1), (-1, 1), (1, 1))):
            k = t + 2
            sparkle(img, cx + dx * (bw / 2 + k * 2), y0 + bh / 2 + dy * (bh / 2 + k), (t + j) // 4, P["Y"])


# ---- 6.2 RTS cursor, selection, wall info panel ----------------------------------------------

def route_tag(img, src, dst, label, t, f, color=None, label_at=None, anchor="br"):
    """6.2 (short cut): a piece of material knows where it goes. A ring on it, a dashed route that draws
    itself to its spot on the building with a dot running along it, a marker there and a small tag."""
    if t < 0:
        return
    color = P["CY"] if color is None else color
    (x0, y0), (x1, y1) = src, dst
    k = ease_out(min(1.0, t / 10))
    xe, ye = lerp(x0, x1, k), lerp(y0, y1, k)
    line(img, x0 + 1, y0 + 1, xe + 1, ye + 1, P["K"], 0.55, dash=(3, 2), phase=-f // 2)
    line(img, x0, y0, xe, ye, color, 0.95, dash=(3, 2), phase=-f // 2)
    r = 4 if (t // 8) % 2 else 3
    circle(img, x0, y0, r + 1, P["K"], 0.6, ring=2)
    circle(img, x0, y0, r, color, 0.95, ring=1)
    if t >= 10:
        u = ((t - 10) % 30) / 30
        circle(img, lerp(x0, x1, u), lerp(y0, y1, u), 1.6, P["W"])
        poly(img, [(x1, y1 - 4), (x1 + 4, y1), (x1, y1 + 4), (x1 - 4, y1)], P["K"])
        poly(img, [(x1, y1 - 3), (x1 + 3, y1), (x1, y1 + 3), (x1 - 3, y1)], color)
    if t >= 4:
        lx, ly = label_at if label_at else (x0 - 6, y0 - 4)
        tw, th = text_size(label)
        bx0 = lx - tw - 6 if anchor[1] == "r" else lx if anchor[1] == "l" else lx - (tw + 6) // 2
        by0 = ly - th - 5 if anchor[0] == "b" else ly
        box(img, bx0, by0, bx0 + tw + 6, by0 + th + 5, a=0.85, top=P["panel"], bot=P["panel2"],
            edge_hi=color, edge_lo=P["K"])
        draw_text(img, label, bx0 + 3, by0 + 3, P["W"], 1, shadow=P["K"], upto=(t - 4) * 3 + 1)


def rts_cursor(img, x, y, pressed=False):
    if pressed:
        blit(img, CURSOR, x + 1, y + 1)
        rect(img, x + 2, y + 3, x + 4, y + 9, P["g2"])
    else:
        blit(img, CURSOR, x, y)


def click_burst(img, x, y, t, color=None):
    if not 0 <= t < 10:
        return
    color = P["GN"] if color is None else color
    r = 3 + 2.2 * t
    al = 1.0 if t < 5 else 0.5
    pts = [(x, y - r), (x + r * 1.6, y), (x, y + r), (x - r * 1.6, y)]
    for a_, b_ in zip(pts, pts[1:] + pts[:1]):
        line(img, a_[0], a_[1], b_[0], b_[1], color, al)


def selection_rect(img, r, t, color=None, f=0):
    """Green RTS selection: thin outline + thick corner brackets; blinks in, then pulses."""
    if t < 0 or r is None:
        return
    color = P["GN"] if color is None else color
    if t < 8 and (t // 2) % 2:
        return
    x0, y0, x1, y1 = int(r[0]) - 2, int(r[1]) - 2, int(r[2]) + 2, int(r[3]) + 2
    c = color if (f // 8) % 2 == 0 or t < 8 else mix(color, P["W"], 0.35)
    frame(img, x0, y0, x1, y1, c, 0.75)
    L = max(4, min(8, (x1 - x0) // 4, (y1 - y0) // 4))
    for (cx, cy, sx, sy) in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)):
        xa, xb = sorted((cx, cx + sx * L))
        ya, yb = sorted((cy, cy + sy * L))
        rect(img, xa - (1 if sx > 0 else 0), cy - (1 if sy > 0 else 1), xb + 1, cy + 1, c)
        rect(img, cx - (1 if sx > 0 else 1), ya - (1 if sy > 0 else 0), cx + 1, yb + 1, c)


def selection_poly(img, pts, t, color=None, f=0):
    """Green selection drawn round a screen-space polygon (e.g. an isometric wall face)."""
    if t < 0 or not pts:
        return
    color = P["GN"] if color is None else color
    if t < 8 and (t // 2) % 2:
        return
    c = color if (f // 8) % 2 == 0 or t < 8 else mix(color, P["W"], 0.35)
    cx = sum(p[0] for p in pts) / len(pts)
    cy = sum(p[1] for p in pts) / len(pts)
    grown = []
    for x, y in pts:                      # push each corner 2 px away from the centre
        dx, dy = x - cx, y - cy
        L = math.hypot(dx, dy) or 1
        grown.append((x + 2 * dx / L, y + 2 * dy / L))
    gx0, gy0, m = poly_mask(grown)
    blend(img, gx0, gy0, m, color, 0.22)
    polyline(img, grown + grown[:1], c, 1.0, w=1)
    for x, y in grown:
        rect(img, x - 1, y - 1, x + 2, y + 2, c)


def info_panel(img, r, t, title, rows, f=0, color=None):
    """RTS object panel beside rect r: header, rows typed in one after another, leader line."""
    if t < 0 or r is None:
        return
    color = P["GN"] if color is None else color
    tw = text_size(title, 2)[0]
    rw = max(text_size(rw_)[0] for rw_ in rows)
    pw = max(tw + 30, rw + 20)
    ph = 26 + 11 * len(rows) + 4
    x0r, y0r, x1r, y1r = r
    if x1r + 14 + pw <= W - SAFE_X:
        px0, side = int(x1r + 14), 1
    elif x0r - 14 - pw >= SAFE_X:
        px0, side = int(x0r - 14 - pw), -1
    else:
        px0, side = int(np.clip((x0r + x1r) / 2 - pw / 2, SAFE_X, W - SAFE_X - pw)), 0
    py0 = int(np.clip(y0r - 6 if side else y1r + 10, SAFE_Y, H - 46 - ph))
    if side:
        ax = x1r + 2 if side > 0 else x0r - 2
        bx = px0 if side > 0 else px0 + pw
        line(img, ax, (y0r + y1r) / 2, bx, py0 + 12, color, 0.9, dash=(2, 1), phase=-f // 2)
    _window(img, px0, py0, px0 + pw, py0 + ph, t)
    if t < 5:
        return
    rect(img, px0 + 3, py0 + 3, px0 + pw - 3, py0 + 21, color, 0.22)
    rect(img, px0 + 3, py0 + 21, px0 + pw - 3, py0 + 22, color, 0.9)
    rect(img, px0 + 7, py0 + 7, px0 + 17, py0 + 17, P["g2"])                 # tiny wall glyph
    frame(img, px0 + 7, py0 + 7, px0 + 17, py0 + 17, P["K"])
    for yy in (10, 13):
        rect(img, px0 + 8, py0 + yy, px0 + 16, py0 + yy + 1, P["g3"])
    draw_text(img, title, px0 + 22, py0 + 5, P["W"], 2, shadow=P["K"])
    for i, row in enumerate(rows):
        tt = t - 7 - 4 * i
        if tt < 0:
            continue
        y = py0 + 27 + 11 * i
        rect(img, px0 + 8, y + 2, px0 + 11, y + 5, color)
        draw_text(img, row, px0 + 15, y, P["W"] if i else P["g1"], 1, shadow=P["K"], upto=tt * 3 + 1)


# ---- result cards (5.4 6.4 7.4) and banner (8.6) ---------------------------------------------

def _split_result(caption):
    if ":" in caption:
        head, rest = caption.split(":", 1)
        return head.strip() + ":", rest.strip()
    return "", caption.strip()


def card_backdrop(img, f, color):
    """Opaque full-screen backdrop: slowly scrolling dark checker in the level colour + vignette."""
    ys, xs = np.mgrid[0:H, 0:W]
    off = f // 2
    chk = (((xs + off) // 20 + (ys + off) // 20) % 2).astype(np.float32)[..., None]
    c1 = mix(P["panel2"], color, 0.22)
    c2 = mix(P["panel2"], color, 0.32)
    base = c1 * (1 - chk) + c2 * chk
    v = np.abs(ys - H / 2) / (H / 2)
    base = base * (1 - 0.55 * v[..., None] ** 2)
    img[..., :3] = dither_rgb(base)
    img[..., 3] = 1.0


def result_card(img, t, caption, icon_name, color, f=0, opaque=True):
    """Full-screen result card: level-coloured backdrop, menu window, icon pop, typed result."""
    if t < 0:
        return
    if opaque:
        card_backdrop(img, f, color)
    head, phrase = _split_result(caption)
    x0, y0, x1, y1 = 52, 62, 428, 192
    _window(img, x0, y0, x1, y1, t, opening=6)
    if t < 6:
        return
    rect(img, x0 + 3, y1 - 8, x1 - 3, y1 - 4, color)
    rect(img, x0 + 3, y1 - 8, x1 - 3, y1 - 7, shade(color, 1.5))
    # icon
    ti = t - 6
    sc = {0: 1, 1: 4, 2: 4}.get(ti, 3)
    icx, icy = x0 + 50, (y0 + y1) // 2 - 3
    glow_circle(img, icx, icy, 18, 40, color, 0.55)
    blit(img, icon(icon_name), icx, icy, sc, "cc")
    if ti < 14:
        for j, (dx, dy) in enumerate(((-30, -26), (28, -22), (-26, 24), (30, 22))):
            sparkle(img, icx + dx, icy + dy, (ti + j * 2) // 3, P["Y"])
    tx = x0 + 96
    tmax = x1 - 14 - tx
    if t >= 8:
        draw_text(img, head, tx, y0 + 16, P["Y"], 2, shadow=P["K"])
    if t >= 10:
        for sc_ in (3, 2):
            txt = phrase if text_size(phrase, sc_)[0] <= tmax else wrap(phrase, tmax, sc_)
            if txt.count("\n") <= 1 and text_size(txt, sc_)[0] <= tmax:
                break
        n = len(phrase)
        upto = min(n + txt.count("\n"), int((t - 10) * 1.5) + 1)
        _, th = text_size(txt, sc_)
        ty = y0 + 40 + max(0, (y1 - 14 - (y0 + 40) - th) // 2)
        draw_text(img, txt, tx, ty, P["W"], sc_, shadow=P["K"], upto=upto)
        if upto >= n and (t // 8) % 2 == 0:
            poly(img, [(x1 - 20, y1 - 18), (x1 - 12, y1 - 18), (x1 - 16, y1 - 13)], P["W"])


def result_banner(img, t, caption, icon_name, color, f=0, y=12):
    """8.6: the result as a banner over the 3D shot (slides down from the top)."""
    if t < 0:
        return
    head, phrase = _split_result(caption)
    x0, x1 = 22, W - 22
    bh = 52
    off = int(-(bh + y + 4) * (1 - ease_out(t / 7)))
    y0 = y + off
    box(img, x0, y0, x1, y0 + bh, a=0.82)
    rect(img, x0 + 3, y0 + bh - 6, x1 - 3, y0 + bh - 3, color)
    if t < 6:
        return
    ti = t - 6
    sc = {0: 1, 1: 3}.get(ti, 2)
    glow_circle(img, x0 + 26, y0 + 23, 10, 24, color, 0.5)
    blit(img, icon(icon_name), x0 + 26, y0 + 23, sc, "cc")
    tx = x0 + 52
    draw_text(img, head, tx, y0 + 8, P["Y"], 1, shadow=P["K"])
    if t >= 9:
        sc_ = 2 if text_size(phrase, 2)[0] <= x1 - 10 - tx else 1
        draw_text(img, phrase, tx, y0 + 21, P["W"], sc_, shadow=P["K"], upto=int((t - 9) * 1.5) + 1)


# ---- speech bubbles --------------------------------------------------------------------------

def speech_bubble(img, text, head, t, scale=2, max_w=200, dx=0, jiggle=False, f=0, avoid=None, place="above"):
    """White rounded bubble above `head` with a tail pointing at it; pops in.

    place: 'above' (default), or 'left' / 'right' of the head for close-ups, where a bubble
    above the head anchor would cover the face.

    avoid: boxes (x0, y0, x1, y1) of bubbles already on screen; this one moves up until it
    only overlaps them by their borders. Returns its own box (for the next bubble's avoid)."""
    if t < 0 or head is None:
        return None
    txt = wrap(text, max_w, scale)
    tw, th = text_size(txt, scale, align="c")
    pad_x, pad_y = 6, 5
    bw, bh = tw + 2 * pad_x, th + 2 * pad_y
    hx, hy = float(head[0]), float(head[1])
    tail = 12
    below = False
    if place in ("left", "right"):
        gap = 44
        side_cx = hx - gap - bw / 2 if place == "left" else hx + gap + bw / 2
        cx = float(np.clip(side_cx, SAFE_X + bw / 2, W - SAFE_X - bw / 2))
        y0 = float(np.clip(hy - bh / 2 - 16, SAFE_Y, H - 44 - bh))
    else:
        cx = float(np.clip(hx + dx, SAFE_X + bw / 2, W - SAFE_X - bw / 2))
        y1 = hy - 5 - tail
        below = y1 - bh < SAFE_Y
        if below:                                     # no room above: hang it below the head
            y0 = hy + 8 + tail
        else:
            y0 = y1 - bh
        y0 = float(np.clip(y0, SAFE_Y, H - 44 - bh))
    for _ in range(60 if avoid else 0):
        hit = any(min(cx + bw / 2, a[2]) - max(cx - bw / 2, a[0]) > 6 and min(y0 + bh, a[3]) - max(y0, a[1]) > 5
                  for a in avoid)
        if not hit or y0 - 3 < SAFE_Y:
            break
        y0 -= 3
    my_box = (cx - bw / 2, y0, cx + bw / 2, y0 + bh)
    if jiggle and t >= 2:
        jx, jy = ((0, 0), (1, 0), (0, -1), (-1, 0))[(f // 2) % 4]
        cx, y0 = cx + jx, y0 + jy
    s = pop_scale(t)
    w_, h_ = max(6, int(bw * s)), max(6, int(bh * s))
    bx0, by0 = int(round(cx - w_ / 2)), int(round(y0 + (bh - h_) / 2))
    # tail triangle: base on the bubble edge facing the head, tip toward the head
    if place in ("left", "right") and not (bx0 <= hx <= bx0 + w_):
        side_x = bx0 + w_ - 1 if hx > bx0 + w_ else bx0
        ty = float(np.clip(hy - 10, by0 + 6, by0 + h_ - 6))
        tgt = (hx - 12 if hx > side_x else hx + 12, hy - 10)
        vx, vy = tgt[0] - side_x, tgt[1] - ty
        L = math.hypot(vx, vy) or 1
        k = min(1.0, max(tail + 2, min(L, 34)) / L)
        tip = (side_x + vx * k, ty + vy * k)
        base = [(side_x, ty - 5), (side_x, ty + 5)]
    else:
        tx = float(np.clip(hx, bx0 + 7, bx0 + w_ - 7))
        if below:
            base_y, tip = by0 + 1, (hx, max(hy + 5, by0 - tail - 6))
        else:
            base_y, tip = by0 + h_ - 1, (hx, min(hy - 5, by0 + h_ + tail + 6))
        vx, vy = tip[0] - tx, tip[1] - base_y
        L = math.hypot(vx, vy) or 1
        k = min(1.0, max(tail + 2, min(L, 34)) / L)
        tip = (tx + vx * k, base_y + vy * k)
        base = [(tx - 5, base_y), (tx + 5, base_y)]
    # one mask for body + tail, so the outline wraps both
    pad = 38
    mw, mh = w_ + 2 * pad, h_ + 2 * pad
    m = np.zeros((mh, mw), np.float32)
    m[pad:pad + h_, pad:pad + w_] = rrect_mask(w_, h_, 4)
    ox, oy = bx0 - pad, by0 - pad
    if s >= 0.9:
        x0_, y0_, tm = poly_mask([(base[0][0] - ox, base[0][1] - oy), (base[1][0] - ox, base[1][1] - oy),
                                  (tip[0] - ox, tip[1] - oy)])
        ys_, xs_ = np.nonzero(tm)
        ys_, xs_ = ys_ + y0_, xs_ + x0_
        ok = (ys_ >= 0) & (ys_ < mh) & (xs_ >= 0) & (xs_ < mw)
        m[ys_[ok], xs_[ok]] = 1
    o = dilate(m, 1)
    blend(img, ox + 1, oy + 1, o, P["K"], 0.45)          # soft drop shadow (down-right)
    blend(img, ox - 1, oy - 1, o, P["K"])
    blend(img, ox, oy, m, P["paper"])
    rect(img, bx0 + 3, by0 + h_ - 2, bx0 + w_ - 3, by0 + h_ - 1, P["g1"])   # bottom shade line
    if s == 1.0:
        draw_text(img, txt, cx, by0 + pad_y, P["ink"], scale, "tc", align="c")
    return my_box


# ---- 9.1 / 9.2 phone ----------------------------------------------------------------------------

PHONE = (162, 8, 318, 300)          # outer body, runs off the bottom of the frame (held close)
SCREEN = (170, 24, 310, 300)


def phone_backdrop(img, f):
    """Opaque background for the full-screen phone cut: out-of-focus site + Erik's hand and cuff."""
    ys = np.arange(H, dtype=np.float32)[:, None]
    t = np.clip((ys - 70) / 140, 0, 1)
    top, bot = rgb(150, 154, 162), rgb(74, 62, 50)
    base = top[None, None, :] * (1 - t[..., None]) + bot[None, None, :] * t[..., None]
    base = np.broadcast_to(base, (H, W, 3)).copy()
    img[..., :3] = dither_rgb(base)
    img[..., 3] = 1
    # blurred site shapes: building block, crane mast, cones (soft, stippled)
    glow_rect(img, 20, 70, 120, 150, 14, rgb(96, 100, 112), 0.8, inside=True)
    glow_rect(img, 360, 40, 372, 160, 8, rgb(170, 140, 40), 0.6, inside=True)
    glow_circle(img, 420, 220, 6, 22, P["O"], 0.7)
    glow_circle(img, 60, 236, 4, 18, P["O"], 0.6)
    # sleeve (orange hi-vis with a reflective stripe) and the hand round the phone's left side
    poly(img, [(70, 270), (150, 214), (176, 236), (130, 270)], P["Od"])
    poly(img, [(98, 270), (158, 226), (166, 233), (110, 270)], P["g1"])
    for i, yy in enumerate((150, 166, 182, 198)):
        x0, y0, m = 152, yy, rrect_mask(16, 13, 4)
        blend(img, x0, y0, m, P["skin"])
        rect(img, x0 + 2, y0 + 10, x0 + 14, y0 + 13, P["skin2"])
    poly(img, [(140, 214), (170, 206), (176, 240), (150, 252)], P["skin"])


def _phone_body(img):
    x0, y0, x1, y1 = PHONE
    m = rrect_mask(x1 - x0, y1 - y0, 14)
    o = dilate(m, 1)
    blend(img, x0 - 1, y0 - 1, o, P["K"])
    blend(img, x0, y0, m, gradient(x1 - x0, y1 - y0, rgb(70, 72, 86), rgb(30, 30, 40), x0, y0))
    rect(img, x0 + 10, y0 + 1, x1 - 10, y0 + 2, P["g2"])          # rim light
    rect(img, (x0 + x1) // 2 - 12, y0 + 7, (x0 + x1) // 2 + 12, y0 + 9, P["K"])   # speaker
    rect(img, x1, y0 + 50, x1 + 2, y0 + 70, P["g4"])              # side button
    sx0, sy0, sx1, sy1 = SCREEN
    rect(img, sx0, sy0, sx1, sy1, rgb(16, 22, 40))


def _phone_map(img, f, walked):
    """Navigation map of the floor plan, route to Shaft B, hard-hat 'you' icon."""
    sx0, sy0, sx1, sy1 = SCREEN
    rect(img, sx0, sy0 + 9, sx1, sy1, rgb(20, 30, 52))
    for gx in range(sx0 + 6, sx1, 12):                         # faint grid
        rect(img, gx, sy0 + 9, gx + 1, sy1, rgb(28, 40, 66))
    bx0, by0, bx1, by1 = sx0 + 12, sy0 + 66, sx1 - 12, sy0 + 290
    rect(img, bx0, by0, bx1, by1, rgb(34, 46, 76))
    frame(img, bx0, by0, bx1, by1, P["g1"], 1.0, 2)
    for yy in (by0 + 60, by0 + 120):                            # interior walls with door gaps
        rect(img, bx0, yy, bx0 + 40, yy + 2, P["g2"])
        rect(img, bx0 + 56, yy, bx1, yy + 2, P["g2"])
    rect(img, bx0 + 70, by0, bx0 + 72, by0 + 60, P["g2"])
    for cx in range(bx0 + 14, bx1, 22):                         # columns
        for cy in range(by0 + 14, by1, 28):
            rect(img, cx, cy, cx + 2, cy + 2, P["g3"])
    shx0, shy0 = bx1 - 30, by0 + 8                               # Shaft B
    rect(img, shx0, shy0, shx0 + 20, shy0 + 20, rgb(60, 40, 40))
    for k in range(0, 40, 4):
        line(img, shx0 + max(0, k - 20), shy0 + min(k, 20) - 1 if k <= 20 else shy0 + 19,
             shx0 + min(k, 20) - 1 if k <= 20 else shx0 + 19, shy0 + max(0, k - 20), P["Rd"])
    frame(img, shx0, shy0, shx0 + 20, shy0 + 20, P["R"])
    route = [(bx0 + 48, sy1 - 4), (bx0 + 48, by0 + 90), (bx1 - 20, by0 + 90), (bx1 - 20, shy0 + 21)]
    polyline(img, route, P["CYd"], w=5)
    polyline(img, route, P["CY"], w=3)
    # hard-hat position along the first leg
    y_you = lerp(H - 18, by0 + 120, walked)
    glow_circle(img, bx0 + 48, y_you, 5, 13, P["CY"], 0.5)
    blit(img, icon("hardhat"), bx0 + 48, y_you, 1, "cc")
    # pulsing clash marker on the shaft
    pr = 4 + (f % 20) / 3
    circle(img, shx0 + 10, shy0 + 10, pr + 2, P["R"], 0.9 if (f // 4) % 2 else 0.5, ring=1.5)
    circle(img, shx0 + 10, shy0 + 10, 4.5, P["R"])
    draw_text(img, "!", shx0 + 10, shy0 + 7, P["W"], 1, "tc")
    draw_text(img, "SHAFT B", shx0 - 4, shy0 + 6, P["W"], 1, "tr", shadow=P["K"])
    # status bar
    rect(img, sx0, sy0, sx1, sy0 + 9, rgb(6, 8, 16))
    for i in range(4):
        rect(img, sx1 - 30 + 3 * i, sy0 + 6 - i, sx1 - 28 + 3 * i, sy0 + 7, P["W"])
    frame(img, sx1 - 15, sy0 + 2, sx1 - 5, sy0 + 7, P["W"])
    rect(img, sx1 - 14, sy0 + 3, sx1 - 8, sy0 + 6, P["GN"])
    rect(img, sx0 + 5, sy0 + 3, sx0 + 8, sy0 + 6, P["CY"])


def _clash_banner(img, t, collapsed=0.0):
    """Notification banner that drops in at the top of the phone screen (clipped to the screen)."""
    if t < 0:
        return
    sx0, sy0, sx1, sy1 = SCREEN
    full = img
    img = canvas(full.shape[1], full.shape[0])
    bx0, bx1 = sx0 + 4, sx1 - 4
    lines = ["PIPE 5 CM OFF, SHAFT B", "REPORTED BY: SPOT"]
    full_h = 14 + 12 * len(lines) + 6
    h = int(lerp(full_h, 14, collapsed))
    drop = ease_out((t + 1) / 6)
    bounce = {6: 2, 7: 1}.get(t, 0)
    y0 = int(sy0 + 11 - (1 - drop) * (full_h + 14)) + bounce
    m = rrect_mask(bx1 - bx0, h, 3)
    blend(img, bx0 - 1, y0 - 1, dilate(m, 1), P["K"])
    blend(img, bx0, y0, m, P["paper"])
    rect(img, bx0, y0, bx1, y0 + 13, P["O"])
    rect(img, bx0 + 1, y0, bx1 - 1, y0 + 1, mix(P["O"], P["W"], 0.5))
    blit(img, icon("warn"), bx0 + 3, y0 + 2)
    hdr = "CLASH REPORTED AHEAD"
    draw_text(img, hdr, bx0 + 15, y0 + 3, P["W"], 1, shadow=P["Od"])
    if h > 20:
        for i, ln in enumerate(lines):
            yy = y0 + 17 + 12 * i
            if yy + 8 > y0 + h:
                break
            draw_text(img, ln, bx0 + 5, yy, P["ink"], 1, upto=None if t >= 8 else 0)
        if y0 + 17 + 12 + 8 <= y0 + h and t >= 8:
            sw = text_size(lines[1])[0]
            blit(img, icon("spot"), bx0 + 8 + sw, y0 + 28)
    cy0 = sy0 + 9                                   # below the status bar
    over_into(full[cy0:sy1, sx0:sx1], img[cy0:sy1, sx0:sx1])


def phone_clash(img, t, f):
    """9.1: full-frame cut to the phone (opaque): nav map, then the clash banner drops in."""
    if t < 0:
        return
    phone_backdrop(img, f)
    _phone_body(img)
    _phone_map(img, f, walked=clamp01(t / 90))
    _clash_banner(img, t - 14)


def phone_cost_bars(img, t, f, n=120):
    """9.2: the banner folds up, two cost bars; the 85,000 kr bar grows off the phone and the frame."""
    phone_backdrop(img, f)
    _phone_body(img)
    _phone_map(img, f, walked=0.6)
    sx0, sy0, sx1, sy1 = SCREEN
    rect(img, sx0, sy0 + 25, sx1, sy1, rgb(8, 10, 22), min(0.85, 0.15 * max(t, 0)))
    _clash_banner(img, 99, collapsed=ease_out(t / 6))
    x0 = sx0 + 8
    if t >= 8:
        draw_text(img, "FIX NOW:", x0, sy0 + 56, P["W"], 1, shadow=P["K"], upto=(t - 8) * 3 + 1)
        draw_text(img, "2,000 KR", x0, sy0 + 66, P["GN"], 2, shadow=P["K"], upto=max(0, (t - 12) * 2))
    if t >= 14:
        w_ = {14: 1, 15: 5}.get(t, 4)
        rect(img, x0 - 1, sy0 + 85, x0 + w_ + 1, sy0 + 97, P["K"])
        rect(img, x0, sy0 + 86, x0 + w_, sy0 + 96, P["GN"])
    t0, t_cross = 30, 74
    if t >= 22:
        draw_text(img, "FIX AFTER DRYWALL:", x0, sy0 + 112, P["W"], 1, shadow=P["K"], upto=(t - 22) * 3 + 1)
    if t >= t0:
        k = clamp01((t - t0) / max(n - 1 - t0, 1))
        L = 4 + (k ** 1.6) * (W + 140 - x0)
        val = int(round((2000 + (85000 - 2000) * ease_io((t - t0) / (t_cross - t0))) / 500.0) * 500)
        draw_text(img, f"{val:,} KR", x0, sy0 + 122, P["R"], 2, shadow=P["K"])
        by0, by1 = sy0 + 142, sy0 + 158
        xe = int(x0 + L)
        rect(img, x0 - 1, by0 - 1, min(xe + 1, W), by1 + 1, P["K"])
        rect(img, x0, by0, min(xe, W), by1, P["R"])
        rect(img, x0, by0, min(xe, W), by0 + 2, mix(P["R"], P["W"], 0.4))
        rect(img, x0, by1 - 3, min(xe, W), by1, P["Rd"])
        for sx in range(x0 + 10, min(xe, W) - 4, 24):            # speed stripes
            rect(img, sx, by0 + 4, sx + 8, by0 + 6, mix(P["R"], P["W"], 0.25))
        px1 = PHONE[2]
        # breaking out of the phone: shards fly where the bar crossed the bezel
        tc = t - int(t0 + (n - 1 - t0) * (((px1 - x0 - 4) / (W + 140 - x0)) ** (1 / 1.6)))
        if 0 <= tc < 16:
            for j, (vx, vy) in enumerate(((2.5, -2.2), (3.4, -0.6), (1.8, 1.6), (3.0, 2.4), (1.2, -3.0))):
                qx = px1 + vx * tc
                qy = (by0 + by1) / 2 + vy * tc + 0.15 * tc * tc
                rect(img, qx, qy, qx + 2, qy + 2, P["g1"] if j % 2 else P["g4"])
        if xe > px1:
            line(img, px1 - 2, by0 - 6, px1 + 3, by0 - 1, P["K"])
            line(img, px1 + 1, by1 + 1, px1 - 3, by1 + 8, P["K"])


# ---- 9.1 ping above Erik before the cut -------------------------------------------------------

def ping(img, pt, t):
    if t < 0 or pt is None:
        return
    x = float(np.clip(pt[0], 20, W - 20))
    y = float(max(pt[1] - 18, 20)) + {0: 4, 1: -2, 2: 1}.get(t, 0)
    if (t // 3) % 2 == 0:
        for s in (-1, 1):
            line(img, x + s * 14, y - 6, x + s * 17, y - 2, P["W"])
            line(img, x + s * 17, y + 2, x + s * 14, y + 6, P["W"])
    circle(img, x, y, 11, P["K"])
    circle(img, x, y, 10, P["O"])
    circle(img, x - 3, y - 4, 2.5, mix(P["O"], P["W"], 0.4))
    draw_text(img, "!", x + 1, y - 7, P["W"], 2, "tc", shadow=P["Od"])


# ---- 10.3 signal icons --------------------------------------------------------------------------

def _hex_pts(cx, cy, r):
    return [(cx + r * math.cos(math.radians(a)), cy + r * math.sin(math.radians(a))) for a in range(0, 360, 60)]


def signal_icon(img, name, pt, t, f, phase=0.0):
    """Hive signal: amber hex badge with a pulsing stippled glow; pops in with a flash ring."""
    if t < 0 or pt is None:
        return
    cx, cy = float(pt[0]), float(pt[1])
    puls = 0.5 + 0.5 * math.sin(f / 7 + phase)
    glow_circle(img, cx, cy, 14, 34 + 6 * puls, P["A"], 0.45 + 0.25 * puls)
    if t < 9:
        r = 6 + 4 * t
        circle(img, cx, cy, r, P["W"] if t < 5 else P["A"], 1.0 if t < 5 else 0.5, ring=2)
    s = pop_scale(t)
    r = 19 * max(s, 0.4)
    poly(img, _hex_pts(cx, cy, r + 1.5), P["K"])
    poly(img, _hex_pts(cx, cy, r), P["A"])
    poly(img, _hex_pts(cx, cy, r - 2), rgb(40, 26, 10), 0.9)
    sc = {0: 1, 1: 2, 2: 2}.get(t, 2) if t >= 0 else 0
    if t >= 1:
        blit(img, icon(name), cx, cy, sc, "cc")


# ---- 10.4 RTS HUD -------------------------------------------------------------------------------

RESOURCES = [("concrete", "CONCRETE", "M³", 128, -1), ("rebar", "REBAR", "T", 42, -1),
             ("board", "PLASTERBOARD", "", 960, +4)]


def rts_hud(img, t, f, crews, select_rect, flow_targets, sel_t0=56):
    """10.4: resource counters, minimap, crew efficiency bars, flow lines, drag-select."""
    if t < 0:
        return
    # top bar
    off = int(-20 * (1 - ease_out(t / 8)))
    box(img, 0, off, W, 19 + off, a=0.8)
    xs = [10, 168, 300]
    icon_pos = []
    for i, ((ic, label, unit, v0, rate), x) in enumerate(zip(RESOURCES, xs)):
        steps = max(0, (t - 14) // 22)
        val = v0 + rate * steps
        changed = t >= 14 and (t - 14) % 22 < 4 and steps > 0
        blit(img, icon(ic), x, 5 + off)
        draw_text(img, label, x + 11, 6 + off, P["g1"], 1, shadow=P["K"])
        vx = x + 11 + text_size(label)[0] + 5
        draw_text(img, f"{val:,}" + (f" {unit}" if unit else ""), vx, 6 + off, P["Y"] if changed else P["W"], 1,
                  shadow=P["K"])
        icon_pos.append((x + 4, 14 + off))
    # flow lines from the counters to their consumers
    if t >= 12:
        cols = [P["g1"], P["O"], P["W"]]
        for (sx, sy), tgt, c in zip(icon_pos, flow_targets, cols):
            if tgt is None:
                continue
            mx = (sx + tgt[0]) / 2
            pts = [(sx, sy + 6), (sx, sy + 16), (mx, sy + 16), (tgt[0], tgt[1] - 10), (tgt[0], tgt[1])]
            polyline(img, pts, c, 0.8, dash=(2, 3), phase=-(t // 2))
            circle(img, tgt[0], tgt[1], 2.5, c, 0.9)
    # minimap
    mx0 = int(6 - 100 * (1 - ease_out((t - 4) / 8))) if t >= 4 else -200
    my0 = 194
    if mx0 > -100:
        box(img, mx0, my0, mx0 + 92, my0 + 68, a=0.85)
        ix0, iy0, ix1, iy1 = mx0 + 4, my0 + 4, mx0 + 88, my0 + 64
        rect(img, ix0, iy0, ix1, iy1, rgb(30, 20, 8))
        for k, hy in enumerate(range(iy0 + 2, iy1, 6)):                 # hex-ish pattern
            for hx in range(ix0 + 2 + (k % 2) * 4, ix1 - 2, 8):
                rect(img, hx, hy, hx + 3, hy + 2, P["Ad"], 0.6)
        rect(img, ix0 + 30, iy0 + 22, ix0 + 60, iy0 + 36, P["g2"])      # building
        frame(img, ix0 + 30, iy0 + 22, ix0 + 60, iy0 + 36, P["W"])
        rect(img, ix0 + 64, iy0 + 18, ix0 + 66, iy0 + 20, P["Y"])       # crane
        for k, (bx, by, c) in enumerate(((ix0 + 22, iy0 + 40, P["GN"]), (ix0 + 46, iy0 + 44, P["GN"]),
                                          (ix0 + 66, iy0 + 30, P["GN"]), (ix0 + 8, iy0 + 10, P["Y"]),
                                          (ix0 + 52, iy0 + 18, P["R"]))):
            if c is not P["R"] or (t // 6) % 2:
                rect(img, bx, by, bx + 2, by + 2, c)
        vx = ix0 + 18 + int(4 * math.sin(t / 30))
        frame(img, vx, iy0 + 12, vx + 46, iy0 + 46, P["W"], 0.9)
    # crew efficiency bars
    effs = [0.92, 0.78, 0.64]
    for i, (pt, e) in enumerate(zip(crews, effs)):
        if pt is None or t < 10 + 3 * i:
            continue
        k = ease_out((t - 10 - 3 * i) / 10)
        bx0, by0 = int(pt[0] - 11), int(pt[1] - 12)
        rect(img, bx0 - 1, by0 - 1, bx0 + 23, by0 + 5, P["K"])
        rect(img, bx0, by0, bx0 + 22, by0 + 4, P["g4"])
        c = P["GN"] if e >= 0.75 else P["Y"]
        rect(img, bx0, by0, bx0 + int(22 * e * k), by0 + 4, c)
        rect(img, bx0, by0, bx0 + int(22 * e * k), by0 + 1, mix(c, P["W"], 0.5))
    # drag selection around the first crew
    if select_rect is None:
        return
    sx0, sy0, sx1, sy1 = select_rect
    ts = t - sel_t0
    if ts < 0:
        return
    if ts < 10:
        k = ease_io(ts / 10)
        rts_cursor(img, lerp(sx0 - 40, sx0, k), lerp(sy0 - 30, sy0, k))
    elif ts < 36:
        k = ease_io((ts - 12) / 22) if ts >= 12 else 0
        cx, cy = lerp(sx0, sx1, k), lerp(sy0, sy1, k)
        if ts >= 12:
            rect(img, sx0, sy0, int(cx), int(cy), P["GN"], 0.25)
            frame(img, sx0, sy0, int(cx) + 1, int(cy) + 1, P["GN"])
        rts_cursor(img, cx, cy, pressed=True)
    else:
        selection_rect(img, select_rect, ts - 36, f=f)
        rts_cursor(img, sx1 + 3, sy1 + 2)
