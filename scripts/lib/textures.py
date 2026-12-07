"""Procedural PSX textures (64-128 px, generated with numpy, seeded).

Every function returns a packed bpy image and caches it by name, so building
the site twice gives identical pixels. Arrays are composed top-down (row 0 =
top) and flipped on write. Colours are sRGB 0..1.

    import textures as T
    img = T.get("concrete_board")       # by name
    T.concrete_board()                  # or call directly
"""
import numpy as np

import bpy
import pixfont

_SEED = 1206


def _rng(name):
    return np.random.default_rng(_seed_of(name))


def _seed_of(name):
    # stable across runs (Python's hash() is salted per process)
    return sum((i + 1) * ord(c) for i, c in enumerate(name)) + _SEED


def _img(name, arr):
    """Write a top-down RGBA array to a packed image called tex_<name>."""
    arr = np.clip(arr, 0.0, 1.0).astype(np.float32)
    h, w = arr.shape[:2]
    key = f"tex_{name}"
    img = bpy.data.images.get(key)
    if img and tuple(img.size) != (w, h):
        bpy.data.images.remove(img)
        img = None
    img = img or bpy.data.images.new(key, w, h, alpha=True)
    img.pixels.foreach_set(np.ascontiguousarray(arr[::-1]).ravel())
    img.update()
    img.pack()
    return img


def _blank(w, h, rgb, a=1.0):
    arr = np.empty((h, w, 4), np.float32)
    arr[..., :3] = rgb
    arr[..., 3] = a
    return arr


def _noise(rng, h, w, cell=1):
    n = rng.standard_normal((max(1, h // cell), max(1, w // cell)))
    if cell > 1:
        n = np.kron(n, np.ones((cell, cell)))[:h, :w]
    return n


def _fbm(rng, h, w, cells=(16, 8, 4, 1), amps=(0.5, 0.3, 0.2, 0.15)):
    out = np.zeros((h, w))
    for c, a in zip(cells, amps):
        out += a * _noise(rng, h, w, c)
    return out


def _tint(arr, rgb, v):
    """Grey value field v (h,w) times colour rgb into arr."""
    arr[..., 0] = v * rgb[0]
    arr[..., 1] = v * rgb[1]
    arr[..., 2] = v * rgb[2]
    return arr


_CACHE = {}


def get(name):
    if name in _CACHE and _CACHE[name].name in bpy.data.images:
        return _CACHE[name]
    img = globals()[name]()
    _CACHE[name] = img
    return img


# ----------------------------------------------------------------------------
# Ground and concrete
# ----------------------------------------------------------------------------

def concrete_board(size=64):
    """Board-marked concrete for columns, walls and slab edges (tile ~2 m)."""
    r = _rng("concrete_board")
    v = 0.47 + 0.06 * _fbm(r, size, size)   # a step darker than the day fog, so the frame holds its shape in haze
    for y in range(0, size, 8):          # board joints every 8 px (~25 cm at 2 m tile)
        v[y, :] -= 0.07
    pits = r.random((size, size)) < 0.015
    v[pits] -= 0.12
    return _img("concrete_board", _tint(_blank(size, size, 0), (0.98, 0.97, 0.93), v))


def concrete_slab(size=64):
    """Smoother floor slab with a couple of stains."""
    r = _rng("concrete_slab")
    v = 0.52 + 0.045 * _fbm(r, size, size)
    yy, xx = np.mgrid[0:size, 0:size]
    for _ in range(3):
        cx, cy, rad = r.integers(0, size, 2).tolist() + [r.integers(5, 12)]
        d = np.hypot(((xx - cx + size // 2) % size) - size // 2, ((yy - cy + size // 2) % size) - size // 2)
        v -= 0.06 * (d < rad)
    v[size // 2, :] -= 0.05
    return _img("concrete_slab", _tint(_blank(size, size, 0), (0.96, 0.96, 0.94), v))


def concrete_quay(size=64):
    """Cracked quay concrete."""
    r = _rng("concrete_quay")
    v = 0.5 + 0.05 * _fbm(r, size, size)
    for _ in range(5):                      # random-walk cracks
        y, x = r.integers(0, size, 2)
        for _ in range(40):
            v[y % size, x % size] -= 0.18
            x += r.integers(-1, 2)
            y += 1 if r.random() < 0.6 else 0
    return _img("concrete_quay", _tint(_blank(size, size, 0), (0.93, 0.93, 0.92), v))


def mud(size=64):
    """Wet site mud with gravel specks and faint tyre ruts (tile ~4 m)."""
    r = _rng("mud")
    v = 0.36 + 0.06 * _fbm(r, size, size, (16, 8, 2, 1), (0.6, 0.4, 0.25, 0.2))
    arr = _tint(_blank(size, size, 0), (1.0, 0.86, 0.68), v)
    specks = r.random((size, size)) < 0.04
    arr[specks, :3] = (0.52, 0.5, 0.47)
    for x0 in (14, 22, 42, 50):               # ruts
        arr[:, x0:x0 + 2, :3] *= 0.82
    return _img("mud", arr)


def asphalt(size=64):
    r = _rng("asphalt")
    v = 0.27 + 0.035 * _fbm(r, size, size, (8, 2, 1), (0.4, 0.4, 0.4))
    arr = _tint(_blank(size, size, 0), (0.95, 0.96, 1.0), v)
    return _img("asphalt", arr)


def puddle(size=32):
    """Flat 'reflection': pale sky grey with noise, darker rim."""
    r = _rng("puddle")
    v = 0.62 + 0.06 * _fbm(r, size, size, (8, 4, 1), (0.5, 0.3, 0.3))
    yy, xx = np.mgrid[0:size, 0:size] - (size - 1) / 2
    d = np.hypot(xx, yy) / (size / 2)
    v = np.where(d > 0.85, v * 0.6, v)
    arr = _tint(_blank(size, size, 0), (0.86, 0.9, 0.98), v)
    arr[..., 3] = (d < 1.0).astype(np.float32)
    return _img("puddle", arr)


def water(size=64):
    """Grey-green harbour water with ripple dashes (scrolls in the material)."""
    r = _rng("water")
    v = 0.34 + 0.03 * _fbm(r, size, size, (8, 4, 1), (0.5, 0.4, 0.3))
    arr = _tint(_blank(size, size, 0), (0.78, 0.92, 0.88), v)
    for _ in range(40):
        y, x = r.integers(0, size, 2)
        L = r.integers(3, 8)
        arr[y, x:x + L, :3] = (0.46, 0.53, 0.52)
    return _img("water", arr)


# ----------------------------------------------------------------------------
# Building materials
# ----------------------------------------------------------------------------

def corrugated(name, rgb, size=64, rust=0.0):
    """Vertical corrugation (2 px period) + weathering; rust streaks if rust > 0."""
    r = _rng(name)
    x = np.arange(size)
    ridge = np.where(x % 4 < 2, 1.06, 0.88)[None, :].repeat(size, 0)
    v = ridge * (1.0 + 0.04 * _fbm(r, size, size, (8, 2), (0.6, 0.3)))
    arr = _tint(_blank(size, size, 0), rgb, v)
    if rust:
        for _ in range(int(rust * 12)):
            x0 = r.integers(0, size)
            L = r.integers(size // 4, size)
            arr[:L, x0, :3] = arr[:L, x0, :3] * 0.6 + np.array((0.45, 0.22, 0.1)) * 0.4
    arr[:2, :, :3] *= 0.8
    arr[-2:, :, :3] *= 0.8
    return _img(name, arr)


def cabin_yellow():
    return corrugated("cabin_yellow", (0.93, 0.74, 0.12), 64, rust=0.3)


def container_green():
    return corrugated("container_green", (0.18, 0.32, 0.22), 128, rust=1.0)


def container_rust():
    return corrugated("container_rust", (0.55, 0.24, 0.14), 64, rust=0.6)


def rollup(size=64):
    """Roll-up door: horizontal slats (dark green-grey)."""
    r = _rng("rollup")
    y = np.arange(size)
    v = np.where(y % 6 < 4, 1.0, 0.8)[:, None].repeat(size, 1) * (1 + 0.04 * _fbm(r, size, size, (8, 2), (0.5, 0.3)))
    return _img("rollup", _tint(_blank(size, size, 0), (0.32, 0.38, 0.36), v))


def timber(size=64):
    """Weathered planks running along u (tile ~2 m)."""
    r = _rng("timber")
    arr = _blank(size, size, 0)
    for i, y in enumerate(range(0, size, 8)):
        shade = 0.55 + 0.08 * r.standard_normal()
        grain = shade + 0.05 * _noise(r, 8, size, 1) * np.linspace(0.5, 1, 8)[:, None]
        arr[y:y + 8, :, 0] = grain * 0.78
        arr[y:y + 8, :, 1] = grain * 0.66
        arr[y:y + 8, :, 2] = grain * 0.48
        arr[y, :, :3] *= 0.55
    return _img("timber", arr)


def plywood(size=64):
    """Formwork ply (orange-brown face film)."""
    r = _rng("plywood")
    v = 0.62 + 0.04 * _fbm(r, size, size, (16, 4, 1), (0.5, 0.3, 0.2))
    arr = _tint(_blank(size, size, 0), (0.86, 0.55, 0.3), v)
    arr[:, ::32, :3] *= 0.6
    arr[::32, :, :3] *= 0.6
    return _img("plywood", arr)


def galvanised(size=32):
    r = _rng("galvanised")
    v = 0.62 + 0.04 * _fbm(r, size, size, (8, 2, 1), (0.4, 0.3, 0.3))
    v += 0.08 * np.sin(np.linspace(0, 6, size))[None, :]
    return _img("galvanised", _tint(_blank(size, size, 0), (0.92, 0.95, 0.97), v))


def rust_metal(size=32):
    r = _rng("rust_metal")
    v = 0.5 + 0.1 * _fbm(r, size, size, (4, 2, 1), (0.5, 0.3, 0.3))
    return _img("rust_metal", _tint(_blank(size, size, 0), (0.62, 0.32, 0.16), v))


def netting(name, rgb, size=64, hole=0, period=8, tear=True):
    """Alpha-cut netting: woven fabric (darker weave lines), optional square holes, a few tears.
    hole=0 keeps it solid: regular holes alias into a 'pegboard' at 480x270."""
    r = _rng(name)
    arr = _tint(_blank(size, size, 0), rgb, 0.85 + 0.12 * _fbm(r, size, size, (8, 2), (0.5, 0.3)))
    yy, xx = np.mgrid[0:size, 0:size]
    arr[(xx % period == 0) | (yy % period == 0), :3] *= 0.82
    a = np.ones((size, size), np.float32)
    if hole:
        a[((xx % period) < hole) & ((yy % period) < hole)] = 0.0
    if tear:
        cx, cy = r.integers(8, size - 8, 2)
        a[(np.abs(xx - cx) < 5) & (np.abs(yy - cy) < 2)] = 0.0
    arr[..., 3] = a
    return _img(name, arr)


def netting_green():
    return netting("netting_green", (0.16, 0.36, 0.2), period=4)


def netting_blue():
    return netting("netting_blue", (0.17, 0.36, 0.66), period=8)


def lattice(name, rgb, size=64, bar=4):
    """Alpha-cut lattice (crane tower/jib, hoist mast): frame + X bracing."""
    arr = _tint(_blank(size, size, 0), rgb, 1.0)
    a = np.zeros((size, size), np.float32)
    a[:bar, :] = a[-bar:, :] = a[:, :bar] = a[:, -bar:] = 1
    for i in range(size):
        for d in range(-bar // 2, bar // 2 + 1):
            for j in (i + d, size - 1 - i + d):
                if 0 <= j < size:
                    a[i, j] = 1
    arr[..., 3] = a
    arr[..., :3] *= (0.85 + 0.15 * (np.arange(size)[None, :, None] % 8 < 4))
    return _img(name, arr)


def crane_lattice():
    return lattice("crane_lattice", (0.95, 0.72, 0.08))


def hoist_lattice():
    return lattice("hoist_lattice", (0.62, 0.64, 0.66), bar=3)


def starter_bars(size=64):
    """Alpha-cut vertical rebar starter bars (rust), for slab edges/top deck."""
    arr = _tint(_blank(size, size, 0), (0.55, 0.28, 0.14), 1.0)
    a = np.zeros((size, size), np.float32)
    a[:, ::6] = 1
    a[:, 1::6] = 1
    a[:3, :] = 0
    arr[..., 3] = a
    return _img("starter_bars", arr)


def fence_mesh(size=64):
    """Mesh fence panel: wires + frame, alpha-cut (netting is a separate layer)."""
    arr = _tint(_blank(size, size, 0), (0.7, 0.72, 0.74), 1.0)
    a = np.zeros((size, size), np.float32)
    a[:, ::8] = a[::8, :] = 1
    a[:2, :] = a[-2:, :] = a[:, :2] = a[:, -2:] = 1
    arr[..., 3] = a
    return _img("fence_mesh", arr)


def tarp_blue(size=32):
    r = _rng("tarp_blue")
    v = 0.8 + 0.12 * _fbm(r, size, size, (8, 4, 1), (0.6, 0.3, 0.2))
    arr = _tint(_blank(size, size, 0), (0.18, 0.36, 0.72), v)
    arr[::8, :, :3] *= 0.85
    return _img("tarp_blue", arr)


def bricks(size=64):
    """Red brick courses for brick pallets (tile ~1 m)."""
    r = _rng("bricks")
    arr = _blank(size, size, (0.62, 0.6, 0.55))
    bh, bw = 4, 12
    for row, y in enumerate(range(0, size, bh)):
        off = (bw // 2) * (row % 2)
        for x in range(-off, size, bw):
            c = np.array((0.58, 0.26, 0.17)) * (0.85 + 0.25 * r.random())
            arr[y:y + bh - 1, max(x, 0):max(x + bw - 1, 0), :3] = c
    return _img("bricks", arr)


def plasterboard(size=32):
    arr = _blank(size, size, (0.82, 0.82, 0.8))
    arr[::3, :, :3] *= 0.85
    arr[:, :2, :3] = (0.7, 0.7, 0.68)
    return _img("plasterboard", arr)


def cement_bag(size=32):
    arr = _blank(size, size, (0.78, 0.7, 0.56))
    arr[10:22, 6:26, :3] = (0.35, 0.42, 0.62)
    pixfont.draw_text(arr, "CEM", 16, 13, (0.95, 0.95, 0.95), anchor="tc")
    arr[::16, :, :3] *= 0.75
    arr[:, ::16, :3] *= 0.75
    return _img("cement_bag", arr)


def binder_spines(w=128, h=32):
    """Strip of binder spines (shared by S2 shelf, S5 paper tower)."""
    r = _rng("binder_spines")
    arr = _blank(w, h, (0.2, 0.2, 0.2))
    palette = [(0.12, 0.25, 0.6), (0.62, 0.12, 0.12), (0.82, 0.8, 0.76), (0.15, 0.45, 0.25),
               (0.85, 0.7, 0.15), (0.3, 0.3, 0.32), (0.2, 0.55, 0.75)]
    x = 0
    while x < w:
        bw = int(r.integers(5, 9))
        c = np.array(palette[r.integers(len(palette))]) * (0.85 + 0.25 * r.random())
        arr[1:h - 1, x:x + bw - 1, :3] = c
        arr[6:14, x + 1:x + bw - 2, :3] = (0.92, 0.92, 0.88)      # label
        arr[20:22, x + 2:x + bw - 3, :3] = (0.1, 0.1, 0.1)        # finger hole
        x += bw
    return _img("binder_spines", arr)


def paper_ribbon(w=64, h=64):
    """Plotter paper: white with blue-grey drawing lines (scrolls along v)."""
    r = _rng("paper_ribbon")
    arr = _blank(w, h, (0.9, 0.9, 0.86))
    for _ in range(14):
        if r.random() < 0.5:
            y = r.integers(0, h)
            x0, x1 = sorted(r.integers(4, w - 4, 2))
            arr[y, x0:x1, :3] = (0.4, 0.45, 0.6)
        else:
            x = r.integers(4, w - 4)
            y0, y1 = sorted(r.integers(0, h, 2))
            arr[y0:y1, x, :3] = (0.4, 0.45, 0.6)
    arr[:, :2, :3] = arr[:, -2:, :3] = (0.8, 0.8, 0.76)
    return _img("paper_ribbon", arr)


def vinyl(size=32):
    r = _rng("vinyl")
    v = 0.5 + 0.04 * _fbm(r, size, size, (4, 1), (0.5, 0.4))
    return _img("vinyl", _tint(_blank(size, size, 0), (0.86, 0.87, 0.86), v))


def laminate(size=64):
    """Off-white site-hut wall laminate with water stains."""
    r = _rng("laminate")
    v = 0.84 + 0.02 * _fbm(r, size, size, (8, 2), (0.5, 0.3))
    arr = _tint(_blank(size, size, 0), (0.98, 0.96, 0.9), v)
    yy, xx = np.mgrid[0:size, 0:size]
    for cx, cy, rad in ((14, 6, 4),):                 # one faint water stain near the top
        d = np.hypot(xx - cx, (yy - cy) * 0.6)
        ring = (d < rad) & (d > rad - 1.0)
        arr[d < rad, :3] *= 0.96
        arr[ring, :3] = arr[ring, :3] * 0.6 + np.array((0.78, 0.7, 0.55)) * 0.4
    arr[:, ::32, :3] *= 0.85                     # panel joints
    return _img("laminate", arr)


def hazard(size=32):
    """Yellow/black diagonal stripes (truck bays, hoist gate, skip edge)."""
    yy, xx = np.mgrid[0:size, 0:size]
    on = ((xx + yy) // 8) % 2 == 0
    arr = _blank(size, size, (0.08, 0.08, 0.08))
    arr[on, :3] = (0.92, 0.75, 0.1)
    return _img("hazard", arr)


def skip_yellow(size=32):
    r = _rng("skip_yellow")
    v = 0.85 + 0.12 * _fbm(r, size, size, (8, 2, 1), (0.5, 0.3, 0.2))
    arr = _tint(_blank(size, size, 0), (0.9, 0.6, 0.08), v)
    for _ in range(5):                       # small rust chips, not blotches
        y, x = r.integers(0, size, 2)
        arr[y, x:x + 2, :3] = (0.55, 0.36, 0.14)
    arr[:2, :, :3] *= 0.75                   # grime under the rim
    return _img("skip_yellow", arr)


def rubber(size=16):
    return _img("rubber", _blank(size, size, (0.09, 0.09, 0.1)))


def block_noise(name, rgb, size=64):
    """Staircase block colour with a slight noise (sampled from the source diagram)."""
    r = _rng(name)
    v = 1.0 + 0.06 * _fbm(r, size, size, (8, 4, 1), (0.5, 0.3, 0.3))
    arr = _tint(_blank(size, size, 0), rgb, v)
    arr[:2, :, :3] *= 1.25
    arr[-2:, :, :3] *= 0.7
    arr[:, :2, :3] *= 1.15
    arr[:, -2:, :3] *= 0.8
    return _img(name, arr)


# ----------------------------------------------------------------------------
# Text and signs
# ----------------------------------------------------------------------------

def text_tex(name, text, w, h, fg, bg, scale=1, border=None, anchor="cc"):
    arr = _blank(w, h, bg[:3], bg[3] if len(bg) > 3 else 1.0)
    if border is not None:
        b = (*border[:3], border[3] if len(border) > 3 else 1.0)    # opaque, also on a transparent bg
        arr[:1, :] = arr[-1:, :] = arr[:, :1] = arr[:, -1:] = b
    pixfont.draw_text(arr, text, w // 2, h // 2, fg, scale=scale, anchor=anchor)
    return _img(name, arr)


def site_sign():
    """Faded yellow Swedish site sign (128 x 64)."""
    w, h = 128, 64
    r = _rng("site_sign")
    arr = _blank(w, h, (0.86, 0.74, 0.2))
    arr[..., :3] *= (0.9 + 0.08 * _fbm(r, h, w, (8, 2), (0.5, 0.3)))[..., None]
    arr[:3, :, :3] = arr[-3:, :, :3] = arr[:, :3, :3] = arr[:, -3:, :3] = (0.12, 0.12, 0.12)
    pixfont.draw_text(arr, "BYGGARBETSPLATS", w // 2, 12, (0.1, 0.1, 0.1), anchor="tc")
    pixfont.draw_text(arr, "OBEHÖRIGA ÄGER\nEJ TILLTRÄDE", w // 2, 30, (0.12, 0.12, 0.12), anchor="tc")
    return _img("site_sign", arr)


def tower_banner():
    w, h = 128, 32
    arr = _blank(w, h, (0.88, 0.86, 0.8))
    arr[:2, :, :3] = arr[-2:, :, :3] = (0.6, 0.1, 0.1)
    pixfont.draw_text(arr, "LEGALLY BINDING", w // 2, h // 2, (0.6, 0.08, 0.08), anchor="cc")
    return _img("tower_banner", arr)


def digit(n, rgb=(1.0, 1.0, 1.0)):
    """Glowing step number (emissive), alpha-cut, 32 x 32."""
    arr = _blank(32, 32, rgb, 0.0)
    m = pixfont.text_mask(str(n), scale=4)
    hh, ww = m.shape
    y0, x0 = (32 - hh) // 2, (32 - ww) // 2
    arr[y0:y0 + hh, x0:x0 + ww, 3] = m.astype(np.float32)
    return _img(f"digit_{n}", arr)


def whiteboard(size=64):
    arr = _blank(size, size, (0.93, 0.94, 0.95))
    arr[:2, :, :3] = arr[-2:, :, :3] = arr[:, :2, :3] = arr[:, -2:, :3] = (0.6, 0.62, 0.64)
    for x in (16, 32, 48):                       # Last Planner columns drawn in marker
        arr[4:-4, x, :3] = (0.2, 0.25, 0.6)
    arr[8, 4:-4, :3] = (0.2, 0.25, 0.6)
    return _img("whiteboard", arr)


def calendar(w=32, h=40):
    arr = _blank(w, h, (0.95, 0.95, 0.92))
    arr[:12, :, :3] = (0.3, 0.5, 0.7)
    for y in range(16, h - 2, 5):
        for x in range(2, w - 2, 4):
            arr[y:y + 3, x:x + 3, :3] = (0.7, 0.7, 0.7)
    arr[26:29, 14:17, :3] = (0.8, 0.1, 0.1)
    return _img("calendar", arr)


def window_view(size=32):
    """Dull glass for cabin windows (grey-blue with a highlight)."""
    arr = _blank(size, size, (0.55, 0.6, 0.66))
    for i in range(size):
        if 0 <= i - 6 < size:
            arr[i, max(0, i - 8):max(0, i - 5), :3] = (0.75, 0.8, 0.85)
    return _img("window_view", arr)


def screen(name, text, rgb_bg=(0.05, 0.1, 0.2), rgb_fg=(0.4, 0.9, 1.0), w=32, h=24):
    return text_tex(name, text, w, h, rgb_fg, (*rgb_bg, 1.0))


# ----------------------------------------------------------------------------
# Billboards (distance silhouettes)
# ----------------------------------------------------------------------------

def _sil(name, mask, rgb=(0.3, 0.33, 0.38)):
    h, w = mask.shape
    arr = _blank(w, h, rgb, 0.0)
    arr[..., 3] = mask.astype(np.float32)
    return _img(name, arr)


def bb_port_crane(w=128, h=128):
    """Ship-to-shore gantry crane silhouette."""
    m = np.zeros((h, w), bool)
    m[40:h, 30:36] = m[40:h, 84:90] = True            # legs
    m[40:46, 24:96] = True                            # portal beam
    m[18:24, 0:w] = True                              # boom
    m[8:24, 52:68] = True                             # machinery house
    m[0:20, 58:61] = True                             # apex
    for i in range(20):                               # stays
        m[2 + i // 2, 60 - i * 3:62 - i * 3] = True
        m[2 + i // 2, 60 + i * 3:62 + i * 3] = True
    m[60:64, 30:90] = True                            # cross brace
    m[24:40, 30:34] = m[24:40, 86:90] = True
    return _sil("bb_port_crane", m)


def bb_warehouses(w=256, h=64):
    """Row of warehouse roofs and a chimney."""
    r = _rng("bb_warehouses")
    m = np.zeros((h, w), bool)
    x = 0
    while x < w:
        bw = int(r.integers(30, 70))
        top = int(r.integers(20, 40))
        m[top:, x:x + bw] = True
        if r.random() < 0.5:                          # saw-tooth roof
            for k in range(0, bw, 10):
                for i in range(6):
                    if x + k + i < w:
                        m[top - i:top, x + k + i] = True
        x += bw + int(r.integers(0, 6))
    m[4:, 180:184] = True
    return _sil("bb_warehouses", m, (0.34, 0.37, 0.42))


def bb_city(w=256, h=64):
    """Far apartment blocks with a few lit windows (used at night too)."""
    r = _rng("bb_city")
    m = np.zeros((h, w), bool)
    x = 0
    while x < w:
        bw = int(r.integers(16, 40))
        top = int(r.integers(8, 36))
        m[top:, x:x + bw] = True
        x += bw + int(r.integers(2, 10))
    return _sil("bb_city", m, (0.38, 0.41, 0.46))


def stars(size=128):
    """Single-pixel stars on black (night sky dome, emissive)."""
    r = _rng("stars")
    arr = _blank(size, size, (0.0, 0.0, 0.0))
    s = r.random((size, size)) < 0.012
    arr[s, :3] = 1.0
    return _img("stars", arr)
