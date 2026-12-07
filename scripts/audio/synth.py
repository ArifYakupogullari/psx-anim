"""Tiny chiptune synthesizer for the film's sound effects (standard library only, no numpy).

Mono float signals in -1..1 at SR = 22050 Hz (PS1-era sample rate). Oscillators: square (duty),
triangle, saw, sine and an NES-style pitched noise; envelopes, pitch sweeps, a one-pole low-pass,
a bit crusher. SFX[name](**kw) returns one effect as a list of floats; render_all() writes every
effect to audio/sfx/<name>.wav for listening.

    python3 scripts/audio/synth.py            # -> audio/sfx/*.wav

All code written for this project.
"""
import array
import math
import pathlib
import random
import struct
import wave

SR = 22050
ROOT = pathlib.Path(__file__).resolve().parents[2]


# ---- building blocks ---------------------------------------------------------------------------
def n_of(sec):
    return max(1, int(sec * SR))


def midi(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def osc(freq, dur, wave="square", duty=0.5, vol=1.0, seed=1, vib=0.0, vib_rate=6.0):
    """freq: Hz or f(t) -> Hz. vib: vibrato depth (fraction of freq)."""
    n = n_of(dur)
    out = [0.0] * n
    ph = 0.0
    rnd = random.Random(seed)
    held, hold_ph = rnd.uniform(-1, 1), 0.0
    fconst = None if callable(freq) else float(freq)
    for i in range(n):
        t = i / SR
        f = fconst if fconst is not None else freq(t)
        if vib:
            f *= 1.0 + vib * math.sin(2 * math.pi * vib_rate * t)
        ph += f / SR
        if wave == "noise":
            hold_ph += f / SR
            if hold_ph >= 1.0:
                hold_ph -= int(hold_ph)
                held = rnd.choice((-1.0, 1.0)) * rnd.uniform(0.5, 1.0)
            v = held
        else:
            p = ph % 1.0
            if wave == "square":
                v = 1.0 if p < duty else -1.0
            elif wave == "tri":
                v = 4 * p - 1 if p < 0.5 else 3 - 4 * p
            elif wave == "saw":
                v = 2 * p - 1
            else:
                v = math.sin(2 * math.pi * p)
        out[i] = v * vol
    return out


def env(x, a=0.005, d=0.05, s=0.6, r=0.1, hold=None):
    """ADSR over a signal; hold = sustain time (default: whatever is left before the release)."""
    n = len(x)
    na, nd, nr = n_of(a), n_of(d), n_of(r)
    ns = n - na - nd - nr if hold is None else n_of(hold)
    out = []
    for i, v in enumerate(x):
        if i < na:
            g = i / na
        elif i < na + nd:
            g = 1 - (1 - s) * (i - na) / nd
        elif i < na + nd + max(0, ns):
            g = s
        else:
            k = i - na - nd - max(0, ns)
            g = s * max(0.0, 1 - k / nr)
        out.append(v * g)
    return out


def decay(x, tau=0.1, attack=0.002):
    na = n_of(attack)
    return [v * (min(1.0, i / na) if na else 1.0) * math.exp(-i / (tau * SR)) for i, v in enumerate(x)]


def lowpass(x, cutoff):
    """One-pole low-pass; cutoff in Hz or f(t)."""
    out, y = [], 0.0
    for i, v in enumerate(x):
        c = cutoff(i / SR) if callable(cutoff) else cutoff
        a = 1 - math.exp(-2 * math.pi * c / SR)
        y += a * (v - y)
        out.append(y)
    return out


def highpass(x, cutoff):
    lp = lowpass(x, cutoff)
    return [v - w for v, w in zip(x, lp)]


def crush(x, bits=6, hold=2):
    q = 2 ** (bits - 1)
    out, last = [], 0.0
    for i, v in enumerate(x):
        if i % hold == 0:
            last = round(v * q) / q
        out.append(last)
    return out


def gain(x, g):
    return [v * g for v in x]


def mix(*xs):
    n = max(len(x) for x in xs)
    out = [0.0] * n
    for x in xs:
        for i, v in enumerate(x):
            out[i] += v
    return out


def cat(*xs):
    out = []
    for x in xs:
        out.extend(x)
    return out


def silence(sec):
    return [0.0] * n_of(sec)


def at(x, sec, total=None):
    """x delayed by sec (padded)."""
    out = silence(sec) + list(x)
    if total:
        out = out[:n_of(total)] + [0.0] * max(0, n_of(total) - len(out))
    return out


def tremolo(x, rate=6.0, depth=0.5):
    return [v * (1 - depth / 2 + depth / 2 * math.sin(2 * math.pi * rate * i / SR)) for i, v in enumerate(x)]


def fade(x, fin=0.01, fout=0.05):
    n, a, b = len(x), n_of(fin), n_of(fout)
    return [v * min(1.0, i / a if a else 1, (n - i) / b if b else 1) for i, v in enumerate(x)]


def norm(x, peak=0.9):
    m = max((abs(v) for v in x), default=0.0)
    return gain(x, peak / m) if m > 1e-9 else x


def note(m, dur, wave="square", duty=0.5, vol=0.5, a=0.002, d=0.04, s=0.7, r=0.04, vib=0.0):
    return env(osc(midi(m), dur, wave, duty, vol, vib=vib), a, d, s, r)


def seq(notes, wave="square", duty=0.5, vol=0.5, gap=0.0, **kw):
    """notes: [(midi or None, seconds)]"""
    return cat(*[(note(m, d, wave, duty, vol, **kw) if m is not None else silence(d)) + silence(gap) for m, d in notes])


def bell(f, dur=0.6, vol=0.5):
    return decay(mix(osc(f, dur, "sine", vol=vol), osc(f * 2.76, dur, "sine", vol=vol * 0.35),
                     osc(f * 5.4, dur, "sine", vol=vol * 0.15)), tau=dur / 3)


# ---- the effects ------------------------------------------------------------------------------
def sfx_pop():
    return decay(osc(lambda t: 700 + 9000 * t, 0.07, "square", 0.25, 0.5), 0.03)


def sfx_pickup():
    return seq([(84, 0.05), (88, 0.05), (91, 0.05), (96, 0.18)], "square", 0.25, 0.4, r=0.12)


def sfx_result():
    return mix(sfx_pop(), at(seq([(67, 0.08), (72, 0.08), (76, 0.08), (79, 0.45)], "square", 0.5, 0.35, r=0.3), 0.08))


def sfx_jump():
    return env(osc(lambda t: 260 + 2600 * t, 0.2, "square", 0.25, 0.45), 0.002, 0.05, 0.6, 0.08)


def sfx_land():
    return mix(decay(lowpass(osc(1200, 0.18, "noise", vol=0.9), 900), 0.05),
               decay(osc(lambda t: 90 - 200 * t, 0.15, "square", vol=0.35), 0.05))


def sfx_step(surface="default", seed=1):
    if surface == "metal":
        return mix(decay(highpass(osc(3000, 0.06, "noise", vol=0.35, seed=seed), 800), 0.015),
                   decay(osc(1150 + 90 * (seed % 3), 0.18, "square", 0.3, 0.12), 0.05))
    if surface == "robot":
        return mix(decay(osc(1800, 0.03, "square", 0.2, 0.25), 0.01),
                   decay(lowpass(osc(4000, 0.05, "noise", vol=0.3, seed=seed), 2500), 0.015))
    if surface == "wood":
        return decay(lowpass(osc(1400, 0.06, "noise", vol=0.5, seed=seed), 1500), 0.02)
    return decay(lowpass(osc(900, 0.05, "noise", vol=0.45, seed=seed), 1000), 0.018)


def sfx_thud_big():
    return crush(mix(decay(osc(lambda t: 70 - 50 * t, 0.6, "sine", vol=0.9), 0.18),
                     decay(lowpass(osc(800, 0.5, "noise", vol=0.9), 600), 0.12),
                     decay(osc(lambda t: 55 - 30 * t, 0.5, "square", vol=0.3), 0.15)), 6, 2)


def sfx_crack():
    return mix(sfx_land(), at(decay(highpass(osc(6000, 0.2, "noise", vol=0.35, seed=7), 2000), 0.05), 0.03))


def sfx_typing(chars=14, rate=0.045):
    out = []
    for k in range(chars):
        out += decay(osc(1500 + 300 * (k % 3), rate, "square", 0.3, 0.18), 0.012)
    return out


def sfx_click():
    return mix(decay(osc(2200, 0.03, "square", 0.5, 0.35), 0.006), decay(osc(5000, 0.02, "noise", vol=0.2), 0.004))


def sfx_cursor():
    return decay(osc(1400, 0.05, "tri", vol=0.3), 0.02)


def sfx_panel():
    return cat(decay(osc(880, 0.05, "square", 0.25, 0.3), 0.025), decay(osc(1320, 0.08, "square", 0.25, 0.3), 0.04))


def sfx_power_on():
    return mix(env(osc(lambda t: 180 + 1400 * t * t, 0.7, "tri", vol=0.4), 0.01, 0.1, 0.8, 0.2),
               at(seq([(88, 0.05), (93, 0.05), (100, 0.12)], "square", 0.125, 0.15, r=0.1), 0.55))


def sfx_whoosh(dur=0.35):
    return env(lowpass(osc(6000, dur, "noise", vol=0.6, seed=3), lambda t: 300 + 3000 * math.sin(math.pi * t / dur)),
               0.05, 0.05, 0.8, dur * 0.5)


def sfx_shimmer():
    return seq([(91, 0.06), (95, 0.06), (98, 0.06), (103, 0.2)], "tri", 0.5, 0.25, r=0.15)


def sfx_record_scratch():
    a = lowpass(osc(lambda t: 3000 * (1 + math.sin(2 * math.pi * 5 * t)), 0.45, "noise", vol=0.7, seed=5), 2500)
    b = osc(lambda t: 600 * (1.6 - 1.2 * t / 0.45) * (1 + 0.5 * math.sin(2 * math.pi * 8 * t)), 0.45, "saw", vol=0.3)
    return env(mix(a, b), 0.01, 0.05, 0.9, 0.12)


def sfx_garble(dur=1.2, pitch=66, seed=1):
    rnd, out = random.Random(seed), []
    while len(out) < n_of(dur):
        m = pitch + rnd.choice((-3, -1, 0, 2, 4, 5))
        out += note(m, rnd.uniform(0.05, 0.09), "square", rnd.choice((0.25, 0.5)), 0.28, r=0.02) + silence(rnd.uniform(0.0, 0.03))
    return out[:n_of(dur)]


def sfx_bee(dur=2.0, seed=2):
    x = osc(lambda t: 205 + 25 * math.sin(2 * math.pi * 0.9 * t) + 10 * math.sin(2 * math.pi * 7.3 * t), dur, "saw", vol=0.3)
    x = mix(x, osc(lambda t: 410 + 40 * math.sin(2 * math.pi * 1.3 * t), dur, "square", 0.3, 0.08))
    return fade(tremolo(lowpass(x, 2200), 23, 0.5), 0.08, 0.2)


def sfx_drone(dur=4.0):
    x = osc(lambda t: 380 + 520 * min(1.0, t / (dur * 0.5)) - 260 * max(0.0, (t - dur * 0.6) / (dur * 0.4)), dur, "saw",
            vol=0.25, vib=0.02, vib_rate=11)
    return fade(lowpass(x, 3000), 0.3, 0.4)


def sfx_rumble(dur=2.5, seed=4):
    x = mix(lowpass(osc(400, dur, "noise", vol=1.0, seed=seed), 180), osc(42, dur, "square", 0.5, 0.15))
    return env(x, dur * 0.25, 0.1, 0.9, dur * 0.35)


def sfx_grind(dur=2.0):
    x = lowpass(osc(lambda t: 900 + 400 * math.sin(2 * math.pi * 9 * t), dur, "noise", vol=0.7, seed=9), 700)
    return env(tremolo(x, 9, 0.6), 0.05, 0.1, 0.8, 0.3)


def sfx_unlock():
    return seq([(72, 0.08), (76, 0.08), (79, 0.08), (84, 0.08), (None, 0.04), (79, 0.1), (84, 0.45)], "square", 0.5, 0.35, r=0.3)


def sfx_creak(dur=1.2):
    return env(lowpass(osc(lambda t: 95 + 35 * math.sin(2 * math.pi * 1.7 * t), dur, "saw", vol=0.5), 900), 0.1, 0.1, 0.8, 0.3)


def sfx_crash(dur=1.6):
    return crush(mix(decay(lowpass(osc(2500, dur, "noise", vol=1.0, seed=11), 1800), dur / 4),
                     decay(osc(lambda t: 60 - 25 * t, dur, "square", vol=0.4), dur / 5),
                     at(decay(lowpass(osc(1500, 0.6, "noise", vol=0.7, seed=12), 900), 0.15), 0.25)), 6, 2)


def sfx_slam():
    return mix(decay(lowpass(osc(1500, 0.35, "noise", vol=0.9, seed=13), 1200), 0.07), decay(osc(110, 0.3, "square", vol=0.3), 0.08))


def sfx_gull():
    def call(t0):
        return at(env(osc(lambda t: 1500 - 900 * t / 0.28, 0.28, "square", 0.25, 0.22, vib=0.04, vib_rate=30), 0.01, 0.05, 0.7, 0.08), t0)
    return mix(call(0.0), call(0.36), gain(call(0.8), 0.6))


def sfx_horn(dur=1.6):
    return env(lowpass(mix(osc(110, dur, "square", 0.5, 0.35), osc(82.4, dur, "square", 0.5, 0.25)), 700), 0.08, 0.1, 0.9, 0.4)


def sfx_sip():
    return env(lowpass(osc(lambda t: 2000 + 3000 * t, 0.4, "noise", vol=0.5, seed=21), lambda t: 500 + 2500 * t), 0.05, 0.05, 0.7, 0.1)


def sfx_engine(dur=3.0):
    return env(tremolo(lowpass(osc(58, dur, "square", 0.3, 0.4), 400), 7, 0.5), 0.4, 0.1, 0.8, 0.5)


def sfx_reverse_beep(n=3):
    return cat(*[note(83, 0.18, "square", 0.5, 0.2) + silence(0.18) for _ in range(n)])


def sfx_whistle():
    a = env(mix(osc(880, 1.1, "square", 0.5, 0.2, vib=0.01), osc(1108, 1.1, "square", 0.5, 0.15, vib=0.01)), 0.05, 0.1, 0.8, 0.3)
    return mix(a, gain(lowpass(osc(6000, 1.1, "noise", vol=0.2), 3000), 0.5))


def sfx_chug(dur=4.0, rate=4.0):
    out = silence(dur)
    k = 0
    while k / rate < dur - 0.1:
        puff = decay(lowpass(osc(2500, 0.12, "noise", vol=0.35, seed=k), 1300), 0.03)
        s = n_of(k / rate)
        for i, v in enumerate(puff):
            if s + i < len(out):
                out[s + i] += v * (1.0 if k % 2 == 0 else 0.6)
        k += 1
    return out


def sfx_flutter(dur=1.2):
    return env(tremolo(lowpass(osc(5000, dur, "noise", vol=0.5, seed=31), 2500), 18, 0.9), 0.1, 0.1, 0.7, 0.4)


def sfx_power_down():
    return env(osc(lambda t: 900 * math.exp(-3.2 * t), 0.9, "square", 0.5, 0.3), 0.005, 0.1, 0.8, 0.3)


def sfx_scanner(dur=4.0):
    return env(mix(osc(300, dur, "sine", vol=0.18), osc(303, dur, "sine", vol=0.18), osc(1200, dur, "tri", vol=0.04)), 0.3, 0.1, 0.9, 0.5)


def sfx_rollup(dur=1.3):
    out = silence(dur)
    for k in range(int(dur * 22)):
        r = decay(highpass(osc(3500, 0.04, "noise", vol=0.3, seed=40 + k), 600), 0.01)
        s = n_of(k / 22)
        for i, v in enumerate(r):
            if s + i < len(out):
                out[s + i] += v
    return mix(out, env(osc(140, dur, "saw", vol=0.08), 0.1, 0.1, 0.9, 0.2))


def sfx_hex_blip(step=0):
    return env(osc(midi(72 + [0, 4, 7, 12, 16, 19][step % 6]), 0.14, "square", 0.25, 0.3), 0.002, 0.03, 0.6, 0.08)


def sfx_clatter():
    return mix(decay(highpass(osc(7000, 0.4, "noise", vol=0.5, seed=50), 1500), 0.08),
               at(decay(osc(1900, 0.2, "square", 0.3, 0.15), 0.04), 0.06), at(decay(osc(1450, 0.2, "square", 0.3, 0.12), 0.04), 0.14))


def sfx_cheer():
    return seq([(76, 0.07), (79, 0.07), (84, 0.07), (88, 0.25)], "square", 0.25, 0.35, r=0.15)


def sfx_happy_beeps(seed=3):
    rnd = random.Random(seed)
    return cat(*[env(osc(lambda t, f=rnd.uniform(900, 2200): f * (1 + 0.6 * t / 0.08), 0.08, "sine", vol=0.3), 0.005, 0.02, 0.7, 0.03)
                 + silence(rnd.uniform(0.02, 0.06)) for _ in range(6)])


def sfx_ping():
    return mix(bell(1760, 0.6, 0.35), at(bell(2637, 0.5, 0.25), 0.09))


def sfx_nav_chime():
    return mix(bell(1568, 0.7, 0.35), at(bell(2093, 0.9, 0.35), 0.14))


def sfx_tick():
    return decay(osc(3000, 0.015, "square", 0.5, 0.15), 0.004)


def sfx_counter(dur=1.4, rate=18):
    return cat(*[sfx_tick() + silence(1 / rate - 0.015) for _ in range(int(dur * rate))])


def sfx_bar_break():
    return mix(decay(highpass(osc(8000, 0.6, "noise", vol=0.6, seed=60), 2500), 0.12), sfx_pop())


def sfx_knock():
    return mix(decay(lowpass(osc(1000, 0.2, "noise", vol=0.6, seed=61), 700), 0.04), decay(osc(320, 0.15, "square", 0.3, 0.2), 0.04))


def sfx_ding():
    return bell(1318.5, 1.6, 0.45)


def sfx_wrench():
    return mix(decay(osc(2400, 0.3, "square", 0.3, 0.12), 0.06), decay(osc(3170, 0.3, "square", 0.3, 0.08), 0.05),
               decay(highpass(osc(6000, 0.05, "noise", vol=0.3, seed=62), 2000), 0.01))


def sfx_wind(dur=5.0):
    x = lowpass(osc(8000, dur, "noise", vol=0.6, seed=70), lambda t: 350 + 250 * math.sin(2 * math.pi * 0.23 * t))
    return env(tremolo(x, 0.4, 0.6), 0.8, 0.1, 0.9, 1.0)


def sfx_hive(dur=6.0):
    x = mix(osc(110, dur, "saw", vol=0.18, vib=0.006, vib_rate=4.7), osc(165.2, dur, "saw", vol=0.12, vib=0.006, vib_rate=5.3),
            osc(220.5, dur, "saw", vol=0.09, vib=0.006, vib_rate=6.1))
    return env(tremolo(lowpass(x, 900), 5.5, 0.35), 1.0, 0.1, 0.9, 1.0)


def sfx_signal(step=0):
    return env(osc(midi(79 + [0, 3, 5, 7, 10, 12][step % 6]), 0.18, "sine", vol=0.35), 0.003, 0.04, 0.6, 0.1)


def sfx_chord_final(dur=3.5):
    return env(mix(*[osc(midi(m), dur, "square" if k == 0 else "tri", 0.5, 0.18) for k, m in enumerate((48, 60, 64, 67, 72))]),
               0.01, 0.3, 0.6, dur * 0.6)


def sfx_synth_note(dur=4.5):
    return env(osc(midi(69), dur, "tri", vol=0.35, vib=0.004, vib_rate=5), dur * 0.3, 0.1, 0.9, dur * 0.4)


def sfx_arp_rise(dur=3.0):
    notes, t, k = [], 0.0, 0
    scale = [60, 64, 67, 72, 76, 79, 84, 88]
    while t < dur:
        step = 0.16 - 0.08 * (t / dur)
        notes.append((scale[k % len(scale)] + 12 * (k // len(scale)), step))
        t += step
        k += 1
    return seq(notes, "square", 0.25, 0.25, r=0.05)


def sfx_oof(seed=0):
    return env(osc(lambda t: 330 - 220 * t / 0.3, 0.3, "square", 0.5, 0.3), 0.005, 0.05, 0.7, 0.1)


def sfx_gate(dur=1.0):
    return mix(sfx_creak(dur), at(sfx_knock(), dur * 0.85))


def sfx_stamp_lift():
    return sfx_whoosh(0.5)


def sfx_sad_trombone():
    """'wah wah wah waaah' on a muted square"""
    def wah(m, d, vib=0.0):
        x = env(osc(midi(m), d, "square", 0.35, 0.3, vib=vib, vib_rate=7), 0.03, 0.05, 0.8, 0.08)
        return lowpass(x, lambda t: 500 + 1400 * math.sin(math.pi * min(1.0, t / d)))
    return cat(wah(58, 0.32), wah(57, 0.32), wah(56, 0.32), wah(55, 1.0, vib=0.02))


def sfx_uhoh():
    return seq([(67, 0.12), (None, 0.03), (60, 0.3)], "square", 0.5, 0.3, r=0.12)


def sfx_knuckles(n=3):
    out = []
    for k in range(n):
        out += decay(highpass(osc(5000, 0.05, "noise", vol=0.6, seed=80 + k), 1500), 0.008) + silence(0.13)
    return out


def sfx_tape():
    x = highpass(osc(lambda t: 2500 + 1500 * math.sin(2 * math.pi * 31 * t), 0.45, "noise", vol=0.5, seed=81), 900)
    return env(tremolo(x, 37, 0.7), 0.01, 0.05, 0.8, 0.1)


def sfx_slide_down(dur=0.8):
    return env(osc(lambda t: 1300 * (1 - 0.6 * t / dur), dur, "sine", vol=0.3, vib=0.01, vib_rate=8), 0.02, 0.05, 0.9, 0.15)


def sfx_printer(dur=3.0):
    out = []
    while len(out) < n_of(dur):
        out += env(osc(lambda t: 420 + 60 * math.sin(2 * math.pi * 3 * t), 0.18, "square", 0.3, 0.12), 0.01, 0.02, 0.8, 0.03)
        out += decay(osc(1800, 0.04, "square", 0.5, 0.08), 0.01)
    return fade(lowpass(out[:n_of(dur)], 2500), 0.05, 0.2)


def sfx_chirp(seed=5):
    rnd = random.Random(seed)
    out = []
    for _ in range(3):
        f0 = rnd.uniform(2800, 3600)
        out += env(osc(lambda t, f0=f0: f0 * (1 + 0.35 * math.sin(2 * math.pi * 14 * t)), 0.09, "sine", vol=0.25), 0.005, 0.02, 0.7, 0.03)
        out += silence(rnd.uniform(0.04, 0.1))
    return out


def sfx_sweep(dur=1.0):
    return env(osc(lambda t: 300 + 900 * t / dur, dur, "tri", vol=0.25), 0.05, 0.1, 0.7, 0.3)


def sfx_pat():
    return decay(lowpass(osc(600, 0.12, "noise", vol=0.6, seed=82), 500), 0.03)


def sfx_splash():
    return mix(decay(lowpass(osc(3000, 0.5, "noise", vol=0.5, seed=83), lambda t: 2500 - 3500 * t), 0.12),
               at(cat(*[decay(osc(midi(84 + k * 3), 0.05, "sine", vol=0.15), 0.02) + silence(0.03) for k in range(4)]), 0.08))


def sfx_clunk():
    """big switch: floodlights going off"""
    return mix(decay(osc(140, 0.25, "square", 0.5, 0.3), 0.04), decay(lowpass(osc(2500, 0.08, "noise", vol=0.5, seed=84), 1800), 0.015))


def sfx_select():
    return seq([(88, 0.04), (95, 0.08)], "square", 0.25, 0.25, r=0.05)


SFX = {k[4:]: v for k, v in dict(globals()).items() if k.startswith("sfx_")}


def write_wav(path, left, right=None, sr=SR):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    right = left if right is None else right
    n = max(len(left), len(right))
    buf = array.array("h", [0]) * (2 * n)
    for i in range(n):
        lv = left[i] if i < len(left) else 0.0
        rv = right[i] if i < len(right) else 0.0
        buf[2 * i] = int(max(-1.0, min(1.0, lv)) * 32767)
        buf[2 * i + 1] = int(max(-1.0, min(1.0, rv)) * 32767)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(buf.tobytes())


def read_wav_mono(path):
    """16-bit PCM WAV at SR -> list of floats (channels averaged)."""
    with wave.open(str(path), "rb") as w:
        ch, sw, sr, n = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
        assert sw == 2 and sr == SR, f"{path}: need 16-bit {SR} Hz, got {sw * 8}-bit {sr} Hz"
        data = array.array("h", w.readframes(n))
    if ch == 1:
        return [v / 32768 for v in data]
    return [sum(data[i:i + ch]) / (ch * 32768) for i in range(0, len(data), ch)]


def render_all(out=ROOT / "audio" / "sfx"):
    for name, fn in SFX.items():
        x = fn()
        write_wav(out / f"{name}.wav", x)
    print(f"{len(SFX)} effects -> {out}")


if __name__ == "__main__":
    render_all()
