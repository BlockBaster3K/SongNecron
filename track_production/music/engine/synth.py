"""Синтез-примитивы и инструменты «Тишины Царя» (48 кГц, numpy).

Все функции возвращают моно (N,) float32, кроме помеченных stereo (N,2).
Инструменты возвращают готовый к подмешиванию звук; реверб/дилей — на шинах в arrange.py.
"""
from __future__ import annotations

import numpy as np
from scipy import signal

from .core import (SR, BEAT, BAR, SIXTEENTH, TAU, db, midi, n_of, stereo, pan, fade,
                   env_exp, env_adsr, hpf, lpf, eq, filt, soft_clip, bitcrush, norm_peak,
                   rng, lerp)


def _mono(x):
    """Привести результат к моно (N,)."""
    x = np.asarray(x, dtype=np.float32)
    return x[:, 0] if x.ndim == 2 else x


# =========================================================================== осцилляторы
def sine(freq: float | np.ndarray, n: int, phase: float = 0.0) -> np.ndarray:
    if np.isscalar(freq):
        t = np.arange(n, dtype=np.float32) / SR
        return np.sin(TAU * freq * t + phase).astype(np.float32)
    ph = np.cumsum(freq.astype(np.float64)) * TAU / SR + phase
    return np.sin(ph).astype(np.float32)


def saw_additive(freq: float, n: int, max_harm: int = 40, phase: float = 0.0,
                 rolloff: float = 1.0) -> np.ndarray:
    """Пила через аддитивный синтез (band-limited). rolloff>1 — темнее."""
    t = np.arange(n, dtype=np.float32) / SR
    y = np.zeros(n, dtype=np.float32)
    kmax = int(min(max_harm, (SR * 0.45) / max(20.0, freq)))
    for k in range(1, max(1, kmax) + 1):
        y += np.sin(TAU * freq * k * t + phase) * np.float32((1.0 / (k ** rolloff)) * (1 if k % 2 else -1))
    return (y * (2.0 / np.pi)).astype(np.float32)


def square_additive(freq: float, n: int, max_harm: int = 40, phase: float = 0.0) -> np.ndarray:
    t = np.arange(n, dtype=np.float32) / SR
    y = np.zeros(n, dtype=np.float32)
    kmax = int(min(max_harm, (SR * 0.45) / max(20.0, freq)))
    for k in range(1, kmax + 1, 2):
        y += np.sin(TAU * freq * k * t + phase) / k
    return (y * (4.0 / np.pi)).astype(np.float32)


def triangle(freq: float, n: int, phase: float = 0.0) -> np.ndarray:
    t = np.arange(n, dtype=np.float32) / SR
    ph = (freq * t + phase) % 1.0
    return (4.0 * np.abs(ph - 0.5) - 1.0).astype(np.float32)


def supersaw(freq: float, n: int, voices: int = 5, detune_cents: float = 14.0,
             seed: int = 0, rolloff: float = 1.1, stereo_out: bool = True):
    """Стэк расстроенных пил (широкий стерео). Возвращает (n,2) если stereo_out."""
    r = rng(seed)
    out = np.zeros((n, 2), dtype=np.float32)
    for v in range(voices):
        cents = (v - (voices - 1) / 2.0) / max(1, (voices - 1) / 2.0) * detune_cents if voices > 1 else 0.0
        f = freq * 2.0 ** (cents / 1200.0)
        w = saw_additive(f, n, max_harm=28, phase=float(r.uniform(0, TAU)), rolloff=rolloff)
        p = (v / max(1, voices - 1)) * 2.0 - 1.0 if voices > 1 else 0.0
        if stereo_out:
            a = (p * 0.85 + 1.0) * 0.25 * np.pi
            out[:, 0] += w * np.float32(np.cos(a))
            out[:, 1] += w * np.float32(np.sin(a))
    out /= np.float32(np.sqrt(voices))
    return out if stereo_out else out.mean(axis=1)


def fm_bell(freq: float, n: int, ratio: float = 1.41, index: float = 3.0,
            index_decay: float = 0.12, decay: float = 1.2) -> np.ndarray:
    """FM-колокол: несущая + модулятор с затухающим индексом."""
    t = np.arange(n, dtype=np.float32) / SR
    idx = index * np.exp(-t / max(0.001, index_decay))
    mod = np.sin(TAU * freq * ratio * t + 0.3) * idx
    y = np.sin(TAU * freq * t + mod)
    e = np.exp(-t / max(0.01, decay))
    return (y * e).astype(np.float32)


def noise(n: int, color: str = "white", seed: int = 0) -> np.ndarray:
    r = rng(seed)
    w = r.standard_normal(n).astype(np.float32)
    if color == "white":
        return w
    if color == "pink":
        # 1/f через фильтр (приближение)
        b = [0.049922035, -0.095993537, 0.050612699, -0.004408786]
        a = [1.0, -2.494956002, 2.017265875, -0.522189400]
        return signal.lfilter(b, a, w).astype(np.float32) * 3.0
    if color == "brown":
        return signal.lfilter([1.0], [1.0, -0.995], w).astype(np.float32) * 6.0
    raise ValueError(color)


# =========================================================================== ударные
def kick(sub_freq: float = 46.0, start_freq: float = 120.0, pitch_time: float = 0.035,
         decay: float = 0.30, click: float = 0.55, drive: float = 1.6,
         dur: float | None = None, seed: int = 1) -> np.ndarray:
    """Сабовый кик: синус-свип + клик. decay — постоянная затухания тела (с)."""
    n = n_of(dur if dur else max(0.45, decay * 4.0))
    t = np.arange(n, dtype=np.float32) / SR
    f = sub_freq + (start_freq - sub_freq) * np.exp(-t / max(1e-4, pitch_time))
    body = np.sin(np.cumsum(f.astype(np.float64)) * TAU / SR).astype(np.float32)
    env = np.exp(-t / max(0.01, decay))
    # микро-атака
    env[: n_of(0.002)] *= np.linspace(0, 1, n_of(0.002), dtype=np.float32)
    body = body * env
    body = soft_clip(body * drive, 1.0)
    # клик: короткий шум + импульс в 2–4 кГц
    if click > 0:
        nc = n_of(0.02)
        ck = noise(nc, seed=seed) * env_exp(nc, 0.004, 0.0005)
        ck = filt(stereo(ck), "bandpass", 2800.0, 1.0)[:, 0] * click * 0.9
        body[:nc] += ck[:nc]
    body = _mono(hpf(body, 20.0))
    return fade(body, 0.0, 0.02)


def eight08(freq: float, dur: float, drive: float = 1.0, attack: float = 0.006,
            decay: float = 0.9, sustain: float = 0.75, release: float = 0.08,
            glide_down: float = 0.0, glide_time: float = 0.08,
            vibrato: float = 0.0, glide_start: float | None = None,
            glide_in_time: float = 0.06) -> np.ndarray:
    """808: синус (+треугольник) с ровной атакой, лёгким глиссандо в конце, сатурацией.

    * drive: 1 — чистый (Verse 2 / интро), 2–6 — «дисторшн-808» (хук).
    * glide_down: на сколько полутонов увести тон вниз в конце (например 2.0).
    * glide_start: стартовая частота (напр. freq*2 — «подъезд» к ноте).
    """
    n = n_of(dur + release)
    t = np.arange(n, dtype=np.float32) / SR
    f = np.full(n, freq, dtype=np.float32)
    if glide_start is not None and glide_in_time > 0:
        k = np.exp(-t / glide_in_time)
        f = (freq + (glide_start - freq) * k).astype(np.float32)
    if glide_down > 0:
        t0 = max(0.0, dur - glide_time)
        g = np.clip((t - t0) / max(1e-4, glide_time), 0.0, 1.0)
        f = (f * 2.0 ** (-(glide_down / 12.0) * g)).astype(np.float32)
    if vibrato > 0:
        f = (f * (1.0 + vibrato * np.sin(TAU * 5.5 * t))).astype(np.float32)
    ph = np.cumsum(f.astype(np.float64)) * TAU / SR
    y = np.sin(ph).astype(np.float32) + 0.18 * np.sin(2 * ph).astype(np.float32) + 0.06 * np.sin(3 * ph).astype(np.float32)
    # огибающая
    a_n = n_of(attack)
    e = np.ones(n, dtype=np.float32)
    e[:a_n] = np.linspace(0, 1, a_n, dtype=np.float32)
    d_n = n_of(decay)
    d_env = sustain + (1.0 - sustain) * np.exp(-np.arange(n, dtype=np.float32) / max(1, d_n / 3.0))
    e *= d_env
    r_n = n_of(release)
    e[-r_n:] *= np.linspace(1, 0, r_n, dtype=np.float32)
    y = y * e
    if drive > 1.001:
        y = np.tanh(y * drive) / np.tanh(drive)
        y = _mono(hpf(y, 24.0))
    return fade(_mono(y), 0.0, 0.015)


def snare_industrial(dur: float = 0.45, seed: int = 3, pitch: float = 180.0,
                     metal: float = 0.6, noise_amt: float = 0.8, bright: float = 4200.0) -> np.ndarray:
    """Индустриальный снейр: металлический «лязг» (негармонические партиалы) + шум-вспышка."""
    n = n_of(dur)
    t = np.arange(n, dtype=np.float32) / SR
    r = rng(seed)
    # металл: 6 негармонических партиалов
    y = np.zeros(n, dtype=np.float32)
    ratios = [1.0, 1.47, 1.93, 2.61, 3.42, 4.37]
    for i, rr in enumerate(ratios):
        f = pitch * rr * r.uniform(0.97, 1.03)
        e = np.exp(-t / (0.09 / (1 + i * 0.35)))
        y += np.sin(TAU * f * t + r.uniform(0, TAU)).astype(np.float32) * e * (1.0 / (1 + i * 0.5))
    y = y * metal
    # шум-вспышка
    nz = noise(n, seed=seed + 10) * env_exp(n, 0.075, 0.001)
    nz = filt(stereo(nz), "bandpass", bright, 0.8)[:, 0] * 0.9 + filt(stereo(nz), "highpass", 1800.0)[:, 0] * 0.25
    y += nz * noise_amt * 0.5
    # «выстрел» на атаке
    tr = noise(n_of(0.012), seed=seed + 20) * env_exp(n_of(0.012), 0.003, 0.0003)
    y[: len(tr)] += tr * 0.6
    y = _mono(hpf(y, 160.0))
    y = _mono(soft_clip(y * 1.8, 1.0))
    return fade(_mono(y), 0.0, 0.03)


def servo_clap(dur: float = 0.38, seed: int = 5) -> np.ndarray:
    """«Клап» из сервопривода: 3 коротких шумовых всплеска + жужжание шагового мотора."""
    n = n_of(dur)
    y = np.zeros(n, dtype=np.float32)
    r = rng(seed)
    for i, off in enumerate([0.0, 0.011, 0.024, 0.038]):
        nn = n_of(0.09)
        b = noise(nn, seed=seed + i) * env_exp(nn, 0.018, 0.0004)
        b = filt(stereo(b), "bandpass", 1100.0 + 250 * i, 1.2)[:, 0]
        s = n_of(off)
        m = min(nn, n - s)
        if m > 0:
            y[s: s + m] += b[:m] * (0.9 if i < 3 else 0.7)
    # мотор-жужжание: пила ~110 Гц с ЧМ
    nm = n_of(0.16)
    tm = np.arange(nm, dtype=np.float32) / SR
    fm = 115.0 + 25.0 * np.sin(TAU * 38 * tm) + 60.0 * np.exp(-tm / 0.03)
    saw = saw_additive(1.0, nm, max_harm=1)  # placeholder shape
    ph = np.cumsum(fm.astype(np.float64)) * TAU / SR
    buzz = (np.sin(ph) + 0.5 * np.sin(2 * ph) + 0.3 * np.sin(3 * ph)).astype(np.float32) * env_exp(nm, 0.05, 0.002)
    s0 = n_of(0.03)
    m = min(nm, n - s0)
    y[s0: s0 + m] += buzz[:m] * 0.35
    y = _mono(hpf(y, 220.0))
    return fade(_mono(soft_clip(y * 1.4, 1.0)), 0.0, 0.02)


def gauss_tick(dur: float = 0.06, freq: float = 5600.0, seed: int = 0, bit: int = 8,
               decay: float = 0.008, q: float = 3.0, buzz: float = 0.0) -> np.ndarray:
    """Гаусс-тик (электрический щелчок): импульс шума через bandpass + bitcrush + микро-хвост."""
    n = n_of(dur)
    r = rng(seed)
    w = r.standard_normal(n).astype(np.float32) * env_exp(n, decay, 0.0003)
    bp = filt(stereo(w), "bandpass", freq * r.uniform(0.92, 1.08), q)[:, 0]
    bp += filt(stereo(w), "highpass", 7000.0)[:, 0] * 0.35
    if buzz > 0:
        nb = min(n, n_of(0.03))
        tb = np.arange(nb, dtype=np.float32) / SR
        bp[:nb] += np.sin(TAU * freq * 0.5 * tb).astype(np.float32) * env_exp(nb, 0.006, 0.0002) * buzz
    y = _mono(bitcrush(bp, bits=bit))
    return fade(y, 0.0, 0.01)


def hat_metal(dur: float = 0.09, seed: int = 0, tone: float = 8200.0, decay: float = 0.02) -> np.ndarray:
    n = n_of(dur)
    w = noise(n, seed=seed) * env_exp(n, decay, 0.0005)
    y = filt(stereo(w), "highpass", tone, 0.9)[:, 0]
    y += filt(stereo(w), "bandpass", tone * 1.25, 2.0)[:, 0] * 0.5
    return fade(y * 0.8, 0.0, 0.008)


def anvil(dur: float = 0.9, freq: float = 520.0, seed: int = 7, bright: float = 1.0) -> np.ndarray:
    """Наковальня/металлический удар (ингармонические моды + шумовая атака)."""
    n = n_of(dur)
    t = np.arange(n, dtype=np.float32) / SR
    r = rng(seed)
    ratios = [1.0, 1.58, 2.24, 2.92, 3.71, 4.86, 6.12, 7.4]
    y = np.zeros(n, dtype=np.float32)
    for i, rr in enumerate(ratios):
        f = freq * rr * r.uniform(0.985, 1.015)
        amp = (1.0 / (1 + i * 0.55)) * r.uniform(0.7, 1.0)
        dec = 0.32 / (1 + i * 0.28)
        y += np.sin(TAU * f * t + r.uniform(0, TAU)).astype(np.float32) * np.exp(-t / dec) * amp
    attack = noise(n_of(0.02), seed=seed) * env_exp(n_of(0.02), 0.004, 0.0004)
    y[: len(attack)] += attack * 0.8
    if bright > 0:
        y = eq(y, ("peak", 2400.0, 3.0 * bright, 1.0), ("highshelf", 6000.0, 2.0 * bright))
    y = _mono(hpf(y, 260.0))
    y = _mono(soft_clip(y * 1.3, 1.0))
    return fade(y, 0.0, 0.05)


def riser(dur: float, f_lo: float = 300.0, f_hi: float = 9000.0, seed: int = 0,
          tone: float | None = None, amp: float = 1.0) -> np.ndarray:
    """Рисерзер: шумовой «вдох» + поднимающийся тон. Стерео."""
    n = n_of(dur)
    t = np.arange(n, dtype=np.float32) / SR
    r = rng(seed)
    wl = r.standard_normal(n).astype(np.float32)
    wr = r.standard_normal(n).astype(np.float32)
    # 4 полосы, кроссфейд снизу вверх по прогрессу
    prog = (t / max(1e-4, dur)) ** 1.6
    bands = [(f_lo, 1.0), (f_lo * 2.7, 2.0), (f_lo * 7.0, 2.0), (min(f_hi, 14000.0), 1.5)]
    out = np.zeros((n, 2), dtype=np.float32)
    for ch, w in enumerate((wl, wr)):
        acc = np.zeros(n, dtype=np.float32)
        for i, (fc, q) in enumerate(bands):
            center = (i + 0.5) / len(bands)
            g = np.exp(-((prog - center) ** 2) / 0.045)
            b = filt(stereo(w), "bandpass", fc, q)[:, 0] * g.astype(np.float32)
            acc += b
        out[:, ch] = acc
    env = (prog ** 0.7) * np.minimum(1.0, (dur - t) / 0.02)
    out *= env[:, None]
    if tone:
        f = tone * (1.0 + 1.5 * prog)
        ph = np.cumsum(f.astype(np.float64)) * TAU / SR
        s = np.sin(ph).astype(np.float32) * env * 0.35
        out[:, 0] += s
        out[:, 1] += s
    return fade(out * np.float32(amp), 0.0, 0.02)


def sub_drop(dur: float = 1.2, f_start: float = 62.0, f_end: float = 28.0, drive: float = 2.5) -> np.ndarray:
    """Саб-дроп: 808-глиссандо вниз (для стоп-тайма)."""
    n = n_of(dur)
    t = np.arange(n, dtype=np.float32) / SR
    f = f_start * (f_end / f_start) ** (t / dur)
    ph = np.cumsum(f.astype(np.float64)) * TAU / SR
    y = np.sin(ph).astype(np.float32) * np.exp(-t / (dur * 0.55))
    y[: n_of(0.004)] *= np.linspace(0, 1, n_of(0.004), dtype=np.float32)
    y = np.tanh(y * drive) / np.tanh(drive)
    return fade(y, 0.0, 0.05)


# =========================================================================== бас / синты
def saw_bass(freq: float, dur: float, drive: float = 2.2, cutoff: float = 750.0,
             env_cut: float = 2.2, seed: int = 0, sub_mix: float = 0.35) -> np.ndarray:
    """«Злой» бас: 2 детюн-пилы + саб-синус → волновой фолдер → LP с огибающей."""
    n = n_of(dur + 0.03)
    t = np.arange(n, dtype=np.float32) / SR
    r = rng(seed)
    s = supersaw(freq, n, voices=2, detune_cents=9.0, seed=seed + 1, rolloff=0.9, stereo_out=False)
    sub = np.sin(TAU * freq * 0.5 * t).astype(np.float32)
    y = s + sub_mix * sub
    # wavefolder-ish
    y = np.sin(y * (1.0 + drive) * 1.4).astype(np.float32)
    y = np.tanh(y * drive * 0.8).astype(np.float32)
    # LP с огибающей: кроссфейд двух статических фильтров (быстро и без «цифры»)
    lo = filt(stereo(y), "lowpass", cutoff * 0.55, 1.1)[:, 0]
    hi = filt(stereo(y), "lowpass", min(cutoff * env_cut, 9000.0), 1.1)[:, 0]
    eg = np.exp(-t / max(0.02, dur * 0.45))
    y = hi * eg + lo * (1 - eg)
    # огибающая амплитуды
    a = n_of(0.004)
    e = np.ones(n, dtype=np.float32)
    e[:a] = np.linspace(0, 1, a)
    rls = n_of(0.03)
    e[-rls:] *= np.linspace(1, 0, rls)
    y *= e
    return fade(_mono(hpf(y, 70.0)), 0.0, 0.01)


def lead_saw(freq: float, dur: float, detune: float = 12.0, cutoff: float = 3200.0,
             seed: int = 0, attack: float = 0.01, release: float = 0.12,
             vibrato: float = 0.004) -> np.ndarray:
    """Лид: супер-пила (стерео) → LP → лёгкое вибрато."""
    n = n_of(dur + release)
    t = np.arange(n, dtype=np.float32) / SR
    st = supersaw(freq, n, voices=3, detune_cents=detune, seed=seed, rolloff=0.95, stereo_out=True)
    if vibrato > 0:
        vib = 1.0 + vibrato * np.sin(TAU * 5.2 * t) * np.clip((t - 0.12) / 0.2, 0, 1)
        # простой способ: умножить на медленный фазовый сдвиг через амплитудную модуляцию гармоник
        st = st * vib.astype(np.float32)[:, None]
    st = hpf(st, 160.0)
    st = filt(st, "lowpass", cutoff, 0.9)
    a_n = n_of(attack)
    e = np.ones(n, dtype=np.float32)
    e[:a_n] = np.linspace(0, 1, a_n) ** 0.6
    e[int(dur * SR):] *= np.linspace(1, 0, n - int(dur * SR)) if int(dur * SR) < n else 1.0
    st *= e[:, None]
    return fade(st, 0.0, 0.01)


def lead_bell(freq: float, dur: float = 1.2, ratio: float = 1.41, index: float = 2.6,
              decay: float = 0.5) -> np.ndarray:
    """Колокольный лид (FM). Моно."""
    n = n_of(dur)
    y = fm_bell(freq, n, ratio=ratio, index=index, index_decay=0.18, decay=decay)
    return fade(np.tanh(y * 1.2).astype(np.float32), 0.001, 0.03)


def pad_cold(notes: list[float], dur: float, cutoff: float = 900.0, attack: float = 1.2,
             release: float = 1.8, seed: int = 0, detune: float = 16.0,
             lfo_rate: float = 0.13, lfo_depth: float = 0.25) -> np.ndarray:
    """Холодный пэд: супер-пилы аккорда → LP (с медленным LFO по кроссфейду) → стерео."""
    n = n_of(dur + release)
    t = np.arange(n, dtype=np.float32) / SR
    out = np.zeros((n, 2), dtype=np.float32)
    for i, m in enumerate(notes):
        out += supersaw(midi(m), n, voices=4, detune_cents=detune, seed=seed + i * 13, rolloff=1.15, stereo_out=True)
    out /= np.float32(np.sqrt(max(1, len(notes))))
    lo = filt(out, "lowpass", cutoff * 0.55, 0.8)
    hi = filt(out, "lowpass", cutoff * 1.6, 0.8)
    lfo = (0.5 + 0.5 * np.sin(TAU * lfo_rate * t + 0.7)).astype(np.float32) * lfo_depth
    y = lo * (1 - lfo)[:, None] + hi * lfo[:, None]
    a_n = n_of(attack)
    e = np.ones(n, dtype=np.float32)
    e[:a_n] = np.linspace(0, 1, a_n) ** 1.5
    r_n = n_of(release)
    e[-r_n:] *= np.linspace(1, 0, r_n) ** 1.3
    y *= e[:, None]
    return fade(hpf(y, 120.0), 0.0, 0.02)


def pad_warm(notes: list[float], dur: float, attack: float = 0.8, release: float = 1.2,
             cutoff: float = 1700.0, seed: int = 0) -> np.ndarray:
    """Тёплый «рассветный» пэд: синус+треугольник+лёгкая пила, мягкий LP, широкий стерео."""
    n = n_of(dur + release)
    t = np.arange(n, dtype=np.float32) / SR
    out = np.zeros((n, 2), dtype=np.float32)
    for i, m in enumerate(notes):
        f = midi(m)
        for ch in range(2):
            det = 1.0 + (0.0015 if ch == 0 else -0.0015) * (1 + i * 0.3)
            ph = TAU * f * det * t
            sig = (np.sin(ph) * 0.6 + np.sin(2 * ph) * 0.12
                   + triangle(f * det, n) * 0.35
                   + saw_additive(f * det, n, max_harm=10, rolloff=1.8) * 0.18)
            out[:, ch] += sig.astype(np.float32)
    out /= np.float32(np.sqrt(max(1, len(notes))))
    out = filt(out, "lowpass", cutoff, 0.75)
    out = hpf(out, 90.0)
    a_n = n_of(attack)
    e = np.ones(n, dtype=np.float32)
    e[:a_n] = np.linspace(0, 1, a_n) ** 1.3
    r_n = n_of(release)
    e[-r_n:] *= np.linspace(1, 0, r_n) ** 1.2
    return fade(out * e[:, None], 0.0, 0.02)


def drone(dur: float, f: float = 36.0, seed: int = 0, bright: float = 0.25) -> np.ndarray:
    """Sub-дрон «гробница дышит»: саб + биения + фильтрованный шум-гул."""
    n = n_of(dur)
    t = np.arange(n, dtype=np.float32) / SR
    r = rng(seed)
    y = np.sin(TAU * f * t).astype(np.float32)
    y += 0.5 * np.sin(TAU * (f * 2.0 + 0.37) * t + 1.1).astype(np.float32)
    y += 0.3 * np.sin(TAU * (f * 3.02 + 0.11) * t + 0.4).astype(np.float32)
    # медленная «волна» дыхания
    y *= (0.75 + 0.25 * np.sin(TAU * 0.11 * t + r.uniform(0, TAU))).astype(np.float32)
    rum = noise(n, "brown", seed=seed + 3)
    rum = filt(stereo(rum), "lowpass", 120.0 + 60.0 * bright, 0.8)[:, 0] * 0.9
    rum = filt(stereo(rum), "bandpass", 70.0, 1.2)[:, 0] * 0.8
    y = y + rum * 0.6
    out = np.stack([y, y], axis=1).astype(np.float32)
    # лёгкая стерео-раскачка шума
    nz = noise(n, seed=seed + 9) * 0.05 * bright
    nz = filt(stereo(nz), "bandpass", 420.0, 1.5)
    out += nz.astype(np.float32)
    return fade(out, 1.0, 1.0)


def choir_ah(notes: list[float], dur: float, attack: float = 0.6, release: float = 1.0,
             seed: int = 0, vowel: str = "ah") -> np.ndarray:
    """«Хор»: пила-стэк → 3 формантных пика (а-а-а), стерео, мягко."""
    n = n_of(dur + release)
    formants = {"ah": [(750, 1.0, 5), (1150, 0.6, 6), (2800, 0.25, 7)],
                "oh": [(500, 1.0, 5), (850, 0.5, 6), (2500, 0.2, 7)],
                "uh": [(350, 1.0, 5), (700, 0.5, 6), (2400, 0.15, 7)]}[vowel]
    out = np.zeros((n, 2), dtype=np.float32)
    for i, m in enumerate(notes):
        st = supersaw(midi(m), n, voices=3, detune_cents=18.0, seed=seed + i * 7, rolloff=1.3, stereo_out=True)
        acc = np.zeros_like(st)
        for fc, g, q in formants:
            acc += filt(st, "bandpass", fc, q) * np.float32(g)
        out += acc
    out = hpf(out, 200.0)
    a_n = n_of(attack)
    e = np.ones(n, dtype=np.float32)
    e[:a_n] = np.linspace(0, 1, a_n)
    r_n = n_of(release)
    e[-r_n:] *= np.linspace(1, 0, r_n)
    return fade(out * e[:, None] * np.float32(0.5 / max(1, np.sqrt(len(notes)))), 0.0, 0.02)


def servo_move(dur: float = 0.6, f0: float = 95.0, f1: float = 150.0, seed: int = 0) -> np.ndarray:
    """Серво-движение: жужжание с подъёмом тона, «тик-тик-ВЖЖ»."""
    n = n_of(dur)
    t = np.arange(n, dtype=np.float32) / SR
    f = f0 + (f1 - f0) * (t / dur)
    f = f * (1.0 + 0.06 * np.sin(TAU * 42.0 * t))      # шаговый «ропот»
    ph = np.cumsum(f.astype(np.float64)) * TAU / SR
    y = np.sin(ph) + 0.6 * np.sin(2 * ph + 0.4) + 0.35 * np.sin(3 * ph)
    y = y.astype(np.float32)
    y *= env_adsr(n, 0.05, 0.15, 0.7, 0.25)
    nz = filt(stereo(noise(n, seed=seed) * env_adsr(n, 0.05, 0.1, 0.4, 0.2)), "bandpass", 1800.0, 1.5)
    y = y + nz[:, 0] * 0.25
    return fade(_mono(hpf(y, 70.0)), 0.0, 0.02)


def gauss_zap(dur: float = 0.5, seed: int = 0, f_lo: float = 1200.0, f_hi: float = 6000.0) -> np.ndarray:
    """Электрический разряд (тесла-дуга): трескучий шум с ЧМ-«жужжанием»."""
    n = n_of(dur)
    t = np.arange(n, dtype=np.float32) / SR
    r = rng(seed)
    # огибающая: резкая атака, дрожащее затухание
    e = np.exp(-t / (dur * 0.35)) * (0.6 + 0.4 * np.abs(np.sin(TAU * 27.0 * t + r.uniform(0, TAU)))).astype(np.float32)
    e[: n_of(0.003)] *= np.linspace(0, 1, n_of(0.003))
    w = r.standard_normal(n).astype(np.float32)
    y = np.zeros(n, dtype=np.float32)
    for i, fc in enumerate([f_lo, (f_lo + f_hi) / 2, f_hi, f_hi * 1.6]):
        g = filt(stereo(w), "bandpass", fc, 1.6)[:, 0]
        y += g * (0.7 ** i)
    # «жужжание» дуги
    fz = 95.0 + 20.0 * np.sin(TAU * 7.0 * t)
    ph = np.cumsum(fz.astype(np.float64)) * TAU / SR
    buzz = (np.sign(np.sin(ph)) * 0.5).astype(np.float32)
    y = y * 0.8 + buzz * 0.25 * (np.abs(y) + 0.05)
    y *= e
    return fade(_mono(bitcrush(np.tanh(y * 2.0).astype(np.float32), 7, 2)), 0.0, 0.02)


def whisper_noise(dur: float, seed: int = 0, f1: float = 2200.0, f2: float = 5200.0) -> np.ndarray:
    """Шёпот-«дыхание» без слов: шум, модулированный формантами (для Break/интро)."""
    n = n_of(dur)
    t = np.arange(n, dtype=np.float32) / SR
    r = rng(seed)
    w = r.standard_normal(n).astype(np.float32)
    mod = 0.55 + 0.45 * np.sign(np.sin(TAU * 3.8 * t + r.uniform(0, TAU))) * np.abs(np.sin(TAU * 1.9 * t)) ** 0.6
    y = filt(stereo(w), "bandpass", f1, 2.2)[:, 0] * 0.9 + filt(stereo(w), "bandpass", f2, 2.5)[:, 0] * 0.5
    y = y * mod.astype(np.float32) * env_adsr(n, 0.15, 0.2, 0.8, 0.3)
    return fade(y, 0.0, 0.05)
