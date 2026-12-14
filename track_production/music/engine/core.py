"""Ядро движка «Тишина Царя»: время, шины, DSP-примитивы, реверб (свёртка), лимитер, LUFS.

Только numpy/scipy — без VST и без внешних бинарников. 48 кГц, стерео, float32.
Главная шина: ровно 115 тактов + 8 с «хвоста» на ревербы; финальный обрез — на мастеринге.

Соглашения:
  * BPM 138, 4/4: 1 такт = 1.7391304 с, 1 доля = 0.4347826 с, 16-я = 0.1086957 с.
  * Такт 1 стартует в 0.0 с. Такты/доли — 1-based, 16-е — 0-based внутри доли.
  * Любой звук — стерео float32 формы (N, 2).
"""
from __future__ import annotations

import numpy as np
from scipy import signal
from scipy.ndimage import minimum_filter1d, uniform_filter1d, maximum_filter1d

SR = 48000
BPM = 138.0
BEAT = 60.0 / BPM          # 0.4347826087 с
BAR = BEAT * 4             # 1.7391304348 с
SIXTEENTH = BEAT / 4       # 0.1086956522 с
TOTAL_BARS = 115
TAIL = 8.0
TOTAL_SEC = TOTAL_BARS * BAR + TAIL
N_TOTAL = int(round(TOTAL_SEC * SR))
TRACK_N = int(round(TOTAL_BARS * BAR * SR))   # ровно 200.0 с

TAU = 2.0 * np.pi


# ----------------------------------------------------------------------------- время
def bar_to_sec(bar: float) -> float:
    """1-based такт (можно дробный: 43.5 — середина 43-го) → секунды от 0."""
    return (bar - 1.0) * BAR


def pos(bar: int, beat: float = 1.0, sixteenth: float = 0.0) -> int:
    """(такт 1-based, доля 1-based дробная, 16-я 0-based дробная) → индекс сэмпла."""
    sec = (bar - 1) * BAR + (beat - 1.0) * BEAT + sixteenth * SIXTEENTH
    return int(round(sec * SR))


def step_pos(bar: int, step: float) -> int:
    """Позиция по 16-шаговой сетке: step ∈ [0..16), 0 = 1-я доля."""
    return pos(bar, 1.0 + step / 4.0)


def n_of(seconds: float) -> int:
    return max(1, int(round(seconds * SR)))


# ----------------------------------------------------------------------------- утилиты
def db(x_db: float) -> float:
    return float(10.0 ** (x_db / 20.0))


def to_db(x: float) -> float:
    return 20.0 * np.log10(max(1e-12, float(x)))


def midi(note: float) -> float:
    return 440.0 * 2.0 ** ((note - 69.0) / 12.0)


def stereo(x) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        x = np.stack([x, x], axis=1)
    return x


def pan(x: np.ndarray, p: float) -> np.ndarray:
    """Панорама p ∈ [-1, 1] (constant-power, центр без усиления)."""
    x = stereo(x)
    a = (p + 1.0) * 0.25 * np.pi
    out = x.copy()
    out[:, 0] *= np.float32(np.cos(a) * np.sqrt(2.0))
    out[:, 1] *= np.float32(np.sin(a) * np.sqrt(2.0))
    return out


def mix_into(buf: np.ndarray, x: np.ndarray, start: int, gain: float = 1.0, pan_: float = 0.0) -> None:
    x = stereo(x)
    if pan_ != 0.0:
        x = pan(x, pan_)
    if gain != 1.0:
        x = x * np.float32(gain)
    if start < 0:
        x = x[-start:]
        start = 0
    end = min(buf.shape[0], start + x.shape[0])
    if end <= start:
        return
    buf[start:end] += x[: end - start]


def fade(x: np.ndarray, a: float = 0.002, r: float = 0.01) -> np.ndarray:
    """Fade-in/out (секунды), сохраняет форму входа (моно/стерео)."""
    a_in = np.asarray(x, dtype=np.float32)
    mono_in = a_in.ndim == 1
    y = (a_in if mono_in else stereo(a_in)).copy()
    na, nr = min(n_of(a), len(y) // 2), min(n_of(r), len(y) // 2)
    if na > 1:
        ramp = np.linspace(0.0, 1.0, na, dtype=np.float32)
        y[:na] = y[:na] * (ramp if mono_in else ramp[:, None])
    if nr > 1:
        ramp = np.linspace(1.0, 0.0, nr, dtype=np.float32)
        y[-nr:] = y[-nr:] * (ramp if mono_in else ramp[:, None])
    return y


def fade_out(x: np.ndarray, r: float) -> np.ndarray:
    return fade(x, 0.0, r)


def fade_in(x: np.ndarray, a: float) -> np.ndarray:
    return fade(x, a, 0.0)


def env_exp(n: int, tau: float, attack: float = 0.001, curve: float = 1.0) -> np.ndarray:
    """Экспоненциальное затухание с линейной атакой (амплитуда)."""
    t = np.arange(n, dtype=np.float32) / SR
    e = np.exp(-t / max(1e-4, tau)) ** curve
    na = min(n_of(attack), n)
    if na > 1:
        e[:na] *= np.linspace(0.0, 1.0, na, dtype=np.float32)
    return e.astype(np.float32)


def env_adsr(n: int, a: float, d: float, s: float, r: float, hold: float | None = None) -> np.ndarray:
    a_n, d_n, r_n = n_of(a), n_of(d), n_of(r)
    hold_n = max(0, n - a_n - d_n - r_n) if hold is None else n_of(hold)
    a_n = max(1, min(a_n, n))
    d_n = max(1, min(d_n, max(1, n - a_n)))
    r_n = max(1, min(r_n, max(1, n - a_n - d_n)))
    hold_n = max(0, min(hold_n, n - a_n - d_n - r_n))
    e = np.concatenate([
        np.linspace(0.0, 1.0, a_n, endpoint=False),
        np.linspace(1.0, s, d_n, endpoint=False),
        np.full(hold_n, s),
        np.linspace(s, 0.0, r_n, endpoint=True),
    ]).astype(np.float32)
    if len(e) < n:
        e = np.concatenate([e, np.zeros(n - len(e), dtype=np.float32)])
    return e[:n]


def lerp(a: float, b: float, n: int) -> np.ndarray:
    return np.linspace(a, b, n, dtype=np.float32)


# ----------------------------------------------------------------------------- фильтры (RBJ biquad)
def biquad_coeffs(kind: str, freq: float, q: float = 0.7071, gain_db: float = 0.0):
    f = float(min(max(freq, 10.0), SR * 0.45))
    A = 10.0 ** (gain_db / 40.0)
    w0 = TAU * f / SR
    cw, sw = np.cos(w0), np.sin(w0)
    alpha = sw / (2.0 * max(q, 1e-3))
    if kind == "lowpass":
        b = [(1 - cw) / 2, 1 - cw, (1 - cw) / 2]
        a = [1 + alpha, -2 * cw, 1 - alpha]
    elif kind == "highpass":
        b = [(1 + cw) / 2, -(1 + cw), (1 + cw) / 2]
        a = [1 + alpha, -2 * cw, 1 - alpha]
    elif kind == "bandpass":
        b = [alpha, 0.0, -alpha]
        a = [1 + alpha, -2 * cw, 1 - alpha]
    elif kind == "notch":
        b = [1.0, -2 * cw, 1.0]
        a = [1 + alpha, -2 * cw, 1 - alpha]
    elif kind == "peak":
        b = [1 + alpha * A, -2 * cw, 1 - alpha * A]
        a = [1 + alpha / A, -2 * cw, 1 - alpha / A]
    elif kind == "lowshelf":
        sq = 2.0 * np.sqrt(A) * alpha
        b = [A * ((A + 1) - (A - 1) * cw + sq), 2 * A * ((A - 1) - (A + 1) * cw), A * ((A + 1) - (A - 1) * cw - sq)]
        a = [(A + 1) + (A - 1) * cw + sq, -2 * ((A - 1) + (A + 1) * cw), (A + 1) + (A - 1) * cw - sq]
    elif kind == "highshelf":
        sq = 2.0 * np.sqrt(A) * alpha
        b = [A * ((A + 1) + (A - 1) * cw + sq), -2 * A * ((A - 1) + (A + 1) * cw), A * ((A + 1) + (A - 1) * cw - sq)]
        a = [(A + 1) - (A - 1) * cw + sq, 2 * ((A - 1) - (A + 1) * cw), (A + 1) - (A - 1) * cw - sq]
    else:
        raise ValueError(kind)
    b = np.array(b, dtype=np.float64) / a[0]
    a = np.array(a, dtype=np.float64) / a[0]
    return b, a


def filt(x: np.ndarray, kind: str, freq: float, q: float = 0.7071, gain_db: float = 0.0,
         order: int = 1) -> np.ndarray:
    """Biquad-фильтр с float64-точностью (важно для НЧ-фильтров), результат — float32 (N,2)."""
    x = stereo(x)
    b, a = biquad_coeffs(kind, freq, q, gain_db)
    out = np.empty(x.shape, dtype=np.float32)
    for ch in range(2):
        col = x[:, ch].astype(np.float64)
        for _ in range(max(1, order)):
            col = signal.lfilter(b, a, col)
        out[:, ch] = col.astype(np.float32)
    return out


def hpf(x, freq, q=0.7071, order=1):
    return filt(x, "highpass", freq, q, order=order)


def lpf(x, freq, q=0.7071, order=1):
    return filt(x, "lowpass", freq, q, order=order)


def eq(x, *bands) -> np.ndarray:
    """bands: (kind, freq, gain_db, q?) для peak/lowshelf/highshelf; (kind, freq, q?) для hp/lp/bp/notch."""
    out = stereo(x)
    for band in bands:
        kind = band[0]
        if kind in ("highpass", "lowpass", "bandpass", "notch"):
            out = filt(out, kind, band[1], band[2] if len(band) > 2 else 0.7071)
        else:
            out = filt(out, kind, band[1], band[3] if len(band) > 3 else 0.7071, band[2])
    return out


def soft_clip(x: np.ndarray, drive: float = 1.0) -> np.ndarray:
    """tanh-насыщение (сохраняет форму входа: моно остаётся моно); drive=1 почти линейно."""
    a = np.asarray(x, dtype=np.float32)
    if drive <= 1.0001:
        return a
    return (np.tanh(a * drive) / np.tanh(drive)).astype(np.float32)


def bitcrush(x: np.ndarray, bits: int = 8, hold: int = 1) -> np.ndarray:
    """Бит-круш (квантование) c опциональным sample-hold."""
    x = stereo(x)
    q = float(2 ** (bits - 1))
    y = np.round(x * q) / q
    if hold > 1:
        y = y[::hold].repeat(hold, axis=0)[: len(x)]
    return y.astype(np.float32)


# ----------------------------------------------------------------------------- реверб через свёртку (IR)
def make_ir(rt60: float = 2.4, pre_delay: float = 0.012, hpf_freq: float = 250.0,
            lpf_freq: float = 6500.0, seed: int = 1, stereo_width: float = 0.95,
            early_ms: float = 0.0, attack_ms: float = 4.0, length: float | None = None) -> np.ndarray:
    """Синтетический импульсный отклик (стерео): шум с экспоненциальным затуханием RT60."""
    rng = np.random.default_rng(seed)
    dur = length if length is not None else min(rt60 * 1.15, 12.0)
    n = n_of(dur)
    t = np.arange(n, dtype=np.float32) / SR
    env = np.exp(-6.9078 * t / max(0.05, rt60))      # 10^-3 = -60 дБ
    na = n_of(attack_ms / 1000.0)
    if na > 1:
        env[:na] *= np.linspace(0.0, 1.0, na, dtype=np.float32) ** 0.5
    ir = rng.standard_normal((n, 2)).astype(np.float32) * env[:, None]
    # тональная окраска (в частотной области — быстро и точно)
    nfft = 1 << int(np.ceil(np.log2(n + 1024)))
    fr = np.fft.rfftfreq(nfft, 1.0 / SR)
    shape = np.ones_like(fr)
    if hpf_freq > 0:
        shape *= (fr ** 2) / (fr ** 2 + hpf_freq ** 2)
    if lpf_freq > 0:
        shape *= 1.0 / np.sqrt(1.0 + (fr / lpf_freq) ** 4)
    # лёгкий наклон спектра (тёплый «зал»: больше низа, меньше верха)
    shape *= 1.0 / np.sqrt(1.0 + fr / 2500.0)
    for ch in range(2):
        spec = np.fft.rfft(ir[:, ch], nfft)
        ir[:, ch] = np.fft.irfft(spec * shape, nfft)[:n].astype(np.float32)
    # стерео-корреляция: смешать каналы (ширина)
    m = 0.5 * (ir[:, 0] + ir[:, 1])
    for ch in range(2):
        s = ir[:, ch]
        ir[:, ch] = stereo_width * s + (1.0 - stereo_width) * m
    # ранние отражения (опционально) — несколько разреженных «отскоков»
    if early_ms > 0:
        rng2 = np.random.default_rng(seed + 977)
        k = 8
        for ch in range(2):
            for i in range(k):
                d = int(rng2.uniform(0.005, early_ms / 1000.0) * SR)
                if d < n:
                    g = float(rng2.uniform(0.15, 0.5)) * (1.0 - i / k * 0.6)
                    ir[d, ch] += np.float32(g * (1 if i % 2 == 0 else -1))
    # пред-задержка
    pd = n_of(pre_delay)
    if pd > 1:
        ir = np.concatenate([np.zeros((pd, 2), dtype=np.float32), ir], axis=0)
    # нормировка энергии (чтобы wet-уровень был предсказуем)
    e = float(np.sqrt(np.mean(np.sum(ir.astype(np.float64) ** 2, axis=0))))
    if e > 0:
        ir /= np.float32(e)
    return ir.astype(np.float32)


def convolve_ir(x: np.ndarray, ir: np.ndarray, out_len: int | None = None) -> np.ndarray:
    """Свёртка (только wet) через FFT; результат обрезается/дополняется до out_len (= len(x))."""
    x = stereo(x)
    n = len(x)
    out_len = n if out_len is None else out_len
    out = np.zeros((out_len, 2), dtype=np.float32)
    for ch in range(2):
        y = signal.fftconvolve(x[:, ch].astype(np.float32), ir[:, ch].astype(np.float32), mode="full")
        m = min(out_len, len(y))
        out[:m, ch] = y[:m]
    return out


def reverb_mix(x: np.ndarray, ir: np.ndarray, wet: float = 0.25, out_len: int | None = None) -> np.ndarray:
    """dry*(1-wet) + wet*conv(x, ir)."""
    x = stereo(x)
    w = convolve_ir(x, ir, out_len)
    return (x * np.float32(1.0 - wet) + w * np.float32(wet)).astype(np.float32)


# ----------------------------------------------------------------------------- дилей
def delay_simple(x: np.ndarray, time_sec: float, mix: float = 0.25, ping_pong: bool = True,
                 hpf_freq: float = 300.0, lpf_freq: float = 5000.0) -> np.ndarray:
    """Однократное эхо (без feedback): x + mix * задержанная копия (пинг-понг опц.)."""
    x = stereo(x)
    src = x
    if hpf_freq > 0:
        src = hpf(src, hpf_freq)
    if lpf_freq > 0:
        src = lpf(src, lpf_freq)
    d = n_of(time_sec)
    out = np.zeros_like(x)
    if d < len(x):
        if ping_pong:
            out[d:, 0] = src[:-d, 1]
            out[d:, 1] = src[:-d, 0]
        else:
            out[d:] = src[:-d]
    return (x + out * np.float32(mix)).astype(np.float32)


def delay_feedback(x: np.ndarray, time_sec: float, feedback: float = 0.35, mix: float = 0.3,
                   ping_pong: bool = True, hpf_freq: float = 300.0, lpf_freq: float = 4500.0,
                   taps: int = 6) -> np.ndarray:
    """Многократное эхо (block-free: сумма затухающих копий). mix — уровень первого эха."""
    x = stereo(x)
    src = x
    if hpf_freq > 0:
        src = hpf(src, hpf_freq)
    if lpf_freq > 0:
        src = lpf(src, lpf_freq)
    d = n_of(time_sec)
    out = np.zeros_like(x)
    g = 1.0
    cur = src
    for t in range(taps):
        off = d * (t + 1)
        if off >= len(x):
            break
        g = mix if t == 0 else g * feedback
        seg = cur[: len(x) - off] * np.float32(g)
        if ping_pong and (t % 2 == 1):
            seg = seg[:, ::-1]
        out[off:] += seg
    return (x + out).astype(np.float32)


# ----------------------------------------------------------------------------- бокчейн / дакинг
def sidechain_env(trigger: np.ndarray, depth_db: float = -3.0, hold: float = 0.02,
                  release: float = 0.12, smooth: float = 0.008) -> np.ndarray:
    """Огибающая дакинга (N,1) float32 из сигнала-триггера (например, кика). Возвращает множитель."""
    tr = np.asarray(trigger)
    if tr.ndim > 1:
        tr = np.abs(tr).max(axis=1)
    else:
        tr = np.abs(tr)
    n = len(tr)
    pk = maximum_filter1d(tr.astype(np.float32), size=n_of(hold))
    pk *= np.float32(1.0 / (float(pk.max()) + 1e-9))
    # однополярный экспоненциальный релиз через lfilter (float64-коэффициенты → каст в float32)
    c = float(np.exp(-1.0 / (SR * max(0.005, release))))
    rel = signal.lfilter([1.0 - c], [1.0, -c], pk).astype(np.float32)
    del pk
    rel *= np.float32(1.0 / (float(rel.max()) + 1e-9))
    if smooth > 0:
        rel = uniform_filter1d(rel, size=n_of(smooth))
    depth = db(depth_db)
    rel *= np.float32(depth - 1.0)
    rel += np.float32(1.0)
    np.clip(rel, depth, 1.0, out=rel)
    return rel[:, None]


def duck(x: np.ndarray, env: np.ndarray) -> np.ndarray:
    return (stereo(x) * env).astype(np.float32)


# ----------------------------------------------------------------------------- измерения и мастер
def rms_db(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64).ravel()
    return float(10.0 * np.log10(np.mean(x * x) + 1e-20))


def peak_db(x: np.ndarray) -> float:
    return float(20.0 * np.log10(np.max(np.abs(x)) + 1e-12))


def norm_peak(x: np.ndarray, peak_dbfs: float = -1.0) -> np.ndarray:
    p = float(np.max(np.abs(x))) + 1e-12
    return (stereo(x) * np.float32(db(peak_dbfs) / p)).astype(np.float32)


def limiter(x: np.ndarray, ceiling_db: float = -1.0, lookahead: float = 0.004,
            release: float = 0.08) -> np.ndarray:
    """Look-ahead лимитер (стерео-линк). Без «залипания»: gain = min(1, ceil/|x|) + сглаживание."""
    x = stereo(x)
    ceil = db(ceiling_db)
    pk = np.abs(x).max(axis=1)
    need = np.minimum(1.0, ceil / (pk + 1e-12)).astype(np.float32)
    w = max(1, n_of(lookahead))
    g = minimum_filter1d(need, size=w)
    g = uniform_filter1d(g, size=w)
    # релиз: держим минимум и плавно отпускаем (максимум из «залипшего» и текущего)
    c = float(np.exp(-1.0 / (SR * max(0.005, release))))
    held = signal.lfilter([1.0 - c], [1.0, -c], g).astype(np.float32)
    np.maximum(g, held, out=held)
    np.minimum(g, held, out=held)
    g2 = uniform_filter1d(held, size=w)
    del held
    np.minimum(g2, need, out=g2)
    x *= g2[:, None]
    return x


def _kfilt(x, b, a):
    return signal.lfilter(b, a, x, axis=0)


def lufs_integrated(x: np.ndarray, sr: int = SR) -> float:
    """LUFS по ITU-R BS.1770-4 (K-weighting + гейтинг 400 мс/75%)."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    b1 = [1.53512485958697, -2.69169618940638, 1.19839281085285]
    a1 = [1.0, -1.69065929318241, 0.73248077421585]
    b2 = [1.0, -2.0, 1.0]
    a2 = [1.0, -1.99004745483398, 0.99007225036621]
    y = _kfilt(_kfilt(x, b1, a1), b2, a2)
    bs, hop = int(0.4 * sr), int(0.1 * sr)
    if len(y) < bs:
        ms = np.mean(y * y, axis=0)
        return float(-0.691 + 10.0 * np.log10(np.sum(ms) + 1e-20))
    n_blocks = 1 + (len(y) - bs) // hop
    # сумма квадратов по блокам без материализации всех блоков сразу
    z = np.empty((n_blocks, y.shape[1]), dtype=np.float64)
    for i in range(n_blocks):
        seg = y[i * hop: i * hop + bs]
        z[i] = np.mean(seg * seg, axis=0)
    l = -0.691 + 10.0 * np.log10(np.sum(z, axis=1) + 1e-20)
    keep = l > -70.0
    if not np.any(keep):
        return -70.0
    rel = -0.691 + 10.0 * np.log10(np.mean(np.sum(z[keep], axis=1)) + 1e-20) - 10.0
    keep2 = keep & (l > rel)
    if not np.any(keep2):
        keep2 = keep
    return float(-0.691 + 10.0 * np.log10(np.mean(np.sum(z[keep2], axis=1)) + 1e-20))


def rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


# ----------------------------------------------------------------------------- компрессор
def compressor(x: np.ndarray, threshold_db: float = -18.0, ratio: float = 3.0,
               attack: float = 0.01, release: float = 0.1, knee_db: float = 0.0,
               makeup_db: float = 0.0, mix: float = 1.0) -> np.ndarray:
    """Компрессор (стерео-линк, пиковый детектор со сглаживанием)."""
    x = stereo(x)
    mono = np.abs(x).max(axis=1).astype(np.float32)
    # сглаживание: быстрый attack (макс-фильтр) + экспоненциальный release
    hold = maximum_filter1d(mono, size=max(1, n_of(attack)))
    c = float(np.exp(-1.0 / (SR * max(0.005, release))))
    env = signal.lfilter([1.0 - c], [1.0, -c], hold).astype(np.float32)
    np.maximum(env, hold * np.float32(0.5), out=env)
    del hold
    env_db = 20.0 * np.log10(env + 1e-9)
    over = env_db - threshold_db
    # мягкое колено
    if knee_db > 0:
        gr = np.where(over <= -knee_db / 2, 0.0,
                      np.where(over >= knee_db / 2, over * (1.0 - 1.0 / ratio),
                               (over + knee_db / 2) ** 2 / (2 * knee_db) * (1.0 - 1.0 / ratio)))
    else:
        gr = np.maximum(0.0, over) * (1.0 - 1.0 / ratio)
    gain = (10.0 ** ((-gr + makeup_db) / 20.0)).astype(np.float32)
    if mix < 1.0:
        # параллельная компрессия: y = x*(1-mix) + x*gain*mix
        gain *= np.float32(mix)
        gain += np.float32(1.0 - mix)
    x *= gain[:, None]
    return x


def transpose_octave_down_ir(ir: np.ndarray, factor: float = 0.5) -> np.ndarray:
    """Не используется (заглушка для ясности)."""
    return ir
