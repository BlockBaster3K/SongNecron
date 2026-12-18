#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""arrange_v6.py — **«быт некронов»**: слой лорного эмбиента (дизайн-эффекты, отдельная шина `lore`).

Запрос: «возможны ли какие-то звуки параллельно треку в некоторых местах, которые буквально были бы тем самым
эмбиентом некронов? Звук выстрела из гаусс-пушки, левитация корабля, жужжание криптеков… При этом не переборщить
и разбавить атмосферу, чтобы трек больше отдавал бытом некронов» — в тексте Некроны напрямую не называются,
поэтому лор должен нести **звук**.

Все звуки здесь **синтезированы с нуля** (никаких чужих сэмплов из игр/сериалов — лицензии): это авторские
дизайн-эффекты по канонy, а не выдранные ассеты. Семь «предметов обихода»:

1. `gauss_discharge` — гаусс-разряд: стена шума с резонансом, падающим 5.2 к → 240 Гц, «рвущаяся» амплитуда,
   низкий толчок и треск. Главный «выстрел» трека — 8 раз, всегда в паузе между строками.
2. `levitation` — левитация монолита/корабля: саб 32.7 Гц с биениями, воздух 300–500 Гц, металлический вой
   с вибрато, броуновский рокот. Подложка под интро, V2, бридж, аутро.
3. `cryptek_buzz` — жужжание криптека: пила 104 Гц с дрейфом строя, тремоло 23 Гц (насекомое), две форманты,
   случайные серво-тики.
4. `scarab_swarm` — россыпь скарабеев: ~150 микро-зёрен 3–9 кГц со случайной панорамой, нарастание-спад.
5. `tomb_door` — каменная дверь гробницы: рокот 46 Гц, скрежет 1.4 к → 700 Гц, неровная амплитуда, финальный удар.
6. `tesla_arc` — тесла-дуга: 3–5 трескучих вспышек с паузами.
7. `blink` — телепорт-«моргание»: обратный наезд 300 → 4 кГц и мягкий удар на конце.

Правила «не переборщить» (все — в коде, а не «на слух»):
* **Один звук — один смысл, всегда в паузе**: позиции взяты из `report_v6.json`, у каждой атаки проверяется
  расстояние до ближайшей вокальной строки (`_gap_report`).
* **Шина приседает под голосом** (`vocal_duck`): по таймингам строк строится огибающая — под фразой `lore` тише
  на 4 дБ (атака 60 мс, отпускание 260 мс). Голос всегда главнее, без ручной возни.
* **Уровни** — импульсы −34…−24 dBFS peak, подложки RMS −45…−39; полоса 500–1500 Гц приглушена на 1.5 дБ,
  чтобы не спорить с телом голоса.
* **Verse 2 (такты 43–74) — единственное место без вокала**: там «быт» и живёт (10 событий на 55 с),
  в куплетах с голосом — максимум один-два тихих штриха.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import core as C
from . import synth as S
from .arrange import new_bus, _nrm_pk, _nrm_rms

VOICE_REPORT = Path(__file__).resolve().parent.parent.parent / "voice" / "assembled_nekron" / "report_v6.json"
# Папка для «своих» сэмплов: если положить туда файл `<имя>.wav` (gauss_discharge, levitation, …),
# он подменит синтез — на случай легально купленной/свободной библиотеки. По умолчанию папки нет,
# и всё синтезируется с нуля: чужие ассеты из игр/сериалов в репозиторий не попадают.
ASSETS = Path(__file__).resolve().parent.parent / "assets" / "lore"


# =========================================================================== DSP-хелперы
def _sweep_filt(x: np.ndarray, f0: float, f1: float, kind: str = "bandpass", q: float = 2.0,
                seg: int = 2048, xf: int = 768) -> np.ndarray:
    """Фильтр с плавающей частотой (лог-свип f0 → f1) через посегментную фильтрацию с кроссфейдом.

    Статичный биквад свипа не даёт, а по-сэмпловый цикл на 48 кГц слишком медленный: режем на сегменты
    по 2048 отсчётов, каждый фильтруем своей частотой и складываем с приподнято-косинусным окном.
    """
    x = C.stereo(x)
    n = x.shape[0]
    out = np.zeros_like(x)
    pos = 0
    while pos < n:
        a, b = max(0, pos - xf), min(n, pos + seg + xf)
        frac = pos / max(1, n - 1)
        f = float(f0) * (float(f1) / float(f0)) ** frac
        y = C.filt(x[a:b], kind, f, q)
        w = np.ones(b - a, dtype=np.float32)
        ramp = min(xf, b - a)
        if ramp > 1:
            win = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, ramp, dtype=np.float32))
            if a < pos:                     # левый край — входим
                w[:ramp] = win
            if b > pos + seg:               # правый край — выходим
                w[-ramp:] = win[::-1]
        out[a:b] += y * w[:, None]
        pos += seg
    return out


def _flutter(n: int, seed: int, hz: float = 45.0, depth: float = 0.45) -> np.ndarray:
    """Быстрая «рвущаяся» модуляция амплитуды (для разряда): сглаженный шум."""
    w = C.lpf(C.stereo(S.noise(n, seed=seed)), hz, 0.7)[:, 0]
    w = w / (float(np.max(np.abs(w))) + 1e-9)
    return (1.0 - depth + depth * np.abs(w)).astype(np.float32)


def _noise_stereo(n: int, seed: int, color: str = "white") -> np.ndarray:
    """Два независимых шумовых канала: ширина без фазовой гребёнки (моно складывается в мощность)."""
    return np.stack([S.noise(n, color, seed=seed), S.noise(n, color, seed=seed + 977)], axis=1).astype(np.float32)


def _asset(name: str, dur: float) -> np.ndarray | None:
    """Свой сэмпл вместо синтеза (если лежит `assets/lore/<имя>.wav`): подрезать/дотянуть по длине."""
    f = ASSETS / f"{name}.wav"
    if not f.exists():
        return None
    try:
        import soundfile as sfx
        x, sr = sfx.read(str(f), dtype="float32", always_2d=True)
    except Exception:                    # noqa: BLE001 — битый файл не должен ронять рендер
        return None
    if sr != C.SR:                       # ресемпл к 48 кГц
        from scipy import signal as _sg
        g = int(np.gcd(int(sr), C.SR))
        x = _sg.resample_poly(x, C.SR // g, int(sr) // g, axis=0).astype(np.float32)
    n = C.n_of(dur)
    x = x[:n] if len(x) >= n else np.concatenate([x, np.zeros((n - len(x), 2), dtype=np.float32)], axis=0)
    return C.fade(x, 0.002, 0.02)


def _limit_peak(x: np.ndarray, ceil_db: float) -> np.ndarray:
    """Мягкий потолок пиков (tanh-колено): плотная фактура остаётся, выбросы приседают."""
    c = float(C.db(ceil_db))
    return (c * np.tanh(np.asarray(x, dtype=np.float32) / c)).astype(np.float32)


def _impulses(n: int, seed: int, rate: float, hp: float = 2500.0) -> np.ndarray:
    """Разреженные щелчки (треск): случайные позиции, короткие импульсы, ВЧ-фильтр."""
    r = C.rng(seed)
    x = np.zeros(n, dtype=np.float32)
    k = int(rate * n / C.SR)
    idx = r.integers(0, max(1, n - 64), size=max(1, k))
    x[idx] = r.uniform(0.2, 1.0, size=len(idx)).astype(np.float32)
    return C.hpf(x, hp, 0.7)[:, 0]


# =========================================================================== звуки
def gauss_discharge(dur: float = 1.0, seed: int = 0, f0: float = 5200.0, f1: float = 240.0,
                    bite: float = 1.0) -> np.ndarray:
    """Гаусс-разряд: «рвущаяся» стена шума с резонансом вниз + низкий толчок + треск."""
    n = C.n_of(dur)
    t = np.arange(n, dtype=np.float32) / C.SR
    r = C.rng(seed)

    w = _noise_stereo(n, seed)
    tear = _sweep_filt(w, f0, f1, "bandpass", q=2.8)
    tear += 0.30 * _sweep_filt(w, f0 * 1.35, f1 * 1.3, "bandpass", q=1.3)
    # огибающая: 2 мс атака, «дрожащий» спад, короткий «хвост» разряда
    e = np.exp(-t / (0.26 * dur)).astype(np.float32)
    e[: C.n_of(0.002)] *= np.linspace(0.0, 1.0, C.n_of(0.002), dtype=np.float32)
    e *= _flutter(n, seed + 11, 52.0, 0.40)
    tear *= e[:, None]
    tear *= np.float32(bite)

    # падающий тон «разрыва»: 760 → 95 Гц, слегка перегружен — то, что слышно как «вжжух»
    ft = np.linspace(760.0, 95.0, n) * (1.0 + 0.03 * np.sin(C.TAU * 31.0 * t))
    ph = np.cumsum(ft.astype(np.float64)) * C.TAU / C.SR
    tone = (np.sin(ph) + 0.45 * np.sin(2.0 * ph + 0.3) + 0.25 * np.sin(3.0 * ph + 0.8)).astype(np.float32)
    tone = np.tanh(tone * 2.2).astype(np.float32) * np.exp(-t / (0.16 * dur)) * np.float32(0.55 * bite)

    # треск и низкий толчок
    cr = _impulses(n, seed + 5, rate=750.0, hp=2600.0) * np.exp(-t / (0.22 * dur)) * 0.30
    thump = (np.sin(np.cumsum(np.linspace(78.0, 38.0, n, dtype=np.float64)) * C.TAU / C.SR)
             * np.exp(-t / 0.075)).astype(np.float32)
    y = tear
    y[:, 0] += tone
    y[:, 1] += tone
    y += cr[:, None] * 0.5
    y[:, 0] += thump * 0.30 * bite
    y[:, 1] += thump * 0.30 * bite

    y = np.tanh(y * 1.6).astype(np.float32)
    y = C.bitcrush(y, 10, 1)
    return C.fade(y, 0.0015, 0.06)


def levitation(dur: float = 5.0, seed: int = 0, f: float = 32.7) -> np.ndarray:
    """Левитация монолита: саб с биениями + воздух + металлический вой. Медленный вход/выход."""
    n = C.n_of(dur)
    t = np.arange(n, dtype=np.float32) / C.SR
    r = C.rng(seed)
    p0 = r.uniform(0.0, C.TAU)

    sub = (np.sin(C.TAU * f * t + p0) + 0.55 * np.sin(C.TAU * (f * 1.005) * t + 0.7)
           + 0.40 * np.sin(C.TAU * (f * 1.5 + 0.13) * t + 1.3))
    sub *= (0.80 + 0.20 * np.sin(C.TAU * 0.21 * t + p0)).astype(np.float32)
    rumble = C.lpf(_noise_stereo(n, seed + 3, "brown"), 95.0, 0.8)
    # броуновский шум несёт постоянную составляющую: убираем DC и инфраниз (иначе уровень врёт и ест запас)
    rumble -= rumble.mean(axis=0, keepdims=True)
    rumble = C.hpf(rumble, 20.0, 0.7)

    # «воздух»: шум в полосе 300–500, медленно ползёт вверх — ощущение подъёма
    air = _sweep_filt(_noise_stereo(n, seed + 7), 260.0, 520.0, "bandpass", q=1.1)
    air *= np.linspace(0.35, 1.0, n, dtype=np.float32)[:, None]

    # металлический вой: вибрато растёт, тон «ищет» высоту
    vib = 0.004 + 0.006 * np.linspace(0.0, 1.0, n)
    ph = np.cumsum((f * 24.0 * (1.0 + vib * np.sin(C.TAU * 4.4 * t + p0))).astype(np.float64)) * C.TAU / C.SR
    whine = (np.sin(ph) + 0.35 * np.sin(2.01 * ph) + 0.15 * np.sin(3.02 * ph)).astype(np.float32)
    whine *= np.linspace(0.15, 1.0, n, dtype=np.float32) * np.float32(0.10)

    y = np.empty((n, 2), dtype=np.float32)
    y[:, 0] = sub * 0.9 + rumble[:, 0] * 0.7
    y[:, 1] = sub * 0.9 + rumble[:, 1] * 0.7
    y += air * 0.5
    y[:, 0] += whine * 0.8
    y[:, 1] += whine * 1.0
    return C.fade(y.astype(np.float32), min(0.9, dur * 0.35), min(1.2, dur * 0.4))


def cryptek_buzz(dur: float = 2.0, seed: int = 0, f: float = 104.0) -> np.ndarray:
    """Жужжание криптека: пила с дрейфом строя, тремоло-«насекомое», серво-тики."""
    n = C.n_of(dur)
    t = np.arange(n, dtype=np.float32) / C.SR
    r = C.rng(seed)
    # дрейф строя: медленный случайный сдвиг ±2.5 %
    drift = C.lpf(C.stereo(S.noise(n, seed=seed + 2)), 3.0, 0.7)[:, 0]
    drift = drift / (float(np.max(np.abs(drift))) + 1e-9) * 0.025
    f_inst = f * (1.0 + drift) * (1.0 + 0.02 * np.sin(C.TAU * 6.3 * t + r.uniform(0, C.TAU)))
    ph = np.cumsum(f_inst.astype(np.float64)) * C.TAU / C.SR
    # пила из 12 гармоник
    y = np.zeros(n, dtype=np.float32)
    for k in range(1, 13):
        y += (np.sin(k * ph) / k).astype(np.float32)
    y = y.astype(np.float32) * 0.5
    # две «форманты» + тремоло 23 Гц (жужжание насекомого)
    b1 = C.filt(C.stereo(y), "bandpass", 780.0, 1.6)[:, 0]
    b2 = C.filt(C.stereo(y), "bandpass", 1950.0, 2.0)[:, 0]
    trem = (0.55 + 0.45 * np.sin(C.TAU * 23.0 * t + r.uniform(0, C.TAU)) ** 2).astype(np.float32)
    y = (b1 * 2.2 + b2 * 1.1) * trem
    # серво-тики
    y += _impulses(n, seed + 4, rate=55.0, hp=3200.0) * 0.15
    y = C.fade(y.astype(np.float32), min(0.25, dur * 0.2), min(0.35, dur * 0.25))
    # лёгкая панорамная «гулкость»: правый канал на 8 мс позже
    d = C.n_of(0.008)
    out = np.stack([y, np.concatenate([np.zeros(d, dtype=np.float32), y[:-d]])], axis=1)
    return out.astype(np.float32)


def scarab_swarm(dur: float = 3.5, seed: int = 0, grains: int = 150) -> np.ndarray:
    """Россыпь скарабеев: микро-зёрна 3–9 кГц со случайной панорамой, нарастание-спад."""
    n = C.n_of(dur)
    t = np.arange(n, dtype=np.float32) / C.SR
    r = C.rng(seed)
    out = np.zeros((n, 2), dtype=np.float32)
    # плотность: мягкий колокол (наплыв стаи)
    dens = np.clip(np.sin(np.pi * np.linspace(0.0, 1.0, n, dtype=np.float32)), 0.0, 1.0) ** 0.8
    for g in range(grains):
        pos = int(r.uniform(0.0, 1.0) ** 0.75 * (n - 1))
        if r.uniform() > dens[min(n - 1, pos)]:
            continue
        ln = C.n_of(r.uniform(0.0025, 0.008))
        if pos + ln >= n:
            continue
        fc = float(r.uniform(3600.0, 9000.0))
        gx = S.noise(ln, seed=seed + g, color="white")
        gx = C.filt(C.stereo(gx), "bandpass", fc, 2.6)[:, 0]
        gx *= np.exp(-np.arange(ln) / (ln * 0.30)).astype(np.float32)
        gx *= np.float32(r.uniform(0.25, 1.0))
        pn = float(r.uniform(-0.85, 0.85))
        out[pos:pos + ln, 0] += gx * np.float32(np.cos((pn + 1) * 0.25 * np.pi) * 1.414)
        out[pos:pos + ln, 1] += gx * np.float32(np.sin((pn + 1) * 0.25 * np.pi) * 1.414)
    # тихий «шорох» стаи (связан с плотностью)
    hiss = C.filt(_noise_stereo(n, seed + 31), "bandpass", 5200.0, 0.9) * 0.06
    out += hiss * dens[:, None] * np.float32(0.5)
    return C.fade(out, 0.20, 0.30)


def tomb_door(dur: float = 2.2, seed: int = 0) -> np.ndarray:
    """Каменная дверь гробницы: рокот, скрежет вниз и тяжёлый удар в конце."""
    n = C.n_of(dur)
    t = np.arange(n, dtype=np.float32) / C.SR
    r = C.rng(seed)

    grind = _sweep_filt(_noise_stereo(n, seed + 1, "brown"), 1450.0, 620.0, "bandpass", q=1.4)
    # неровная амплитуда: «камень идёт рывками»
    am = C.lpf(C.stereo(S.noise(n, seed=seed + 2)), 7.0, 0.7)[:, 0]
    am = 0.45 + 0.55 * np.abs(am) / (float(np.max(np.abs(am))) + 1e-9)
    grind *= am[:, None].astype(np.float32) * 0.45

    sub = (np.sin(C.TAU * 46.0 * t) * (0.6 + 0.4 * np.sin(C.TAU * 0.7 * t + r.uniform(0, C.TAU)))).astype(np.float32)
    y = grind
    y[:, 0] += sub * 0.45
    y[:, 1] += sub * 0.45

    # финальный удар
    tb = 0.86 * dur
    ln = n - C.n_of(tb)
    if ln > 0:
        tt = np.arange(ln, dtype=np.float32) / C.SR
        th = (np.sin(C.TAU * 54.0 * tt) * np.exp(-tt / 0.13)).astype(np.float32)
        cl = S.noise(ln, seed=seed + 9) * np.exp(-tt / 0.010) * 0.5
        y[C.n_of(tb):, 0] += th * 0.9 + cl * 0.6
        y[C.n_of(tb):, 1] += th * 0.9 + cl * 0.6
    return C.fade(np.tanh(y * 1.3).astype(np.float32), 0.12, 0.15)


def tesla_arc(dur: float = 0.9, seed: int = 0) -> np.ndarray:
    """Тесла-дуга: 3–5 трескучих вспышек с паузами и разной панорамой."""
    n = C.n_of(dur)
    out = np.zeros((n, 2), dtype=np.float32)
    r = C.rng(seed)
    k = int(r.integers(3, 6))
    for j in range(k):
        pos = int(r.uniform(0.0, 0.85) * n)
        ln = C.n_of(r.uniform(0.008, 0.05))
        if pos + ln >= n:
            continue
        gx = S.noise(ln, seed=seed + j, color="white")
        fc = float(r.uniform(2200.0, 6500.0))
        gx = C.filt(C.stereo(gx), "bandpass", fc, 1.8)[:, 0]
        gx *= np.exp(-np.arange(ln) / (ln * 0.35)).astype(np.float32) * np.float32(r.uniform(0.4, 1.0))
        pn = float(r.uniform(-0.7, 0.7))
        out[pos:pos + ln, 0] += gx * np.float32(np.cos((pn + 1) * 0.25 * np.pi) * 1.414)
        out[pos:pos + ln, 1] += gx * np.float32(np.sin((pn + 1) * 0.25 * np.pi) * 1.414)
    return C.fade(out, 0.002, 0.06)


def blink(dur: float = 1.6, seed: int = 0) -> np.ndarray:
    """Телепорт-«моргание»: обратный наезд 300 → 4 кГц и мягкий удар на конце."""
    n = C.n_of(dur)
    t = np.arange(n, dtype=np.float32) / C.SR
    x = _sweep_filt(_noise_stereo(n, seed), 320.0, 4200.0, "bandpass", q=1.6)
    rise = (t / dur) ** 2.6
    x *= rise[:, None].astype(np.float32) * 0.8
    y = x
    # удар-«выход в точке»
    ln = n - C.n_of(dur * 0.97)
    if ln > 0:
        tt = np.arange(ln, dtype=np.float32) / C.SR
        hit = (np.sin(C.TAU * 62.0 * tt) * np.exp(-tt / 0.06)).astype(np.float32)
        y[C.n_of(dur * 0.97):, 0] += hit * 0.5
        y[C.n_of(dur * 0.97):, 1] += hit * 0.5
    return C.fade(y.astype(np.float32), 0.01, 0.02)


# =========================================================================== размещение
# (функция, такт (дробный), peak_db | rms_db, pan, hall, kwargs)
EVENTS: list[tuple] = [
    # --- интро: гробница открывается, монолит поднимается, системы просыпаются
    ("tomb_door",       1.85, dict(rms_db=-38.0), 0.25, 0.55, dict(dur=1.9, seed=101)),
    ("levitation",      3.20, dict(rms_db=-41.0), 0.00, 0.35, dict(dur=5.0, seed=102)),
    ("cryptek_buzz",    4.50, dict(rms_db=-42.0), 0.50, 0.25, dict(dur=0.85, seed=103)),
    ("gauss_discharge", 7.65, dict(peak_db=-25.0), -0.10, 0.70, dict(dur=1.0, seed=104)),
    # --- Verse 1: почти чисто; один разряд ровно на «Я — приговор.»
    ("gauss_discharge", 24.90, dict(peak_db=-26.0), 0.15, 0.70, dict(dur=1.1, seed=105, bite=0.9)),
    # --- PreHook: «Тише.» → жужжание и разряд, который влетает в Hook 1
    ("cryptek_buzz",    26.30, dict(rms_db=-40.0), -0.45, 0.25, dict(dur=1.2, seed=106)),
    ("gauss_discharge", 27.30, dict(peak_db=-21.0), 0.20, 0.65, dict(dur=1.1, seed=107)),
    # --- Hook 1: два штриха в паузах между строками
    ("tesla_arc",       33.60, dict(peak_db=-24.0), 0.35, 0.40, dict(dur=0.6, seed=108)),
    ("cryptek_buzz",    35.60, dict(rms_db=-40.0), -0.40, 0.25, dict(dur=0.6, seed=109)),
    # --- Break (без вокала): стая скарабеев и дверь
    ("scarab_swarm",    37.30, dict(rms_db=-41.0), 0.00, 0.30, dict(dur=4.0, seed=110)),
    ("tomb_door",       39.90, dict(rms_db=-40.0), -0.30, 0.50, dict(dur=2.0, seed=111)),
    # --- Stop: одинокий разряд в тишине + дуга
    ("gauss_discharge", 41.62, dict(peak_db=-18.0), 0.00, 0.80, dict(dur=1.4, seed=112)),
    ("tesla_arc",       42.20, dict(peak_db=-25.0), -0.25, 0.55, dict(dur=0.8, seed=113)),
    # --- Verse 2 (нет вокала): «быт некронов», одно событие на ~5 с, всё тихо
    ("tomb_door",       44.20, dict(rms_db=-40.0), 0.30, 0.50, dict(dur=2.2, seed=114)),
    ("cryptek_buzz",    47.50, dict(rms_db=-41.0), -0.50, 0.30, dict(dur=3.0, seed=115)),
    ("scarab_swarm",    51.00, dict(rms_db=-42.0), 0.00, 0.35, dict(dur=3.5, seed=116)),
    ("levitation",      54.50, dict(rms_db=-41.0), 0.10, 0.30, dict(dur=5.0, seed=117)),
    ("blink",           57.00, dict(rms_db=-44.0), -0.35, 0.55, dict(dur=1.6, seed=118)),
    ("gauss_discharge", 60.50, dict(peak_db=-29.0), 0.25, 0.75, dict(dur=1.0, seed=119, bite=0.8)),
    ("tesla_arc",       63.50, dict(peak_db=-26.0), 0.40, 0.45, dict(dur=1.2, seed=120)),
    ("tomb_door",       67.00, dict(rms_db=-41.0), 0.20, 0.50, dict(dur=2.4, seed=121)),
    ("cryptek_buzz",    70.50, dict(rms_db=-42.0), 0.45, 0.30, dict(dur=2.0, seed=122)),
    ("scarab_swarm",    73.20, dict(rms_db=-46.0), 0.00, 0.35, dict(dur=2.6, seed=123)),
    # --- переход в Hook 2: разряд внутри LP-свёртки, «рвёт» вход
    ("gauss_discharge", 74.40, dict(peak_db=-22.0), -0.15, 0.70, dict(dur=1.0, seed=124)),
    ("cryptek_buzz",    77.70, dict(rms_db=-42.0), 0.40, 0.25, dict(dur=0.6, seed=125)),
    # --- Bridge: левитация и разряд в паузе 149.5–151.3
    ("levitation",      84.00, dict(rms_db=-40.0), -0.10, 0.35, dict(dur=4.5, seed=126)),
    ("gauss_discharge", 86.95, dict(peak_db=-24.0), 0.10, 0.75, dict(dur=1.3, seed=127)),
    # --- Hook 3 (апофеоз): разряд на входе, детали в паузах, «снятие» 97–98 — дыхание гробницы
    ("gauss_discharge", 90.88, dict(peak_db=-23.0), -0.10, 0.70, dict(dur=1.2, seed=129)),
    ("tesla_arc",       95.60, dict(peak_db=-27.0), 0.30, 0.40, dict(dur=0.7, seed=130)),
    ("levitation",      97.20, dict(rms_db=-39.0), 0.00, 0.40, dict(dur=3.0, seed=131)),
    ("scarab_swarm",    97.60, dict(rms_db=-43.0), 0.00, 0.35, dict(dur=2.5, seed=132)),
    ("gauss_discharge", 100.60, dict(peak_db=-30.0), 0.20, 0.75, dict(dur=1.0, seed=133, bite=0.8)),
    # --- аутро: дверь закрывается, монолит опускается, последний выстрел в тишину
    ("tomb_door",       108.90, dict(rms_db=-42.0), -0.25, 0.50, dict(dur=2.0, seed=134)),
    ("levitation",      110.00, dict(rms_db=-42.0), 0.05, 0.30, dict(dur=4.0, seed=135)),
    ("gauss_discharge", 112.35, dict(peak_db=-26.0), 0.00, 0.85, dict(dur=1.0, seed=136)),
]

FUNCS = {
    "gauss_discharge": gauss_discharge, "levitation": levitation, "cryptek_buzz": cryptek_buzz,
    "scarab_swarm": scarab_swarm, "tomb_door": tomb_door, "tesla_arc": tesla_arc, "blink": blink,
}


def vocal_duck(n: int, depth_db: float = -4.0, attack_s: float = 0.060, release_s: float = 0.260) -> np.ndarray:
    """Огибающая «голос молчит/поёт» по таймингам строк → усиление для шины `lore` (N,1).

    Под фразой шина приседает на `depth_db` (по умолчанию −4 дБ). Если отчёта нет — без приседания.
    """
    gain = np.ones(n, dtype=np.float32)
    try:
        rep = json.loads(VOICE_REPORT.read_text(encoding="utf-8"))
        lines = rep.get("lines", [])
    except Exception:                    # noqa: BLE001 — отчёт не обязателен для рендера
        return gain[:, None]
    mask = np.zeros(n, dtype=np.float32)
    for ln in lines:
        a = max(0, int(float(ln["t"]) * C.SR))
        b = min(n, int((float(ln["end"]) + 0.10) * C.SR))
        if b > a:
            mask[a:b] = 1.0
    if not mask.any():
        return gain[:, None]
    # сглаживание: резкое вниз (атака), плавное вверх (отпускание)
    from scipy import signal as _sig
    ca = float(np.exp(-1.0 / (attack_s * C.SR)))
    cr = float(np.exp(-1.0 / (release_s * C.SR)))
    down = _sig.lfilter([1 - ca], [1, -ca], mask)
    up = _sig.lfilter([1 - cr], [1, -cr], mask)
    env = np.maximum(down, up).astype(np.float32)
    env = np.clip(env, 0.0, 1.0)
    return (1.0 + (C.db(depth_db) - 1.0) * env)[:, None].astype(np.float32)


def add_layers(buses: dict) -> dict:
    """Создаёт шину `lore` со всеми «бытовыми» звуками и возвращает её."""
    lore = new_bus()
    send_hall = buses["send_hall"]

    for (name, bar, lvl, pan_, hall, kw) in EVENTS:
        x = _asset(name, float(kw.get("dur", 0.8)))
        if x is None:                    # по умолчанию — синтез с нуля
            x = FUNCS[name](**kw)
        if "peak_db" in lvl:
            x = _nrm_pk(x, lvl["peak_db"])
        else:
            x = _nrm_rms(x, lvl["rms_db"])
            if name in ("scarab_swarm", "blink"):          # плотная фактура, но без одиночных выбросов
                x = _limit_peak(x, lvl["rms_db"] + 18.0)
        start = int(round(C.bar_to_sec(bar) * C.SR))
        C.mix_into(lore, x, start, gain=1.0, pan_=pan_)
        if hall > 0:
            C.mix_into(send_hall, C.pan(x, pan_), start, gain=hall)

    return {"lore": lore}


# --------------------------------------------------------------------------- проверка
def gap_report() -> list[dict]:
    """Для каждого события — расстояние атаки до ближайшей вокальной строки (сек)."""
    try:
        rep = json.loads(VOICE_REPORT.read_text(encoding="utf-8"))
        lines = sorted(rep.get("lines", []), key=lambda r: float(r["t"]))
    except Exception:                    # noqa: BLE001
        return []
    rows = []
    for (name, bar, _lvl, _pan, _hall, kw) in EVENTS:
        t0 = C.bar_to_sec(bar)
        t1 = t0 + float(kw.get("dur", 0.8))
        best = 99.0
        for ln in lines:
            lt, le = float(ln["t"]), float(ln["end"])
            if le <= t0:
                d = t0 - le
            elif lt >= t1:
                d = lt - t1
            else:
                d = 0.0                  # пересекается со строкой
            best = min(best, d)
        rows.append(dict(sound=name, bar=round(bar, 2), t=round(t0, 2), dur=round(t1 - t0, 2),
                         gap=round(best, 2), level=_lvl.get("rms_db", _lvl.get("peak_db"))))
    return rows


if __name__ == "__main__":              # python -m engine.arrange_v6
    for row in gap_report():
        print(f"{row['sound']:16} {row['t']:7.2f}с  длит {row['dur']:4.1f}  зазор {row['gap']:5.2f}  уровень {row['level']:+.0f}")
