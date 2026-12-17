#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""arrange_v2.py — «полировка» инструментала «Тишина Царя»: эмоциональный слой Verse 2 и уместные эффекты.

Зачем: анализ v1 (`analyze` по секциям и 4-тактовым окнам) показал три вещи:
  1) **Verse 2 (43–74) ровный по энергии** (разброс RMS 0.58 дБ) и почти без «воздуха» (2–6 кГц: 0.2–1.7 % энергии);
     гость поёт в одиночестве — не хватает живого, «человеческого» слоя, который ведёт фразу и поднимает к хуку;
  2) **низкая ширина** в куплетах (side/mid 0.04 в Verse 1, 0.07–0.15 в Verse 2): стерео-образа почти нет;
  3) **переходы между секциями** сухие: хук входит «в лоб» (кроме риcера в 90), нет обратных наездов,
     импактов и «вдоха» перед сбросами.

Что добавляет этот модуль (всё — на уровне шин, до сведения):
  * **STRINGS** — смычковая контр-линия (виолончельный регистр, 2 расстроенных пилы, LP 2.6 кГц, медленная атака,
    тремоло 0.7 Гц) в Verse 2: входит в 47-м, ведёт по гармонии, к 71–74 поднимается (Db3→Db4→Eb3) и «передаёт»
    ноту в Hook 2. Плюс тихое «мычание» хора (vowel «oh») на 66–74 — тот самый «ком в горле».
  * **REC-наезды** (`rev_cymbal`) перед 25, 29, 37, 43, 75, 104, 110 — обратный шум-свелл, только 2–12 кГц.
  * **IMPACT** — короткий суб-дроп под даунбиты хуков (29 / 75 / 91) и в 110: низкий «удар в грудь», без гула.
  * **MUSIC BOX** — редкие высокие колокольчики в Verse 2 (по одной ноте на смену аккорда) — «стеклянный» воздух.
  * **THROWS** — тихие «броски в дилей» на хвостах хуков (36.6, 82.6, 98.6): эхо улетает в следующую секцию.
  * **HISS** — лента-шум в Intro (1–4) и в самом конце (111–115) — «архивная запись», −44 дБ, только ВЧ.
  * **V2 air** — дополнительные шёпот-пятна воздуха в 55 и 70 (очень тихо, −36…−38 дБ).

Слой «переходов» и ширина стерео — в `engine/render_v2.py` (там же сборка `instrumental_v2`).
"""
from __future__ import annotations

import numpy as np

from . import core as C
from . import synth as S
from .arrange import put, new_bus, _nrm_pk, _nrm_rms

# ----------------------------------------------------------------------------- синтез слоёв
def _bowed(notes: list[float], dur: float, seed: int = 0, lp: float = 2600.0, attack: float = 0.45,
           detune_cents: float = 4.5, trem: float = 0.06) -> np.ndarray:
    """Смычковый тон: две расстроенные пилы (L/R) → LP → тремоло → огибающая. Стерео, 48 кГц."""
    n = C.n_of(dur)
    t = np.arange(n, dtype=np.float32) / C.SR
    out = np.zeros((n, 2), dtype=np.float32)
    for i, m in enumerate(notes):
        f = C.midi(m)
        for ch, det in ((0, 1.0 - detune_cents / 1200.0), (1, 1.0 + detune_cents / 1200.0)):
            out[:, ch] += S.saw_additive(f * det * (1.0 + 0.0007 * (i + 1)),
                                         n, max_harm=22, rolloff=1.7, phase=0.37 * i)
    out /= np.float32(max(1.0, np.sqrt(len(notes)) * 1.4))
    # чуть уже: 80 % стерео + 20 % моно — смычок не должен «расходиться» шире хука
    mono = 0.5 * (out[:, 0] + out[:, 1])
    out[:, 0] = out[:, 0] * 0.8 + mono * 0.2
    out[:, 1] = out[:, 1] * 0.8 + mono * 0.2
    lfo = (1.0 + trem * np.sin(2 * np.pi * 0.7 * t + 0.4)).astype(np.float32)
    out *= lfo[:, None]
    out = C.lpf(out, lp, 0.7, order=2)
    a = max(1, C.n_of(attack))
    r = max(1, C.n_of(min(1.5, dur * 0.45)))
    e = np.ones(n, dtype=np.float32)
    e[:a] = np.linspace(0.0, 1.0, a) ** 1.6
    e[-r:] *= np.linspace(1.0, 0.0, r) ** 1.1
    out *= e[:, None]
    return S.fade(out, 0.004, 0.02)


def _rev_cymbal(dur: float, seed: int = 0, f_lo: float = 2200.0, f_hi: float = 11000.0,
                power: float = 2.6) -> np.ndarray:
    """Обратный «наезд»: шум с растущей огибающей (то же, что реверс тарелки). Стерео."""
    n = C.n_of(dur)
    x = np.zeros((n, 2), dtype=np.float32)
    for ch in range(2):
        x[:, ch] = S.noise(n, color="white", seed=seed + 17 * ch)
    x = C.hpf(x, f_lo, 0.7, order=2)
    x = C.lpf(x, f_hi, 0.7, order=2)
    ramp = (np.linspace(0.0, 1.0, n, dtype=np.float32) ** power)
    x *= ramp[:, None]
    x *= np.float32(C.db(-6.0))
    return S.fade(x, 0.002, 0.004)


def _impact(dur: float = 0.9, f_start: float = 78.0, f_end: float = 33.0, drive: float = 2.0) -> np.ndarray:
    """Короткий суб-импакт (удар в грудь): быстрый спуск синуса + сатурация, без длинного гула."""
    return S.sub_drop(dur, f_start=f_start, f_end=f_end, drive=drive)


def _bell(note: int, dur: float = 2.4, index: float = 1.5, decay: float = 0.55) -> np.ndarray:
    """Высокий «стеклянный» колокольчик (музыкальная шкатулка): FM с малым индексом."""
    n = C.n_of(dur)
    y = S.fm_bell(C.midi(note), n, ratio=2.01, index=index, index_decay=0.1, decay=decay)
    return S.fade(np.tanh(y * 1.1).astype(np.float32), 0.002, 0.05)


def _hiss(dur: float, seed: int = 0, f_hi: float = 9000.0) -> np.ndarray:
    """Лента-шум: узкая ВЧ-полоса шума, очень тихо."""
    n = C.n_of(dur)
    x = np.zeros((n, 2), dtype=np.float32)
    for ch in range(2):
        x[:, ch] = S.noise(n, color="pink", seed=seed + 31 * ch)
    x = C.hpf(x, 2400.0, 0.7, order=2)
    x = C.lpf(x, f_hi, 0.7, order=2)
    # медленное «дыхание» ленты
    t = np.arange(n, dtype=np.float32) / C.SR
    x *= (1.0 + 0.18 * np.sin(2 * np.pi * 0.11 * t + 1.1)).astype(np.float32)[:, None]
    return S.fade(x, 0.05, 0.05)


# ----------------------------------------------------------------------------- партитура Verse 2
STRINGS_GAIN_DB = 1.5           # общий подъём смычкового слоя относительно таблицы ниже

# Смычковая линия: (такт, тактов, ноты MIDI, rms дБ в шине strings). Ноты — по гармонии V2 (Gb/DbM/B/Eb),
# к 71–74 линия поднимается и в 74-м «отдаёт» Eb3+Bb3 в Hook 2.
STRINGS = [
    (47, 4, [49, 56], -25.0),   # DbM: Db3 + Ab3
    (51, 3, [47, 54], -24.0),   # B:   B2 + F#3
    (54, 2, [42, 49], -24.5),   # Gb:  Gb2 + Db3
    (56, 2, [46, 49], -24.0),   # Gb:  Bb2 + Db3
    (58, 2, [42, 46], -24.0),   # Gb:  Gb2 + Bb2
    (60, 3, [49, 56], -23.5),   # DbM: Db3 + Ab3
    (63, 3, [47, 54], -23.0),   # B:   B2 + F#3
    (66, 3, [51, 58], -22.5),   # Eb:  Eb3 + Bb3
    (69, 2, [47, 54], -22.0),   # B:   B2 + F#3
    (71, 1, [54, 59], -21.5),   # B:   F#3 + B3   — перелом
    (72, 2, [46, 49], -21.0),   # Gb:  Bb2 + Db3
    (74, 1, [51, 58], -20.0),   # Eb:  Eb3 + Bb3  — в Hook 2
]

# Сольная «виолончельная» линия в инструментальной части Verse 2 (59–74): гость к этому времени
# уже допел (его фразы — 43–58), поэтому линия звучит одна и ведёт к хуку. (такт, шаг, долей, нота)
STRINGS_MEL = [
    (60, 0, 3.6, 49),   # DbM: Db3
    (61, 0, 3.6, 53),   #      F3
    (62, 0, 3.6, 56),   #      Ab3
    (63, 0, 3.6, 47),   # B:   B2
    (64, 0, 3.6, 51),   #      D#3
    (65, 0, 3.6, 54),   #      F#3
    (66, 0, 3.6, 51),   # Eb:  Eb3
    (67, 0, 3.6, 54),   #      Gb3
    (68, 0, 3.6, 58),   #      Bb3
    (69, 0, 3.6, 59),   # B:   B3
    (70, 0, 3.6, 54),   #      F#3
    (71, 0, 1.8, 59),   #      B3
    (71, 8, 1.8, 63),   #      D#4  — вершина
    (72, 0, 3.6, 61),   # Gb:  Db4
    (73, 0, 3.6, 58),   #      Bb3
    (74, 0, 3.8, 51),   # Eb:  Eb3 — уходит в Hook 2
]


# Музыкальная шкатулка: (такт, шаг, нота) — по одной ноте на смену аккорда, высокий регистр.
MUSIC_BOX = [
    (47, 8, 73),   # Db5
    (51, 0, 83),   # B5
    (54, 8, 78),   # Gb5
    (57, 4, 82),   # Bb5
    (60, 8, 85),   # Db6
    (63, 0, 83),   # B5
    (66, 8, 87),   # Eb6
    (69, 4, 90),   # F#6
    (72, 8, 85),   # Db6
    (73, 8, 87),   # Eb6 — подъём в хук
]


def add_layers(buses: dict) -> dict:
    """Добавляет слой v2 в шины `buses` (из `arrange.build_all()`), возвращает новую шину `strings`."""
    lead, pad, choir = buses["lead"], buses["pad"], buses["choir"]
    fx, atmo = buses["fx"], buses["atmo"]
    send_hall, send_delay = buses["send_hall"], buses["send_delay"]
    strings = new_bus()
    gate = None

    # ---------------------------------------------------------------- 1. смычковая контр-линия (Verse 2)
    for (bar, nbars, notes, rms) in STRINGS:
        x = _bowed(notes, nbars * C.BAR + 0.15, seed=bar * 7 + 3)
        x = _nrm_rms(x, rms + STRINGS_GAIN_DB)
        C.mix_into(strings, x, C.step_pos(bar, 0), gain=1.0)
        # в зал — щедро: смычок должен «плыть», а не торчать
        C.mix_into(send_hall, x, C.step_pos(bar, 0), gain=0.34)

    # сольная линия (59–74): по одной ноте, короткая атака — это уже «мелодия», а не педаль
    for i, (bar, step, beats, note) in enumerate(STRINGS_MEL):
        x = _bowed([note], beats * C.BEAT + 0.10, seed=900 + i, attack=0.09, trem=0.05, lp=2400.0)
        lvl = -22.0 + 0.12 * i                 # мягкий крешендо к 74-му
        x = _nrm_rms(x, lvl)
        C.mix_into(strings, x, C.step_pos(bar, step), gain=1.0, pan_=0.10 if i % 2 else -0.10)
        C.mix_into(send_hall, x, C.step_pos(bar, step), gain=0.32)

    # «мычание» хора (oh) на 66–74 — тихо, только чтобы низ фразы стал тёплым
    hum = S.choir_ah([51, 58, 63], 8.6 * C.BAR, attack=1.6, release=1.8, seed=88, vowel="oh")
    hum = _nrm_rms(hum, -29.0)
    C.mix_into(strings, hum, C.step_pos(66, 0), gain=1.0)
    C.mix_into(send_hall, hum, C.step_pos(66, 0), gain=0.45)

    # ---------------------------------------------------------------- 2. музыкальная шкатулка (Verse 2)
    for (bar, step, note) in MUSIC_BOX:
        x = _bell(note, dur=2.4, index=1.5, decay=0.55)
        pan_ = 0.28 if (bar // 3) % 2 else -0.28
        put(lead, x, bar, step, peak_db=-24.0, pan_=pan_)
        C.mix_into(send_hall, C.pan(_nrm_pk(x, -24.0), pan_), C.step_pos(bar, step), gain=0.5)

    # ---------------------------------------------------------------- 3. обратные наезды (переходы)
    # ВАЖНО: не ставим в зоны гейта (8:4→9, 20:3→21, 24:3→25, 28:14→29, 41.5→42, 90.5→91) — их срежет гейт.
    swells = [
        (24, 2, 0.72, -21.0),    # перед Pre-Hook... нет: гейт с 24.5 → наезд 24.2–24.5 (короткий)
        (28, 2, 0.72, -20.0),    # перед сбросом в Hook 1 (обрывается гейтом на 28.87 — так и надо)
        (36, 10, 0.72, -22.0),   # в Break
        (42, 8, 0.62, -20.0),    # вход Отголоска (43)
        (74, 8, 0.55, -25.0),    # перед Hook 2: короткий «вдох», не «вжух»
        (102, 8, 0.86, -21.0),   # из эхо-секции в Outro
        (109, 8, 0.62, -20.0),   # перед «Царь встал»
    ]
    for i, (bar, step, dur_bar, peak) in enumerate(swells):
        x = _rev_cymbal(dur_bar * C.BAR, seed=400 + i, f_hi=8000.0 if bar == 74 else 9500.0)
        put(fx, x, bar, step, peak_db=peak, pan_=0.0)
        C.mix_into(send_hall, _nrm_pk(x, peak), C.step_pos(bar, step), gain=0.3)

    # ---------------------------------------------------------------- 4. импакты под даунбиты хуков
    for (bar, peak) in ((29, -18.0), (75, -17.0), (91, -17.0), (110, -16.0)):
        x = _impact(0.9, f_start=80.0, f_end=34.0, drive=2.0)
        put(fx, x, bar, 0, peak_db=peak)
    # «выдох» после импакта — очень короткий шум-хвост (воздух удара)
    for (bar, peak) in ((29, -26.0), (75, -25.0), (91, -25.0)):
        x = _rev_cymbal(0.28, seed=500 + bar, power=1.0)
        x = x[::-1].copy()          # падающий, а не нарастающий — «пыль» после удара
        put(fx, x, bar, 0, peak_db=peak, pan_=0.15)

    # ---------------------------------------------------------------- 5. броски в дилей на хвостах хуков
    for (bar, step, note) in ((36, 12, 75), (82, 12, 75), (98, 12, 75), (103, 8, 63)):
        x = _bell(note, dur=2.0, index=1.2, decay=0.45)
        C.mix_into(send_delay, C.pan(_nrm_pk(x, -20.0), 0.2), C.step_pos(bar, step), gain=0.55)

    # ---------------------------------------------------------------- 6. лента-шум (архивность)
    put(atmo, _hiss(4 * C.BAR, seed=600), 1, 0, rms_db=-37.0, pan_=-0.1)
    put(atmo, _hiss(5 * C.BAR, seed=601), 111, 0, rms_db=-38.0, pan_=0.1)

    # ---------------------------------------------------------------- 7. воздух Verse 2
    put(atmo, S.whisper_noise(2 * C.BAR, seed=602, f1=2400.0, f2=6200.0), 55, 0, rms_db=-36.0, pan_=0.25)
    put(atmo, S.whisper_noise(2 * C.BAR, seed=603, f1=2000.0, f2=5200.0), 70, 0, rms_db=-37.0, pan_=-0.25)

    # нормализация новой шины и «гейт» (обрывы должны резать и её)
    from .arrange import make_gate
    gate = make_gate()
    strings *= gate[:, None]
    del gate
    return {"strings": strings}
