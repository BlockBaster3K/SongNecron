#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""arrange_v4.py — **мотив-визитка**: тема появляется трижды в разных обличьях (идея C из `10 §5`).

Зачем: у трека не было узнаваемого мотива. Тема Verse 2 (восходящие арпеджио по аккорду) звучала только в куплете
и — с v8 — в финальном хуке. Теперь она замыкает арку:

  1. **Интро (такты 1–8)** — та же тема, но **низко и далеко**: виолончельный регистр, LP 900 Гц, RMS −28…−26,
     зал 0.55. Как «память, которую ещё не узнаёшь». Ноты по аккордам интро: Eb3–Gb3–Bb3 (Eb, 1–4),
     B2–D#3 (B, 5–6), Db3 (Db, 7–8).
  2. **Verse 2 (60–71)** — тема в среднем регистре, уже как живой смычок (`arrange_v2`, без изменений).
  3. **Hook 3 (91–98)** — та же тема двумя октавами выше (`arrange_v3`, скрипичный регистр) — апофеоз.
  4. **Аутро (104–105)** — **ответ**: четыре ноты колоколом (Eb4–Gb4–Bb4–Eb5), тихо, в большом зале,
     за 7 секунд до обрыва.

Все ноты — аккордовые тона звучащего в этот момент аккорда, поэтому мотив консонантен в любом из своих обличий.
"""
from __future__ import annotations

import numpy as np

from . import core as C
from .arrange import put
from .arrange_v2 import _bowed, _bell

# Интро: (такт, step, длит. в долях, MIDI, RMS дБ)  — виолончельный регистр, далеко
INTRO_MOTIF = [
    (1, 0.0, 3.6, 51, -28.0),   # Eb: Eb3
    (2, 0.0, 3.6, 54, -27.5),   # Eb: Gb3
    (3, 0.0, 3.6, 58, -27.0),   # Eb: Bb3
    (5, 0.0, 3.4, 47, -27.0),   # B:  B2
    (6, 0.0, 3.4, 51, -26.5),   # B:  D#3
    (7, 0.0, 3.4, 49, -26.0),   # Db: Db3
]

# Аутро: ответ колоколом, (такт, step, MIDI, пик дБ)
OUTRO_MOTIF = [
    (104, 0.0, 63, -25.0),      # Eb4
    (104, 8.0, 66, -24.0),      # Gb4
    (105, 0.0, 70, -23.0),      # Bb4
    (105, 8.0, 75, -22.5),      # Eb5
]


def add_layers(buses: dict) -> dict:
    """Добавляет мотив прямо в шины (после arrange_v2/v3). Новых шин нет — возвращает {}."""
    strings = buses["strings"]
    lead = buses["lead"]
    send_hall = buses["send_hall"]

    # ---------------------------------------------------------------- 1. интро: тема «за стеной»
    for i, (bar, step, beats, note, rms) in enumerate(INTRO_MOTIF):
        x = _bowed([note], beats * C.BEAT + 0.25, seed=2100 + i, lp=900.0, attack=0.55, trem=0.04)
        x = _rm(x, rms)
        pan_ = 0.16 if i % 2 else -0.16
        C.mix_into(strings, x, C.step_pos(bar, step), gain=1.0, pan_=pan_)
        C.mix_into(send_hall, C.pan(x, pan_), C.step_pos(bar, step), gain=0.55)

    # ---------------------------------------------------------------- 2. аутро: ответ колоколом
    for j, (bar, step, note, peak) in enumerate(OUTRO_MOTIF):
        x = _bell(note, dur=2.8, index=1.2, decay=0.62)
        pan_ = 0.25 if j % 2 else -0.25
        put(lead, x, bar, step, peak_db=peak, pan_=pan_)
        C.mix_into(send_hall, C.pan(x, pan_), C.step_pos(bar, step), gain=0.55)
    return {}


def _rm(x: np.ndarray, target_db: float) -> np.ndarray:
    """Нормировать по RMS."""
    r = float(np.sqrt(np.mean(np.asarray(x, dtype=np.float64) ** 2)) + 1e-12)
    return (x * np.float32(C.db(target_db) / r)).astype(np.float32)
