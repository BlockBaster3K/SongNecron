#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""arrange_v3.py — **финальный хук-апофеоз**: возврат смычковой темы, снятие перед 99, обрыв в аутро.

Зачем (из отчёта 10 §5, идея B): замер показал, что хуки 1 / 2 / 3 — это один и тот же музыкальный материал
(спектральное сходство 0.997 и 0.982), а финальный хук длиной 13 тактов обязан быть **событием**,
а не «то же самое громче». Плюс аутро 104–115 (20 с) просто затухало.

Что добавляет модуль (шины, до сведения; ничего не перезаписывает в прошлых версиях):

1. **ВОЗВРАТ ТЕМЫ (91–98).** Смычковая тема Verse 2 (`STRINGS_MEL`, 60–71) — это восходящие арпеджио по 3 ноты
   на аккорд. В финальном хуке она звучит **на октаву выше** и пересобрана по аккордам хука (Eb | B | Db | B | Db),
   поэтому консонансна по построению: 91 Eb4 · 92 Bb4 · 93 B3 · 94 F#4 · 95 Db4 · 96 Ab4 · 97 F#4 · 98 Db4.
   Тембр тот же (2 расстроенных смычка + тремоло), зал щедрый — «тема вернулась».
2. **ПЕДАЛЬ-ЦИТАТА (99–103).** В эхо-секции — те же педали, что в Verse 2: Gb3+Db4 → Db3+F3+Ab3 → Eb3+Bb3.
   Это буквальная цитата входа Отголоска, только тише и в зале.
3. **СНЯТИЕ 97–98** (сам гейт — в `render_v3.py`): остаются только голос, смычок, хор-свэлл и рисер;
   барабаны и 808 уходят на два такта, чтобы «Это не сон. Это — пробуждение.» прозвучало в пустоте.
   Поверх — хоровой свэлл (Eb, «oh»), а в 99 — гонг + саб-импакт и возврат бита.
4. **ОБРЫВ В АУТРО** (в `render_v3.py`): вместо затухания 112–115 — гонг в 112-м, обрыв сухого микса через 0.96 с,
   дальше только хвост зала и лента-шум; «Разбуди…» в 115-м падает уже в тишину.

Уровни: смычок в хуке −13…−9.5 dB RMS (яркий тон, rolloff 0.9) (крешендо к снятию), зал +0.36; педаль −23…−22; хор-свэлл −20.
Проверено разницей `instrumental_v3 − instrumental_v2`: в Hook 1 отличие −70 дБ (ничего не задето), в 91–98 — слой темы.
"""
from __future__ import annotations

import numpy as np

from . import core as C
from . import synth as S
from .arrange import put, _nrm_pk, _nrm_rms
from .arrange_v2 import _bowed, _impact, _rev_cymbal, _bell, _hiss

# ----------------------------------------------------------------------------- материал
# Дескант финального хука: (такт, step, длит. в долях, MIDI, пик дБ в шине lead). Все ноты — аккордовые тона.
HOOK3_DESCANT = [
    (91, 0.0, 3.4, 75, -19.5),   # Eb: Eb4
    (92, 0.0, 3.4, 82, -19.0),   # Eb: Bb4
    (93, 0.0, 3.4, 71, -18.5),   # B:  B3
    (94, 0.0, 3.4, 78, -18.0),   # B:  F#4
    (95, 0.0, 3.4, 73, -17.5),   # Db: Db4
    (96, 0.0, 3.4, 80, -17.0),   # Db: Ab4
    (97, 0.0, 1.7, 78, -14.0),   # B:  F#4  (снятие — смычок выходит вперёд)
    (98, 0.0, 1.7, 73, -13.0),   # Db: Db4
]

# Педаль-цитата в эхо-секции: (такт, тактов, ноты, RMS)
HOOK3_PEDAL = [
    (99, 2, [54, 61], -23.0),        # Gb3 + Db4  — как вход Отголоска
    (101, 2, [49, 53, 56], -22.5),   # Db3 + F3 + Ab3 (DbM)
    (103, 1, [51, 58], -22.0),       # Eb3 + Bb3
]

OUTRO_FINAL_BAR = 112.0    # гонг; обрыв делает render_v3 (112.6)


def _bowed_bright(notes: list[float], dur: float, seed: int = 0, lp: float = 5200.0, attack: float = 0.12,
                  detune_cents: float = 5.0, trem: float = 0.05) -> np.ndarray:
    """Яркий смычковый тон для апофеоза: те же 2 расстроенные пилы, но больше гармоник и мягче rolloff.

    `_bowed` из v2 намеренно тёмный (rolloff 1.7, 22 гармоники) — в плотном хуке такой слой не читается:
    в полосе 500–2500 он был на 6 дБ ниже микса. Здесь rolloff 0.9 и 30 гармоник — тема «пробивает» хук,
    оставаясь смычковой, а не синтетической.
    """
    n = C.n_of(dur)
    t = np.arange(n, dtype=np.float32) / C.SR
    out = np.zeros((n, 2), dtype=np.float32)
    for i, m in enumerate(notes):
        f = C.midi(m)
        for ch, det in ((0, 1.0 - detune_cents / 1200.0), (1, 1.0 + detune_cents / 1200.0)):
            out[:, ch] += S.saw_additive(f * det * (1.0 + 0.0007 * (i + 1)), n, max_harm=30, rolloff=0.9,
                                         phase=0.31 * i + 0.1 * seed % 1.0)
    out /= np.float32(max(1.0, np.sqrt(len(notes)) * 1.4))
    mono = 0.5 * (out[:, 0] + out[:, 1])
    out[:, 0] = out[:, 0] * 0.82 + mono * 0.18
    out[:, 1] = out[:, 1] * 0.82 + mono * 0.18
    out *= (1.0 + trem * np.sin(2 * np.pi * 0.7 * t + 0.4)).astype(np.float32)[:, None]
    out = C.lpf(out, lp, 0.7, order=2)
    a = max(1, C.n_of(attack))
    r = max(1, C.n_of(min(1.5, dur * 0.45)))
    e = np.ones(n, dtype=np.float32)
    e[:a] = np.linspace(0.0, 1.0, a) ** 1.6
    e[-r:] *= np.linspace(1.0, 0.0, r) ** 1.1
    out *= e[:, None]
    return S.fade(out, 0.004, 0.02)


def add_layers(buses: dict) -> dict:
    """Добавляет апофеоз прямо в шины `buses` (после arrange_v2). Возвращает {} — новых шин нет."""
    strings = buses["strings"]
    fx, atmo = buses["fx"], buses["atmo"]
    send_hall = buses["send_hall"]
    perc = buses["perc"]

    # ---------------------------------------------------------------- 1. возврат темы (91–98)
    # ВАЖНО: тема идёт в шину `lead` (там живёт рифф хука), а не в `strings`. Проверено замерами: шина strings
    # проходит свой компрессор (−26 дБ, 2:1) и soft-clip 1.2, из-за чего подъём уровня на 8 дБ давал в миксе лишь
    # +0.5 дБ в полосе 500–2500 — тема «не пробивала» хук. В `lead` она встаёт рядом с риффом и читается.
    lead = buses["lead"]
    for i, (bar, step, beats, note, peak) in enumerate(HOOK3_DESCANT):
        x = _bowed_bright([note], beats * C.BEAT + 0.18, seed=1300 + i, attack=0.14, trem=0.06, lp=5200.0)
        pan_ = 0.20 if i % 2 else -0.20
        put(lead, x, bar, step, peak_db=peak, pan_=pan_)
        C.mix_into(send_hall, C.pan(_nrm_pk(x, peak), pan_), C.step_pos(bar, step), gain=0.34)
    del i

    # ---------------------------------------------------------------- 2. педаль-цитата (99–103)
    for j, (bar, nbars, notes, rms) in enumerate(HOOK3_PEDAL):
        x = _bowed(notes, nbars * C.BAR + 0.20, seed=1400 + j, lp=2400.0, attack=0.35)
        x = _nrm_rms(x, rms)
        C.mix_into(strings, x, C.step_pos(bar, 0), gain=1.0)
        C.mix_into(send_hall, x, C.step_pos(bar, 0), gain=0.42)

    # ---------------------------------------------------------------- 3. апекс: гонги, рисер, импакт, хор
    # гонг в даунбит Hook 3 и в возврат после снятия
    put(perc, _anvil(330.0, 0.6), 91, 0, peak_db=-13.0, pan_=0.0)
    put(perc, _anvil(330.0, 0.6), 99, 0, peak_db=-12.0, pan_=0.0)
    # саб-импакт на возврате
    imp = _impact(1.2, f_start=72.0, f_end=30.0, drive=2.2)
    put(fx, imp, 99, 0, peak_db=-12.0)
    C.mix_into(send_hall, _nrm_pk(imp, -12.0), C.step_pos(99, 0), gain=0.25)
    # рисер через снятие (97.0 → 99.0) — «натяжение» перед возвратом
    rs = S.riser(2.0 * C.BAR, f_lo=180.0, f_hi=12000.0, seed=91, tone=110.0)
    put(fx, rs, 97, 0, peak_db=-15.0)
    # обратный наезд на 98.6 — короткий, только 3–10 кГц
    rv = _rev_cymbal(0.55 * C.BAR, seed=92, f_lo=3000.0, f_hi=10000.0)
    put(fx, rv, 98, 6, peak_db=-17.0)
    # хоровой свэлл в снятии: Eb, «oh», широкая атака — заполняет пустоту без бита
    sw = S.choir_ah([51, 58, 63], 2.0 * C.BAR, attack=1.05, release=0.45, seed=93, vowel="oh")
    sw = _nrm_rms(sw, -20.0)
    C.mix_into(buses["choir"], sw, C.step_pos(97, 0), gain=1.0)
    C.mix_into(send_hall, sw, C.step_pos(97, 0), gain=0.50)

    # ---------------------------------------------------------------- 4. финальный гонг и «лента остаётся»
    g = _anvil(300.0, 0.5)
    put(perc, g, OUTRO_FINAL_BAR, 0, peak_db=-9.0)
    put(fx, _impact(1.4, f_start=66.0, f_end=28.0, drive=2.4), OUTRO_FINAL_BAR, 0, peak_db=-11.0)
    C.mix_into(send_hall, _nrm_pk(g, -9.0), C.step_pos(OUTRO_FINAL_BAR, 0), gain=0.45)
    # лента-шум после обрыва: пусть в тишине остаётся «воздух архива»
    hs = _hiss(6.0 * C.BAR, seed=95, f_hi=8500.0)
    put(atmo, hs, 111, 8, rms_db=-40.0)
    return {}


# ----------------------------------------------------------------------------- утилиты
def _anvil(freq: float = 330.0, bright: float = 0.6) -> np.ndarray:
    """Гонг-удар: низкая наковальня (тот же синт, что в перкуссии, но длиннее хвост)."""
    return S.anvil(dur=1.6, freq=freq, seed=52, bright=bright)
