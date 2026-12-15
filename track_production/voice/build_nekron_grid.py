#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build_nekron_grid.py — голоса НЕКРОНОВ («Хронист», «Царь», толпа-хук, шёпот) по сетке 138 BPM.

Чем: espeak-ng через python-обёртку `espeakng-loader` (ctypes), DSP — движок `music/engine/core.py`
(те же биквады/компрессор/свёрточный реверб/дилей, что у минусовки). Никаких внешних бинарей.

Что делает:
  1. Синтезирует 113 фрагментов по плану PLAN (такт, шаг_старт, шаг_конец, роль, текст).
     Слот фрагмента = (шаг_конец − шаг_старт) × 1/16; темп речи espeak подбирается под слот
     перебором rate (90…360, монотонность до 360 подтверждена; выше — espeak «ломается»).
  2. Прогоняет каждый фрагмент через вокальный чейн по `03_mix_and_master_guide.md` §2–§3 и
     `voice/00_voice_model_research.md` §4:
       * Хронист (verse / verse_fast / prehook / hook / outro): HPF 90 · notch 220 · полка 150 +2 ·
         400 −2 · 2.5k +1.5 · де-эсс 6.5k −3 · комп 3:1 · сатурация · де-эсс #2 · паралл. комп 8:1
         (−12 дБ) · plate 0.9 с wet 12% · delay 1/4 wet 9%;
       * хук: HPF 140, де-эсс жёстче (−4) + «толпа»: 3 дубля (pitch −6/+5/+9, rate ±6%, панорама
         −25%/+25%/−8%, задержки 8/10/12 мс, −6 дБ);
       * шёпот (intro_whisper / prehook_whisper / bridge_whisper): голос `ru+whisper` (истинный шёпот),
         HPF 170 · комп 2.5:1 · реверб 1.4 с wet 30% · delay 1/4 wet 12% · HPF 150–200 (по 00 §4.3);
       * Царь (1 фрагмент, 90): тот же `ru+m2`, pitch 12, ниже на 3 полутона через
         resample_poly(44, 37) с компенсацией rate×1.189, СУХО (без реверба/дилея);
       * outro_big (110–111): лид + шёпот-дубль −8 дБ; echo (109/112–113): эхо Хрониста — HPF 300,
         зал 2.2 с wet 55%, delay 1/4, тихо.
  3. Калибрует громкость каждого фрагмента по активному RMS полосы 300–4000 Гц к цели роли
     (по замерам минусовки: mid-band active у бита по секциям: Intro −22.4, V1 −24.7, PreHook −25.0,
     Hook1 −18.1, V2 −22.4, Hook2 −16.9, Bridge −27.0, Hook3 −16.6, Outro −21.4 дБ;
     гость в контрольном миксе — −22.5).
  4. Раскладывает по 16-шаговой сетке (такт N = (N−1)·1.73913 с) в стерео-стем 48 кГц, 115 тактов
     = 200.000 с → `assembled_nekron/nekron_grid_stem.wav` (+ report.txt).

Не входит: Отголосок (гость) — это `build_vocal_grid.py`; их сводит `music/engine/mix_v1.py`.
Роль «Оклеветанный» (Break 37–40) — по 00 §4.4 по умолчанию ВЫКЛ.

Запуск:
    python track_production/voice/build_nekron_grid.py           # весь план
    NEKRON_ONLY=1,29,90 python track_production/voice/build_nekron_grid.py  # только эти такты (тест)

Нужно: numpy, scipy, soundfile, espeakng-loader  (pip install espeakng-loader)
"""
from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path

import numpy as np
from scipy import signal

BASE = Path(__file__).resolve().parent               # track_production/voice
MUSIC = (BASE.parent / "music").resolve()            # track_production/music
if str(MUSIC) not in sys.path:
    sys.path.insert(0, str(MUSIC))
from engine import core as C                         # noqa: E402

OUT_DIR = BASE / "assembled_nekron"
SR = C.SR                                            # 48000
BPM = 138.0
BEAT = 60.0 / BPM                                    # 0.43478 с
BAR = BEAT * 4.0                                     # 1.73913 с
SIX = BEAT / 4.0                                     # 0.10870 с — 16-шаг
TOTAL_BARS = 115
N_OUT = int(round(TOTAL_BARS * BAR * SR))            # 9 600 000 сэмплов = 200.000 с

SR_ES = 22050                                        # частота синтеза espeak-ng
TSAR_UP, TSAR_DOWN = 44, 37                          # Царь: −3 полутона (37/44 = 0.8409), длина ×1.189
SRC_UP, SRC_DOWN = 320, 147                          # 22050 → 48000 (48000/22050 = 320/147)

# ----------------------------------------------------------------------------- план (113 фрагментов)
# (такт, шаг_старт, шаг_конец, роль, текст). Шаги — 1..16 внутри такта (1.0 = 1-я доля).
# Источники: 02_lyric_sheet.md (слоговая сетка), 06_structure_v2.md (структура 2.0), 00_track_bible.md Q10.
PLAN = [
    (  1,  1.00, 15.80, "intro_whisper", "В начале была тишина."),
    (  3,  1.00,  4.40, "intro_whisper", "Потом"),
    (  3, 11.00, 15.00, "intro_whisper", "звёзды."),
    (  4,  1.00,  4.40, "intro_whisper", "Потом"),
    (  4, 11.00, 15.00, "intro_whisper", "печь."),
    (  5,  1.00,  4.40, "intro_whisper", "Потом"),
    (  5, 11.00, 15.00, "intro_whisper", "мы."),
    (  6,  1.00, 15.80, "intro_whisper", "Шестьдесят миллионов лет."),
    (  7,  1.00,  5.40, "intro_whisper", "Сон"),
    (  7,  6.00, 10.40, "intro_whisper", "без"),
    (  7, 11.00, 15.00, "intro_whisper", "снов."),
    (  8,  1.00,  5.80, "intro_whisper", "Подъём."),
    (  9,  1.00, 10.40, "verse", "Шестьдесят миллионов"),
    (  9, 11.90, 15.80, "verse", "ни вдоха."),
    ( 10,  1.00,  4.80, "verse", "Гробница спит."),
    ( 10,  5.20,  8.30, "verse", "Проснулся."),
    ( 10,  8.75, 15.80, "verse", "Здравствуй, эпоха."),
    ( 11,  1.00,  4.60, "verse", "Не дышу"),
    ( 11,  6.00, 15.80, "verse", "я помню, как дышали."),
    ( 12,  1.00,  4.40, "verse", "Мы в печь"),
    ( 12,  4.90,  8.60, "verse", "шагали."),
    ( 12,  9.57, 15.80, "verse", "Там — замолчали."),
    ( 13,  1.00, 15.80, "verse", "Звёздный обманщик сделал предложение:"),
    ( 14,  1.00, 15.80, "verse", "Вечность — в обмен на полное подчинение."),
    ( 15,  1.00, 15.80, "verse", "Нам обещали вечность — вышла пустота."),
    ( 16,  1.00, 15.80, "verse", "А в теле — не душа, а немота."),
    ( 17,  1.00, 15.80, "verse_fast", "Я не повышаю голос — поднимаю мёртвых."),
    ( 18,  1.00, 15.80, "verse_fast", "Я не считаю трупы — я считаю поголовье."),
    ( 19,  1.00, 15.80, "verse_fast", "А после приговора — тишина и безголовье."),
    ( 20,  1.00,  9.90, "verse_fast", "И если ты из твёрдых"),
    ( 20, 10.30, 15.80, "verse_fast", "станешь из стёртых."),
    ( 21,  1.00, 15.80, "verse", "Вы построили храм на моей могиле."),
    ( 22,  1.00, 15.80, "verse", "Вы пели псалмы — вы меня разбудили."),
    ( 23,  1.00, 15.80, "verse", "Я не веду с вами переговоров."),
    ( 24,  1.00,  5.40, "verse", "Я не судья."),
    ( 24,  5.90, 10.40, "verse", "Я — приговор."),
    ( 24, 11.70, 15.80, "verse", "Без разговоров."),
    ( 25,  1.00, 12.00, "prehook", "Ты ещё дышишь?"),
    ( 26,  1.00, 12.00, "prehook", "Ты ещё дышишь?"),
    ( 27,  1.00,  3.80, "prehook_whisper", "Тише."),
    ( 28,  1.00,  6.60, "prehook_whisper", "Тише…"),
    ( 29,  1.00,  4.20, "hook1", "Тишина"),
    ( 29, 11.00, 15.60, "hook1", "царя"),
    ( 30,  1.00,  8.66, "hook1", "Это не милость."),
    ( 30,  9.14, 15.80, "hook1", "Это — приговор."),
    ( 31,  1.00,  4.20, "hook1", "Тишина"),
    ( 31, 11.00, 15.60, "hook1", "царя"),
    ( 32,  1.00,  9.40, "hook1", "Это не пауза."),
    ( 32, 10.62, 15.80, "hook1", "Это — приговор."),
    ( 33,  1.00,  4.20, "hook1", "Живой"),
    ( 33, 11.00, 15.60, "hook1", "металл"),
    ( 34,  1.00,  6.67, "hook1", "Это не смерть."),
    ( 34,  8.00, 15.80, "hook1", "Это — возвращение."),
    ( 35,  1.00,  4.20, "hook1", "Живой"),
    ( 35, 11.00, 15.60, "hook1", "металл"),
    ( 36,  1.00,  6.93, "hook1", "Это не сон."),
    ( 36,  7.58, 15.80, "hook1", "Это — пробуждение."),
    ( 75,  1.00,  4.20, "hook2", "Тишина"),
    ( 75, 11.00, 15.60, "hook2", "царя"),
    ( 76,  1.00,  8.66, "hook2", "Это не милость."),
    ( 76,  9.14, 15.80, "hook2", "Это — приговор."),
    ( 77,  1.00,  4.20, "hook2", "Тишина"),
    ( 77, 11.00, 15.60, "hook2", "царя"),
    ( 78,  1.00,  9.40, "hook2", "Это не пауза."),
    ( 78, 10.62, 15.80, "hook2", "Это — приговор."),
    ( 79,  1.00,  4.20, "hook2", "Живой"),
    ( 79, 11.00, 15.60, "hook2", "металл"),
    ( 80,  1.00,  6.67, "hook2", "Это не смерть."),
    ( 80,  8.00, 15.80, "hook2", "Это — возвращение."),
    ( 81,  1.00,  4.20, "hook2", "Живой"),
    ( 81, 11.00, 15.60, "hook2", "металл"),
    ( 82,  1.00,  6.93, "hook2", "Это не сон."),
    ( 82,  7.58, 15.80, "hook2", "Это — пробуждение."),
    ( 83,  1.00, 15.80, "bridge_whisper", "Шестьдесят миллионов"),
    ( 84,  1.00,  6.00, "bridge_whisper", "я не спал."),
    ( 84, 12.00, 15.00, "bridge_whisper", "Я ждал."),
    ( 85,  1.00, 15.80, "bridge_whisper", "Шестьдесят миллионов"),
    ( 86,  1.00,  5.70, "bridge_whisper", "я не ждал."),
    ( 86, 11.18, 15.80, "bridge_whisper", "Я считал."),
    ( 88,  1.00, 15.80, "bridge_whisper", "Ты называешь это тишиной."),
    ( 89,  1.00,  9.26, "bridge_whisper", "Я называю это"),
    ( 89,  9.88, 15.80, "bridge_whisper", "царской тишиной."),
    ( 90,  8.80, 15.90, "tsar", "Царь — слушает."),
    ( 91,  1.00,  4.20, "hook3", "Тишина"),
    ( 91, 11.00, 15.60, "hook3", "царя"),
    ( 92,  1.00,  8.66, "hook3", "Это не милость."),
    ( 92,  9.14, 15.80, "hook3", "Это — приговор."),
    ( 93,  1.00,  4.20, "hook3", "Тишина"),
    ( 93, 11.00, 15.60, "hook3", "царя"),
    ( 94,  1.00,  9.40, "hook3", "Это не пауза."),
    ( 94, 10.62, 15.80, "hook3", "Это — приговор."),
    ( 95,  1.00,  4.20, "hook3", "Живой"),
    ( 95, 11.00, 15.60, "hook3", "металл"),
    ( 96,  1.00,  6.67, "hook3", "Это не смерть."),
    ( 96,  8.00, 15.80, "hook3", "Это — возвращение."),
    ( 97,  1.00,  4.20, "hook3", "Живой"),
    ( 97, 11.00, 15.60, "hook3", "металл"),
    ( 98,  1.00,  6.93, "hook3", "Это не сон."),
    ( 98,  7.58, 15.80, "hook3", "Это — пробуждение."),
    (104,  1.00, 11.00, "outro", "Мы не умерли."),
    (105,  1.00, 14.00, "outro", "Мы переехали."),
    (106,  1.00,  6.60, "outro", "Из плоти"),
    (106, 11.00, 15.00, "outro", "в металл."),
    (107,  1.00,  6.30, "outro", "Из металла"),
    (107, 10.25, 15.80, "outro", "в тишину."),
    (108,  1.00,  4.50, "outro", "В вашу"),
    (108, 10.20, 15.80, "outro", "тишину."),
    (109,  1.00, 12.00, "echo", "В вашу тишину."),
    (110,  1.00,  6.00, "outro_big", "Царь встал."),
    (111,  1.00,  4.80, "outro_big", "Приговор"),
    (111,  6.00, 11.40, "outro_big", "исполнен."),
    (112,  1.00,  7.00, "echo", "исполнен"),
    (113,  2.00,  8.00, "echo", "исполнен"),
]

# ----------------------------------------------------------------------------- роли
# voice/pitch/range — espeak-ng (pitch 0..99, range 0..99; см. пробы: ru+m2 pitch 20 → F0 ≈77 Гц).
# target — целевой активный RMS полосы 300–4000 Гц, dBFS (после цепи); tail — длина хвоста после речи.
ROLES = {
    "intro_whisper":   dict(voice="ru+whisper", pitch=26, rng=30, cap=300, chain="whisper", target=-24.5, tail=1.4),
    "verse":           dict(voice="ru+m2",      pitch=26, rng=45, cap=360, chain="lead",    target=-22.5, tail=0.8),
    "verse_fast":      dict(voice="ru+m2",      pitch=24, rng=40, cap=360, chain="lead",    target=-22.0, tail=0.7),
    "prehook":         dict(voice="ru+m2",      pitch=32, rng=55, cap=360, chain="lead",    target=-22.5, tail=0.8),
    "prehook_whisper": dict(voice="ru+whisper", pitch=28, rng=30, cap=300, chain="whisper", target=-25.5, tail=1.0),
    "hook1":           dict(voice="ru+m2",      pitch=22, rng=55, cap=360, chain="hook",    target=-16.8, tail=0.6, crowd=True),
    "hook2":           dict(voice="ru+m2",      pitch=22, rng=55, cap=360, chain="hook",    target=-15.8, tail=0.6, crowd=True),
    "hook3":           dict(voice="ru+m2",      pitch=22, rng=55, cap=360, chain="hook",    target=-15.5, tail=0.6, crowd=True),
    "bridge_whisper":  dict(voice="ru+whisper", pitch=22, rng=30, cap=300, chain="whisper", target=-24.5, tail=1.4),
    "tsar":            dict(voice="ru+m2",      pitch=12, rng=26, cap=360, chain="tsar",    target=-19.8, tail=0.06, tsar=True),
    "outro":           dict(voice="ru+m2",      pitch=24, rng=40, cap=360, chain="outro",   target=-20.2, tail=0.6),
    "outro_big":       dict(voice="ru+m2",      pitch=20, rng=50, cap=360, chain="big",     target=-18.6, tail=0.8, octave_whisper=True),
    "echo":            dict(voice="ru+m2",      pitch=24, rng=40, cap=360, chain="echo",    target=-26.5, tail=2.0),
}
# «толпа» в хуке: (Δpitch, ×rate, панорама, задержка с, Δуровня дБ) — 00_voice_model_research.md §4.5
CROWD = [
    (-6, 0.94, -0.25, 0.008, -6.0),
    (+5, 1.06, +0.25, 0.010, -6.0),
    (+9, 1.00, -0.08, 0.012, -7.0),
]

# ----------------------------------------------------------------------------- espeak-ng (ctypes)
_LIB = None
_CB = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_short), ctypes.c_int, ctypes.c_void_p)
_CB_REF = None


def es_init():
    global _LIB
    if _LIB is not None:
        return _LIB
    try:
        import espeakng_loader
    except ImportError:
        raise SystemExit("нужен espeak-ng: pip install espeakng-loader numpy scipy soundfile")
    lib = ctypes.CDLL(espeakng_loader.get_library_path())
    data = espeakng_loader.get_data_path()
    lib.espeak_Initialize.restype = ctypes.c_int
    lib.espeak_Initialize.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
    sr = lib.espeak_Initialize(2, 0, data.encode(), 0)
    if sr <= 0:
        raise RuntimeError("espeak_Initialize вернул ошибку")
    lib.espeak_SetVoiceByName.argtypes = [ctypes.c_char_p]
    lib.espeak_SetParameter.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.espeak_Synth.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_uint, ctypes.c_int,
                                 ctypes.c_uint, ctypes.c_uint, ctypes.POINTER(ctypes.c_uint), ctypes.c_void_p]
    lib.espeak_Synth.restype = ctypes.c_int
    _LIB = lib
    return lib


def es_synth(voice: str, text: str, rate: int = 175, pitch: int = 26, rng: int = 45, volume: int = 100) -> np.ndarray:
    """Синтез строки (UTF-8) → моно float32 @ 22050. Параметры: 1=rate, 2=volume, 3=pitch, 4=range."""
    global _CB_REF
    lib = es_init()
    if lib.espeak_SetVoiceByName(voice.encode()) != 0:
        raise RuntimeError(f"espeak: голос {voice!r} не найден")
    lib.espeak_SetParameter(1, int(rate), 0)
    lib.espeak_SetParameter(2, int(volume), 0)
    lib.espeak_SetParameter(3, int(pitch), 0)
    lib.espeak_SetParameter(4, int(rng), 0)
    chunks = []

    def _cb(wav, n, ev):
        if n > 0 and wav:
            chunks.append(bytes(ctypes.cast(wav, ctypes.POINTER(ctypes.c_short * n)).contents))
        return 0

    _CB_REF = _CB(_cb)                     # держим ссылку, пока идёт синтез
    lib.espeak_SetSynthCallback(_CB_REF)
    b = text.encode("utf-8")
    lib.espeak_Synth(b, len(b), 0, 0, 0, 1, None, None)   # flags=1 (позиции/utf8) — как в пробах
    lib.espeak_Synchronize()
    if not chunks:
        return np.zeros(1, dtype=np.float32)
    return np.frombuffer(b"".join(chunks), dtype=np.int16).astype(np.float32) / 32768.0


# ----------------------------------------------------------------------------- утилиты сигнала
def active_bounds(a: np.ndarray, thr_db: float = -45.0) -> tuple[int, int]:
    """(начало речи, конец речи) по порогу −45 дБ от пика."""
    pk = float(np.max(np.abs(a))) or 1.0
    idx = np.flatnonzero(np.abs(a) > pk * C.db(thr_db))
    if len(idx) == 0:
        return 0, len(a)
    return int(idx[0]), int(idx[-1]) + 1


def speech_len(a: np.ndarray) -> float:
    i0, i1 = active_bounds(a)
    return (i1 - i0) / SR_ES


def trim_speech(a: np.ndarray, pre_ms: float = 10.0, post_ms: float = 40.0) -> np.ndarray:
    i0, i1 = active_bounds(a)
    a0 = max(0, int(i0 - pre_ms * SR_ES / 1000.0))
    b0 = min(len(a), int(i1 + post_ms * SR_ES / 1000.0))
    y = a[a0:b0].copy()
    nf = max(1, int(0.004 * SR_ES))
    if len(y) > 2 * nf:
        y[:nf] *= np.linspace(0.0, 1.0, nf, dtype=np.float32)
        y[-nf:] *= np.linspace(1.0, 0.0, nf, dtype=np.float32)
    return y


def to_48k(a: np.ndarray) -> np.ndarray:
    """22050 → 48000 (питч и длительность сохраняются)."""
    return signal.resample_poly(a.astype(np.float64), SRC_UP, SRC_DOWN).astype(np.float32)


def to_48k_tsar(a: np.ndarray) -> np.ndarray:
    """Царь: −3 полутона (37/44) и длина ×44/37; затем 22050 → 48000."""
    b = signal.resample_poly(a.astype(np.float64), TSAR_UP, TSAR_DOWN).astype(np.float32)
    return to_48k(b)


def fit_rate(clean: str, voice: str, pitch: int, rng: int, target_dur: float, cap: int = 360,
             tsar: bool = False) -> tuple[int, np.ndarray, float]:
    """Подбор rate под слот: |длительность − target_dur| минимальна, rate ≤ cap (360).
    Перебор (не бисекция): зависимость длительности от rate у espeak местами немонотонна.
    Если и на cap фрагмент не влезает — «форсаж» до 480 (только для не-шёпота и не-Царя).
    Возвращает (rate, синтез, длит_итог); длит_итог — в секундах после ресемпла (Царь ×44/37)."""
    k = (TSAR_UP / TSAR_DOWN) if tsar else 1.0
    best = None
    rates = list(range(90, min(cap, 360) + 1, 20))
    for r in rates:
        a = es_synth(voice, clean, r, pitch, rng)
        d = speech_len(a) * k
        err = abs(d - target_dur)
        if best is None or err < best[0] - 1e-9:
            best = (err, r, a, d)
    r0 = best[1]
    for r in sorted({max(90, r0 - 10), min(cap, 360), r0 + 10}):
        if r == r0:
            continue
        a = es_synth(voice, clean, r, pitch, rng)
        d = speech_len(a) * k
        err = abs(d - target_dur)
        if err < best[0] - 1e-9:
            best = (err, r, a, d)
    # «форсаж»: не влезает даже на cap → расширить перебор до 480 (минимум ошибки сохраняется,
    # принимаем только если длительность стала ближе к слоту и ≤ target_dur)
    if best[3] > target_dur * 1.03 and not tsar and not voice.endswith("whisper"):
        for r in range(380, 481, 10):
            a = es_synth(voice, clean, r, pitch, rng)
            d = speech_len(a) * k
            if d <= target_dur and abs(d - target_dur) < best[0]:
                best = (abs(d - target_dur), r, a, d)
    return best[1], best[2], best[3]


# ----------------------------------------------------------------------------- вокальный чейн (03 §2–§3)
def reverb_tail(x: np.ndarray, ir: np.ndarray, wet: float, tail: float,
                dly_t: float = 0.0, dly_mix: float = 0.0,
                hpf: float = 300.0, lpf: float = 5000.0) -> np.ndarray:
    """x → dry*(1−wet) + wet*conv(x, ir) + дилей 1/4; выход длиннее на `tail` секунд (с фейд-аутом)."""
    x = C.stereo(x)
    n = x.shape[0]
    nt = max(1, int(round(tail * SR)))
    w = C.convolve_ir(x, ir, out_len=n + nt)
    y = np.zeros((n + nt, 2), dtype=np.float32)
    y[:n] += x * np.float32(1.0 - wet)
    y += w * np.float32(wet)
    if dly_mix > 0.0 and dly_t > 0.0:
        src = C.lpf(C.hpf(x, hpf), lpf)
        d = int(round(dly_t * SR))
        m = min(n, max(0, y.shape[0] - d))
        if m > 0:
            y[d:d + m, 0] += src[:m, 1] * np.float32(dly_mix)      # пинг-понг
            y[d:d + m, 1] += src[:m, 0] * np.float32(dly_mix)
    nf = min(int(0.08 * SR), y.shape[0] // 4)
    if nf > 1:
        y[-nf:] *= np.linspace(1.0, 0.0, nf, dtype=np.float32)[:, None]
    return y


def _norm_peak(x: np.ndarray, peak_db: float = -3.0) -> np.ndarray:
    x = C.stereo(x)
    p = float(np.max(np.abs(x))) + 1e-12
    return (x * np.float32(C.db(peak_db) / p)).astype(np.float32)


def chain_lead(x: np.ndarray, hpf: float = 90.0, deess: float = -3.0) -> np.ndarray:
    """Хронист: HPF · notch · EQ · де-эсс · комп 3:1 · сатурация · де-эсс #2 · паралл. комп 8:1."""
    y = _norm_peak(x, -3.0)
    y = C.eq(y,
             ("highpass", hpf, 0.707),
             ("notch", 220.0, 3.0),
             ("lowshelf", 150.0, 2.0, 0.7),
             ("peak", 400.0, -2.0, 2.0),
             ("peak", 2500.0, 1.5, 1.2),
             ("peak", 6500.0, deess, 1.5))
    y = C.compressor(y, threshold_db=-16.0, ratio=3.0, attack=0.010, release=0.060,
                     knee_db=6.0, makeup_db=3.0)
    y = C.soft_clip(y, 1.15)
    y = C.eq(y, ("peak", 6500.0, -2.0, 1.5))
    par = C.compressor(y, threshold_db=-24.0, ratio=8.0, attack=0.005, release=0.080, makeup_db=2.0)
    return (y + par * np.float32(C.db(-12.0))).astype(np.float32)


def chain_whisper(x: np.ndarray) -> np.ndarray:
    """Шёпот: HPF 170 · комп 2.5:1 · лёгкий подъём 3k."""
    y = _norm_peak(x, -3.0)
    y = C.eq(y, ("highpass", 170.0, 0.707), ("peak", 3000.0, 1.5, 1.2), ("peak", 6500.0, -2.0, 1.5))
    return C.compressor(y, threshold_db=-18.0, ratio=2.5, attack=0.008, release=0.070,
                        knee_db=6.0, makeup_db=3.0)


def chain_tsar(x: np.ndarray) -> np.ndarray:
    """Царь: ниже, суше; без реверба. HPF 70 · notch 200 · полка 120 +2 · комп 3:1 · лёгкая сатурация."""
    y = _norm_peak(x, -3.0)
    y = C.eq(y, ("highpass", 70.0, 0.707), ("notch", 200.0, 3.0),
             ("lowshelf", 120.0, 2.0, 0.7), ("peak", 400.0, -1.5, 2.0))
    y = C.compressor(y, threshold_db=-16.0, ratio=3.0, attack=0.010, release=0.080,
                     knee_db=6.0, makeup_db=3.0)
    return C.soft_clip(y, 1.10)


def chain_echo(x: np.ndarray) -> np.ndarray:
    """Эхо (109/112–113): HPF 300, комп 2:1 — дальше уходит в зал 2.2 с."""
    y = _norm_peak(x, -3.0)
    y = C.eq(y, ("highpass", 300.0, 0.707), ("peak", 2500.0, 1.5, 1.2))
    return C.compressor(y, threshold_db=-18.0, ratio=2.0, attack=0.015, release=0.090,
                        knee_db=6.0, makeup_db=3.0)


_IR = {}


def get_ir(kind: str) -> np.ndarray:
    """Общие IR (как в music/engine/render.py: plate seed 71, hall seed 74)."""
    if kind not in _IR:
        if kind == "plate":
            _IR[kind] = C.make_ir(rt60=0.9, pre_delay=0.010, hpf_freq=200.0, lpf_freq=8000.0, seed=71)
        elif kind == "shh":
            _IR[kind] = C.make_ir(rt60=1.4, pre_delay=0.012, hpf_freq=250.0, lpf_freq=7000.0, seed=72)
        elif kind == "hall":
            _IR[kind] = C.make_ir(rt60=2.2, pre_delay=0.020, hpf_freq=300.0, lpf_freq=6000.0, seed=74)
    return _IR[kind]


def space(x: np.ndarray, kind: str, tail: float) -> np.ndarray:
    """Реверб + delay 1/4 по роли (03 §2: plate 0.9 wet 12% + delay 9%; 00 §4.3: шёпот 30% + 1/4)."""
    if kind == "lead":
        return reverb_tail(x, get_ir("plate"), 0.12, tail, BEAT, 0.09)
    if kind == "hook":
        return reverb_tail(x, get_ir("plate"), 0.12, tail, BEAT, 0.09)
    if kind == "crowd":
        return reverb_tail(x, get_ir("plate"), 0.10, tail, BEAT, 0.07)
    if kind == "whisper":
        return reverb_tail(x, get_ir("shh"), 0.30, tail, BEAT, 0.12)
    if kind == "outro":
        return reverb_tail(x, get_ir("plate"), 0.08, tail, BEAT, 0.06)
    if kind == "big":
        return reverb_tail(x, get_ir("plate"), 0.12, tail, BEAT, 0.08)
    if kind == "echo":
        return reverb_tail(x, get_ir("hall"), 0.55, tail, BEAT, 0.25)
    return x


# ----------------------------------------------------------------------------- калибровка по полосе 300–4000 Гц
def mid_active_db(x: np.ndarray) -> float:
    """Активный RMS полосы 300–4000 Гц (окно активности: |моно| > пик −30 дБ)."""
    y = C.stereo(x)
    m = y.mean(axis=1)
    pk = float(np.max(np.abs(m))) + 1e-12
    act = np.abs(m) > pk * C.db(-30.0)
    if int(act.sum()) < 64:
        act = np.ones(m.shape[0], dtype=bool)
    b = C.lpf(C.hpf(y, 300.0), 4000.0).mean(axis=1)
    return float(10.0 * np.log10(float(np.mean(b[act] ** 2)) + 1e-20))


def clamp_peak(x: np.ndarray, ceiling_db: float = -1.5) -> np.ndarray:
    pk = float(np.max(np.abs(x))) + 1e-12
    if C.to_db(pk) > ceiling_db:
        x = (x * np.float32(C.db(ceiling_db) / pk)).astype(np.float32)
    return x


def calibrate(x: np.ndarray, target_db: float, speech_sec: float | None = None,
              ceiling_db: float = -1.5) -> tuple[np.ndarray, float]:
    """Масштаб по активному mid-band RMS к target_db, но пик не выше ceiling_db (−1.5 dBFS).
    speech_sec — длина речи: mid-RMS меряется только по ней (хвост реверба не занижает уровень)."""
    if speech_sec is not None:
        n = min(len(x), int(round((speech_sec + 0.05) * SR)))
        cur = mid_active_db(x[:max(n, 64)])
    else:
        cur = mid_active_db(x)
    g = float(C.db(target_db - cur))
    pk = float(np.max(np.abs(x))) + 1e-12
    g_max = float(C.db(ceiling_db) / pk)
    g = min(g, g_max)
    return (x * np.float32(g)).astype(np.float32), float(cur + C.to_db(g))


# ----------------------------------------------------------------------------- синтез одного фрагмента
def espeak_text(t: str) -> str:
    """Текст для espeak: тире «—» → запятая (короткая пауза); в план-слоте пауза уже учтена окном."""
    s = t.replace("—", ",").replace("–", ",")
    while "  " in s:
        s = s.replace("  ", " ")
    s = s.replace(" ,", ",").replace(",  ", ", ").strip()
    # тире в начале/конце фрагмента (не должно быть) — просто убрать
    return s.strip(" ,")


def synth_fragment(text: str, rp: dict, slot: float, rate_mul: float = 1.0,
                   pitch_add: int = 0, rng_add: int = 0, rate_fixed: int | None = None):
    """Вернуть (clean, rate, raw_48k, dur_speech_s, timed_out)."""
    clean = espeak_text(text)
    target = max(0.18, min(0.93 * slot, slot - 0.03))
    if rate_fixed is None:
        rate, raw, _ = fit_rate(clean, rp["voice"], rp["pitch"] + pitch_add, rp["rng"] + rng_add,
                                target, cap=rp["cap"], tsar=rp.get("tsar", False))
    else:
        rate = int(max(90, min(360, round(rate_fixed * rate_mul))))
        raw = es_synth(rp["voice"], clean, rate, rp["pitch"] + pitch_add, rp["rng"] + rng_add)
    raw = trim_speech(raw)
    if rp.get("tsar", False):
        x = to_48k_tsar(raw)
    else:
        x = to_48k(raw)
    dur = speech_len(raw) * ((TSAR_UP / TSAR_DOWN) if rp.get("tsar", False) else 1.0)
    return clean, rate, x, dur, bool(dur > slot + 0.02)


def chain_and_space(x: np.ndarray, chain: str, tail: float) -> np.ndarray:
    if chain == "lead":
        return space(chain_lead(x, 90.0, -3.0), "lead", tail)
    if chain == "hook":
        return space(chain_lead(x, 140.0, -4.0), "hook", tail)
    if chain == "whisper":
        return space(chain_whisper(x), "whisper", tail)
    if chain == "tsar":
        return chain_tsar(x)
    if chain == "outro":
        return space(chain_lead(x, 90.0, -3.0), "outro", tail)
    if chain == "big":
        return space(chain_lead(x, 90.0, -3.0), "big", tail)
    if chain == "echo":
        return space(chain_echo(x), "echo", tail)
    raise ValueError(chain)


def process(bar: int, a: float, b: float, role: str, text: str):
    rp = ROLES[role]
    slot = (b - a) * SIX
    lead_clean, rate, raw, dur, over = synth_fragment(text, rp, slot)
    seg = chain_and_space(raw, rp["chain"], rp["tail"])
    seg, _ = calibrate(seg, rp["target"], speech_sec=dur)
    meta = dict(bar=bar, role=role, slot=slot, dur=dur, rate=rate, over=over, text=text, crowd=0, wdub=0)

    if rp.get("crowd"):
        # толпа: 3 дубля, тот же чейн, −6 дБ каждый, панорама/задержки по CROWD
        parts = [(seg, 0.0, 0.0)]
        for dpitch, rmul, pan, delay, dgain in CROWD:
            _, r2, raw2, dur2, _ = synth_fragment(text, rp, slot, rate_mul=rmul, pitch_add=dpitch,
                                                  rng_add=5, rate_fixed=rate)
            seg2 = space(chain_lead(raw2, 140.0, -4.0), "crowd", rp["tail"])
            seg2, _ = calibrate(seg2, rp["target"] + dgain, speech_sec=dur2)
            parts.append((seg2, pan, delay))
            meta["crowd"] += 1
        n = max(len(p[0]) + int(round(p[2] * SR)) for p in parts)
        mix = np.zeros((n, 2), dtype=np.float32)
        for s_, pan_, dl_ in parts:
            y = C.pan(s_, pan_) if pan_ != 0.0 else s_
            st = int(round(dl_ * SR))
            mix[st:st + len(y)] += y
        seg = clamp_peak(mix, -1.5)

    if rp.get("octave_whisper"):
        # шёпот-октава: тот же текст шёпотом, −8 дБ (лист-шит: «110–111 — лид + шёпот-октава»)
        wvoice = "ru+whisper"
        wraw = es_synth(wvoice, lead_clean, int(max(90, min(360, round(rate * 0.95)))), 20, 26)
        wraw = trim_speech(wraw)
        wseg = space(chain_whisper(to_48k(wraw)), "whisper", min(rp["tail"], 0.8))
        wseg, _ = calibrate(wseg, rp["target"] - 8.0)
        n = max(len(seg), len(wseg) + int(0.010 * SR))
        mix = np.zeros((n, 2), dtype=np.float32)
        mix[:len(seg)] += seg
        st = int(0.010 * SR)
        mix[st:st + len(wseg)] += wseg
        seg = clamp_peak(mix, -1.5)
        meta["wdub"] = 1

    return seg, meta


# ----------------------------------------------------------------------------- main
def main() -> int:
    only = os.environ.get("NEKRON_ONLY", "").strip()
    only_bars = {int(x) for x in only.split(",") if x.strip()} if only else None

    rows = sorted(PLAN, key=lambda r: (r[0], r[1]))
    if only_bars:
        rows = [r for r in rows if r[0] in only_bars]

    stem = np.zeros((N_OUT, 2), dtype=np.float32)
    report = []
    report.append("build_nekron_grid: espeak-ng (%s) → %s" % (sys.version.split()[0], OUT_DIR.name))
    report.append(f"BPM {BPM}, такт {BAR:.4f} с, 16-шаг {SIX:.5f} с; план: {len(rows)} фрагментов; стем {TOTAL_BARS} тактов = {TOTAL_BARS * BAR:.3f} с")
    report.append("")
    report.append(f"{'такт':>4} {'роль':16} {'шаг':>11} {'слот':>5} {'речь':>5} {'rate':>4} {'mid_dB':>7}  флаг  текст")
    counts = {}
    flagged = 0
    for (bar, a, b, role, text) in rows:
        seg, meta = process(bar, a, b, role, text)
        t0 = (bar - 1) * BAR + (a - 1.0) * SIX
        start = int(round(t0 * SR))
        if start >= N_OUT:
            continue
        C.mix_into(stem, seg, start, gain=1.0, pan_=0.0)
        db_now = mid_active_db(seg[: max(64, min(len(seg), int((meta["dur"] + 0.05) * SR)))])
        flag = "OVER" if meta["over"] else "ok"
        flagged += int(meta["over"])
        counts[role] = counts.get(role, 0) + 1
        extra = f" +толпа×{meta['crowd']}" if meta["crowd"] else ""
        extra += " +шёпот-дубль" if meta["wdub"] else ""
        report.append(f"{bar:4d} {role:16} {a:5.2f}→{b:5.2f} {meta['slot']:5.2f} {meta['dur']:5.2f} {meta['rate']:4d} "
                      f"{db_now:7.1f}  {flag:4}  «{text}»{extra}")
        print(f"[{bar:3d}] {role:15} rate {meta['rate']:3d}  речь {meta['dur']:.2f}/{meta['slot']:.2f} с  «{text}»{extra}")

    pk = float(np.max(np.abs(stem))) + 1e-12
    pk_db = float(C.to_db(pk))
    if pk_db > -1.5:
        g = C.db(-1.5) / pk
        stem *= np.float32(g)
        report.append("")
        report.append(f"пик стема {pk_db:.2f} dBFS > −1.5 → масштаб ×{g:.3f}")
        pk_db = -1.5

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    import soundfile as sf
    sf.write(str(OUT_DIR / "nekron_grid_stem.wav"), np.clip(stem, -1.0, 1.0), SR, subtype="PCM_16")
    report.append("")
    report.append("роли: " + ", ".join(f"{k}×{v}" for k, v in sorted(counts.items())))
    report.append(f"фрагментов: {len(rows)}; не влезает в слот: {flagged}; пик стема: {pk_db:.2f} dBFS")
    report.append("файл: nekron_grid_stem.wav (48 кГц, стерео, PCM16, 200.000 с)")
    (OUT_DIR / "report.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report[-3:]))
    print("→", OUT_DIR / "nekron_grid_stem.wav")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
