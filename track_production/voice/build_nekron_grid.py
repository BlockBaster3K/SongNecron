#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build_nekron_grid.py (v2) — голоса НЕКРОНОВ («Хронист», «Царь», толпа-хук, шёпот) по сетке 138 BPM.

Чем: espeak-ng через python-обёртку `espeakng-loader` (ctypes), DSP — движок `music/engine/core.py`
(те же биквады/компрессор/свёрточный реверб/дилей, что у минусовки). Никаких внешних бинарей.

Что нового в v2 (после прослушивания микса v1 — «слишком быстро, неразборчиво, шёпота не понять»):
  1. ОДНА СТРОКА ЛИСТ-ШИТА = ОДИН ЦЕЛЫЙ ФРАГМЕНТ (69 строк вместо 113 обрывков). Строка не режется
     на куски: паузы внутри строки — управляемые <break>, а не «дырки» между обрывками.
  2. УМЕРЕННЫЙ ТЕМП: rate 75–240 вместо 300–450 (v1 «форсажил» espeak до 450, чтобы втиснуть обрывки).
     Единый rate на строку/блок: verse 225, verse_fast 240, хук-ядро 125 / развёртки 170,
     pre-hook 85, шёпот 70–105, бридж 105–170, Царь 220, аутро 100, эхо 75.
  3. ИНТОНАЦИЯ через SSML (espeak-ng, флаги espeakSSML|espeakCHARS_UTF8 = 0x11; теги работают и БЕЗ
     обёртки <speak>, что экономит ~0.12 с на строку):
       * контур фразы: первая клауза — выше (pitch="40"), финальное слово — ниже и чуть медленнее
         (pitch="13" rate="88%"); вопрос pre-hook — вверх (pitch="66");
       * ядро хука — «Тишина — царя.» / «Живой — металл.»: первая клауза высоко (pitch="54"),
         вторая — низко (pitch="10"), между ними длинная пауза <break 300ms>;
       * паузы: точка 35–45 мс, тире 55–70 мс (в шёпоте тире = 300–520 мс — «Потом … звёзды»),
         двоеточие 45–60 мс; никаких «пауз для красоты» — каждая учтена в бюджете строки.
     SSML-строки пишутся в report.txt — видно ровно то, что ушло в синтез.
  4. ШЁПОТ — ДВУХСЛОЙНЫЙ «сценический»: чистый `ru+whisper` (истинный шёпот, шум) + тихий звонкий
     слой `ru+m2` (pitch 12, rng 26) на том же rate и том же тексте, −9 дБ. Слои синхронны (±2–4 %),
     тихий тон даёт опору согласным — слова читаются, шёпот остаётся шёпотом.
     Меньше реверба: IR 1.2 с (было 1.4), wet 16–25 % (было 30 %), HPF 140 Гц (было 170), delay 7 %.
  5. РАСКЛАДКА «анкор на такт + мягкий ранний старт»: строка встаёт на сетку (такт = (N−1)·1.73913 с);
     если строка длиннее такта, она стартует чуть раньше якоря (early ≤ 0.35–0.55 с) и следующая
     подтягивается вперёд — без «перепрыгивания» через такты. Дрейфы ≤ ~0.3 с, секции не переполняются.
  6. Царь (такт 90) — по-прежнему `ru+m2` pitch 12 rng 26, −3 полутона (resample_poly 44/37), СУХО,
     но rate 220 (было 270): «Царь — слушает.» звучит ровно, в конце — тишина гейта 90-го такта.
  7. Прочее без изменений: цепи Хрониста/хука/Царя/эха, «толпа» хука (3 дубля), шёпот-октава в
     110–111, калибровка по активному mid-RMS 300–4000 Гц, хвосты реверба, пик стема ≤ −1.5 dBFS.
     Роль «Оклеветанный» (Break 37–40) — по 00 §4.4 по умолчанию ВЫКЛ.

Не входит: Отголосок (гость) — это `build_vocal_grid.py`; их сводит `music/engine/mix_v2.py`.

Запуск:
    python track_production/voice/build_nekron_grid.py               # весь план
    NEKRON_ONLY=1,29,90 python track_production/voice/build_nekron_grid.py  # только эти такты (тест)

Нужно: numpy, scipy, soundfile, espeakng-loader  (pip install espeakng-loader)
"""
from __future__ import annotations

import ctypes
import os
import re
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

# ----------------------------------------------------------------------------- план (69 строк)
# (такт, роль, rate, текст). Текст — строка лист-шита 02_lyric_sheet.md целиком (тире «—» сохранено:
# композер SSML превращает его в паузу <break>). rate — espeak-ng (units/s; 175 ≈ обычная речь):
#   verse 225 · verse_fast 240 · хук-ядро 125 / развёртки 170 · pre-hook 85 · шёпот 70–105 ·
#   бридж 105–170 · Царь 220 · аутро/биг 100 · эхо 75.
PLAN = [
    # --- INTRO (1–8): шёпот-Хронист, медленно, паузы «Потом … звёзды»
    (  1, "intro_whisper",   75, "В начале была тишина."),
    (  3, "intro_whisper",   75, "Потом — звёзды."),
    (  4, "intro_whisper",   75, "Потом — печь."),
    (  5, "intro_whisper",   75, "Потом — мы."),
    (  6, "intro_whisper",   75, "Шестьдесят миллионов лет."),
    (  7, "intro_whisper",   75, "Сон без снов."),
    (  8, "intro_whisper",   75, "Подъём."),
    # --- VERSE 1 (9–24): Хронист; блок A/B/D — verse 225, блок C (панч-блок) — verse_fast 240
    (  9, "verse",          225, "Шестьдесят миллионов — ни вдоха."),
    ( 10, "verse",          225, "Гробница спит. Проснулся. Здравствуй, эпоха."),
    ( 11, "verse",          225, "Не дышу — я помню, как дышали."),
    ( 12, "verse",          225, "Мы в печь — шагали. Там — замолчали."),
    ( 13, "verse",          225, "Звёздный обманщик сделал предложение:"),
    ( 14, "verse",          225, "Вечность — в обмен на полное подчинение."),
    ( 15, "verse",          225, "Нам обещали вечность — вышла пустота."),
    ( 16, "verse",          225, "А в теле — не душа, а немота."),
    ( 17, "verse_fast",     240, "Я не повышаю голос — поднимаю мёртвых."),
    ( 18, "verse_fast",     240, "Я не считаю трупы — я считаю поголовье."),
    ( 19, "verse_fast",     240, "А после приговора — тишина и безголовье."),
    ( 20, "verse_fast",     240, "И если ты из твёрдых — станешь из стёртых."),
    ( 21, "verse",          225, "Вы построили храм на моей могиле."),
    ( 22, "verse",          225, "Вы пели псалмы — вы меня разбудили."),
    ( 23, "verse",          225, "Я не веду с вами переговоров."),
    ( 24, "verse",          225, "Я не судья. Я — приговор. Без разговоров."),
    # --- PRE-HOOK (25–28): вопросы вверх, «Тише» — шёпот
    ( 25, "prehook",         85, "Ты ещё дышишь?"),
    ( 26, "prehook",         85, "Ты ещё дышишь?"),
    ( 27, "prehook_whisper", 70, "Тише."),
    ( 28, "prehook_whisper", 70, "Тише…"),
    # --- HOOK 1 (29–36): ядро 125 (высоко → низко, пауза 300 мс) / развёртки 170
    ( 29, "hook1",          125, "Тишина — царя."),
    ( 30, "hook1",          170, "Это не милость. Это — приговор."),
    ( 31, "hook1",          125, "Тишина — царя."),
    ( 32, "hook1",          170, "Это не пауза. Это — приговор."),
    ( 33, "hook1",          125, "Живой — металл."),
    ( 34, "hook1",          170, "Это не смерть. Это — возвращение."),
    ( 35, "hook1",          125, "Живой — металл."),
    ( 36, "hook1",          170, "Это не сон. Это — пробуждение."),
    # --- HOOK 2 (75–82): то же
    ( 75, "hook2",          125, "Тишина — царя."),
    ( 76, "hook2",          170, "Это не милость. Это — приговор."),
    ( 77, "hook2",          125, "Тишина — царя."),
    ( 78, "hook2",          170, "Это не пауза. Это — приговор."),
    ( 79, "hook2",          125, "Живой — металл."),
    ( 80, "hook2",          170, "Это не смерть. Это — возвращение."),
    ( 81, "hook2",          125, "Живой — металл."),
    ( 82, "hook2",          170, "Это не сон. Это — пробуждение."),
    # --- BRIDGE (83–90): шёпот; 83–86 медленно (105), 88–90 — 160–170, Царь — 220, сухо
    ( 83, "bridge_whisper", 105, "Шестьдесят миллионов"),
    ( 84, "bridge_whisper", 105, "я не спал. Я ждал."),
    ( 85, "bridge_whisper", 105, "Шестьдесят миллионов"),
    ( 86, "bridge_whisper", 105, "я не ждал. Я считал."),
    ( 88, "bridge_whisper", 160, "Ты называешь это тишиной."),
    ( 89, "bridge_whisper", 160, "Я называю это — царской тишиной."),
    ( 90, "bridge_whisper", 170, "Царь не говорит."),
    ( 90, "tsar",           220, "Царь — слушает."),
    # --- HOOK 3 (91–98): то же
    ( 91, "hook3",          125, "Тишина — царя."),
    ( 92, "hook3",          170, "Это не милость. Это — приговор."),
    ( 93, "hook3",          125, "Тишина — царя."),
    ( 94, "hook3",          170, "Это не пауза. Это — приговор."),
    ( 95, "hook3",          125, "Живой — металл."),
    ( 96, "hook3",          170, "Это не смерть. Это — возвращение."),
    ( 97, "hook3",          125, "Живой — металл."),
    ( 98, "hook3",          170, "Это не сон. Это — пробуждение."),
    # --- OUTRO (104–115): сухо, близко; эхо — 109 / 112–113
    (104, "outro",          100, "Мы не умерли."),
    (105, "outro",          100, "Мы переехали."),
    (106, "outro",          100, "Из плоти — в металл."),
    (107, "outro",          100, "Из металла — в тишину."),
    (108, "outro",          100, "В вашу тишину."),
    (109, "echo",            75, "В вашу тишину."),
    (110, "outro_big",      100, "Царь встал."),
    (111, "outro_big",      100, "Приговор исполнен."),
    (112, "echo",            75, "исполнен"),
    (113, "echo",            75, "исполнен"),
]
# порядок внутри такта (в 90-м сначала шёпот Хрониста, потом Царь)
_ORDER = {"bridge_whisper": 0, "tsar": 1}
PLAN.sort(key=lambda r: (r[0], _ORDER.get(r[1], 0)))

# --- границы секций (для клампа раннего старта и контроля переполнения)
SECTIONS = [
    ("Intro", 1, 9), ("Verse1", 9, 25), ("PreHook", 25, 29), ("Hook1", 29, 37),
    ("Hook2", 75, 83), ("Bridge", 83, 91), ("Hook3", 91, 99), ("Outro", 104, 116),
]

# ----------------------------------------------------------------------------- роли
# voice/pitch/range — espeak-ng (0..99). early — насколько строка может стартовать раньше якоря такта
# (если она длиннее такта), gap — минимальный зазор после предыдущей строки.
# target — целевой активный RMS полосы 300–4000 Гц, dBFS (после цепи); tail — хвост после речи.
# chain: lead — Хронист · hook — хук (+толпа) · whisper — шёпот (двухслойный) · tsar — Царь (сухо) ·
#        outro — аутро (сухо) · big — outro_big (+шёпот-октава) · echo — эхо (зал 2.2 с).
ROLES = {
    "intro_whisper":   dict(voice="ru+whisper", pitch=26, rng=30, early=0.30, gap=0.08, chain="whisper", target=-24.5, tail=1.0, wet=0.25),
    "verse":           dict(voice="ru+m2",      pitch=26, rng=45, early=0.35, gap=0.05, chain="lead",    target=-22.5, tail=0.8),
    "verse_fast":      dict(voice="ru+m2",      pitch=24, rng=45, early=0.35, gap=0.05, chain="lead",    target=-22.0, tail=0.7),
    "prehook":         dict(voice="ru+m2",      pitch=32, rng=55, early=0.20, gap=0.08, chain="lead",    target=-22.5, tail=0.8),
    "prehook_whisper": dict(voice="ru+whisper", pitch=28, rng=30, early=0.20, gap=0.08, chain="whisper", target=-25.5, tail=0.8, wet=0.20),
    "hook1":           dict(voice="ru+m2",      pitch=22, rng=55, early=0.35, gap=0.05, chain="hook",    target=-16.8, tail=0.6, crowd=True),
    "hook2":           dict(voice="ru+m2",      pitch=22, rng=55, early=0.35, gap=0.05, chain="hook",    target=-15.8, tail=0.6, crowd=True),
    "hook3":           dict(voice="ru+m2",      pitch=22, rng=55, early=0.35, gap=0.05, chain="hook",    target=-15.5, tail=0.6, crowd=True),
    "bridge_whisper":  dict(voice="ru+whisper", pitch=22, rng=30, early=0.35, gap=0.05, chain="whisper", target=-24.5, tail=0.6, wet=0.16),
    "tsar":            dict(voice="ru+m2",      pitch=12, rng=26, early=0.55, gap=0.05, chain="tsar",    target=-19.8, tail=0.06, tsar=True),
    "outro":           dict(voice="ru+m2",      pitch=24, rng=40, early=0.40, gap=0.06, chain="outro",   target=-20.2, tail=0.6),
    "outro_big":       dict(voice="ru+m2",      pitch=20, rng=50, early=0.40, gap=0.06, chain="big",     target=-18.6, tail=0.8, octave_whisper=True),
    "echo":            dict(voice="ru+m2",      pitch=24, rng=40, early=0.00, gap=0.06, chain="echo",    target=-26.5, tail=2.0),
}
# «толпа» в хуке: (Δpitch, ×rate, панорама, задержка с, Δуровня дБ) — 00_voice_model_research.md §4.5
CROWD = [
    (-6, 0.94, -0.25, 0.008, -6.0),
    (+5, 1.06, +0.25, 0.010, -6.0),
    (+9, 1.00, -0.08, 0.012, -7.0),
]

# ----------------------------------------------------------------------------- сценический SSML
# Профили пауз (мс) по ролям: period / colon / dash / ellipsis / comma.
# Это единственные паузы внутри строки: между словами espeak держит собственную микропаузу.
PAUSE = {
    "intro_whisper":   dict(period=160, colon=160, dash=520, ellipsis=300, comma=140),
    "prehook_whisper": dict(period=140, colon=140, dash=300, ellipsis=300, comma=120),
    "bridge_whisper":  dict(period=380, colon=150, dash=130, ellipsis=260, comma=110),
    "verse":           dict(period=45,  colon=60,  dash=70,  ellipsis=150, comma=55),
    "verse_fast":      dict(period=35,  colon=45,  dash=55,  ellipsis=140, comma=45),
    "prehook":         dict(period=70,  colon=80,  dash=110, ellipsis=150, comma=70),
    "hook1":           dict(period=55,  colon=70,  dash=300, ellipsis=150, comma=60),
    "hook2":           dict(period=55,  colon=70,  dash=300, ellipsis=150, comma=60),
    "hook3":           dict(period=55,  colon=70,  dash=300, ellipsis=150, comma=60),
    "tsar":            dict(period=90,  colon=90,  dash=140, ellipsis=150, comma=90),
    "outro":           dict(period=70,  colon=90,  dash=220, ellipsis=150, comma=80),
    "outro_big":       dict(period=80,  colon=90,  dash=140, ellipsis=150, comma=90),
    "echo":            dict(period=80,  colon=80,  dash=110, ellipsis=150, comma=80),
}
# Абсолютные питч-контуры (шкала espeak 0..99; базовый pitch роли ≈ 22–32):
#   hi — первая клауза (заход), lo — финальное слово (+ end_rate — его лёгкое замедление),
#   question — последнее слово вопроса (вверх), core_hi/core_lo — ядро хука «Тишина — царя».
CONTOUR = {
    "verse":      dict(hi="40", lo="13", end_rate="88%"),
    "verse_fast": dict(hi="42", lo="13", end_rate="90%"),
    "prehook":    dict(hi="52", lo="18", end_rate="88%", question="66"),
    "hook1":      dict(hi="50", lo="11", end_rate="86%", core_hi="54", core_lo="10"),
    "hook2":      dict(hi="50", lo="11", end_rate="86%", core_hi="54", core_lo="10"),
    "hook3":      dict(hi="50", lo="11", end_rate="86%", core_hi="54", core_lo="10"),
    "tsar":       dict(),
    "outro":      dict(hi="38", lo="14", end_rate="88%"),
    "outro_big":  dict(hi="42", lo="12", end_rate="86%"),
    "echo":       dict(hi="36", lo="15", end_rate="90%"),
    "intro_whisper":   dict(), "prehook_whisper": dict(), "bridge_whisper": dict(),
}
# ядро хука (H-A: «ядро → развёртка»): эти строки получают ядровый контур и длинную паузу
HOOK_CORE = {"Тишина — царя.", "Живой — металл."}
WHISPER_ROLES = {"intro_whisper", "prehook_whisper", "bridge_whisper"}


def _split_clauses(text: str):
    """→ [(clause, sep)]; sep ∈ '.', ':', '—', '…', '?', '!' или '' (последняя клауза)."""
    t = text.strip()
    out, cur, i = [], "", 0
    while i < len(t):
        ch = t[i]
        if ch in ".?!…:—–":
            sep = "—" if ch in "—–" else ch
            if ch == "." and i + 1 < len(t) and t[i + 1] == "…":
                sep = "…"
                i += 1
            cur = cur.strip()
            if cur:
                out.append((cur, sep))
            cur = ""
        else:
            cur += ch
        i += 1
    cur = cur.strip()
    if cur:
        out.append((cur, ""))
    return out


def _split_last_word(clause: str):
    m = re.search(r'^(.*?)([А-Яа-яЁёA-Za-z0-9-]+)([,.!?…:]*)$', clause)
    if not m:
        return clause, None, ""
    return m.group(1), m.group(2), m.group(3)


def _pause_for(P, sep):
    return {".": P["period"], ":": P["colon"], "—": P["dash"], "…": P["ellipsis"],
            "?": P["period"], "!": P["period"]}.get(sep, P["comma"])


def stage_ssml(text: str, role: str) -> str:
    """Строка лист-шита → строка SSML для espeak-ng (без обёртки <speak>: теги сами по себе работают).
    Шёпот и Царь — только паузы (без питч-контуров); голосовые роли — контур «заход высоко → финал низко»."""
    t = text.strip()
    if "<" in t:
        return t
    P = PAUSE.get(role, PAUSE["verse"])
    cls = _split_clauses(t)
    if len(cls) == 0:
        return t
    C = CONTOUR.get(role, {})
    whisper_like = (role in WHISPER_ROLES) or (role == "tsar") or (not C)
    out = []
    n = len(cls)
    is_q = cls[-1][1] == "?"
    for i, (c, sep) in enumerate(cls):
        last = (i == n - 1)
        body = c
        if not whisper_like and n == 1 and C and not (is_q and C.get("question")):
            # однокраузная строка: первое слово — заход (hi), последнее — финал (lo + end_rate)
            words = body.split()
            if len(words) >= 3:
                head, mid, tail_w = words[0], words[1:-1], words[-1]
                wl, w, tl = _split_last_word(tail_w)
                attrs = f'pitch="{C["lo"]}" rate="{C["end_rate"]}"'
                fin = (f'{wl}<prosody {attrs}>{w}</prosody>{tl}' if w else
                       f'<prosody {attrs}>{tail_w}</prosody>')
                out.append(f'<prosody pitch="{C["hi"]}">{head}</prosody> ' + " ".join(mid + [fin]))
                out.append(sep or "")
                continue
        if not whisper_like:
            if is_q and last and sep == "?" and C.get("question"):
                wl, w, tail = _split_last_word(body)
                body = (f'{wl}<prosody pitch="{C["question"]}">{w}</prosody>{tail}' if w else
                        f'<prosody pitch="{C["question"]}">{body}</prosody>')
            elif role.startswith("hook") and t in HOOK_CORE:
                if last:
                    wl, w, tail = _split_last_word(body)
                    attrs = f'pitch="{C["core_lo"]}" rate="{C["end_rate"]}"'
                    body = (f'{wl}<prosody {attrs}>{w}</prosody>{tail}' if w else
                            f'<prosody {attrs}>{body}</prosody>')
                else:
                    body = f'<prosody pitch="{C["core_hi"]}">{body}</prosody>'
            elif last and n > 1:
                wl, w, tail = _split_last_word(body)
                attrs = f'pitch="{C["lo"]}" rate="{C["end_rate"]}"'
                body = (f'{wl}<prosody {attrs}>{w}</prosody>{tail}' if w else
                        f'<prosody {attrs}>{body}</prosody>')
            elif i == 0 and n > 1 and C.get("hi"):
                body = f'<prosody pitch="{C["hi"]}">{body}</prosody>'
        out.append(body)
        if last:
            out.append(sep or "")
            continue
        out.append(f'<break time="{_pause_for(P, sep)}ms"/> ')
    s = "".join(out)
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"\s+([,.?!…:])", r"\1", s)
    return s


# ----------------------------------------------------------------------------- espeak-ng (ctypes)
_LIB = None
_CB = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_short), ctypes.c_int, ctypes.c_void_p)
_CB_REF = None
_ES_FLAGS_SSML = 0x11          # espeakSSML | espeakCHARS_UTF8 (0x10 | 0x01)
_ES_FLAGS_TEXT = 1             # espeakCHARS_UTF8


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
    """Синтез строки (UTF-8; если есть теги — SSML) → моно float32 @ 22050.
    Параметры espeak: 1=rate, 2=volume, 3=pitch, 4=range. SSML-флаги — когда в тексте есть '<'."""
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
    flags = _ES_FLAGS_SSML if "<" in text else _ES_FLAGS_TEXT
    lib.espeak_Synth(b, len(b), 0, 0, 0, flags, None, None)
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


def _norm_peak(x: np.ndarray, peak_db: float = -3.0) -> np.ndarray:
    x = C.stereo(x)
    p = float(np.max(np.abs(x))) + 1e-12
    return (x * np.float32(C.db(peak_db) / p)).astype(np.float32)


def _layer(whisper_raw: np.ndarray, m2_raw: np.ndarray, gain_db: float = -9.0) -> np.ndarray:
    """«Сценический шёпот»: чистый шёпот + тихий звонкий слой (тот же текст/rate, pitch 12 rng 26).
    Слои синхронны (±2–4 %), тихий тон даёт опору согласным — шёпот читается, оставаясь шёпотом."""
    a = whisper_raw / (float(np.max(np.abs(whisper_raw))) + 1e-12)
    b = m2_raw / (float(np.max(np.abs(m2_raw))) + 1e-12)
    n = max(len(a), len(b))
    y = np.zeros(n, dtype=np.float32)
    y[:len(a)] += a
    y[:len(b)] += b * np.float32(C.db(gain_db))
    return y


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


def chain_lead(x: np.ndarray, hpf: float = 90.0, deess: float = -3.0) -> np.ndarray:
    """Хронист: HPF · notch · EQ · де-эсс · комп 3:1 · сатурация · де-эсс #2 · паралл. комп 8:1."""
    y = _norm_peak(x, -3.0)
    y = C.eq(y,
             ("highpass", hpf, 0.707),
             ("notch", 220.0, 3.0),
             ("lowshelf", 150.0, 2.0, 0.7),
             ("peak", 400.0, -2.0, 2.0),
             ("peak", 2500.0, 2.0, 1.2),
             ("peak", 6500.0, deess, 1.5))
    y = C.compressor(y, threshold_db=-16.0, ratio=3.0, attack=0.010, release=0.060,
                     knee_db=6.0, makeup_db=3.0)
    y = C.soft_clip(y, 1.15)
    y = C.eq(y, ("peak", 6500.0, -2.0, 1.5))
    par = C.compressor(y, threshold_db=-24.0, ratio=8.0, attack=0.005, release=0.080, makeup_db=2.0)
    return (y + par * np.float32(C.db(-12.0))).astype(np.float32)


def chain_whisper(x: np.ndarray) -> np.ndarray:
    """Шёпот (двухслойный): HPF 140 · presence 3k +2.5 · де-эсс · комп 2.5:1."""
    y = _norm_peak(x, -3.0)
    y = C.eq(y, ("highpass", 140.0, 0.707), ("peak", 3000.0, 2.5, 1.2), ("peak", 6500.0, -2.0, 1.5))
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
    """Общие IR: plate 0.9 с (seed 71), шёпот-зал 1.2 с (seed 72, HPF 140), hall 2.2 с (seed 74)."""
    if kind not in _IR:
        if kind == "plate":
            _IR[kind] = C.make_ir(rt60=0.9, pre_delay=0.010, hpf_freq=200.0, lpf_freq=8000.0, seed=71)
        elif kind == "shh":
            _IR[kind] = C.make_ir(rt60=1.2, pre_delay=0.012, hpf_freq=140.0, lpf_freq=7000.0, seed=72)
        elif kind == "hall":
            _IR[kind] = C.make_ir(rt60=2.2, pre_delay=0.020, hpf_freq=300.0, lpf_freq=6000.0, seed=74)
    return _IR[kind]


def space(x: np.ndarray, kind: str, tail: float, wet: float | None = None) -> np.ndarray:
    """Реверб + delay по роли. Шёпот: wet 16–25 % (роль), delay 7 %; Хронист: plate wet 12 % + delay 9 %."""
    if kind == "lead":
        return reverb_tail(x, get_ir("plate"), 0.12, tail, BEAT, 0.09)
    if kind == "hook":
        return reverb_tail(x, get_ir("plate"), 0.12, tail, BEAT, 0.09)
    if kind == "crowd":
        return reverb_tail(x, get_ir("plate"), 0.10, tail, BEAT, 0.07)
    if kind == "whisper":
        return reverb_tail(x, get_ir("shh"), 0.22 if wet is None else wet, tail, BEAT, 0.07)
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
    """Чистый текст для шёпот-дубля (без SSML): тире → запятая."""
    s = t.replace("—", ",").replace("–", ",")
    while "  " in s:
        s = s.replace("  ", " ")
    s = s.replace(" ,", ",").strip()
    return s.strip(" ,")


def synth_line(role: str, rate: int, text: str) -> dict:
    """Синтез одной строки: SSML-композер → espeak (48 кГц) → для шёпота двухслойка.
    Возвращает dict(x48 — речь без хвостов, dur — длительность речи в секундах, opts, ssml)."""
    rp = ROLES[role]
    ssml = stage_ssml(text, role)
    raw = trim_speech(es_synth(rp["voice"], ssml, rate, rp["pitch"], rp["rng"]))
    k = (TSAR_UP / TSAR_DOWN) if rp.get("tsar") else 1.0
    dur = speech_len(raw) * k
    if role in WHISPER_ROLES:
        # двухслойный «сценический» шёпот: whisper + тихий m2 (−9 дБ), тот же SSML и rate
        raw_m = trim_speech(es_synth("ru+m2", ssml, rate, 12, 26))
        raw = _layer(raw, raw_m, -9.0)
        dur = speech_len(raw)
    opts = dict(rate=rate, plain=espeak_text(text))
    if rp.get("tsar"):
        x = to_48k_tsar(raw)
    else:
        x = to_48k(raw)
    return dict(x48=x, dur=dur, opts=opts, ssml=ssml)


def chain_and_space(x: np.ndarray, role: str) -> np.ndarray:
    rp = ROLES[role]
    chain, tail = rp["chain"], rp["tail"]
    if chain == "lead":
        return space(chain_lead(x, 90.0, -3.0), "lead", tail)
    if chain == "hook":
        return space(chain_lead(x, 140.0, -4.0), "hook", tail)
    if chain == "whisper":
        return space(chain_whisper(x), "whisper", tail, wet=rp.get("wet"))
    if chain == "tsar":
        return chain_tsar(x)
    if chain == "outro":
        return space(chain_lead(x, 90.0, -3.0), "outro", tail)
    if chain == "big":
        return space(chain_lead(x, 90.0, -3.0), "big", tail)
    if chain == "echo":
        return space(chain_echo(x), "echo", tail)
    raise ValueError(chain)


def process(role: str, rate: int, text: str):
    """Полный чейн строки: синтез → цепь → пространство → калибровка (+толпа/шёпот-октава)."""
    rp = ROLES[role]
    sy = synth_line(role, rate, text)
    seg = chain_and_space(sy["x48"], role)
    seg, _ = calibrate(seg, rp["target"], speech_sec=sy["dur"])
    meta = dict(role=role, rate=rate, dur=sy["dur"], ssml=sy["ssml"], crowd=0, wdub=0)

    if rp.get("crowd"):
        # толпа: 3 дубля (Δpitch, ×rate, панорама, задержка, Δуровня), тот же SSML; −6 дБ каждый
        parts = [(seg, 0.0, 0.0)]
        for dpitch, rmul, pan, delay, dgain in CROWD:
            r2 = int(round(rate * rmul))
            raw2 = trim_speech(es_synth(rp["voice"], sy["ssml"], r2, rp["pitch"] + dpitch, rp["rng"] + 5))
            seg2 = space(chain_lead(to_48k(raw2), 140.0, -4.0), "crowd", rp["tail"])
            seg2, _ = calibrate(seg2, rp["target"] + dgain, speech_sec=speech_len(raw2))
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
        # шёпот-октава: тот же текст шёпотом на том же rate, −8 дБ (лист-шит: «110–111 — лид + шёпот-октава»)
        wraw = trim_speech(es_synth("ru+whisper", sy["opts"]["plain"], rate, 20, 26))
        wseg = space(chain_whisper(to_48k(wraw)), "whisper", min(rp["tail"], 0.8), wet=0.18)
        wseg, _ = calibrate(wseg, rp["target"] - 8.0)
        n = max(len(seg), len(wseg) + int(0.010 * SR))
        mix = np.zeros((n, 2), dtype=np.float32)
        mix[:len(seg)] += seg
        st = int(0.010 * SR)
        mix[st:st + len(wseg)] += wseg
        seg = clamp_peak(mix, -1.5)
        meta["wdub"] = 1

    return seg, meta


# ----------------------------------------------------------------------------- раскладка по сетке
def layout(entries: list[dict]) -> list[dict]:
    """«Анкор на такт + мягкий ранний старт»: строка встаёт на якорь (такт−1)·BAR; если она длиннее
    такта, стартует раньше (≤ early роли, но не раньше начала секции) — следующая подтягивается вперёд."""
    out = []
    prev_end = None
    for e in entries:
        rp = ROLES[e["role"]]
        anchor = (e["bar"] - 1) * BAR
        sec_start = e["sec_start"]
        early = min(rp["early"], max(0.0, e["dur"] - BAR + 0.03))
        st = anchor - early
        if prev_end is not None:
            st = max(st, prev_end + rp["gap"])
        if e["bar"] == e["sec_b0"]:
            st = max(st, sec_start)                     # первая строка секции — ровно в её начале
        else:
            st = max(st, sec_start)
        e2 = dict(e)
        e2.update(anchor=anchor, start=st, drift=st - anchor, end=st + e["dur"])
        out.append(e2)
        prev_end = st + e["dur"]
    return out


# ----------------------------------------------------------------------------- main
def main() -> int:
    only = os.environ.get("NEKRON_ONLY", "").strip()
    only_bars = {int(x) for x in only.split(",") if x.strip()} if only else None

    # 1) синтез всех строк плана (длительности нужны для раскладки)
    entries = []
    for bar, role, rate, text in PLAN:
        sy = synth_line(role, rate, text)
        entries.append(dict(bar=bar, role=role, rate=rate, text=text, dur=sy["dur"], ssml=sy["ssml"]))

    # 2) раскладка по секциям
    for name, b0, b1 in SECTIONS:
        sec_start, sec_end = (b0 - 1) * BAR, (b1 - 1) * BAR
        rows = [e for e in entries if b0 <= e["bar"] < b1]
        for e in rows:
            e.update(sec_name=name, sec_b0=b0, sec_b1=b1, sec_start=sec_start,
                     sec_end=sec_end, sec_len=sec_end - sec_start)
    entries = layout(entries)
    # контроль: (а) не вылезает ли строка за границу секции в следующую (реальное наложение),
    #          (б) не наезжает ли на следующую строку, (в) не «дрейфует» ли дальше 0.35 с.
    for i, e in enumerate(entries):
        e["over"] = bool(e["end"] > e["sec_end"] + 1e-6)
        nxt = entries[i + 1] if i + 1 < len(entries) else None
        e["hit_next"] = bool(nxt is not None and e["end"] > nxt["start"] - 0.02)
        e["late"] = bool(abs(e["drift"]) > 0.35 + 1e-6)

    if only_bars:
        entries_out = [e for e in entries if e["bar"] in only_bars]
    else:
        entries_out = entries

    # 3) голосовые цепи + укладка в стем
    stem = np.zeros((N_OUT, 2), dtype=np.float32)
    report = []
    report.append("build_nekron_grid v2: espeak-ng (%s) → %s" % (sys.version.split()[0], OUT_DIR.name))
    report.append(f"BPM {BPM}, такт {BAR:.4f} с, 16-шаг {SIX:.5f} с; строк плана: {len(PLAN)}; стем {TOTAL_BARS} тактов = {TOTAL_BARS * BAR:.3f} с")
    report.append("v2: целые строки лист-шита · сценический SSML (абс. питч + <break>) · rate 70–240 · шёпот = whisper + m2 −9 дБ")
    report.append("")
    report.append(f"{'такт':>4} {'роль':16} {'шаг':>11} {'rate':>4} {'речь':>5} {'сдвиг':>6} {'mid_dB':>7}  флаг  текст")
    counts = {}
    flagged = 0
    for e in entries_out:
        seg, meta = process(e["role"], e["rate"], e["text"])
        start = int(round(e["start"] * SR))
        if start >= N_OUT:
            continue
        C.mix_into(stem, seg, start, gain=1.0, pan_=0.0)
        db_now = mid_active_db(seg[: max(64, min(len(seg), int((meta["dur"] + 0.05) * SR)))])

        step0 = 1.0 + (e["start"] - (e["bar"] - 1) * BAR) / SIX
        step1 = 1.0 + (e["end"] - (e["bar"] - 1) * BAR) / SIX
        flag = "OVER" if e["over"] else ("HIT" if e["hit_next"] else ("LATE" if e["late"] else "ok"))
        flagged += int(e["over"] or e["hit_next"] or e["late"])
        counts[e["role"]] = counts.get(e["role"], 0) + 1
        extra = f" +толпа×{meta['crowd']}" if meta["crowd"] else ""
        extra += " +шёпот-дубль" if meta["wdub"] else ""
        report.append(f"{e['bar']:4d} {e['role']:16} {step0:5.2f}→{step1:5.2f} {meta['rate']:4d} {meta['dur']:5.2f} "
                      f"{e['drift']:+6.2f} {db_now:7.1f}  {flag:4}  «{e['text']}»{extra}")
        report.append(f"      SSML: {meta['ssml']}")
        print(f"[{e['bar']:3d}] {e['role']:15} rate {meta['rate']:3d}  речь {meta['dur']:.2f}  сдвиг {e['drift']:+.2f} с  «{e['text']}»{extra}")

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
    max_drift = max((e["drift"] for e in entries_out), default=0.0)
    min_drift = min((e["drift"] for e in entries_out), default=0.0)
    report.append(f"строк: {len(entries_out)} из {len(PLAN)}; замечаний (OVER/HIT/LATE): {flagged}; "
                  f"сдвиг от якоря {min_drift:+.2f}…{max_drift:+.2f} с; пик стема: {pk_db:.2f} dBFS")
    if only_bars:
        report.append(f"NEKRON_ONLY={only} — записаны только эти такты")
    report.append("файл: nekron_grid_stem.wav (48 кГц, стерео, PCM16, 200.000 с)")
    (OUT_DIR / "report.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report[-4:]))
    print("→", OUT_DIR / "nekron_grid_stem.wav")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
