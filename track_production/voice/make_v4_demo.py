#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""make_v4_demo.py — демо «поющего» Некрона v4 (до полного стема).

Собирает три демо-файла в `music/preview/`:
    voice_v4_solo.mp3   — один голос (лид), без хоруса/толпы: слышно «как поёт»
    voice_v4_heavy.mp3  — полный вокал-чейн: лид + грудной дубль + толпа в хуке + plate
    voice_v4_mix.mp3    — «heavy» поверх минусовки (фрагмент 0:00–1:10 с duck по голосу) — контроль разборчивости

Запуск (из любого места):
    python track_production/voice/make_v4_demo.py
Нужно: piper-tts (+ ONNX-голос ru_RU-ruslan-medium), praat-parselmouth, numpy, scipy, soundfile.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
MUSIC = BASE.parent / "music"
sys.path.insert(0, str(MUSIC))

import nekron_sing as ns                      # noqa: E402
from engine import core as C                  # noqa: E402
from engine.mix_v2 import mid_active_db, fit_len, resample_to   # noqa: E402

PREVIEW = MUSIC / "preview"

# (роль, текст) — строки из плана v2; порядок = как звучат в демо
DEMO_LINES = [
    ("intro_whisper", "В начале была тишина."),
    ("verse", "Шестьдесят миллионов — ни вдоха."),
    ("verse", "Я не судья. Я — приговор. Без разговоров."),
    ("prehook", "Ты ещё дышишь?"),
    ("hook1", "Тишина — царя."),
    ("hook1", "Это не милость. Это — приговор."),
    ("hook1", "Живой металл —"),
    ("hook1", "Это не смерть. Это — возвращение."),
    ("bridge_whisper", "Ты называешь это тишиной."),
    ("tsar", "Царь — слушает."),
    ("outro", "Из плоти — в металл."),
    ("outro", "Из металла — в тишину."),
]


def _norm_to_mid(x: np.ndarray, target_mid: float) -> np.ndarray:
    cur = mid_active_db(x)
    return (x * np.float32(C.db(target_mid - cur))).astype(np.float32)


def main() -> int:
    t0 = time.time()
    PREVIEW.mkdir(parents=True, exist_ok=True)
    solo_parts, heavy_parts, marks = [], [], []
    t = 0.0
    print("Синтез демо-строк v4 (поющий Некрон)…")
    for i, (role, text) in enumerate(DEMO_LINES):
        ts = time.time()
        seg_h, meta = ns.process_v4(role, text, seed=100 + 13 * i)
        # сольный вариант: тот же текст, только лид без дублей/толпы
        if role == "tsar":
            seg_s = seg_h
        elif role in ("intro_whisper",):
            seg_s = seg_h
        elif role in ("bridge_whisper",):
            seg_h, meta = ns.process_v4(role, text, seed=100 + 13 * i)
            x, dur, met = ns.render_sung("ruslan", text, seed=100 + 13 * i + 2, formant=0.90, f0_med=95.0, base=44,
                                         vib_depth=0.22, humanize=0.010, nw=0.30)
            seg_s = ns.space_plate(C.stereo(ns.heavy_chain(ns.to48(x), drive=1.0, air=0.6, body=1.4)), wet=0.10, tail=0.35, dly_mix=0.03)
        elif role.startswith("hook"):
            seg_s = ns.build_line("ruslan", text, role=role, seed=100 + 13 * i, low_dub=False, crowd=False, dry=False)[0]
        elif role == "prehook":
            seg_s = seg_h
        else:
            seg_s = ns.build_line("ruslan", text, role=role, seed=100 + 13 * i, low_dub=False, crowd=False, dry=False,
                                  base=ns.ROLE_V4[role]["base"], formant=ns.ROLE_V4[role]["formant"])[0]
        seg_h = _norm_to_mid(seg_h, meta["lev"] + 12.0)      # подъём до «микса»: −20.5 → −8.5 mid и т. п.
        seg_s = _norm_to_mid(seg_s, meta["lev"] + 12.0)
        gap = np.zeros((int(0.42 * C.SR), 2), dtype=np.float32)
        solo_parts += [seg_s, gap]
        heavy_parts += [seg_h, gap]
        marks.append(dict(t=round(t, 2), role=role, text=text, dur=meta["dur"], lev=meta["lev"]))
        t += (len(seg_h) + len(gap)) / C.SR
        print(f"  [{i:2d}] {role:15s} {text[:38]:38s} {meta['dur']:4.1f} с  ({time.time() - ts:.1f} с синтез)")
    # «Разбуди…» в 115 (шёпот гостя — не трогаем; в демо не входит)

    def finish(parts, name):
        mix = np.concatenate(parts)
        pk = float(np.max(np.abs(mix))) + 1e-12
        mix = (mix * np.float32(0.89 / pk)).astype(np.float32)
        # мягкий лимитер до −1.0 dBFS
        mix = C.limiter(mix, ceiling_db=-1.0, lookahead=0.004, release=0.09)
        wav = PREVIEW / f"{name}.wav"
        mp3 = PREVIEW / f"{name}.mp3"
        sf.write(str(mp3), mix, C.SR, format="MP3", subtype="MPEG_LAYER_III")
        return mix, mp3

    solo, solo_mp3 = finish(solo_parts, "voice_v4_solo")
    heavy, heavy_mp3 = finish(heavy_parts, "voice_v4_heavy")

    # «heavy» поверх минусовки: первые 0:00–1:10 с (Intro + Verse1 до 25-го такта включительно ≈ 48.7 с)
    inst, sri = sf.read(str(MUSIC / "out" / "instrumental_v1.wav"), dtype="float32")
    n68 = int(round(70.0 * C.SR))
    inst_f = inst[:min(len(inst), n68)].copy()
    hv = fit_len(heavy, len(inst_f))
    hv = C.eq(hv, ("highpass", 60.0, 0.707))
    trig = np.abs(hv).max(axis=1)
    env = C.sidechain_env(trig, depth_db=-1.5, hold=0.05, release=0.20, smooth=0.02)
    inst_d = C.duck(inst_f, env)
    mix = inst_d + hv[:len(inst_d)]
    mix = C.soft_clip(mix, 1.05)
    pk = float(np.max(np.abs(mix))) + 1e-12
    if pk > C.db(-1.0):
        mix = (mix * np.float32(C.db(-1.0) / pk)).astype(np.float32)
    mix = C.limiter(mix, ceiling_db=-1.0, lookahead=0.004, release=0.09)
    mix_mp3 = PREVIEW / "voice_v4_mix.mp3"
    sf.write(str(mix_mp3), mix, C.SR, format="MP3", subtype="MPEG_LAYER_III")
    print(f"→ {solo_mp3} ({len(solo) / C.SR:.1f} с)")
    print(f"→ {heavy_mp3} ({len(heavy) / C.SR:.1f} с)")
    print(f"→ {mix_mp3} ({len(mix) / C.SR:.1f} с)")
    print(f"готово за {time.time() - t0:.1f} с")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
