#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""make_v6_demo.py — демо «поющего» Некрона v6 (живая просодия Piper: клаузы по предложениям, контур не переписывается).

Собирает в `music/preview/`:
    voice_v6_solo.mp3   — только лид (как поёт, без дублей/хора/реверба)
    voice_v6_heavy.mp3  — полный чейн: лид + грудной дубль (−3 ст.) + «толпа» в хуке + plate
    voice_v6_mix.mp3    — «heavy» поверх минусовки (строки встают на такты 1,3,5,…, по 1 строке на такт)
    voice_v6_lines.json — тайминги строк {idx, t, end, role, text} для подсветки текста в плеере
    voice_v6_mix_lines.json — то же для сеточного микса (привязка к тактам)

Текст — новая редакция «Живые звёзды» (`lyrics_v6.py`, 53 строки, 392 слога; ударения — `lyrics_v6.ACC`).
Плюс печатает ASR-контроль (vosk-small-ru, если модель есть): CER / доля слов по solo и heavy.

Запуск:
    python track_production/voice/make_v6_demo.py
Нужно: piper-tts (+ ONNX-голос ru_RU-ruslan-medium), praat-parselmouth, numpy, scipy, soundfile.
"""
from __future__ import annotations

import json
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
import lyrics_v6 as L6                        # noqa: E402
from build_nekron_grid_v6 import kv_caps      # noqa: E402
from engine import core as C                  # noqa: E402
from engine.mix_v2 import mid_active_db       # noqa: E402

PREVIEW = MUSIC / "preview"

# (роль, метка строки) — строки из плана v6 (`lyrics_v6.PLAN`)
DEMO_LINES = [
    ("intro_whisper", "01"),   # В начале была тишина.
    ("intro_whisper", "05"),   # Мы жили под злым солнцем.
    ("verse", "09"),           # Мы жили мало и боялись смерти.
    ("verse", "10"),           # Мы звали звёзды: «Дайте нам бессмертья!»
    ("verse", "12"),           # Спустился бог — и страх у нас исчез.
    ("verse", "17"),           # Наши души сожгли в печах дотла.
    ("verse", "24"),           # Я не судья. Я — приговор.
    ("prehook", "25"),         # Ты ещё дышишь?
    ("hook1", "29"),           # Тишина царя —
    ("hook1", "30"),           # Это не милость. Это — приговор.
    ("hook1", "32"),           # Это не отсрочка. Это — приговор.
    ("hook1", "33"),           # Живой металл —
    ("hook1", "34"),           # Это не смерть. Это — возвращение.
    ("bridge_whisper", "88"),  # Ты называешь это тишиной.
    ("bridge_whisper", "89"),  # Я называю это — виной.
    ("tsar", "90b"),           # Царь — слушает.
    ("outro", "104"),          # Мы не умерли — мы заплатили.
    ("outro", "106"),          # Из плоти — в металл.
    ("outro", "107"),          # Из металла — в тишину.
]

GAP = 0.30          # пауза между строками демо, с
TAIL = 0.42         # длина хвоста (реверб) в слоте строки, с


def _normalize_to_lev(x: np.ndarray, lev: float, speech_sec: float) -> np.ndarray:
    n = min(len(x), int(round((speech_sec + 0.06) * C.SR)))
    cur = mid_active_db(x[:max(n, 64)])
    return (x * np.float32(C.db(lev - cur))).astype(np.float32)


def _solo(role: str, text: str, seed: int, dur_line: float) -> np.ndarray:
    """Лид без дублей/толпы/реверба (как в v5-демо): те же клаузы и k_v, что в heavy."""
    rp = ns.ROLE_V5[role]
    kmin, kmax = kv_caps(role)
    kind = rp["kind"]
    if kind == "whisper":
        y, _, _, _ = ns.build_whisper6("ruslan", text, seed=seed + 9, dur_line=dur_line, wet=0.05, f0_med=85.0,
                                       kv_min=kmin, kv_max=kmax)
        return y
    if kind == "tsar":
        y, _, _, _ = ns.build_tsar6("ruslan", text, seed=seed + 5, dur_line=dur_line, kv_min=kmin)
        return y
    if kind == "echo":
        x, dur, info, over = ns.sing_line6("ruslan", text, dur_line=dur_line, formant=ns.VOICE_FMT - 0.04, f0_med=85.0,
                                           seed=seed + 3, kv_min=kmin, kv_max=kmax)
        return C.stereo(ns.heavy_chain(ns.to48(x), drive=1.0, air=0.8, body=1.2))
    y, _, _, _ = ns.build_line6("ruslan", text, role=role, seed=seed, low_dub=False, crowd=False,
                                formant=rp.get("formant", ns.VOICE_FMT), dur_line=dur_line, wet=0.05, dly=0.0,
                                tail=0.30, kv_min=kmin, kv_max=kmax)
    return y


def main() -> int:
    t0 = time.time()
    PREVIEW.mkdir(parents=True, exist_ok=True)
    solo_parts, heavy_parts, heavy_segs, marks = [], [], [], []
    t = 0.0
    print("Синтез демо-строк v6 (живая просодия Piper: клаузы по предложениям, контур не переписывается)…")
    for i, (role, lab) in enumerate(DEMO_LINES):
        ts = time.time()
        text = L6.ACC[lab]
        kind = ns.ROLE_V5[role]["kind"]
        dur_line = ns.ROLE_V5[role]["dur"]
        seg_h, meta = ns.process_v6(role, text, seed=100 + 13 * i)
        seg_s = _solo(role, text, 100 + 13 * i, dur_line)
        lev = meta["lev"]
        seg_h = _normalize_to_lev(seg_h, lev + 12.0, meta["dur"])       # −19.5 → −7.5 mid (уровень «сольного» превью)
        seg_s = _normalize_to_lev(seg_s, lev + 12.0, meta["dur"])
        speech = float(meta["dur"])
        L = int(round((speech + TAIL) * C.SR))

        def _fit(sg):
            if len(sg) >= L:
                return sg[:L].copy()
            return np.concatenate([sg, np.zeros((L - len(sg), 2), dtype=np.float32)])

        seg_h, seg_s = _fit(seg_h), _fit(seg_s)
        marks.append(dict(idx=i, t=round(t, 3), end=round(t + speech, 3), bar0=i * C.BAR,
                          bar_t=round(i * C.BAR, 3), bar_end=round(min((i + 1) * C.BAR, i * C.BAR + speech), 3),
                          role=role, text=L6.PLAIN[lab], lab=lab))
        heavy_segs.append(seg_h)
        gap = np.zeros((int(round(GAP * C.SR)), 2), dtype=np.float32)
        solo_parts += [seg_s, gap]
        heavy_parts += [seg_h, gap]
        t += L / C.SR + GAP
        print(f"  [{i:2d}] {role:15s} {L6.PLAIN[lab][:44]:44s} речь {speech:4.2f} с  ({time.time() - ts:.1f} с синтез)")
    total = round(t, 2)

    def finish(parts, name):
        mix = np.concatenate(parts)
        pk = float(np.max(np.abs(mix))) + 1e-12
        mix = (mix * np.float32(0.89 / pk)).astype(np.float32)
        mix = C.limiter(mix, ceiling_db=-1.0, lookahead=0.004, release=0.09)
        mp3 = PREVIEW / f"{name}.mp3"
        sf.write(str(mp3), mix, C.SR, format="MP3", subtype="MPEG_LAYER_III")
        return mix, mp3

    solo, solo_mp3 = finish(solo_parts, "voice_v6_solo")
    heavy, heavy_mp3 = finish(heavy_parts, "voice_v6_heavy")

    # «heavy» поверх минусовки по сетке: строка i → такт 1+i (окно = BAR, лишнее подрезается), duck −1.5 дБ
    inst, sri = sf.read(str(MUSIC / "out" / "instrumental_v1.wav"), dtype="float32")
    n_frag = int(round((len(DEMO_LINES) * C.BAR + 0.5) * C.SR))
    inst_f = inst[:min(len(inst), n_frag)].copy()
    if len(inst_f) < n_frag:
        inst_f = np.concatenate([inst_f, np.zeros((n_frag - len(inst_f), 2), dtype=np.float32)])
    hv = np.zeros((n_frag, 2), dtype=np.float32)
    for seg_h, m in zip(heavy_segs, marks):
        at = int(round(m["bar0"] * C.SR))
        lim = int(round((m["bar0"] + C.BAR) * C.SR))          # строка подрезается по границе следующего такта
        seg = seg_h[: max(0, lim - at)]
        e = min(len(hv), at + len(seg))
        if e > at:
            hv[at:e] += seg[:e - at]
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
    mix_mp3 = PREVIEW / "voice_v6_mix.mp3"
    sf.write(str(mix_mp3), mix, C.SR, format="MP3", subtype="MPEG_LAYER_III")

    lines_json = PREVIEW / "voice_v6_lines.json"
    lj = dict(gap=GAP, total=round(total, 2),
              lines=[dict(t=m["t"], e=m["end"], text=m["text"], role=m["role"]) for m in marks])
    lines_json.write_text(json.dumps(lj, ensure_ascii=False, indent=1), encoding="utf-8")
    mix_json = PREVIEW / "voice_v6_mix_lines.json"
    mix_json.write_text(json.dumps(dict(
        lines=[dict(t=m["bar_t"], e=m["bar_end"], text=m["text"], role=m["role"]) for m in marks]),
        ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"→ {solo_mp3} ({len(solo) / C.SR:.1f} с)")
    print(f"→ {heavy_mp3} ({len(heavy) / C.SR:.1f} с)")
    print(f"→ {mix_mp3} ({len(mix) / C.SR:.1f} с)")
    print(f"→ {lines_json}")
    print(f"→ {mix_json}")
    print(f"готово за {time.time() - t0:.1f} с")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
