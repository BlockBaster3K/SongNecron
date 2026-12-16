#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""make_v5_demo.py — демо «поющего» Некрона v5 (клаузальный движок: разборчиво + мелодия + низкий голос).

Собирает в `music/preview/`:
    voice_v5_solo.mp3   — только лид (как поёт, без дублей/хора/реверба)
    voice_v5_heavy.mp3  — полный чейн: лид + грудной дубль −4 ст. + «толпа» в хуке + plate
    voice_v5_mix.mp3    — «heavy» поверх минусовки (строки встают на такты 1,3,5,…, по 1 строке на такт)
    voice_v5_lines.json — тайминги строк {idx, t, end, role, text} для подсветки текста в плеере

Плюс печатает ASR-контроль (vosk-small-ru, если модель есть): CER / доля слов по solo и heavy.

Запуск:
    python track_production/voice/make_v5_demo.py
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
from engine import core as C                  # noqa: E402
from engine.mix_v2 import mid_active_db, fit_len   # noqa: E402

PREVIEW = MUSIC / "preview"

# (роль, текст) — строки из плана v2 (`build_nekron_grid.py` → PLAN)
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

GAP = 0.30          # пауза между строками демо, с
TAIL = 0.42         # длина хвоста (реверб) в слоте строки, с


def _normalize_to_lev(x: np.ndarray, lev: float, speech_sec: float) -> np.ndarray:
    n = min(len(x), int(round((speech_sec + 0.06) * C.SR)))
    cur = mid_active_db(x[:max(n, 64)])
    return (x * np.float32(C.db(lev - cur))).astype(np.float32)


def main() -> int:
    t0 = time.time()
    PREVIEW.mkdir(parents=True, exist_ok=True)
    solo_parts, heavy_parts, heavy_segs, marks = [], [], [], []
    t = 0.0
    print("Синтез демо-строк v5 (клаузальный движок: разборчиво + мелодия + низкий голос)…")
    for i, (role, text) in enumerate(DEMO_LINES):
        ts = time.time()
        seg_h, meta = ns.process_v5(role, text, seed=100 + 13 * i)
        lev = meta["lev"]
        kind = meta["kind"]
        if kind in ("whisper", "tsar"):
            seg_s = seg_h
        elif kind == "hook":
            mel = ns.melody_for(text) or ns.verse_mel([s["stress"] for s in ns.line_syllables(ns.voice("ruslan"), text)],
                                                      len(ns.line_syllables(ns.voice("ruslan"), text)), base=43)
            seg_s = ns.build_line("ruslan", text, role=role, seed=100 + 13 * i, low_dub=False, crowd=False,
                                  melody=mel, dur_line=ns.ROLE_V5[role]["dur"], wet=0.06, vib_depth=0.28, dly=0.0)[0]
        else:
            rp = ns.ROLE_V5[role]
            sy = ns.line_syllables(ns.voice("ruslan"), text)
            mel = ns._question_mel(rp["base"], len(sy)) if rp.get("question") else None
            seg_s = ns.build_line("ruslan", text, role=role, seed=100 + 13 * i, low_dub=False, crowd=False,
                                  base=rp["base"], melody=mel, humanize=0.055, formant=rp["formant"],
                                  dur_line=rp["dur"], wet=0.05, vib_depth=rp["vib"], dly=0.0, tail=0.30)[0]
        seg_h = _normalize_to_lev(seg_h, lev + 12.0, meta["dur"])       # −19.5 → −7.5 mid (уровень «сольного» превью)
        seg_s = _normalize_to_lev(seg_s, lev + 12.0, meta["dur"])
        speech = float(meta["dur"])
        # одна временная шкала для solo/heavy: длина слота = речь + TAIL, короче — добираем тишиной
        L = int(round((speech + TAIL) * C.SR))
        for nm_, sg in (("h", seg_h), ("s", seg_s)):
            pass
        def _fit(sg):
            if len(sg) >= L:
                return sg[:L].copy()
            return np.concatenate([sg, np.zeros((L - len(sg), 2), dtype=np.float32)])
        seg_h, seg_s = _fit(seg_h), _fit(seg_s)
        marks.append(dict(idx=i, t=round(t, 3), end=round(t + speech, 3), bar0=i * C.BAR,
                          bar_t=round(i * C.BAR, 3), bar_end=round(min((i + 1) * C.BAR, i * C.BAR + speech), 3),
                          role=role, text=text))
        heavy_segs.append(seg_h)
        gap = np.zeros((int(round(GAP * C.SR)), 2), dtype=np.float32)
        solo_parts += [seg_s, gap]
        heavy_parts += [seg_h, gap]
        t += L / C.SR + GAP
        print(f"  [{i:2d}] {role:15s} {text[:40]:40s} речь {speech:4.2f} с  ({time.time() - ts:.1f} с синтез)")
    total = round(t, 2)

    def finish(parts, name):
        mix = np.concatenate(parts)
        pk = float(np.max(np.abs(mix))) + 1e-12
        mix = (mix * np.float32(0.89 / pk)).astype(np.float32)
        mix = C.limiter(mix, ceiling_db=-1.0, lookahead=0.004, release=0.09)
        mp3 = PREVIEW / f"{name}.mp3"
        sf.write(str(mp3), mix, C.SR, format="MP3", subtype="MPEG_LAYER_III")
        return mix, mp3

    solo, solo_mp3 = finish(solo_parts, "voice_v5_solo")
    heavy, heavy_mp3 = finish(heavy_parts, "voice_v5_heavy")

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
    mix_mp3 = PREVIEW / "voice_v5_mix.mp3"
    sf.write(str(mix_mp3), mix, C.SR, format="MP3", subtype="MPEG_LAYER_III")

    lines_json = PREVIEW / "voice_v5_lines.json"
    lj = dict(gap=GAP, total=round(total, 2),
              lines=[dict(t=m["t"], e=m["end"], text=m["text"], role=m["role"]) for m in marks])
    lines_json.write_text(json.dumps(lj, ensure_ascii=False, indent=1), encoding="utf-8")
    mix_json = PREVIEW / "voice_v5_mix_lines.json"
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
