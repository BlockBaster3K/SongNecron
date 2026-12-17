#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build_hook3_octave.py — **октавный дубль голоса на «пробуждении»** (такты 97–98, финальный хук v8).

Зачем: в миксе v8 финальный хук перестроен (см. `music/10 §5`, идея B): в 97–98 барабаны и 808 сняты,
остаются голос, смычок и хор. Это самый «открытый» момент трека — и именно там нужен второй голос,
который поднимает «Это не сон. Это — пробуждение.» вверх, а не просто дублирует.

Почему октава, а не терция: мелодия Некронов — не ноты, а живой речевой контур (±4–7 ст.). Параллельная терция
на таком контуре даёт случайные b2/b5 (в хуке аккорды Eb/B/Db, и контур регулярно выходит за аккордовые тона),
октава консонантна всегда. Поэтому гармония — октавой выше, тише лида на ~6 дБ, с более светлым формантом.

Как: та же строка текста пересинтезируется движком v6 (`ns.build_line6`) с `f0_med × 2` (октава) и формантой
`F0 + 0.03`; «толпа» и грудной дубль выключены (иначе дубль дубля), зал — умеренный (0.20), хвост 0.5 с.
Уровень калибруется по активному mid (300–4к), чтобы попасть в микс предсказуемо.

Запуск (из track_production/voice):
    python build_hook3_octave.py

Выходы:
    assembled_nekron/hook3_octave_v8.wav   (48 кГц, стерео, PCM16, 200.000 с — только 97–98, остальное тишина)
    assembled_nekron/hook3_octave_v8.json  (строки: такт, старт, mid-dB, текст)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE.parent / "music"))

from engine import core as C                         # noqa: E402
import nekron_sing as ns                             # noqa: E402
import lyrics_v6 as L6                               # noqa: E402

OUT_DIR = BASE / "assembled_nekron"
SR = C.SR
TOTAL_BARS = 115
N_OUT = int(round(TOTAL_BARS * C.BAR * SR))
TARGET_MID_DB = -20.0        # на сколько тише лида (лид в хуке ~ −18.6 по mid)
BARS = (97, 98)


def mid_active_db(x: np.ndarray) -> float:
    y = C.lpf(C.hpf(x, 300.0), 4000.0)
    act = np.abs(x).max(axis=1) if x.ndim > 1 else np.abs(x)
    thr = np.percentile(act, 60)
    m = act > max(thr, 1e-4)
    if not m.any():
        return -120.0
    e = np.mean((y[m].astype(np.float64)) ** 2)
    return float(10.0 * np.log10(e + 1e-20))


def main() -> int:
    t0 = time.time()
    rep_path = OUT_DIR / "report_v6.json"
    rep = json.loads(rep_path.read_text(encoding="utf-8"))
    lines = [l for l in rep["lines"] if l.get("t") is not None and int(l["bar"]) in BARS]
    if not lines:
        raise SystemExit("в report_v6.json нет строк 97–98")

    stem = np.zeros((N_OUT, 2), dtype=np.float32)
    out_rows = []
    for i, L in enumerate(lines):
        ts = time.time()
        seg, info, speech, over = ns.build_line6("ruslan", L6.ACC[L["lab"]], role="hook3", seed=5000 + 7 * i,
                                   low_dub=False, crowd=False,
                                   formant=min(0.99, ns.VOICE_FMT + 0.03),
                                   f0_med=ns.F0_MED * 2.0,          # октава выше
                                   dur_line=float(L.get("dur_line", 1.70)), wet=0.20, dly=0.05, tail=0.50,
                                   kv_min=ns.V6_KV_MIN, kv_max=ns.V6_KV_MAX)
        cur = mid_active_db(seg)
        seg = seg * np.float32(C.db(TARGET_MID_DB - cur))
        start = int(round(float(L["t"]) * SR))
        C.mix_into(stem, seg, start, gain=1.0, pan_=0.0)
        out_rows.append(dict(bar=L["bar"], t=round(float(L["t"]), 3), mid_db=TARGET_MID_DB,
                             text=L["text"], sec=round(time.time() - ts, 1)))
        print(f"[{L['bar']}] дубль «{L['text']}» — {time.time() - ts:.1f} с, mid {TARGET_MID_DB:.1f} дБ")

    pk = float(np.max(np.abs(stem))) + 1e-12
    if C.to_db(pk) > -1.0:
        stem *= np.float32(C.db(-1.0) / pk)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    wav = OUT_DIR / "hook3_octave_v8.wav"
    sf.write(str(wav), np.clip(stem, -1, 1), SR, subtype="PCM_16")
    (OUT_DIR / "hook3_octave_v8.json").write_text(
        json.dumps({"target_mid_db": TARGET_MID_DB, "bars": list(BARS), "f0": "F0_MED × 2 (октава)",
                    "formant": round(ns.VOICE_FMT + 0.03, 3), "lines": out_rows},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"→ {wav}  ({time.time() - t0:.1f} с)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
