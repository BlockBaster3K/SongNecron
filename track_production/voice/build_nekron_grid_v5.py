#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build_nekron_grid_v5.py — голоса НЕКРОНОВ v5 (поёт «по-человечески», низко и разборчиво) по сетке 138 BPM.

Что это: замена v2-стема (`build_nekron_grid.py`, espeak) и слогового v4 (`nekron_sing.py` v4) на клаузальный
движок `nekron_sing.py` v5 (Piper-фразы + Praat: растяжение гласных, мелодия по слогам, низкий тембр).

План — тот же `PLAN` v2 (69 строк, `build_nekron_grid.PLAN`), но rate-поле v2 игнорируется: темп задаёт сетка.
Раскладка — «клаузальная»: строка = окно от своего такта до следующего якоря (обычно 1 такт = 1.73913 с),
клаузы делят окно по весу слогов; последняя строка такта получает `dur_line` до следующего такта/конца
секции, но не короче `MIN_WINDOW` и не длиннее `MAX_WINDOW`.

Слои (как в v2, но на новом движке):
  * verse / verse_fast / prehook / outro / outro_big — лид + грудной дубль −4 ст. (тихо), сухо (plate wet 8–12 %)
  * hook1/2/3 — лид + дубль + «толпа» (3 голоса: −3/0/+2 ст. по умолчанию), plate 11 %
  * intro_whisper / prehook_whisper / bridge_whisper — STFT-шёпот фразы + тональный призрак −11 дБ
  * tsar — F2–A♭2, тембр ×0.92, сухо; echo — «дальний зал» 2.1 с
  * «Отголосок» (гость) — не здесь: `build_vocal_grid.py` (без изменений).

Уровни: калибровка по активному mid-RMS 300–4000 Гц (`lev` из ROLE_V5), пик стема ≤ −1.5 dBFS.

Запуск (из track_production/voice):
    python build_nekron_grid_v5.py              # весь план → assembled_nekron/nekron_grid_stem_v5.wav
    NEKRON_ONLY=1,29,90 python build_nekron_grid_v5.py
    NEKRON_VOICE_DIR=... (папка с ru_RU-ruslan-medium.onnx)  NEKRON_FORMANT=0.98  NEKRON_F0=90  NEKRON_TRANSPOSE=-2

Выходы:
    assembled_nekron/nekron_grid_stem_v5.wav   (48 кГц, стерео, PCM16, 200.000 с = 115 тактов)
    assembled_nekron/report_v5.txt             (строки: такт, роль, окно, mid-dB, флаг, текст)
    assembled_nekron/report_v5.json            (то же + тайминги строк для подсветки текста в плеере)
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

BASE = Path(__file__).resolve().parent               # track_production/voice
MUSIC = (BASE.parent / "music").resolve()
if str(MUSIC) not in sys.path:
    sys.path.insert(0, str(MUSIC))
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))
from engine import core as C                         # noqa: E402
import nekron_sing as ns                             # noqa: E402
import build_nekron_grid as bg                       # noqa: E402  (PLAN, BAR, SECTIONS, _ORDER)

OUT_DIR = BASE / "assembled_nekron"
SR = C.SR
BAR = C.BAR
SIX = ns.SIX
TOTAL_BARS = 115
N_OUT = int(round(TOTAL_BARS * BAR * SR))

MIN_WINDOW = 0.55          # окно строки не короче (короткие строки в конце такта)
MAX_WINDOW = float(os.environ.get("NEKRON_MAX_WINDOW", "1.70"))   # окно «речи» не длиннее такта (паузы — тишина)
EARLY = float(os.environ.get("NEKRON_EARLY", "0.42"))             # насколько строка может стартовать раньше якоря (как early в v2)
GAP = 0.03                 # минимальный зазор после предыдущей строки


def mid_active_db(x: np.ndarray, lo: float = 300.0, hi: float = 4000.0) -> float:
    y = C.stereo(x)
    m = y.mean(axis=1)
    pk = float(np.max(np.abs(m))) + 1e-12
    act = np.abs(m) > pk * C.db(-30.0)
    if int(act.sum()) < 64:
        act = np.ones(m.shape[0], dtype=bool)
    b = C.lpf(C.hpf(y, lo), hi).mean(axis=1)
    return float(10.0 * np.log10(float(np.mean(b[act] ** 2)) + 1e-20))


def calibrate(x: np.ndarray, target_db: float, speech_sec: float, ceiling_db: float = -1.5) -> tuple[np.ndarray, float]:
    n = min(len(x), int(round((speech_sec + 0.06) * SR)))
    cur = mid_active_db(x[:max(n, 64)])
    g = float(C.db(target_db - cur))
    pk = float(np.max(np.abs(x))) + 1e-12
    g = min(g, float(C.db(ceiling_db) / pk))
    return (x * np.float32(g)).astype(np.float32), float(cur + C.to_db(g))


def _order(bg_plan):
    """Порядок строк внутри такта: сначала шёпот бриджа, потом Царь (как в v2), иначе — порядок плана."""
    out = []
    for bar, role, rate, text in bg_plan:
        out.append(dict(bar=bar, role=role, rate=rate, text=text))
    out.sort(key=lambda e: (e["bar"], bg._ORDER.get(e["role"], 0)))
    return out


def main() -> int:
    t0 = time.time()
    only = os.environ.get("NEKRON_ONLY", "").strip()
    only_bars = {int(x) for x in only.split(",") if x.strip()} if only else None

    plan_rows = _order(bg.PLAN)
    # окна: строка i получает окно до следующего якоря (<= MAX_WINDOW, >= MIN_WINDOW); темп (сл/с) выбирается
    # так, чтобы строка ровно уложилась в своё окно (яснее медленнее — но не длиннее такта).
    marks = []
    for i, e in enumerate(plan_rows):
        anchor = (e["bar"] - 1) * BAR
        nxt = plan_rows[i + 1] if i + 1 < len(plan_rows) else None
        if nxt is not None and nxt["bar"] != e["bar"]:
            nxt_anchor = (nxt["bar"] - 1) * BAR
        elif nxt is not None and nxt["bar"] == e["bar"]:
            nxt_anchor = anchor + BAR / 2.0          # две строки в такте (90-й): делим такт пополам
        else:
            nxt_anchor = anchor + BAR
        win = float(np.clip(nxt_anchor - anchor, MIN_WINDOW, MAX_WINDOW)) - GAP
        n_syl = len(ns.line_syllables(ns.voice("ruslan"), e["text"])) if e["role"] not in ("intro_whisper", "prehook_whisper", "bridge_whisper") else 0
        sps = max(4.5, n_syl / win) if n_syl else ns.MAX_SPS
        marks.append(dict(idx=i, bar=e["bar"], role=e["role"], text=e["text"], anchor=anchor, start=round(anchor, 4),
                          dur_line=round(win, 3), sps=round(sps, 2), n_syl=n_syl, sec="?"))
    for nm, b0, b1 in bg.SECTIONS:
        for m in marks:
            if b0 <= m["bar"] < b1:
                m["sec"] = nm

    todo = [m for m in marks if (only_bars is None or m["bar"] in only_bars)]

    # 1) синтез всех строк (нужны длительности для раскладки)
    print("Синтез строк плана v5 (клаузальный поющий движок)…")
    for m in todo:
        ts = time.time()
        seg, meta = ns.process_v5(m["role"], m["text"], seed=1000 + 13 * m["idx"], dur_line=m["dur_line"],
                                  max_sps=m["sps"])
        seg, db_now = calibrate(seg, meta["lev"], meta["dur"])
        m.update(dict(seg=seg, lev=meta["lev"], speech=meta["dur"], mid_db=round(db_now, 1), meta=meta))
        print(f"[{m['bar']:3d}] {m['role']:15} окно {m['dur_line']:.2f} речь {meta['dur']:.2f} {db_now:6.1f} dB «{m['text']}»  ({time.time() - ts:.1f} с)")

    # 2) раскладка: строка стартует ровно на якорь такта; если предыдущая строка ещё звучит — сдвиг вперёд
    # (должен быть ~0, т.к. темп подобран под окно); ранний заход — только для «двухстрочного» 90-го такта.
    prev_end = -1e9
    for m in todo:
        st = m["anchor"]
        if m["role"] == "tsar":
            st = m["anchor"] + min(0.45, max(0.0, m["speech"] - m["dur_line"]))
        st = max(st, prev_end + GAP * 0.5)
        m["start"] = st
        m["drift"] = st - m["anchor"]
        prev_end = st + m["speech"]

    # 3) укладка
    stem = np.zeros((N_OUT, 2), dtype=np.float32)
    report = []
    report.append("build_nekron_grid v5: Piper (ruslan, клаузальный поющий движок) + Praat → %s" % OUT_DIR.name)
    report.append(f"BPM 138, такт {BAR:.4f} с, 16-шаг {SIX:.5f} с; строк плана: {len(plan_rows)}; стем {TOTAL_BARS} тактов = {TOTAL_BARS * BAR:.3f} с")
    report.append(f"formant={ns.VOICE_FMT} f0_med={ns.F0_MED} transpose={ns.TRANSPOSE} max_sps={ns.MAX_SPS} early={EARLY} voice_dir={ns.VOICE_DIR}")
    report.append("")
    report.append(f"{'такт':>4} {'сек':9} {'роль':16} {'шаг':>11} {'речь':>5} {'сдвиг':>6} {'mid_dB':>7} {'флаг':>5}  текст")
    counts, flagged = {}, 0
    for m in todo:
        seg = m.pop("seg")
        start = int(round(m["start"] * SR))
        if start < N_OUT:
            C.mix_into(stem, seg, start, gain=1.0, pan_=0.0)
        # OVER: речь длиннее окна (залезает на следующий такт); LATE: большой сдвиг от якоря
        over = (m["speech"] > (m["dur_line"] + 0.06)) or (m["drift"] > 0.15)
        late = abs(m["drift"]) > 0.15
        flagged += int(over or late)
        counts[m["role"]] = counts.get(m["role"], 0) + 1
        flag = "OVER" if over else ("LATE" if late else "ok")
        step0 = 1.0 + (m["start"] - m["anchor"]) / SIX
        step1 = 1.0 + (m["start"] + m["speech"] - m["anchor"]) / SIX
        report.append(f"{m['bar']:4d} {m['sec']:9} {m['role']:16} {step0:5.2f}→{step1:5.2f} {m['speech']:5.2f} {m['drift']:+6.2f} {m['mid_db']:7.1f} {flag:>5}  «{m['text']}»")
        m.update(dict(flag=flag, t=round(m["start"], 3), end=round(m["start"] + m["speech"], 3)))

    pk = float(np.max(np.abs(stem))) + 1e-12
    pk_db = float(C.to_db(pk))
    if pk_db > -1.5:
        g = C.db(-1.5) / pk
        stem *= np.float32(g)
        report.append("")
        report.append(f"пик стема {pk_db:.2f} dBFS > −1.5 → масштаб ×{g:.3f}")
        pk_db = -1.5

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sf.write(str(OUT_DIR / "nekron_grid_stem_v5.wav"), np.clip(stem, -1.0, 1.0), SR, subtype="PCM_16")
    report.append("")
    report.append("роли: " + ", ".join(f"{k}×{v}" for k, v in sorted(counts.items())))
    report.append(f"строк: {len(todo)} из {len(plan_rows)}; выходящих за окно (OVER): {flagged}; пик стема: {pk_db:.2f} dBFS")
    if only_bars:
        report.append(f"NEKRON_ONLY={only} — записаны только эти такты")
    report.append("файл: nekron_grid_stem_v5.wav (48 кГц, стерео, PCM16, 200.000 с)")
    (OUT_DIR / "report_v5.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    (OUT_DIR / "report_v5.json").write_text(json.dumps(dict(
        engine="v5 clause", formant=ns.VOICE_FMT, f0_med=ns.F0_MED, transpose=ns.TRANSPOSE,
        lines=[{k: m.get(k) for k in ("idx", "bar", "sec", "role", "text", "anchor", "dur_line", "speech", "mid_db", "flag", "t", "end")} for m in marks]
    ), ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n".join(report[-4:]))
    print("→", OUT_DIR / "nekron_grid_stem_v5.wav", f"({time.time() - t0:.1f} с)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
