#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build_nekron_grid_v6.py — голоса НЕКРОНОВ v6 (живая просодия Piper, клаузы по предложениям) по сетке 138 BPM.

Что это: стем v6 по тексту «редакции Живых звёзд» (`lyrics_v6.py`, 53 строки, 392 слога; план озвучки — 69 строк,
как в v5). Движок — `nekron_sing.process_v6`:
  * строка режется на КЛАУЗЫ-ПРЕДЛОЖЕНИЯ (по «. : ! ? …») — строки с внутренним «.» синтезируются отдельными
    фразами (одна Piper-фраза с точкой внутри паузы не даёт);
  * мелодия НЕ переписывается в ноты: после `Change gender` (форманты 0.98, F0 90 Гц) у Piper сохраняется живой
    речевой контур ±4–7 ст. — в v5 PitchTier заменял его на плоскую ноту (p10/p90 87.2/89.4 Гц), в v6 контур жив;
  * растяжение — только гласные (DurationTier: согласные ×0.94, гласные ×k_v ∈ [KV_MIN, KV_MAX]); клаузы делят
    окно такта по весу слогов (ударные +30 %); если окно тесно даже при KV_MIN — строка выходит за такт (OVER);
  * ударения — комбинирующий акцент U+0301 на ударной гласной в тексте для синтеза (`lyrics_v6.ACC`).

Роли/уровни — те же, что в v5 (`nekron_sing.ROLE_V5`): verse, verse_fast, prehook, hook1/2/3, intro_whisper,
prehook_whisper, bridge_whisper, tsar, outro, outro_big, echo. Шёпоты — при KV_MAX ≤ 1.15 (выше ASR теряет слова).

Укладка по сетке — как в v5: строка стартует на якорь своего такта (две строки в 90-м — Хронист, затем Царь);
строка, вышедшая за такт (OVER), сдвигает следующую только на минимальный зазор GAP_START.

Запуск (из track_production/voice):
    python build_nekron_grid_v6.py
    NEKRON_ONLY=1,29,90 python build_nekron_grid_v6.py        # только эти такты (в отчёт)
    NEKRON_VOICE_DIR=...  NEKRON_FORMANT=0.98  NEKRON_F0=90

Выходы:
    assembled_nekron/nekron_grid_stem_v6.wav   (48 кГц, стерео, PCM16, 200.000 с = 115 тактов)
    assembled_nekron/report_v6.txt             (строки: такт, роль, окно, речь, сдвиг, mid-dB, kv, флаг, текст)
    assembled_nekron/report_v6.json            (то же + тайминги строк для подсветки текста в плеере)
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
import lyrics_v6 as L6                               # noqa: E402

OUT_DIR = BASE / "assembled_nekron"
SR = C.SR
BAR = C.BAR
SIX = ns.SIX
TOTAL_BARS = 115
N_OUT = int(round(TOTAL_BARS * BAR * SR))

MIN_WINDOW = 0.55
MAX_WINDOW = float(os.environ.get("NEKRON_MAX_WINDOW", "1.70"))
GAP_START = 0.015                 # мин. зазор после предыдущей строки (доля такта уже в окне)
GAP = 0.03                        # минус к окну (как в v5)
KV_MIN = float(os.environ.get("NEKRON_V6_KV_MIN", str(ns.V6_KV_MIN)))
KV_MAX = float(os.environ.get("NEKRON_V6_KV_MAX", str(ns.V6_KV_MAX)))
KV_MAX_WHISPER = float(os.environ.get("NEKRON_V6_KV_MAX_WHISPER", "1.15"))
KV_MAX_TSAR = float(os.environ.get("NEKRON_V6_KV_MAX_TSAR", "1.05"))
KV_MAX_ECHO = float(os.environ.get("NEKRON_V6_KV_MAX_ECHO", "1.30"))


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


def kv_caps(role: str) -> tuple[float, float]:
    """Пределы k_v по роли: шёпот — не тянуть (ASR), Царь — ровно, эхо — чуть мягче."""
    kind = ns.ROLE_V5.get(role, {}).get("kind", "sing")
    if kind == "whisper":
        return KV_MIN, min(KV_MAX, KV_MAX_WHISPER)
    if kind == "tsar":
        return KV_MIN, KV_MAX_TSAR
    if kind == "echo":
        return KV_MIN, min(KV_MAX, KV_MAX_ECHO)
    return KV_MIN, KV_MAX


def main() -> int:
    t0 = time.time()
    only = os.environ.get("NEKRON_ONLY", "").strip()
    only_bars = {int(x) for x in only.split(",") if x.strip()} if only else None

    rows = []
    for i, (bar, role, lab) in enumerate(L6.PLAN):
        anchor = (bar - 1) * BAR
        if i + 1 < len(L6.PLAN):
            nb = L6.PLAN[i + 1][0]
            nxt_anchor = (nb - 1) * BAR if nb != bar else anchor + BAR / 2.0
        else:
            nxt_anchor = anchor + BAR
        win = float(np.clip(nxt_anchor - anchor, MIN_WINDOW, MAX_WINDOW)) - GAP
        rows.append(dict(idx=i, bar=bar, role=role, lab=lab, text=L6.PLAIN[lab], acc=L6.ACC[lab],
                         anchor=anchor, dur_line=round(win, 3), sec="?"))
    for nm, b0, b1 in L6.SECTIONS:
        for m in rows:
            if b0 <= m["bar"] < b1:
                m["sec"] = nm

    todo = [m for m in rows if (only_bars is None or m["bar"] in only_bars)]

    print("Синтез строк плана v6 (живая просодия Piper: клаузы по предложениям, контур не переписывается)…")
    for m in todo:
        ts = time.time()
        kmin, kmax = kv_caps(m["role"])
        seg, meta = ns.process_v6(m["role"], m["acc"], seed=1000 + 13 * m["idx"], dur_line=m["dur_line"],
                                  kv_min=kmin, kv_max=kmax)
        seg, db_now = calibrate(seg, meta["lev"], meta["dur"])
        m.update(dict(seg=seg, lev=meta["lev"], speech=meta["dur"], mid_db=round(db_now, 1), meta=meta,
                      over_total=meta.get("over", 0.0)))
        kv_s = ",".join(f"{c['k_v']:.2f}" for c in meta["info"])
        print(f"[{m['bar']:3d}] {m['role']:15} окно {m['dur_line']:.2f} речь {meta['dur']:.2f} "
              f"kv {kv_s:12} {db_now:6.1f} dB «{m['text']}»  ({time.time() - ts:.1f} с)", flush=True)

    prev_end = -1e9
    for m in todo:
        st = m["anchor"]
        if m["role"] == "tsar":
            st = m["anchor"] + min(0.45, max(0.0, m["speech"] - m["dur_line"]))
        st = max(st, prev_end + GAP_START)
        m["start"] = st
        m["drift"] = st - m["anchor"]
        prev_end = st + m["speech"]

    stem = np.zeros((N_OUT, 2), dtype=np.float32)
    report = []
    report.append("build_nekron_grid v6: Piper (ruslan, живая просодия + Praat DurationTier) по тексту «редакции Живых звёзд» → %s" % OUT_DIR.name)
    report.append(f"BPM 138, такт {BAR:.4f} с, 16-шаг {SIX:.5f} с; строк плана: {len(rows)} (поются {len(L6.PLAIN)} строк лист-шита, 392 слога); "
                  f"стем {TOTAL_BARS} тактов = {TOTAL_BARS * BAR:.3f} с")
    report.append(f"formant={ns.VOICE_FMT} f0_med={ns.F0_MED} kv=[{KV_MIN}, {KV_MAX}] (шёпот ≤{KV_MAX_WHISPER}, Царь ≤{KV_MAX_TSAR}, эхо ≤{KV_MAX_ECHO}) "
                  f"cons_k={ns.V6_CONS_K} clause_gap={ns.V6_GAP} voice_dir={ns.VOICE_DIR}")
    report.append("")
    report.append(f"{'такт':>4} {'сек':9} {'роль':16} {'окно':>5} {'речь':>5} {'сдвиг':>6} {'mid_dB':>7} {'k_v':>11} {'флаг':>5}  текст")
    counts, flagged = {}, 0
    for m in todo:
        seg = m.pop("seg")
        start = int(round(m["start"] * SR))
        if start < N_OUT:
            C.mix_into(stem, seg, start, gain=1.0, pan_=0.0)
        over = (m["speech"] > (m["dur_line"] + 0.06)) or (m["drift"] > 0.15)
        late = abs(m["drift"]) > 0.15
        flagged += int(over or late)
        counts[m["role"]] = counts.get(m["role"], 0) + 1
        flag = "OVER" if over else ("LATE" if late else "ok")
        kvs = ",".join(f"{c['k_v']:.2f}" for c in m["meta"]["info"])
        report.append(f"{m['bar']:4d} {m['sec']:9} {m['role']:16} {m['dur_line']:5.2f} {m['speech']:5.2f} "
                      f"{m['drift']:+6.2f} {m['mid_db']:7.1f} {kvs:>11} {flag:>5}  «{m['text']}»")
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
    sf.write(str(OUT_DIR / "nekron_grid_stem_v6.wav"), np.clip(stem, -1.0, 1.0), SR, subtype="PCM_16")
    report.append("")
    report.append("роли: " + ", ".join(f"{k}×{v}" for k, v in sorted(counts.items())))
    report.append(f"строк: {len(todo)} из {len(rows)}; выходящих за окно (OVER/LATE): {flagged}; пик стема: {pk_db:.2f} dBFS")
    if only_bars:
        report.append(f"NEKRON_ONLY={only} — записаны только эти такты")
    report.append("файл: nekron_grid_stem_v6.wav (48 кГц, стерео, PCM16, 200.000 с)")
    (OUT_DIR / "report_v6.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    (OUT_DIR / "report_v6.json").write_text(json.dumps(dict(
        engine="v6 natural prosody", formant=ns.VOICE_FMT, f0_med=ns.F0_MED,
        kv=[KV_MIN, KV_MAX], kv_whisper=KV_MAX_WHISPER, kv_tsar=KV_MAX_TSAR, kv_echo=KV_MAX_ECHO,
        clause_gap=ns.V6_GAP, text_edition="Живые звёзды (v6), 392 слога",
        lines=[{k: m.get(k) for k in ("idx", "bar", "sec", "role", "lab", "text", "anchor", "dur_line", "speech",
                                      "mid_db", "flag", "t", "end")} for m in rows]
    ), ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n".join(report[-4:]))
    print("→", OUT_DIR / "nekron_grid_stem_v6.wav", f"({time.time() - t0:.1f} с)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
