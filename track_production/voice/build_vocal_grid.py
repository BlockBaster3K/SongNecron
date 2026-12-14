#!/usr/bin/env python3
"""
build_vocal_grid.py — сборка голоса Отголоска в единую дорожку по сетке 138 BPM.

Читает wav из папки (по умолчанию track_production/voice/gen_otgolosok), проверяет,
подрезает тишину, ставит каждую фразу на свою долю такта (таблица POS), собирает:
  - vocal_grid_stem.wav   — только голос, выровненный по времени (96 тактов = 166.96 с)
  - vocal_grid_click.wav  — голос + клик-метроном 1/4 (для проверки на слух)
  - report.txt            — отчёт: длительности, влезает ли фраза в такт, уровень

Зависимости: numpy, soundfile  (pip install numpy soundfile)
Запуск:  python track_production/voice/build_vocal_grid.py
"""
from __future__ import annotations
import os, sys, wave
from pathlib import Path

try:
    import numpy as np
    import soundfile as sf
except Exception as e:  # noqa: BLE001
    print("Нужны numpy и soundfile: pip install numpy soundfile\n", e); raise SystemExit(2)

BPM = 138.0
BEAT = 60.0 / BPM          # 0.43478 с
BAR = BEAT * 4             # 1.73913 с
TOTAL_BARS = 96
SR = 44100

# такт -> список (файл, доля старта внутри такта 0..1)
POS = {
    43: [("v2_43a", 0.0), ("v2_43b", 0.5)],
    44: [("v2_44a", 0.0), ("v2_44b", 0.5)],
    45: [("v2_45", 0.0)],
    46: [("v2_46", 0.0)],
    47: [("v2_47a", 0.0), ("v2_47b", 0.5)],
    48: [("v2_48a", 0.0), ("v2_48b", 0.5)],
    49: [("v2_49a", 0.0), ("v2_49b", 0.5)],
    50: [("v2_50", 0.0)],
    51: [("v2_51a", 0.0), ("v2_51b", 0.5)],
    52: [("v2_52a", 0.0), ("v2_52b", 0.5)],
    53: [("v2_53a", 0.0), ("v2_53b", 0.5)],
    54: [("v2_54a", 0.0), ("v2_54b", 0.375), ("v2_54c", 0.5625)],
    55: [("v2_55", 0.0)],
    56: [("v2_56", 0.0)],
    57: [("v2_57", 0.0)],
    58: [("v2_58", 0.0)],
    # эхо-рефрен в Hook 3 (83–84)
    83: [("hook3_83", 0.0)],
    84: [("hook3_84", 0.0)],
}
# ad-lib в Hook 2: сетка под хук (59–66) — по 4 доли; ставим на 3-ю долю тактов 63, 65, 66
ADLIB = {
    63: [("adlib_razbudi", 0.5)],
    65: [("adlib_pomni", 0.5)],
    66: [("adlib_etobilya", 0.5)],
}


def trim_silence(x: np.ndarray, sr: int, thresh_db: float = -45.0, pad: float = 0.02) -> np.ndarray:
    if x.ndim > 1:
        mono = x.mean(axis=1)
    else:
        mono = x
    thr = 10 ** (thresh_db / 20.0) * (np.max(np.abs(mono)) or 1.0)
    idx = np.where(np.abs(mono) > thr)[0]
    if len(idx) == 0:
        return x
    a = max(0, idx[0] - int(pad * sr))
    b = min(len(x), idx[-1] + int(pad * sr))
    return x[a:b]


def fade_edges(x: np.ndarray, sr: int, ms: float = 8.0) -> np.ndarray:
    n = int(sr * ms / 1000.0)
    if n <= 0 or len(x) < 2 * n:
        return x
    w = np.linspace(0, 1, n)[:, None] if x.ndim > 1 else np.linspace(0, 1, n)
    y = x.copy()
    y[:n] *= w
    y[-n:] *= w[::-1]
    return y


def peak_norm(x: np.ndarray, target_db: float = -3.0) -> np.ndarray:
    p = float(np.max(np.abs(x))) or 1.0
    return x * (10 ** (target_db / 20.0) / p)


def main() -> int:
    base = Path(__file__).resolve().parent
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else base / "gen_otgolosok"
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else base / "assembled"
    if not src.is_dir():
        print(f"нет папки {src}"); return 2
    out.mkdir(parents=True, exist_ok=True)

    total_len = int(round(TOTAL_BARS * BAR * SR))
    stem = np.zeros((total_len, 2), dtype=np.float32)
    report = [f"build_vocal_grid: {src} -> {out}",
              f"BPM {BPM}, такт {BAR:.4f} с, всего {TOTAL_BARS} тактов = {TOTAL_BARS*BAR:.2f} с", ""]

    placed = []
    for table_name, table in (("Verse2/Hook3", POS), ("Adlib", ADLIB)):
        for bar, items in table.items():
            bar_t0 = (bar - 1) * BAR
            for name, frac in items:
                fp = src / f"{name}.wav"
                if not fp.exists():
                    report.append(f"!! {name}: ФАЙЛ ОТСУТСТВУЕТ")
                    continue
                x, sr = sf.read(str(fp), always_2d=True)
                if sr != SR:
                    # простое ресемплирование линейной интерполяцией (для отчёта/черновика)
                    n_new = int(round(len(x) * SR / sr))
                    idx = np.linspace(0, len(x) - 1, n_new)
                    x = np.stack([np.interp(idx, np.arange(len(x)), x[:, c]) for c in range(x.shape[1])], axis=1)
                    sr = SR
                x = trim_silence(x, sr)
                x = fade_edges(x, sr)
                x = peak_norm(x.astype(np.float32), -3.0)
                if x.shape[1] == 1:
                    x = np.repeat(x, 2, axis=1)
                elif x.shape[1] > 2:
                    x = x[:, :2]
                dur = len(x) / sr
                t0 = bar_t0 + frac * BAR
                s0 = int(round(t0 * SR))
                s1 = min(total_len, s0 + len(x))
                if s1 > s0:
                    seg = x[: s1 - s0]
                    stem[s0:s1] += seg * 0.75  # запас по уровню
                over = (frac * BAR + dur) - BAR
                flag = "OK" if over <= 0.02 else f"ВЫХОДИТ ЗА ТАКТ на +{over:.2f} с"
                rms = float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))
                report.append(f"{name:14s} такт {bar:2d}  старт {t0:7.3f} с  длит {dur:5.2f} с  RMS {20*np.log10(rms+1e-9):6.1f} дБ  {flag}")
                placed.append((name, bar, t0, dur, over))

    # клик
    click = np.zeros(total_len, dtype=np.float32)
    nb = int(round(TOTAL_BARS * 4))
    for i in range(nb):
        s = int(round(i * BEAT * SR))
        if s >= total_len:
            break
        n = int(0.03 * SR)
        t = np.arange(n) / SR
        f = 1500.0 if i % 4 == 0 else 1000.0
        amp = 0.5 if i % 4 == 0 else 0.28
        click[s:s + n] += (amp * np.sin(2 * np.pi * f * t) * np.exp(-t * 60)).astype(np.float32)

    stem_pk = float(np.max(np.abs(stem))) or 1.0
    if stem_pk > 0.98:
        stem *= 0.98 / stem_pk
    withclick = stem.copy()
    withclick[:, 0] += click
    withclick[:, 1] += click
    pk = float(np.max(np.abs(withclick))) or 1.0
    if pk > 0.98:
        withclick *= 0.98 / pk

    sf.write(str(out / "vocal_grid_stem.wav"), stem, SR, subtype="PCM_16")
    sf.write(str(out / "vocal_grid_click.wav"), withclick, SR, subtype="PCM_16")
    report.append("")
    report.append(f"размещено фраз: {len(placed)} (ожидалось {sum(len(v) for v in POS.values()) + sum(len(v) for v in ADLIB.values())})")
    report.append(f"фраз, выходящих за такт: {sum(1 for p in placed if p[4] > 0.02)}")
    report.append("")
    report.append("файлы: vocal_grid_stem.wav (голос), vocal_grid_click.wav (голос + клик), report.txt")
    (out / "report.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report[-5:]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
