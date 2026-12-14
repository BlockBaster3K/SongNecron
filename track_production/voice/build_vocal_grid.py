#!/usr/bin/env python3
"""
build_vocal_grid.py — сборка голоса «Отголосок» в единую дорожку по сетке 138 BPM.

ТОЛЬКО стандартная библиотека Python (ничего ставить не нужно: ни numpy, ни ffmpeg).
Читает wav из папки (по умолчанию gen_otgolosok рядом со скриптом), подрезает тишину,
выравнивает пик, расставляет фразы по тактам и собирает:
    assembled/vocal_grid_stem.wav   — только голос, по сетке (96 тактов = 166.96 с)
    assembled/vocal_grid_click.wav  — голос + клик-метроном (проверка на слух)
    assembled/report.txt            — отчёт: длительность, слот, влезает ли фраза

Режимы:
    python build_vocal_grid.py                 # FIT=0: не сжимать, показать, что не влезает
    FIT=1 python build_vocal_grid.py           # FIT=1: черновик — сжать фразы в слот (питч поплывёт)
    python build_vocal_grid.py <src> <out>     # свои папки

Важно про wav от Fish Audio: заголовок потоковый (data-size = 0xFFFFFFFF), поэтому длительность
считается по реальному размеру файла, а не по заголовку.
"""
from __future__ import annotations
import os
import sys
import wave
from array import array
from pathlib import Path

BPM = 138.0
BEAT = 60.0 / BPM          # 0.43478 с
BAR = BEAT * 4             # 1.73913 с
OUT_SR = 44100
TOTAL_BARS = 115   # версия 2.0: Verse 2 = 43–74 (32 такта под «натуральную» длину фраз)

# Раскладка v2.0 (по натуральной длине сгенерированных фраз, без стретча):
# такт -> список (файл, доля старта внутри такта 0..1). Проверено: перехлёстов 0.
POS = {
    43: [("v2_43a", 0.0)],
    44: [("v2_43b", 0.0625)],
    45: [("v2_44a", 0.125)],
    46: [("v2_44b", 0.25)],
    47: [("v2_45", 0.4375)],
    49: [("v2_46", 0.3125)],
    51: [("v2_47a", 0.0), ("v2_47b", 0.875)],
    52: [("v2_48a", 0.5)],
    53: [("v2_48b", 0.3125), ("v2_49a", 0.9375)],
    54: [("v2_49b", 0.8125)],
    55: [("v2_50", 0.4375)],
    57: [("v2_51a", 0.0)],
    58: [("v2_51b", 0.0)],
    59: [("v2_52a", 0.125)],
    60: [("v2_52b", 0.125)],
    61: [("v2_53a", 0.1875)],
    62: [("v2_53b", 0.375)],
    63: [("v2_54a", 0.75)],
    64: [("v2_54b", 0.5625)],
    65: [("v2_54c", 0.1875)],
    66: [("v2_55", 0.0)],
    67: [("v2_56", 0.6875)],
    70: [("v2_57", 0.25)],
    72: [("v2_58", 0.4375)],
    # Hook 3 (91–103): chant 91–98, эхо Отголоска — 99 и 101
    99: [("hook3_83", 0.0)],
    101: [("hook3_84", 0.125)],
}
# ad-lib в Hook 2 (75–82) — на 4-й доле тактов 79, 81, 82
ADLIB = {
    79: [("adlib_razbudi", 0.5)],
    81: [("adlib_pomni", 0.5)],
    82: [("adlib_etobilya", 0.5)],
}


def read_wav_mono(path: Path) -> array:
    """Читает 16-бит PCM wav (моно или стерео, 44.1 кГц) в массив int16-моно. Потоковый
    заголовок Fish (data-size = 0xFFFFFFFF) не проблема: берём всё, что есть до конца файла."""
    raw = path.read_bytes()
    if raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise ValueError(f"{path.name}: не RIFF/WAVE")
    pos = 12
    fmt = None
    data_start = data_end = None
    while pos + 8 <= len(raw):
        cid = raw[pos:pos + 4]
        csize = int.from_bytes(raw[pos + 4:pos + 8], "little")
        body = pos + 8
        if cid == b"fmt ":
            fmt = raw[body:body + csize]
        elif cid == b"data":
            data_start = body
            data_end = min(len(raw), body + csize) if csize not in (0xFFFFFFFF, 0) else len(raw)
            break
        pos = body + csize + (csize & 1)
    if fmt is None or data_start is None:
        raise ValueError(f"{path.name}: нет fmt/data")
    tag = int.from_bytes(fmt[0:2], "little")
    ch = int.from_bytes(fmt[2:4], "little")
    sr = int.from_bytes(fmt[4:8], "little")
    bits = int.from_bytes(fmt[14:16], "little")
    if tag != 1 or bits != 16 or sr != OUT_SR:
        raise ValueError(f"{path.name}: ожидается PCM16 44100 Гц (получено tag={tag}, {sr} Гц, {bits} бит)")
    n = (data_end - data_start) // 2
    a = array("h")
    a.frombytes(raw[data_start:data_start + n * 2])
    if ch == 2:
        mono = array("h", [((a[i] + a[i + 1]) >> 1) for i in range(0, len(a) - 1, 2)])
        return mono
    return a


def check_sr_warn(path: Path) -> None:
    the_rest = None  # placeholder to keep linters quiet


def trim(x: array, thresh_db: float = -40.0, pad: float = 0.02) -> array:
    if not len(x):
        return x
    pk = max(abs(v) for v in x) or 1
    thr = pk * (10 ** (thresh_db / 20.0))
    a = 0
    n = len(x)
    while a < n and abs(x[a]) < thr:
        a += 1
    b = n - 1
    while b > a and abs(x[b]) < thr:
        b -= 1
    p = int(pad * OUT_SR)
    a = max(0, a - p)
    b = min(n, b + p)
    return x[a:b]


def fade(x: array, ms: float = 8.0) -> array:
    n = int(OUT_SR * ms / 1000.0)
    if len(x) <= 2 * n or n <= 0:
        return x
    for i in range(n):
        g = i / n
        x[i] = int(x[i] * g)
        x[-1 - i] = int(x[-1 - i] * g)
    return x


def peak_norm(x: array, target_db: float = -3.0) -> array:
    pk = max((abs(v) for v in x), default=0) or 1
    k = (10 ** (target_db / 20.0)) * 32767.0 / pk
    return array("h", [max(-32767, min(32767, int(v * k))) for v in x])


def resample(x: array, factor: float) -> array:
    """Сжать/растянуть в factor раз (factor < 1 — короче и быстрее, питч сместится — черновик)."""
    n_out = int(len(x) * factor)
    if n_out < 2 or abs(factor - 1.0) < 1e-4:
        return x
    out = array("h", [0]) * n_out
    step = (len(x) - 1) / (n_out - 1)
    for i in range(n_out):
        p = i * step
        j = int(p)
        f = p - j
        if j + 1 < len(x):
            out[i] = int(x[j] * (1 - f) + x[j + 1] * f)
        else:
            out[i] = x[j]
    return out


def write_stereo_wav(path: Path, data: array) -> None:
    """data — чередующиеся L,R int16."""
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(OUT_SR)
        w.writeframes(data.tobytes())


def main() -> int:
    base = Path(__file__).resolve().parent
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else base / "gen_otgolosok"
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else base / "assembled"
    fit_mode = os.environ.get("FIT", "0") == "1"
    if not src.is_dir():
        print(f"нет папки {src}")
        return 2
    out.mkdir(parents=True, exist_ok=True)

    total = int(round(TOTAL_BARS * BAR * OUT_SR))
    stem = array("h", [0]) * (total * 2)  # стерео, L R L R ...

    report = [f"build_vocal_grid: {src} -> {out}",
              f"BPM {BPM}, такт {BAR:.4f} с, всего {TOTAL_BARS} тактов = {TOTAL_BARS * BAR:.2f} с",
              f"режим: {'FIT=1 (черновик, сжатие в слот)' if fit_mode else 'FIT=0 (без сжатия)'}", ""]

    # все старты фраз (для расчёта «слот = до следующей фразы»)
    all_rows = []
    for table in (POS, ADLIB):
        for bar_, items_ in table.items():
            for nm_, fr_ in items_:
                all_rows.append(((bar_ - 1) * BAR + fr_ * BAR, nm_))
    all_rows.sort()
    next_start = {nm_: (all_rows[i + 1][0] if i + 1 < len(all_rows) else (TOTAL_BARS + 1) * BAR)
                  for i, (_, nm_) in enumerate(all_rows)}

    placed = []
    missing = []
    for table in (POS, ADLIB):
        for bar, items in sorted(table.items()):
            items_sorted = sorted(items, key=lambda it: it[1])
            bar_t0 = (bar - 1) * BAR
            for i, (name, frac) in enumerate(items_sorted):
                fp = src / f"{name}.wav"
                if not fp.exists():
                    missing.append(name)
                    report.append(f"!! {name}: ФАЙЛ ОТСУТСТВУЕТ")
                    continue
                try:
                    x = read_wav_mono(fp)
                except Exception as e:  # noqa: BLE001
                    report.append(f"!! {name}: не читается ({e})")
                    continue
                dur0 = len(x) / OUT_SR
                x = trim(x)
                x = fade(x)
                x = peak_norm(x, -3.0)
                # в v2.0 фразы идут «натуральной» длиной: слот = до начала следующей фразы
                t0 = bar_t0 + frac * BAR
                slot = next_start.get(name, (TOTAL_BARS + 1) * BAR) - t0
                factor = 1.0
                if fit_mode and len(x) / OUT_SR > slot:
                    factor = max(0.35, (slot - 0.04) / (len(x) / OUT_SR))
                    x = resample(x, factor)
                dur = len(x) / OUT_SR
                s0 = int(round(t0 * OUT_SR))
                # подмешиваем (голос пока в центре: L=R=0.75*x)
                L = len(x)
                for k in range(L):
                    idx = (s0 + k) * 2
                    if idx + 1 >= len(stem):
                        break
                    v = stem[idx] + int(x[k] * 0.75)
                    stem[idx] = v
                    stem[idx + 1] = v
                over = dur - slot
                flag = "OK" if over <= 0.02 else f"НЕ ВЛЕЗАЕТ +{over:.2f} с (нужно ×{slot / dur:.2f} быстрее)"
                if fit_mode and factor < 0.999:
                    flag += f" | сжат ×{factor:.2f}"
                rms = (sum(float(v) * v for v in x[::7]) / max(1, len(x[::7]))) ** 0.5 / 32768.0
                rms_db = 20 * (rms and __import__('math').log10(rms)) if rms > 0 else -99
                report.append(f"{name:14s} такт {bar:2d}  старт {t0:7.3f} с  длит {dur:5.2f} с  слот {slot:4.2f} с  RMS {rms_db:6.1f} дБ  {flag}")
                placed.append((name, bar, dur, slot))

    # клик
    click = array("h", [0]) * (total * 2)
    nb = TOTAL_BARS * 4
    for i in range(nb):
        s0 = int(round(i * BEAT * OUT_SR))
        n = int(0.03 * OUT_SR)
        f = 1500.0 if i % 4 == 0 else 1000.0
        amp = 0.45 if i % 4 == 0 else 0.22
        import math
        for k in range(n):
            idx = (s0 + k) * 2
            if idx + 1 >= len(click):
                break
            v = int(amp * 32767 * math.sin(2 * math.pi * f * k / OUT_SR) * math.exp(-k / OUT_SR * 60))
            click[idx] = v
            click[idx + 1] = v
    n = min(len(stem), len(click))
    mixed = array("h", [0]) * n
    for i in range(n):
        mixed[i] = max(-32767, min(32767, stem[i] + click[i]))

    pk = max((abs(v) for v in stem), default=1) or 1
    if pk > 32760:
        k = 32760.0 / pk
        stem = array("h", [int(v * k) for v in stem])
    pk2 = max((abs(v) for v in mixed), default=1) or 1
    if pk2 > 32760:
        k2 = 32760.0 / pk2
        mixed = array("h", [int(v * k2) for v in mixed])

    write_stereo_wav(out / "vocal_grid_stem.wav", stem)
    write_stereo_wav(out / "vocal_grid_click.wav", mixed)
    report.append("")
    report.append(f"размещено фраз: {len(placed)}; отсутствует файлов: {len(missing)}")
    report.append(f"фраз, не влезающих в слот: {sum(1 for p in placed if p[2] - p[3] > 0.02)}")
    report.append("файлы: vocal_grid_stem.wav (голос), vocal_grid_click.wav (голос + клик), report.txt")
    (out / "report.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report[-4:]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
