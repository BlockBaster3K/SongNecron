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
    """Старая обрезка по порогу: оставлена для совместимости (FIT=1-черновик)."""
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


# --- v2.1 (14.12.2026): естественные хвосты + выравнивание громкости по активному RMS ---
# Раньше фраза обрезалась по порогу -40 дБ от пика (т.е. посреди ещё слышимого хвоста/дыхания)
# и получала 8-мс фейд — на стыках это слышалось как «обрыв». Теперь:
#   * начало — по порогу -45 дБ от пика, с пре-роллом 12 мс и мягким входом 3 мс;
#   * конец — ЕСТЕСТВЕННЫЙ хвост (до -75 дБ от пика),
#     а если хвост не влезает в слот — плавный косинус-спад 25–150 мс, заканчивающийся на границе слота;
#   * громкость — по активному RMS (а не по пику), с целью по роли фразы.
SPEECH_START_DB = -45.0     # порог «началась речь» (относительно пика файла)
TAIL_END_DB = -75.0         # порог «хвост закончился»
PRE_ROLL = 0.012            # с, пре-ролл до начала речи
FADE_IN_MS = 3.0
FADE_OUT_TAIL_MS = 60.0     # фейд в конце естественного хвоста (он и так на -75 дБ)
FADE_OUT_CUT_MIN_MS = 25.0  # мин. фейд, если хвост обрезан границей слота
FADE_OUT_CUT_MAX_MS = 60.0  # макс. фейд при обрезке (не съедать концовку слова)
RMS_ACTIVE_WIN_DB = -30.0   # активная часть фразы: выше -30 дБ от пика

# Целевой активный RMS по ролям (дБFS): строки Verse 2 — ровно, эхо Hook 3 — тише, ad-lib — ещё тише
def target_rms_db(name: str) -> float:
    if name.startswith("adlib"):
        return -25.5
    if name.startswith("hook3"):
        return -24.0
    return -19.0


def speech_bounds(x: array) -> tuple[int, int]:
    """(начало речи, естественный конец хвоста) в сэмплах. Начало — по -45 дБ от пика (с пре-роллом),
    конец — последний сэмпл выше -75 дБ от пика + 10 мс."""
    if not len(x):
        return 0, 0
    pk = max(abs(v) for v in x) or 1
    thr_start = pk * (10 ** (SPEECH_START_DB / 20.0))
    thr_end = pk * (10 ** (TAIL_END_DB / 20.0))
    n = len(x)
    a = 0
    while a < n and abs(x[a]) < thr_start:
        a += 1
    b = n - 1
    while b > a and abs(x[b]) < thr_end:
        b -= 1
    a = max(0, a - int(PRE_ROLL * OUT_SR))
    b = min(n, b + int(0.010 * OUT_SR))
    # конец речи (для расчёта длины фейда, если хвост режется слотом)
    se = b
    while se > a and abs(x[se - 1]) < thr_start:
        se -= 1
    return a, b


def speech_end(x: array, a: int, b: int) -> int:
    """Конец собственно речи (последний сэмпл выше -45 дБ от пика) в пределах [a, b]."""
    pk = max((abs(v) for v in x[a:b]), default=0) or 1
    thr = pk * (10 ** (SPEECH_START_DB / 20.0))
    e = b
    while e > a and abs(x[e - 1]) < thr:
        e -= 1
    return e


def fade_in_out(seg: array, ms_in: float, ms_out: float) -> None:
    """Косинусные вход/выход (in-place)."""
    n_in = int(OUT_SR * ms_in / 1000.0)
    n_out = int(OUT_SR * ms_out / 1000.0)
    L = len(seg)
    n_in = max(0, min(n_in, L // 2))
    n_out = max(0, min(n_out, L // 2))
    import math as _m
    for i in range(n_in):
        g = 0.5 - 0.5 * _m.cos(_m.pi * i / n_in)
        seg[i] = int(seg[i] * g)
    for i in range(n_out):
        g = 0.5 + 0.5 * _m.cos(_m.pi * (i + 1) / n_out)
        seg[L - 1 - i] = int(seg[L - 1 - i] * g)


def active_rms(seg: array) -> float:
    """RMS активной части (выше RMS_ACTIVE_WIN_DB от пика), в единицах int16."""
    pk = max((abs(v) for v in seg), default=0) or 1
    thr = pk * (10 ** (RMS_ACTIVE_WIN_DB / 20.0))
    s = 0.0
    c = 0
    for v in seg[::3]:
        if abs(v) >= thr:
            s += float(v) * v
            c += 1
    if c == 0:
        return float(pk) / 3.0
    return (s / c) ** 0.5


def rms_norm(seg: array, target_db: float, peak_ceiling_db: float = -1.5) -> tuple[array, float]:
    """Нормирует фразу по активному RMS к target_db; если пик вылезает за peak_ceiling_db —
    урезает усиление по пику. Возвращает (новый массив, применённое усиление в дБ)."""
    r = active_rms(seg) or 1.0
    k = (10 ** (target_db / 20.0)) * 32768.0 / r
    # потолок по пику
    pk = max((abs(v) for v in seg), default=0) or 1
    k_max = (10 ** (peak_ceiling_db / 20.0)) * 32767.0 / pk
    if k > k_max:
        k = k_max
    out = array("h", [max(-32767, min(32767, int(v * k))) for v in seg])
    return out, 20.0 * (k and __import__("math").log10(k))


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
              f"режим: {'FIT=1 (черновик, сжатие в слот)' if fit_mode else 'FIT=0 (без сжатия)'}",
              "v2.1: естественные хвосты фраз, косинусные входы/выходы, выравнивание по активному RMS", ""]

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
                # в v2.0 фразы идут «натуральной» длиной: слот = до начала следующей фразы
                t0 = bar_t0 + frac * BAR
                slot = next_start.get(name, (TOTAL_BARS + 1) * BAR) - t0
                # --- v2.1: естественный хвост + плавные вход/выход + выравнивание по активному RMS
                a, b = speech_bounds(x)
                slot_sm = int(round(slot * OUT_SR))
                nat_len = b - a
                natural_tail = nat_len <= slot_sm
                if natural_tail:
                    seg = x[a:b]
                    fade_in_out(seg, FADE_IN_MS, FADE_OUT_TAIL_MS)
                    tail_ms = FADE_OUT_TAIL_MS
                else:
                    end = a + slot_sm
                    seg = x[a:end]
                    se = speech_end(x, a, end)   # где кончилась речь (относительно всего файла)
                    room_ms = (end - se) / OUT_SR * 1000.0   # сколько «хвоста» осталось до границы слота
                    fo = min(FADE_OUT_CUT_MAX_MS, max(FADE_OUT_CUT_MIN_MS, room_ms))
                    fo = min(fo, (len(seg) / OUT_SR) * 1000.0 * 0.5)
                    # фейд начинается ПОСЛЕ конца речи: слово не задеваем (если хвоста меньше 12 мс — фейдим как есть)
                    body_ms = (se - a) / OUT_SR * 1000.0
                    fade_in_out(seg, FADE_IN_MS, 0.0)
                    if fo > 0.5:
                        n_fo = int(OUT_SR * fo / 1000.0)
                        n_fo = min(n_fo, len(seg))
                        if n_fo > 1:
                            import math as _m
                            # усечённый косинус: от 1 до 0, начинается после конца речи (body_ms)
                            start = max(0, int(OUT_SR * body_ms / 1000.0))
                            n_fo = min(n_fo, len(seg) - start)
                            for i in range(n_fo):
                                g = 0.5 + 0.5 * _m.cos(_m.pi * (i + 1) / n_fo)
                                seg[start + i] = int(seg[start + i] * g)
                            # всё, что после фейда (не должно быть), обнуляем
                            for i in range(start + n_fo, len(seg)):
                                seg[i] = 0
                    tail_ms = fo
                seg, gain_db = rms_norm(seg, target_rms_db(name))
                x = seg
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
                tail_kind = f"хвост {tail_ms:.0f} мс" if natural_tail else f"хвост срезан слотом, спад {tail_ms:.0f} мс"
                rms_db = 20 * (active_rms(x) / 32768.0 and __import__('math').log10(active_rms(x) / 32768.0)) if active_rms(x) > 0 else -99
                report.append(f"{name:14s} такт {bar:2d}  старт {t0:7.3f} с  длит {dur:5.2f} с  слот {slot:4.2f} с  RMS(акт) {rms_db:6.1f} дБ  {tail_kind}  {flag}")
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
