"""Сведение и мастеринг инструментала «Тишина Царя» → WAV/MP3 + отчёт.

Запуск (из папки track_production/music):
    python -m engine.render            # полный рендер (WAV + MP3 + report)
    python -m engine.render --quick    # фрагмент 25–45 такты для быстрой проверки

Память: шины по 80 МБ (208 с × 48 кГц × стерео float32). Поэтому обработка идёт
стадиями; сырые шины освобождаются сразу после обработки (del), аккумуляция — in-place.
"""
from __future__ import annotations

import json
import resource
import sys
import time
from pathlib import Path

import numpy as np

from . import core as C
from . import arrange as A

try:
    import soundfile as sf
except Exception:  # pragma: no cover
    sf = None

# Баланс шин (дБ относительно нормализованных шин). Общий для render и debug.
BUS_GAINS = {
    "drums": 7.5, "b808": -3.0, "bsaw": -3.0,
    "lead": 8.5, "pad": -2.5, "choir": 0.0, "fx": 0.0, "atmo": -6.0,
    "hall": -7.5, "plate": -6.0, "delay": -2.0,
}

HERE = Path(__file__).resolve().parent.parent
OUT = HERE / "out"
PREVIEW = HERE / "preview"
N = C.N_TOTAL


# ----------------------------------------------------------------------------- утилиты
def mem_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def section_curve(points: list[tuple[float, float]]) -> np.ndarray:
    """Кусочно-линейная в дБ кривая по (такт 1-based, дБ); (N,1) float32."""
    xs = np.array([C.bar_to_sec(p[0]) * C.SR for p in points], dtype=np.float64)
    ys = np.array([p[1] for p in points], dtype=np.float64)
    db_curve = np.interp(np.arange(N, dtype=np.float64), xs, ys)
    return (10.0 ** (db_curve / 20.0)).astype(np.float32)[:, None]


def scale_inplace(x: np.ndarray, gain_db: float) -> np.ndarray:
    x *= np.float32(C.db(gain_db))
    return x


def apply_auto(x: np.ndarray, curve: np.ndarray) -> np.ndarray:
    x *= curve
    return x


# ----------------------------------------------------------------------------- стадии
def stage_drums(buses, tick):
    tick("барабаны…")
    raw = buses.pop("kick")
    k = C.eq(raw, ("highpass", 24.0, 0.7), ("lowshelf", 55.0, 2.0, 0.7),
             ("peak", 250.0, -3.0, 1.0), ("peak", 3200.0, 1.5, 1.0))
    del raw
    k = C.soft_clip(k, 1.35)
    k = C.compressor(k, threshold_db=-10.0, ratio=3.0, attack=0.004, release=0.08, makeup_db=1.0)
    kick_trig = k.copy()                    # для сайдчейна (не трогаем)
    kick_trig = kick_trig.max(axis=1).astype(np.float32)

    raw = buses.pop("snare")
    sn = C.eq(raw, ("highpass", 170.0, 0.7), ("peak", 3500.0, 3.5, 1.0),
              ("peak", 260.0, 2.0, 1.0), ("highshelf", 9000.0, 2.0, 0.7))
    del raw
    sn = C.soft_clip(sn, 1.6)
    sn = C.compressor(sn, threshold_db=-12.0, ratio=4.0, attack=0.002, release=0.09, makeup_db=1.5)
    ir_plate = C.make_ir(rt60=1.05, pre_delay=0.012, hpf_freq=350.0, lpf_freq=7500.0, seed=71)
    sn = C.reverb_mix(sn, ir_plate, wet=0.10)
    del ir_plate

    raw = buses.pop("hats")
    h = C.eq(raw, ("highpass", 1800.0, 0.7), ("peak", 5200.0, 1.5, 0.9), ("highshelf", 9000.0, 1.5, 0.7))
    del raw
    h = C.compressor(h, threshold_db=-16.0, ratio=2.5, attack=0.001, release=0.05, makeup_db=0.5)

    raw = buses.pop("perc")
    pc = C.eq(raw, ("highpass", 280.0, 0.7), ("peak", 1500.0, 1.5, 1.0))
    del raw
    ir_small = C.make_ir(rt60=1.8, pre_delay=0.02, hpf_freq=400.0, lpf_freq=6000.0, seed=72)
    pc = C.reverb_mix(pc, ir_small, wet=0.08)
    del ir_small

    # сумма: кик — «монолит», снейр — выстрел, хэты — искры, перкуссия — металл
    drums = k                                   # переиспользуем буфер кика как аккумулятор
    sn *= np.float32(C.db(6.5)); drums += sn; del sn
    h *= np.float32(C.db(5.0)); drums += h; del h
    pc *= np.float32(C.db(3.5)); drums += pc; del pc

    # параллельная компрессия (glue)
    glue = C.compressor(drums, threshold_db=-16.0, ratio=4.0, attack=0.012, release=0.14, makeup_db=6.0)
    glue *= np.float32(0.22)
    drums += glue
    del glue
    drums = C.limiter(drums, ceiling_db=-1.0, lookahead=0.003, release=0.05)
    tick(f"  барабаны готовы (maxrss {mem_mb():.0f} МБ)")
    return drums, kick_trig


def stage_bass(buses, tick, kick_trig):
    tick("бас: 808 и saw-бас…")
    sc = C.sidechain_env(kick_trig, depth_db=-3.0, hold=0.012, release=0.11)
    del kick_trig

    raw = buses.pop("b808")
    b8 = C.eq(raw, ("highpass", 22.0, 0.7), ("peak", 220.0, -3.0, 1.0), ("lowshelf", 60.0, 2.0, 0.7))
    del raw
    b8 = C.compressor(b8, threshold_db=-8.0, ratio=2.5, attack=0.008, release=0.16, makeup_db=1.0)
    b8 *= sc
    # моно ниже 120 Гц (side сохраняем)
    mid = 0.5 * (b8[:, 0] + b8[:, 1])
    low = C.filt(C.stereo(mid), "lowpass", 120.0, 0.7)[:, 0]
    del mid
    side = 0.5 * (b8[:, 0] - b8[:, 1])
    b8[:, 0] = low + side
    b8[:, 1] = low - side
    del low, side
    b8 = C.soft_clip(b8, 1.5)
    b8 = C.limiter(b8, ceiling_db=-0.5, lookahead=0.003, release=0.06)

    raw = buses.pop("bsaw")
    bs = C.eq(raw, ("highpass", 80.0, 0.7), ("peak", 420.0, 1.5, 1.0),
              ("peak", 1400.0, 2.0, 1.2), ("lowshelf", 70.0, -5.0, 0.7))
    del raw
    bs = C.soft_clip(bs, 1.8)
    bs *= sc
    del sc
    tick(f"  бас готов (maxrss {mem_mb():.0f} МБ)")
    return b8, bs


def stage_synths(buses, tick):
    tick("лид, пэд, хор, fx, атмосфера…")
    # ------------------------------------------------ лид
    raw = buses.pop("lead")
    ld = C.eq(raw, ("highpass", 160.0, 0.7), ("peak", 2800.0, 1.5, 0.9), ("highshelf", 7000.0, 1.0, 0.7))
    del raw
    ld = C.compressor(ld, threshold_db=-18.0, ratio=2.5, attack=0.012, release=0.12, makeup_db=1.0)
    apply_auto(ld, section_curve([(1, -8.0), (24, -8.0), (25, -6.0), (28.7, -3.0), (29, 0.0),
                                  (36.5, 0.0), (37, -4.0), (40.8, -4.0), (43, -3.0), (74.9, -3.0),
                                  (75, 0.0), (82.9, 0.0), (83, -6.0), (90.9, -6.0), (91, 0.5),
                                  (103, 0.5), (104, -2.0), (115, -3.0)]))

    # ------------------------------------------------ пэд (автоматизация LP по секциям — срезами)
    raw = buses.pop("pad")
    pd = C.eq(raw, ("highpass", 160.0, 0.7), ("highpass", 160.0, 0.7),
              ("peak", 320.0, -2.0, 1.0), ("peak", 900.0, 1.5, 1.0), ("highshelf", 5000.0, 2.0, 0.7))
    del raw
    # интро: LP 1200 → открытие к 9-му
    i0, i1 = C.pos(1, 1), C.pos(9, 1)
    w = np.linspace(0.0, 1.0, i1 - i0, dtype=np.float32)[:, None] ** 1.5
    seg = C.lpf(pd[i0:i1], 1200.0, 0.7, order=2)
    pd[i0:i1] = seg * (1 - w) + pd[i0:i1] * w
    del seg, w
    # Break 37–40: LP 800, открытие к 43
    i0, i1 = C.pos(37, 1), C.pos(43, 1)
    w = np.linspace(0.0, 1.0, i1 - i0, dtype=np.float32)[:, None]
    seg = C.lpf(pd[i0:i1], 800.0, 0.7, order=2)
    pd[i0:i1] = seg * (1 - w) + pd[i0:i1] * w
    del seg, w
    # Bridge 83–90: LP 600, открытие к 91
    i0, i1 = C.pos(83, 1), C.pos(91, 1)
    w = np.linspace(0.0, 1.0, i1 - i0, dtype=np.float32)[:, None]
    seg = C.lpf(pd[i0:i1], 600.0, 0.7, order=2)
    pd[i0:i1] = seg * (1 - w) + pd[i0:i1] * w
    del seg, w
    # Outro 104–115: гаснет в LP 900
    i0, i1 = C.pos(104, 1), N
    w = np.linspace(0.0, 1.0, i1 - i0, dtype=np.float32)[:, None]
    seg = C.lpf(pd[i0:i1], 900.0, 0.7, order=2)
    pd[i0:i1] = pd[i0:i1] * (1 - 0.8 * w) + seg * (0.8 * w)
    del seg, w
    # Verse 2: пэд «впереди» (+2 дБ)
    pd[C.pos(43, 1):C.pos(75, 1)] *= np.float32(C.db(2.0))
    # затухание пэда в круге IV (66–74): -1.5 дБ постепенно
    i0, i1 = C.pos(66, 1), C.pos(75, 1)
    pd[i0:i1] *= np.linspace(1.0, C.db(-2.5), i1 - i0, dtype=np.float32)[:, None]

    # ------------------------------------------------ хор
    raw = buses.pop("choir")
    ch = C.eq(raw, ("highpass", 220.0, 0.7), ("peak", 900.0, 1.5, 1.0), ("highshelf", 6000.0, 1.5, 0.7))
    del raw
    ir_choir = C.make_ir(rt60=3.2, pre_delay=0.03, hpf_freq=350.0, lpf_freq=6000.0, seed=73)
    wchoir = C.convolve_ir(ch, ir_choir)
    del ir_choir
    ch *= np.float32(0.72)
    wchoir *= np.float32(0.28)
    ch += wchoir
    del wchoir

    # ------------------------------------------------ fx
    raw = buses.pop("fx")
    fxb = C.eq(raw, ("highpass", 30.0, 0.7))
    del raw

    # ------------------------------------------------ атмосфера
    raw = buses.pop("atmo")
    atm = C.eq(raw, ("highpass", 26.0, 0.7), ("peak", 60.0, 1.0, 1.0))
    del raw
    apply_auto(atm, section_curve([(1, 0.0), (8.9, 0.0), (9, -1.0), (25, -3.0), (29, -8.0),
                                   (36.9, -8.0), (37, 0.0), (42.9, 0.0), (43, -6.0), (74.9, -6.0),
                                   (75, -10.0), (82.9, -10.0), (83, 0.0), (90.9, 0.0), (91, -9.0),
                                   (103, -9.0), (104, -1.0), (115, 0.0)]))

    # ------------------------------------------------ сенды → свёртка
    raw = buses.pop("send_hall")
    ir_hall = C.make_ir(rt60=2.4, pre_delay=0.02, hpf_freq=250.0, lpf_freq=6000.0, seed=74)
    hall_wet = C.convolve_ir(raw, ir_hall)
    del raw, ir_hall

    raw = buses.pop("send_delay")
    ir_mem = C.make_ir(rt60=1.6, pre_delay=0.015, hpf_freq=200.0, lpf_freq=9000.0, seed=75)
    plate_wet = C.convolve_ir(raw, ir_mem)
    del ir_mem
    # дилей 1/4 пинг-понг из того же сенда
    src = C.hpf(raw, 350.0)
    del raw
    d = C.n_of(C.BEAT)
    delay_wet = np.zeros((N, 2), dtype=np.float32)
    if d < N:
        delay_wet[d:, 0] = src[:-d, 1]
        delay_wet[d:, 1] = src[:-d, 0]
    del src
    delay_wet = C.lpf(delay_wet, 4500.0)

    tick(f"  синты/сенды готовы (maxrss {mem_mb():.0f} МБ)")
    return {"lead": ld, "pad": pd, "choir": ch, "fx": fxb, "atmo": atm,
            "hall": hall_wet, "plate": plate_wet, "delay": delay_wet}


def build_mix(verbose: bool = True):
    t0 = time.time()
    log = print if verbose else (lambda *a, **k: None)

    def tick(msg):
        log(f"[{time.time() - t0:6.1f}s] {msg}")

    tick("генерирую шины (синтез)…")
    buses = A.build_all()
    tick(f"  шины готовы (maxrss {mem_mb():.0f} МБ)")

    drums, kick_trig = stage_drums(buses, tick)
    b8, bs = stage_bass(buses, tick, kick_trig)
    syn = stage_synths(buses, tick)
    assert not buses, f"остались неиспользованные шины: {list(buses.keys())}"
    # баланс шин (дБ относительно нормализованных шин: пик -1.5 для барабанов, -2 для баса, -3..-4 для синтов)
    BUS_GAIN = BUS_GAINS
    drums *= np.float32(C.db(BUS_GAIN["drums"]))
    b8 *= np.float32(C.db(BUS_GAIN["b808"]))
    bs *= np.float32(C.db(BUS_GAIN["bsaw"]))
    for kk in ("lead", "pad", "choir", "fx", "atmo", "hall", "plate", "delay"):
        syn[kk] *= np.float32(C.db(BUS_GAIN[kk]))
    tick(f"  всё сведено в шины (maxrss {mem_mb():.0f} МБ)")

    # ---------------------------------------------------------------- баланс секций
    hook_auto = section_curve([(1, -6.0), (28.9, -6.0), (29, 0.0), (36.9, 0.0), (37, -10.0),
                               (42.9, -10.0), (43, -5.0), (74.9, -5.0), (75, 0.4), (82.9, 0.4),
                               (83, -12.0), (90.9, -12.0), (91, 1.0), (103.9, 1.0), (104, -1.5),
                               (115, -5.0)])
    drums *= hook_auto
    b8 *= hook_auto
    bs *= hook_auto
    del hook_auto

    # ---------------------------------------------------------------- сумма (in-place)
    tick("суммирую…")
    mix = drums
    mix += b8; del b8
    mix += bs; del bs
    mix += syn["lead"]; del syn["lead"]
    mix += syn["pad"]; del syn["pad"]
    mix += syn["choir"]; del syn["choir"]
    mix += syn["fx"]; del syn["fx"]
    mix += syn["atmo"]; del syn["atmo"]
    mix += syn["hall"]; del syn["hall"]
    mix += syn["plate"]; del syn["plate"]
    mix += syn["delay"]; del syn["delay"]
    del syn
    mix = mix.astype(np.float32)
    mix = mix[:C.TRACK_N]      # ровно 200.000 с
    # пост-гейт: те же обрывы, но уже ПОСЛЕ ревербов/дилеев — чтобы паузы были настоящей тишиной
    mix *= A.make_gate()[:C.TRACK_N, None]
    tick(f"  сумма готова: peak {C.peak_db(mix):.1f} dBFS, maxrss {mem_mb():.0f} МБ")

    # ---------------------------------------------------------------- мастер-чейн
    tick("мастер: glue-компрессор, EQ, лимитер…")
    # 1) привести сумму к пику -3 дБ, чтобы клиппер/компрессор работали в разумном диапазоне
    pk0 = C.peak_db(mix)
    mix *= np.float32(C.db(-3.0 - pk0))
    tick(f"  pre-master: peak {pk0:.1f} → -3.0 dBFS")
    # 2) glue-компрессор
    mix = C.compressor(mix, threshold_db=-16.0, ratio=2.0, attack=0.03, release=0.18, makeup_db=1.5)
    # 3) EQ мастера
    mix = C.eq(mix, ("highpass", 25.0, 0.7), ("peak", 250.0, -1.2, 1.0),
               ("highshelf", 8000.0, 2.2, 0.7), ("peak", 3000.0, 0.8, 0.8), ("peak", 9000.0, 1.2, 1.0))
    # 4) мягкий клиппер (лёгкая сатурация верхов)
    mix = C.soft_clip(mix, 1.12)
    # 5) нормализация по LUFS и лимитер с диагностикой
    l0 = C.lufs_integrated(mix)
    target = -13.5
    tick(f"  LUFS после компрессора/клиппера: {l0:.2f}; целюсь в {target}")
    for attempt in range(3):
        mix *= np.float32(C.db(target - C.lufs_integrated(mix)))
        pk_before = C.peak_db(mix)
        mix = C.limiter(mix, ceiling_db=-1.0, lookahead=0.004, release=0.09)
        l_now = C.lufs_integrated(mix)
        tick(f"  проход {attempt + 1}: peak до лимитера {pk_before:.2f} dBFS (GR {pk_before - (-1.0):.2f} дБ) → LUFS {l_now:.2f}")
        if abs(l_now - target) < 0.15:
            break
    l2 = C.lufs_integrated(mix)
    tick(f"  LUFS: {l2:.2f}, peak {C.peak_db(mix):.2f} dBFS, длина {len(mix) / C.SR:.3f} с")

    meta = {"lufs": round(l2, 2), "peak_db": round(C.peak_db(mix), 2), "length_sec": round(len(mix) / C.SR, 3),
            "bpm": C.BPM, "bars": C.TOTAL_BARS, "render_sec": round(time.time() - t0, 1),
            "maxrss_mb": round(mem_mb(), 0)}
    return mix, meta


def save_outputs(mix: np.ndarray, meta: dict):
    OUT.mkdir(parents=True, exist_ok=True)
    PREVIEW.mkdir(parents=True, exist_ok=True)
    if sf is None:
        raise RuntimeError("soundfile не установлен")
    wav_path = OUT / "instrumental_v1.wav"
    sf.write(str(wav_path), np.clip(mix, -1, 1), C.SR, subtype="PCM_16")
    try:
        mp3_path = PREVIEW / "instrumental_v1.mp3"
        sf.write(str(mp3_path), np.clip(mix, -1, 1), C.SR, format="MP3", subtype="MPEG_LAYER_III")
    except Exception as e:  # pragma: no cover
        print("MP3 не записан:", e)
    with open(OUT / "instrumental_v1_report.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    return wav_path


def main(quick: bool = False):
    mix, meta = build_mix()
    if quick:
        i0, i1 = C.pos(25, 1), C.pos(45, 1)
        seg = mix[i0:i1]
        PREVIEW.mkdir(parents=True, exist_ok=True)
        sf.write(str(PREVIEW / "quick_25_45.wav"), np.clip(seg, -1, 1), C.SR, subtype="PCM_16")
        print("quick segment saved:", round(len(seg) / C.SR, 2), "s")
        return
    p = save_outputs(mix, meta)
    print("saved", p, meta)


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
