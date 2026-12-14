"""Пробная стыковка: инструментал + голос Отголоска (без вокального чейна) → preview/mix_test.mp3.

Это КОНТРОЛЬНЫЙ ТЕСТ (не финальный микс): проверяем, что голос ложится по сетке и что
уровни/частоты не конфликтуют. Полный вокальный чейн (HPF, EQ, компрессор, реверб, дилей,
автоматизация по секциям) — следующий этап (`track_production/voice/…` + `03_mix_and_master_guide.md`).

Запуск (из track_production/music):
    python -m engine.mix_test
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from . import core as C

HERE = Path(__file__).resolve().parent.parent          # track_production/music
VOICE_DIR = HERE.parent / "voice" / "assembled"
OUT = HERE / "out"
PREVIEW = HERE / "preview"


def resample_to(x: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    from scipy import signal
    g = np.gcd(src_sr, dst_sr)
    up, down = dst_sr // g, src_sr // g
    return signal.resample_poly(x, up, down, axis=0).astype(np.float32)


def main():
    inst_path = OUT / "instrumental_v1.wav"
    inst, sr_i = sf.read(str(inst_path), dtype="float32")
    assert sr_i == C.SR, f"ожидался SR {C.SR}, получен {sr_i}"
    vpath = VOICE_DIR / "vocal_grid_stem.wav"
    if not vpath.exists():
        raise SystemExit("нет vocal_grid_stem.wav — сначала: python track_production/voice/build_vocal_grid.py")
    vox, sr_v = sf.read(str(vpath), dtype="float32")
    if sr_v != C.SR:
        vox = resample_to(vox, sr_v, C.SR)
    n = min(len(inst), len(vox))
    inst, vox = inst[:n], vox[:n]

    # лёгкий «контрольный» чейн гостя (по 03_mix_and_master_guide.md §3, укороченный):
    # HPF 100 Гц, тёплый полк 180 Гц, воздух 10 кГц, компрессор 3:1, Plate 1.6 с (wet 16%)
    v = C.eq(vox, ("highpass", 100.0, 0.7), ("lowshelf", 180.0, 2.0, 0.7),
             ("peak", 3400.0, 1.5, 1.2), ("highshelf", 10000.0, 2.0, 0.7))
    v = C.compressor(v, threshold_db=-22.0, ratio=2.5, attack=0.015, release=0.09, makeup_db=6.0)
    ir = C.make_ir(rt60=1.6, pre_delay=0.015, hpf_freq=200.0, lpf_freq=9000.0, seed=91)
    v = C.reverb_mix(v, ir, wet=0.16)
    # уровень: голос впереди бита в Verse 2 (по гайду — вровень/на 0.5–1 дБ впереди лида).
    # инструментал −13.5 LUFS; голос нормализуем по RMS активных мест до −16.5 dBFS RMS.
    p = float(np.max(np.abs(v))) + 1e-12
    act = np.abs(v) > p * 0.02
    r = float(np.sqrt(np.mean(v[act] ** 2))) + 1e-12
    v *= np.float32(C.db(-16.0) / r)

    # автоматизация гостя: в 66–74 — тише на 4 дБ (растворяется), в Hook 2 ad-lib уже тихие в исходнике
    i0, i1 = C.pos(66, 1), C.pos(75, 1)
    v[i0:i1] *= np.linspace(1.0, C.db(-4.0), i1 - i0, dtype=np.float32)[:, None]

    mix = inst + v
    pk = C.peak_db(mix)
    if pk > -1.0:
        mix *= np.float32(C.db(-1.0 - pk))
    # мягкая нормализация до −14 LUFS (цель стриминга)
    l = C.lufs_integrated(mix)
    mix *= np.float32(C.db(-14.0 - l))
    mix = C.limiter(mix, ceiling_db=-1.0, lookahead=0.004, release=0.09)

    PREVIEW.mkdir(parents=True, exist_ok=True)
    out_wav = OUT / "mix_test_v1.wav"
    sf.write(str(out_wav), np.clip(mix, -1, 1), C.SR, subtype="PCM_16")
    try:
        sf.write(str(PREVIEW / "mix_test_v1.mp3"), np.clip(mix, -1, 1), C.SR, format="MP3", subtype="MPEG_LAYER_III")
    except Exception as e:
        print("MP3 не записан:", e)
    print(f"mix_test: {len(mix)/C.SR:.3f} с, LUFS {C.lufs_integrated(mix):.2f}, peak {C.peak_db(mix):.2f} dBFS")
    print("→", out_wav)


if __name__ == "__main__":
    main()
