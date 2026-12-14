"""Диагностика инструментала: громкость/спектр/стерео по секциям + спектрограмма.

Запуск: python -m engine.analyze [путь_к_wav]
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from . import core as C

HERE = Path(__file__).resolve().parent.parent

SECTIONS = [
    ("Intro 1–8", 1, 9),
    ("Verse1 9–24", 9, 25),
    ("PreHook 25–28", 25, 29),
    ("Hook1 29–36", 29, 37),
    ("Break 37–40", 37, 41),
    ("StopTime 41–42", 41, 43),
    ("Verse2 43–74", 43, 75),
    ("Hook2 75–82", 75, 83),
    ("Bridge 83–90", 83, 91),
    ("Hook3 91–103", 91, 104),
    ("Outro 104–115", 104, 116),
]


def band_energy(x: np.ndarray, sr: int = C.SR) -> dict[str, float]:
    """Доля энергии по полосам (моно-сумма): sub<60, low 60-250, mid 250-2k, hi 2k-8k, air>8k."""
    m = x.mean(axis=1).astype(np.float64)
    n = min(len(m), 1 << 21)
    X = np.fft.rfft(m[:n] * np.hanning(n))
    P = np.abs(X) ** 2
    f = np.fft.rfftfreq(n, 1.0 / sr)
    tot = P.sum() + 1e-20
    edges = [("sub<60", 0, 60), ("low 60-250", 60, 250), ("mid 250-2k", 250, 2000),
             ("hi 2k-8k", 2000, 8000), ("air>8k", 8000, sr / 2)]
    out = {}
    for name, a, b in edges:
        out[name] = float(P[(f >= a) & (f < b)].sum() / tot)
    return out


def corr(x: np.ndarray) -> float:
    if x.ndim < 2:
        return 1.0
    a, b = x[:, 0].astype(np.float64), x[:, 1].astype(np.float64)
    d = np.sqrt(np.sum(a * a) * np.sum(b * b)) + 1e-20
    return float(np.sum(a * b) / d)


def main(path: str | None = None):
    p = Path(path) if path else HERE / "out" / "instrumental_v1.wav"
    import soundfile as sf
    x, sr = sf.read(str(p), dtype="float32")
    print(f"файл: {p.name}  sr={sr}  len={len(x)/sr:.3f}s  peak={C.peak_db(x):.2f} dBFS  LUFS={C.lufs_integrated(x):.2f}")
    print(f"{'секция':16s} {'RMS dB':>7s} {'LUFS':>7s} {'peak':>6s} {'corr':>6s} | {'sub':>5s} {'low':>5s} {'mid':>5s} {'hi':>5s} {'air':>5s}")
    for name, b0, b1 in SECTIONS:
        i0, i1 = C.pos(b0, 1), min(len(x), C.pos(b1, 1))
        seg = x[i0:i1]
        if len(seg) < sr // 4:
            continue
        be = band_energy(seg, sr)
        print(f"{name:16s} {C.rms_db(seg):7.1f} {C.lufs_integrated(seg):7.1f} {C.peak_db(seg):6.1f} {corr(seg):6.2f} | "
              f"{be['sub<60']*100:5.1f} {be['low 60-250']*100:5.1f} {be['mid 250-2k']*100:5.1f} {be['hi 2k-8k']*100:5.1f} {be['air>8k']*100:5.1f}")
    # тишина/паузы
    print("\nпроверка гейтов (RMS 0.25 с окном):")
    for name, bar, beat in [("конец Intro (8.4)", 8, 4.2), ("PreHook 28.9", 28, 4.7), ("Stop-time 41.5", 41, 2.5),
                            ("Stop-time 41.9", 41, 3.8), ("Bridge 90.6", 90, 3.0), ("V1 бар20 пауза", 20, 3.5),
                            ("V1 бар24 пауза", 24, 3.5), ("после 74-го (пауза)", 75, 1.0)]:
        i = C.pos(bar, beat)
        seg = x[i:i + int(0.25 * sr)]
        print(f"  {name:22s} RMS {C.rms_db(seg):6.1f} dB")
    # спектрограмма
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from scipy import signal as sg
        f, t, S = sg.spectrogram(x.mean(axis=1), fs=sr, nperseg=4096, noverlap=3072)
        fig, ax = plt.subplots(figsize=(16, 5), dpi=110)
        ax.pcolormesh(t, f, 10 * np.log10(S + 1e-12), shading="auto", vmin=-110, vmax=-30, cmap="magma")
        ax.set_yscale("symlog", linthresh=100)
        ax.set_ylim(20, 16000)
        ax.set_xlabel("сек"); ax.set_ylabel("Гц")
        for nm, b0, _ in SECTIONS:
            ax.axvline(C.bar_to_sec(b0), color="cyan", lw=0.6, alpha=0.6)
        fig.tight_layout()
        outp = HERE / "preview" / "spectrogram_v1.png"
        fig.savefig(outp)
        print("спектрограмма:", outp)
    except Exception as e:
        print("спектрограмма не построена:", e)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
