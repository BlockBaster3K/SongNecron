"""Финальный микс v9: инструментал v2 + Некроны v6 + Отголосок + «Разбуди…» — **вокально-ориентированная полировка**.

Запуск (из track_production/music):
    python -m engine.mix_v9

Читает:
    out/instrumental_v4.wav                       — минусовка v2 (−13.55 LUFS, 48 кГц, 200.000 с; смычковый слой,
                                                    обратные наезды, импакты, ширина — см. 08_instrumental_v2.md)
    ../voice/assembled_nekron/nekron_grid_stem_v6.wav — Хронист / Царь / толпа / шёпот (build_nekron_grid_v6.py, 69 строк)
    ../voice/assembled/vocal_grid_stem.wav        — Отголосок, гость (build_vocal_grid.py, 44.1 кГц)
    ../voice/gen_otgolosok/adlib_razbudi.wav      — «Разбуди…» в 115 (шёпот Отголоска, Q10)

Отличия v9 от v8 — **мотив-визитка и детали** (идеи C и D из `10 §5`):
  * инструментал **v4** (`arrange_v4.py`): тема в интро (виолончельный регистр, LP 900, далеко) и ответ колоколом
    в аутро 104–105 — арка мотива замыкается; **+1.2 дБ саба** в 50 Гц на шине 808 (низ был на 0.4 дБ ниже 60–120).
  * **де-эссер гостя** (5–9 кГц, 3:1 по огибающей полосы): «с» перестают заостряться.
  * **телефонная строка**: бар 19 «Мы получили вечность. Мы не дышим.» — полоса 420–3300 + лёгкая перегрузка,
    уровень выровнен по mid (эффект «связи», а не провала).
  * **дилей-броски**: хвост каждой хуковой строки улетает в 3/16 (3 повтора, вправо) — −13 дБ под суммой.
  * **фикс Царя** (бар 90): −0.5 дБ на 3 кГц на окне строки — ASR-просадка из v6 была из-за пресенса на низком голосе.
  * мастер и автоматизация секций v7/v8 — без изменений.

Экспорт: out/mix_v9.wav (48 кГц PCM16) + preview/mix_v9.mp3 (192k) + out/mix_v9_report.json + preview/mix_v9_lines.json.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import os
import numpy as np
import soundfile as sf

from . import core as C

HERE = Path(__file__).resolve().parent.parent          # track_production/music
VOICE = HERE.parent / "voice"
OUT = HERE / "out"
PREVIEW = HERE / "preview"
NEKRON_DIR = VOICE / "assembled_nekron"
ASSEMBLED = VOICE / "assembled"
GEN = VOICE / "gen_otgolosok"

SLOTS = {0: "Intro", 1: "V1", 2: "PreHook", 3: "Hook1", 4: "Break", 5: "Stop", 6: "V2", 7: "Hook2",
         8: "Bridge", 9: "Hook3", 10: "Outro"}


def resample_to(x: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    from scipy import signal
    g = int(np.gcd(src_sr, dst_sr))
    return signal.resample_poly(x, dst_sr // g, src_sr // g, axis=0).astype(np.float32)


def fit_len(x: np.ndarray, n: int) -> np.ndarray:
    if len(x) == n:
        return x
    if len(x) > n:
        return x[:n]
    return np.concatenate([x, np.zeros((n - len(x), x.shape[1]), dtype=np.float32)], axis=0)


def mid_active_db(x: np.ndarray, lo: float = 300.0, hi: float = 4000.0) -> float:
    y = C.stereo(x)
    m = y.mean(axis=1)
    pk = float(np.max(np.abs(m))) + 1e-12
    act = np.abs(m) > pk * C.db(-30.0)
    if int(act.sum()) < 64:
        act = np.ones(m.shape[0], dtype=bool)
    b = C.lpf(C.hpf(y, lo), hi).mean(axis=1)
    return float(10.0 * np.log10(float(np.mean(b[act] ** 2)) + 1e-20))


def section_marks():
    """Границы секций (такты 1-based): [(имя, t0, t1), ...]."""
    bounds = [(1, 9, "Intro"), (9, 25, "V1"), (25, 29, "PreHook"), (29, 37, "Hook1"), (37, 41, "Break"),
              (41, 43, "Stop"), (43, 75, "V2"), (75, 83, "Hook2"), (83, 91, "Bridge"), (91, 104, "Hook3"),
              (104, 116, "Outro")]
    return [(nm, (b0 - 1) * C.BAR, (b1 - 1) * C.BAR) for (b0, b1, nm) in bounds]


def section_lufs_db(inst: np.ndarray, t0: float, t1: float) -> dict:
    a, b = int(t0 * C.SR), min(len(inst), int(t1 * C.SR))
    seg = inst[a:b]
    return {"rms": round(C.rms_db(seg), 1), "lufs": round(C.lufs_integrated(seg), 1), "mid": round(mid_active_db(seg), 1)}


# ----------------------------------------------------------------------------- гость: полный чейн §3
def guest_chain(vox: np.ndarray) -> np.ndarray:
    """Отголосок по 03 §3. vox — стерео 48 кГц, 200 с. Возвращает ту же длину."""
    n = len(vox)
    v = C.eq(vox,
             ("highpass", 100.0, 0.707),
             ("lowshelf", 180.0, 2.0, 0.7),
             ("peak", 500.0, 1.5, 0.9),
             ("peak", 300.0, -2.0, 2.0),
             ("peak", 3500.0, 1.5, 1.2),
             ("highshelf", 10000.0, 2.0, 0.7),
             ("peak", 6500.0, -3.0, 1.5))
    v = C.compressor(v, threshold_db=-22.0, ratio=3.0, attack=0.015, release=0.090, knee_db=6.0, makeup_db=6.0)
    # Tube-сатурация 15–20 %
    v = C.soft_clip(v * np.float32(1.36), 1.25) * np.float32(1.0 / 1.36)
    v = C.eq(v, ("peak", 7000.0, -2.0, 1.5))
    # стерео-дубл: ±6 центов (ре-сэмпл на 1 ± 6/1200), задержки 12/18 мс, L/R ±15 %
    from scipy import signal as _sg
    dup_l = _sg.resample_poly(v, 300, 301, axis=0).astype(np.float32)   # −5.76 цента (медленнее/ниже)
    dup_r = _sg.resample_poly(v, 301, 300, axis=0).astype(np.float32)   # +5.76 цента
    dup_l, dup_r = fit_len(dup_l, n), fit_len(dup_r, n)
    dl, dr = int(0.012 * C.SR), int(0.018 * C.SR)
    wide = v.copy()
    wide[dl:, 0] = v[dl:, 0] * np.float32(0.85) + dup_l[: n - dl, 1] * np.float32(0.15)
    wide[dr:, 1] = v[dr:, 1] * np.float32(0.85) + dup_r[: n - dr, 0] * np.float32(0.15)
    v = wide
    # «воздушный» параллельный дубль: HPF 350, +3 дБ 2–5k, под −14 дБ
    air = C.eq(v, ("highpass", 350.0, 0.707), ("peak", 3000.0, 3.0, 1.0), ("peak", 5000.0, 2.0, 1.0))
    air = C.soft_clip(air, 1.1)
    v = v + air * np.float32(C.db(-14.0))
    # «память»: Plate 1.6 с (seed 75, как ir_mem в render.py), сенд 16 % → 28 % в 66–74
    ir_mem = C.make_ir(rt60=1.6, pre_delay=0.015, hpf_freq=200.0, lpf_freq=9000.0, seed=75)
    send = np.full(n, 0.16, dtype=np.float32)
    i0, i1 = C.pos(66, 1), C.pos(75, 1)
    send[i0:i1] = np.linspace(0.16, 0.28, i1 - i0, dtype=np.float32)
    # после 74 (в Hook 2) — без сенда: фраза «обрыв» (в 75-м уже хук)
    send[i1:] = np.minimum(send[i1:], 0.10)
    wet = C.convolve_ir(v, ir_mem, out_len=n)
    wet *= send[:, None]
    v = v + wet
    # delay 1/4 (HPF 350), 14 % — только «хвосты»: лёгким общим сендом
    src = C.lpf(C.hpf(v, 350.0), 4500.0)
    d = int(round(C.BEAT * C.SR))
    dl_out = np.zeros_like(v)
    dl_out[d:, 0] = src[: n - d, 1] * np.float32(0.14)
    dl_out[d:, 1] = src[: n - d, 0] * np.float32(0.14)
    v = v + dl_out
    return v.astype(np.float32)


def razbudi_115() -> np.ndarray:
    """«Разбуди…» в такт 115: шёпот Отголоска (adlib_razbudi.wav), HPF 220, реверб 2.2 с wet 35 %."""
    w, sr = sf.read(str(GEN / "adlib_razbudi.wav"), dtype="float32")
    if w.ndim > 1:
        w = w.mean(axis=1)
    pk = float(np.max(np.abs(w))) + 1e-12
    idx = np.flatnonzero(np.abs(w) > pk * C.db(-45.0))
    a = max(0, int(idx[0] - 0.012 * sr))
    b = min(len(w), int(idx[-1] + 0.30 * sr))
    seg = w[a:b].copy()
    nf = int(0.004 * sr)
    seg[:nf] *= np.linspace(0.0, 1.0, nf, dtype=np.float32)
    seg[-nf:] *= np.linspace(1.0, 0.0, nf, dtype=np.float32)
    x = resample_to(seg, sr, C.SR)
    x = C.stereo(x)
    x = C.eq(x, ("highpass", 220.0, 0.707), ("peak", 3500.0, 2.0, 1.2), ("highshelf", 10000.0, 2.0, 0.7))
    x = C.compressor(x, threshold_db=-24.0, ratio=2.5, attack=0.010, release=0.120, knee_db=6.0, makeup_db=5.0)
    # далёкий зал 2.2 с (hpf 250) wet 35 %
    ir_far = C.make_ir(rt60=2.2, pre_delay=0.020, hpf_freq=250.0, lpf_freq=6000.0, seed=74)
    tail = 1.6
    nt = int(tail * C.SR)
    wet = C.convolve_ir(x, ir_far, out_len=len(x) + nt)
    out = np.zeros((len(x) + nt, 2), dtype=np.float32)
    out[: len(x)] += x * np.float32(0.65)
    out += wet * np.float32(0.35)
    nf = int(0.10 * C.SR)
    out[-nf:] *= np.linspace(1.0, 0.0, nf, dtype=np.float32)[:, None]
    return out


# ----------------------------------------------------------------------------- вокальная полировка v6
def level_lines(nk: np.ndarray, rep_path: Path) -> tuple[np.ndarray, dict]:
    """Выровнять строки стема по громкости: к медиане своей роли, лимит ±1.5 дБ.

    Для чего: в отчёте стема (`report_v6.json`) у каждой строки есть измеренный `mid_db` (активный 300–4к).
    Внутри роли разброс доходит до 3.6 дБ (хук: −17.3 … −20.9) — тихие строки «проваливаются» в минусовке.
    """
    if not rep_path.exists():
        return nk, {}
    d = json.loads(rep_path.read_text(encoding="utf-8"))
    lines = [l for l in d.get("lines", []) if l.get("mid_db") is not None and l.get("t") is not None]
    by_role: dict[str, list[float]] = {}
    for l in lines:
        by_role.setdefault(l["role"], []).append(float(l["mid_db"]))
    med = {r: float(np.median(v)) for r, v in by_role.items()}
    gain = np.ones(len(nk), dtype=np.float32)
    nf = int(0.015 * C.SR)
    applied = {}
    for l in lines:
        g_db = float(np.clip(med[l["role"]] - float(l["mid_db"]), -1.5, 1.5))
        a, b = int(float(l["t"]) * C.SR), min(len(nk), int(float(l["end"]) * C.SR))
        if b - a < nf * 2:
            continue
        seg = np.ones(b - a, dtype=np.float32) * np.float32(C.db(g_db))
        seg[:nf] *= np.linspace(0.0, 1.0, nf, dtype=np.float32)
        seg[-nf:] *= np.linspace(1.0, 0.0, nf, dtype=np.float32)
        # линии не перекрываются, но на такте 90 (Хронист + Царь) — умножаем, а не присваиваем
        gain[a:b] *= seg
        applied[l["lab"]] = round(g_db, 2)
    out = (nk * gain[:, None]).astype(np.float32)
    return out, applied


def nekron_chain(x: np.ndarray) -> np.ndarray:
    """Вокальный чейн Некронов: муть вниз, тело слова и разборчивость вверх, мягкая сатурация."""
    y = C.eq(x, ("highpass", 65.0, 0.707), ("peak", 320.0, -1.0, 1.0),
              ("peak", 800.0, 0.9, 1.2), ("peak", 1100.0, 1.0, 0.8), ("peak", 3000.0, 1.5, 1.0),
              ("highshelf", 9000.0, 1.0, 0.7))
    y = C.compressor(y, threshold_db=-20.0, ratio=2.2, attack=0.008, release=0.10, knee_db=6.0, makeup_db=1.5)
    y = C.soft_clip(y * np.float32(1.12), 1.2) * np.float32(1.0 / 1.12)
    return y.astype(np.float32)


def duck_band(x: np.ndarray, env: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Динамическая расчистка ОДНОЙ полосы: полоса вычитается, умножается на env и возвращается.

    Точная реконструкция (band вычитается тем же фильтром, которым извлечён) — без фазовых артефактов."""
    band = C.lpf(C.hpf(x, lo), hi)
    return (x - band + band * env).astype(np.float32)


SECTION_GAIN_DB = {"Intro": -2.0, "V1": -1.5, "PreHook": -1.0, "Hook1": 0.4, "Break": -3.5, "Stop": -2.0,
                   "V2": -0.8, "Hook2": 0.5, "Bridge": -3.0, "Hook3": 0.6, "Outro": -1.5}


def section_automation(n: int, ramp_s: float = 0.040) -> np.ndarray:
    """Кривая громкости по секциям (N,1): одинаково для голоса и минусовки, стыки сглажены 40 мс."""
    from scipy.ndimage import uniform_filter1d
    g = np.ones(n, dtype=np.float32)
    for nm, t0, t1 in section_marks():
        a, b = int(t0 * C.SR), min(n, int(t1 * C.SR))
        g[a:b] = np.float32(C.db(SECTION_GAIN_DB.get(nm, 0.0)))
    g = uniform_filter1d(g, size=max(3, int(ramp_s * C.SR)), mode="nearest").astype(np.float32)
    return g[:, None]


def speech_mask(trigger: np.ndarray, thr_rel: float = 0.22, smooth_ms: float = 28.0) -> np.ndarray:
    """Маска «звучит слово» (N,1): 1 на речи, 0 в паузах.

    Почему не `sidechain_env`: он нормирует огибающую по ГЛОБАЛЬНОМУ пику, поэтому тихие строки (а в хуках
    голос на 2–3 дБ тише куплетов) получали половинную глубину расчистки. Маска же даёт полную глубину
    на любом слове и полностью прозрачна в паузах.
    """
    act = np.abs(trigger).max(axis=1) if trigger.ndim > 1 else np.abs(trigger)
    hop = int(0.010 * C.SR)
    n = len(act) // hop
    rms = np.sqrt(np.mean((act[: n * hop].reshape(n, hop).astype(np.float64)) ** 2, axis=1))
    ref = float(np.percentile(rms, 95)) + 1e-9
    m = (rms > thr_rel * ref).astype(np.float32)
    m = np.repeat(m, hop)[: len(act)]
    if len(m) < len(act):
        m = np.concatenate([m, np.zeros(len(act) - len(m), dtype=np.float32)])
    from scipy.ndimage import uniform_filter1d
    m = uniform_filter1d(m, size=max(1, int(smooth_ms * 0.001 * C.SR))).astype(np.float32)
    return m[:, None]


def env_from_mask(mask: np.ndarray, depth_db: float) -> np.ndarray:
    """Множитель для duck_band: 1 вне речи → db(depth_db) на речи."""
    return (1.0 + (np.float32(C.db(depth_db)) - 1.0) * mask).astype(np.float32)


def presence_double(nk: np.ndarray, hooks: list[tuple[int, int]]) -> np.ndarray:
    """Параллельный «край» слова для хуков: полоса 2.2–6.5 кГц, компрессор, только в окнах хуков."""
    band = C.lpf(C.hpf(nk, 2200.0), 6500.0)
    band = C.compressor(band, threshold_db=-24.0, ratio=3.0, attack=0.004, release=0.06, knee_db=4.0, makeup_db=4.0)
    g = np.zeros((len(nk), 1), dtype=np.float32)
    for b0, b1 in hooks:
        i0, i1 = C.pos(b0, 1), min(len(nk), C.pos(b1, 1))
        g[i0:i1] = 1.0
        nf = int(0.060 * C.SR)
        if i0 - nf >= 0:
            g[i0 - nf:i0] = np.maximum(g[i0 - nf:i0], np.linspace(0.0, 1.0, nf, dtype=np.float32)[:, None])
        if i1 + nf <= len(nk):
            g[i1:i1 + nf] = np.maximum(g[i1:i1 + nf], np.linspace(1.0, 0.0, nf, dtype=np.float32)[:, None])
    return (band * g * np.float32(C.db(-13.5))).astype(np.float32)


MARGIN_BANDS = ((200, 500), (500, 1000), (1000, 2000), (2000, 4000), (4000, 8000))
MARGIN_SECTIONS = (("Intro", 1, 9), ("V1", 9, 25), ("PreHook", 25, 29), ("Hook1", 29, 37), ("V2", 43, 59),
                   ("Hook2", 75, 83), ("Bridge", 83, 91), ("Hook3", 91, 99), ("Outro", 104, 116))


def de_ess(x: np.ndarray, lo: float = 4500.0, hi: float = 9000.0, thr_db: float = -34.0,
           ratio: float = 3.0, smooth_ms: float = 6.0) -> np.ndarray:
    """Де-эссер: полоса 5–9 кГц приседает, когда её огибающая выше порога (шипящие «с/ш/ц»)."""
    band = C.lpf(C.hpf(x, lo), hi)
    env = np.abs(band).max(axis=1)
    from scipy.ndimage import uniform_filter1d, maximum_filter1d
    env = maximum_filter1d(env, size=max(1, int(0.004 * C.SR)))
    env = uniform_filter1d(env, size=max(1, int(0.002 * C.SR))) + 1e-9
    thr = float(C.db(thr_db))
    g = np.where(env > thr, (thr / env) ** ((ratio - 1.0) / ratio), 1.0).astype(np.float32)
    g = uniform_filter1d(g, size=max(1, int(smooth_ms * 0.001 * C.SR)))[:, None]
    return (x - band + band * g).astype(np.float32)


def eq_window(x: np.ndarray, t0: float, t1: float, eqs: tuple, fade_ms: float = 18.0) -> np.ndarray:
    """Применить EQ только к одному окну (строка) с плавными краями."""
    y = x.copy()
    a, b = max(0, int(t0 * C.SR)), min(len(x), int(t1 * C.SR))
    if b - a < 64:
        return y
    seg = C.eq(y[a:b], *eqs)
    nf = max(8, int(fade_ms * 0.001 * C.SR))
    w = np.ones(b - a, dtype=np.float32)
    w[:nf] = np.linspace(0.0, 1.0, nf, dtype=np.float32)
    w[-nf:] *= np.linspace(1.0, 0.0, nf, dtype=np.float32)
    y[a:b] = y[a:b] * (1.0 - w[:, None]) + seg * w[:, None]
    return y


def phone_line(x: np.ndarray, t0: float, t1: float) -> tuple[np.ndarray, float]:
    """«Телефонная» строка: полоса 420–3300 + лёгкая перегрузка, уровень выровнен по mid. → (y, Δmid дБ)."""
    y = x.copy()
    a, b = max(0, int(t0 * C.SR)), min(len(x), int(t1 * C.SR))
    if b - a < 64:
        return y, 0.0
    seg = y[a:b].copy()
    mid0 = mid_active_db(seg)
    seg = C.lpf(C.hpf(seg, 420.0), 3300.0)
    seg = C.soft_clip(seg * np.float32(1.35), 1.35)
    seg *= np.float32(C.db(mid0 - mid_active_db(seg)))          # тот же уровень, другой тембр
    nf = max(8, int(0.020 * C.SR))
    w = np.ones(b - a, dtype=np.float32)
    w[:nf] = np.linspace(0.0, 1.0, nf, dtype=np.float32)
    w[-nf:] = np.linspace(1.0, 0.0, nf, dtype=np.float32)
    y[a:b] = y[a:b] * (1.0 - w[:, None]) + seg * w[:, None]
    return y, float(mid_active_db(seg) - mid0)


def make_throws(vox: np.ndarray, wins: list[tuple[float, float]], delay_s: float = 0.163,
                taps: int = 3) -> np.ndarray:
    """Дилей-бросок: хвост строки улетает в 3/16, 3 повтора с затуханием, уходит вправо."""
    out = np.zeros_like(vox)
    d = int(delay_s * C.SR)
    for (t0, t1) in wins:
        a = max(0, int((t1 - 0.30) * C.SR))
        b = min(len(vox), int(t1 * C.SR))
        if b - a < 64:
            continue
        src = vox[a:b]
        for k in range(1, taps + 1):
            gain = 0.52 ** k
            s0 = b + (k - 1) * d
            s1 = min(len(out), s0 + len(src))
            if s1 - s0 < 64:
                continue
            frag = src[: s1 - s0] * np.float32(gain)
            frag = C.pan(frag, 0.15 + 0.15 * k)
            out[s0:s1] += frag
    return out


def voice_margins(v: np.ndarray, m: np.ndarray) -> dict:
    """«Запас» голоса над минусовкой по полосам на активных кадрах голоса (дБ). > 0 — голос слышен."""
    out = {}
    for nm, b0, b1 in MARGIN_SECTIONS:
        i0, i1 = C.pos(b0, 1), min(len(v), C.pos(b1, 1))
        vv, mm = v[i0:i1], m[i0:i1]
        act = np.abs(vv).max(axis=1)
        thr = np.percentile(act, 60)
        mask = act > max(thr, 1e-4)
        row = {}
        for lo, hi in MARGIN_BANDS:
            pv = np.mean((C.lpf(C.hpf(vv, lo), hi).astype(np.float64) ** 2), axis=1)
            pm = np.mean((C.lpf(C.hpf(mm, lo), hi).astype(np.float64) ** 2), axis=1)
            row[f"{lo}-{hi}"] = round(float(10 * np.log10((np.mean(pv[mask]) + 1e-20) / (np.mean(pm[mask]) + 1e-20))), 1)
        out[nm] = row
    return out


def main():
    t_start = time.time()
    sr_i = C.SR
    inst, sri = sf.read(str(OUT / "instrumental_v4.wav"), dtype="float32")
    assert sri == sr_i
    n = len(inst)
    assert n == C.TRACK_N, f"инструментал {n} сэмплов ≠ {C.TRACK_N}"

    nk_path = NEKRON_DIR / "nekron_grid_stem_v6.wav"
    if not nk_path.exists():
        raise SystemExit("нет assembled_nekron/nekron_grid_stem_v6.wav — сначала: python track_production/voice/build_nekron_grid_v6.py")
    nk, sr_n = sf.read(str(nk_path), dtype="float32")
    if sr_n != sr_i:
        nk = resample_to(nk, sr_n, sr_i)
    nk = fit_len(nk, n)
    nk = C.eq(nk, ("highpass", 60.0, 0.707))          # бас-раздел: НЧ не спорят с минусовкой

    gp = ASSEMBLED / "vocal_grid_stem.wav"
    if not gp.exists():
        raise SystemExit("нет assembled/vocal_grid_stem.wav — сначала: python track_production/voice/build_vocal_grid.py")
    guest, sr_g = sf.read(str(gp), dtype="float32")
    if sr_g != sr_i:
        guest = resample_to(guest, sr_g, sr_i)
    guest = fit_len(guest, n)
    oct_path = NEKRON_DIR / "hook3_octave_v8.wav"
    octv = None
    if oct_path.exists():
        octv, sr_o = sf.read(str(oct_path), dtype="float32")
        if sr_o != sr_i:
            octv = resample_to(octv, sr_o, sr_i)
        octv = fit_len(octv, n)
    print(f"загружено: inst/nebula {n / sr_i:.3f} с; некроны/гость выровнены; октавный дубль: {'да' if octv is not None else 'нет'}")

    # уровни до мастера
    rep = {"sections_before": {}, "levels": {}}
    for nm, t0, t1 in section_marks():
        rep["sections_before"][nm] = section_lufs_db(inst, t0, t1)

    # 1. гость: полный чейн (+0.5 дБ — чтобы «Отголосок» не отставал от Некронов) + де-эссер
    g = guest_chain(guest)
    g = de_ess(g, thr_db=-34.0, ratio=3.0)
    segs = []
    for nm, t0, t1 in section_marks():
        if nm == "V2":
            segs.append(g[int(t0 * sr_i): int(t1 * sr_i)])
    act = np.concatenate(segs, axis=0)
    r = mid_active_db(act)
    g *= np.float32(C.db(-22.0 - r))
    i0, i1 = C.pos(66, 1), C.pos(75, 1)
    g[i0:i1] *= np.linspace(1.0, C.db(-4.0), i1 - i0, dtype=np.float32)[:, None]
    rep["levels"]["guest_mid_V2"] = -22.0
    del segs, act

    # 2. ЗАМЕР «до»: запас голоса над минусовкой (голос = Некроны как в v5 + гость)
    rep["margins_before"] = voice_margins(nk + g, inst)

    # 3. голос Некронов: выравнивание строк → вокальный чейн → пресенс-дубль в хуках
    nk, line_gains = level_lines(nk, NEKRON_DIR / "report_v6.json")
    rep["levels"]["line_gains"] = line_gains
    nk = nekron_chain(nk)
    # телефонная строка: бар 19 «Мы получили вечность. Мы не дышим.»
    ph = [l for l in json.loads((NEKRON_DIR / "report_v6.json").read_text(encoding="utf-8"))["lines"]
          if l.get("t") is not None and int(l["bar"]) == 19]
    if ph:
        nk, d_ph = phone_line(nk, float(ph[0]["t"]), float(ph[0]["end"]))
        rep["levels"]["phone_line"] = {"bar": 19, "d_mid_db": round(d_ph, 2)}
    # фикс Царя: −0.5 дБ на 3 кГц на окне строки (бар 90)
    tz = [l for l in json.loads((NEKRON_DIR / "report_v6.json").read_text(encoding="utf-8"))["lines"]
          if l.get("t") is not None and int(l["bar"]) == 90]
    if tz:
        nk = eq_window(nk, float(tz[0]["t"]), float(tz[0]["end"]), (("peak", 3000.0, -0.5, 1.0),))
        rep["levels"]["tsar_fix"] = "−0.5 дБ @ 3 кГц на 90"
    nk += presence_double(nk, [(29, 37), (75, 83), (91, 99)])
    nk *= np.float32(C.db(0.5))
    rep["levels"]["nekron_gain"] = 0.5

    # 4. динамическая многополосная расчистка минусовки по огибающей ГОЛОСА (Некроны + гость)
    vtrig = np.maximum(np.abs(nk).max(axis=1), np.abs(g).max(axis=1))
    if octv is not None:
        vtrig = np.maximum(vtrig, np.abs(octv).max(axis=1))
    mask = speech_mask(vtrig, thr_rel=0.22, smooth_ms=28.0)
    rep["levels"]["speech_fraction"] = round(float(mask.mean()), 3)
    inst_d = inst
    for lo, hi, depth in ((200.0, 500.0, -0.9), (500.0, 1500.0, -3.6), (1500.0, 4000.0, -3.0), (4000.0, 8000.0, -2.2)):
        inst_d = duck_band(inst_d, env_from_mask(mask, depth), lo, hi)
    inst_d = C.duck(inst_d, env_from_mask(mask, -0.9))
    del vtrig
    rep["levels"]["duck_bands"] = {"200-500": -0.9, "500-1500": -3.6, "1500-4000": -3.0, "4000-8000": -2.2, "broad": -0.9}

    # 5. замер «после»
    rep["margins_after"] = voice_margins(nk + g, inst_d)

    # 3. «Разбуди…» в 115 (такт 115, шаг 1.0 = 2:59.130 + 14×1.73913 = 3:23.4 — нет: такт 115 = 114×BAR = 198.26 с)
    rz = razbudi_115()
    rz_gain = 1.0
    cur_mid = mid_active_db(rz[: int(1.1 * sr_i)])
    rz_gain = float(C.db(-27.0 - cur_mid))
    rz = rz * np.float32(rz_gain)
    t115 = (115 - 1) * C.BAR + 0.05 * C.BAR        # 198.35 с: «Разбуди…» в начале 115-го бара
    start115 = int(round(t115 * sr_i))
    # жёсткий cut на 3:20.000: всё за N не выходит
    cut = int(round(115 * C.BAR * sr_i))
    if start115 + len(rz) > cut:
        rz = rz[: cut - start115]
        nf = int(0.012 * sr_i)
        rz[-nf:] *= np.linspace(1.0, 0.0, nf, dtype=np.float32)[:, None]
    rep["levels"]["razbudi_mid"] = -27.0
    rep["levels"]["razbudi_t"] = round(start115 / sr_i, 3)

    # 4. сумма
    mix = inst_d
    mix += nk
    mix += g
    if octv is not None:
        mix += octv * np.float32(C.db(-1.0))
        rep["levels"]["octave_double"] = "bars 97-98, mid -20 dB, -1 dB в миксе"
    mix = fit_len(mix, n)
    C.mix_into(mix, rz, start115, gain=1.0, pan_=0.0)
    # дилей-броски с хвостов хуковых строк
    _rep_lines = json.loads((NEKRON_DIR / "report_v6.json").read_text(encoding="utf-8"))["lines"]
    _wins = [(float(l["t"]), float(l["end"])) for l in _rep_lines
             if l.get("t") is not None and str(l.get("role", "")).startswith("hook")]
    if _wins:
        thr_ = make_throws(nk, _wins)
        mix += thr_ * np.float32(C.db(-13.0))
        rep["levels"]["throws"] = f"{len(_wins)} строк, 3×3/16, −13 дБ"

    # дыхание: автоматизация секций (v7)
    mix = (mix * section_automation(n)).astype(np.float32)
    rep["levels"]["section_gain_db"] = SECTION_GAIN_DB
    rep["levels"]["mix_mid_hook2_before_master"] = round(mid_active_db(mix[C.pos(75, 1): C.pos(83, 1)]), 1)

    # 5. мастер §5 (v7): glue мягче · клип ПОСЛЕ усиления · 4×-оверсэмпленный лимитер
    pre = mix.astype(np.float32)
    if os.environ.get("MIX7_DUMP"):
        np.save(os.environ["MIX7_DUMP"], pre)
    from scipy import signal as _sg

    def _tp(y_):
        return float(20.0 * np.log10(np.max(np.abs(_sg.resample_poly(y_, 4, 1, axis=0))) + 1e-12))

    mix = pre.copy()
    pk = C.peak_db(mix)
    if pk > -3.0:
        mix *= np.float32(C.db(-3.0 - pk))
    # glue мягче, чем в v6 (1.25:1 @ −10 → 1.35:1 @ −12): динамика не «склеивается в стену»
    mix = C.compressor(mix, threshold_db=-12.0, ratio=1.35, attack=0.040, release=0.200, knee_db=6.0, makeup_db=0.0)
    mix = C.eq(mix,
               ("highpass", 25.0, 0.707),
               ("peak", 250.0, -1.5, 1.0),
               ("peak", 3000.0, 0.5, 1.0),
               ("highshelf", 8000.0, 1.0, 0.7))

    def _limit_os(x_, os_=4, ceil=-1.2, look=0.004, rel=0.12):
        """Лимитер на 4× частоте: видит истинные пики, поэтому не «плющит» верх и не даёт межсэмпловых выбросов."""
        up = _sg.resample_poly(x_, os_, 1, axis=0).astype(np.float32)
        up = C.limiter(up, ceiling_db=ceil, lookahead=look, release=rel)
        return _sg.resample_poly(up, 1, os_, axis=0).astype(np.float32)

    CLIP = 1.06
    g = float(C.db(-14.0 - C.lufs_integrated(mix)))
    mix_l = mix
    for _it in range(5):
        mix_l = _limit_os(C.soft_clip(mix * np.float32(g), CLIP))
        guard = min(0.0, -1.05 - _tp(mix_l))
        mix_l = mix_l * np.float32(C.db(guard))
        l_ = C.lufs_integrated(mix_l)
        if abs(l_ + 14.0) < 0.03:
            break
        g *= float(C.db(-14.0 - l_))
    mix = mix_l
    rep["levels"]["master"] = {"glue": "1.35:1 @ -12 dB, atk 40 ms", "clip_drive": CLIP,
                               "limiter": "4× oversampled, ceil -1.2 dB, look 4 ms, rel 120 ms"}

    # жёсткий cut на ровно 200.000 с + микро-фейд (2 мс) на конце, чтобы не было щелчка
    mix = fit_len(mix, n)
    nf = int(0.002 * sr_i)
    mix[-nf:] *= np.linspace(1.0, 0.0, nf, dtype=np.float32)[:, None]

    # 6. экспорт
    OUT.mkdir(parents=True, exist_ok=True)
    PREVIEW.mkdir(parents=True, exist_ok=True)
    out_wav = OUT / "mix_v9.wav"
    sf.write(str(out_wav), np.clip(mix, -1.0, 1.0), sr_i, subtype="PCM_16")
    mp3 = PREVIEW / "mix_v9.mp3"
    try:
        sf.write(str(mp3), np.clip(mix, -1.0, 1.0), sr_i, format="MP3", subtype="MPEG_LAYER_III")
    except Exception as e:  # noqa: BLE001
        print("MP3 не записан:", e)

    def _lra(x, sr_=sr_i):
        b1 = [1.53512485958697, -2.69169618940638, 1.19839281085285]
        a1 = [1.0, -1.69065929318241, 0.73248077421585]
        b2 = [1.0, -2.0, 1.0]
        a2 = [1.0, -1.99004745483398, 0.99007225036621]
        z = C._kfilt(C._kfilt(np.asarray(x, dtype=np.float64), b1, a1), b2, a2)
        bs, hop = int(0.4 * sr_), int(0.1 * sr_)
        nb = 1 + (len(z) - bs) // hop
        ms = np.array([np.sum(np.mean(z[i * hop:i * hop + bs] ** 2, axis=0)) for i in range(nb)])
        ll = -0.691 + 10 * np.log10(ms + 1e-20)
        k = ll > -70.0
        rel = -0.691 + 10 * np.log10(np.mean(ms[k])) - 20.0
        v = ll[k & (ll > rel)]
        return float(np.percentile(v, 95) - np.percentile(v, 10))

    tp_final = float(20.0 * np.log10(np.max(np.abs(_sg.resample_poly(mix, 4, 1, axis=0))) + 1e-12))
    out = {
        "lufs": round(C.lufs_integrated(mix), 2),
        "peak_db": round(C.peak_db(mix), 2),
        "true_peak_dbtp": round(tp_final, 2),
        "lra_lu": round(_lra(mix), 2),
        "corr_lr": round(float(np.corrcoef(mix[:, 0], mix[:, 1])[0, 1]), 3),
        "length_sec": round(len(mix) / sr_i, 3),
        "bpm": C.BPM, "bars": 115,
        "sections": {},
        "levels": rep["levels"],
        "margins_before": rep.get("margins_before"),
        "margins_after": rep.get("margins_after"),
        "elapsed_sec": round(time.time() - t_start, 1),
    }
    out["voice_vs_inst"] = {}
    inst_eq = C.eq(inst, ("highpass", 60.0, 0.707))
    for nm, t0, t1 in section_marks():
        s = mix[int(t0 * sr_i): min(len(mix), int(t1 * sr_i))]
        out["sections"][nm] = {"rms": round(C.rms_db(s), 1), "lufs": round(C.lufs_integrated(s), 1),
                               "mid": round(mid_active_db(s), 1)}
        before = rep["sections_before"][nm]
        out["sections"][nm]["mid_delta"] = round(out["sections"][nm]["mid"] - before["mid"], 1)
        # голос vs минус: активная часть голоса в окне секции (mid 300–4000 Гц)
        a, b = int(t0 * sr_i), min(n, int(t1 * sr_i))
        v = nk[a:b]
        nz = np.flatnonzero(np.abs(v).max(axis=1) > 1e-4)
        if len(nz) > 64:
            vm = mid_active_db(v[nz[0]: nz[-1] + 1])
            im = mid_active_db(inst_eq[a:b])
            out["voice_vs_inst"][nm] = {"voice_mid": round(vm, 1), "inst_mid": round(im, 1),
                                        "delta": round(vm - im, 1)}
    (OUT / "mix_v9_report.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    # словарь строк для плеера: тайминги из отчёта стема v6 (report_v6.json)
    lines_json = PREVIEW / "mix_v9_lines.json"
    rep6 = NEKRON_DIR / "report_v6.json"
    if rep6.exists():
        d6 = json.loads(rep6.read_text(encoding="utf-8"))
        lj = dict(track="mix_v6",
                  lines=[dict(t=round(l["t"], 3), e=round(l["end"], 3), text=l["text"], role=l["role"], bar=l["bar"])
                         for l in d6["lines"] if l.get("t") is not None])
        lines_json.write_text(json.dumps(lj, ensure_ascii=False, indent=1), encoding="utf-8")
        print("→", lines_json)
    else:
        print("нет", rep6, "— mix_v9_lines.json не обновлён")

    print(f"mix_v9: {len(mix) / sr_i:.3f} с, LUFS {out['lufs']:.2f}, peak {out['peak_db']:.2f} dBFS, "
          f"TP {out['true_peak_dbtp']:.2f} dBTP, LRA {out['lra_lu']:.1f} LU, {out['elapsed_sec']:.1f} с")
    print("секции (mid 300–4k до → после):")
    for nm, _t0, _t1 in section_marks():
        b, a = rep["sections_before"][nm]["mid"], out["sections"][nm]["mid"]
        print(f"  {nm:8} {b:6.1f} → {a:6.1f}  ({out['sections'][nm]['mid_delta']:+.1f})   LUFS {out['sections'][nm]['lufs']:6.1f}")
    print("запас голоса над минусовкой по полосам (дБ, было → стало):")
    for nm in out["margins_after"]:
        b, a = out["margins_before"][nm], out["margins_after"][nm]
        cells = "  ".join(f"{k}: {b[k]:+.1f}→{a[k]:+.1f}" for k in ("500-1000", "1000-2000", "2000-4000"))
        print(f"  {nm:8} {cells}")
    print("голос − минус (active mid 300–4k):")
    for nm, vv in out["voice_vs_inst"].items():
        print(f"  {nm:8} голос {vv['voice_mid']:6.1f}  минус {vv['inst_mid']:6.1f}  Δ {vv['delta']:+5.1f}")
    print("→", out_wav)
    print("→", mp3)


if __name__ == "__main__":
    main()
    # жёсткий cut на ровно 200.000 с + микро-фейд (2 мс) на конце, чтобы не было щелчка
    mix = fit_len(mix, n)
    nf = int(0.002 * sr_i)
    mix[-nf:] *= np.linspace(1.0, 0.0, nf, dtype=np.float32)[:, None]

    # 6. экспорт
    OUT.mkdir(parents=True, exist_ok=True)
    PREVIEW.mkdir(parents=True, exist_ok=True)
    out_wav = OUT / "mix_v9.wav"
    sf.write(str(out_wav), np.clip(mix, -1.0, 1.0), sr_i, subtype="PCM_16")
    mp3 = PREVIEW / "mix_v9.mp3"
    try:
        sf.write(str(mp3), np.clip(mix, -1.0, 1.0), sr_i, format="MP3", subtype="MPEG_LAYER_III")
    except Exception as e:  # noqa: BLE001
        print("MP3 не записан:", e)

    def _lra(x, sr_=sr_i):
        b1 = [1.53512485958697, -2.69169618940638, 1.19839281085285]
        a1 = [1.0, -1.69065929318241, 0.73248077421585]
        b2 = [1.0, -2.0, 1.0]
        a2 = [1.0, -1.99004745483398, 0.99007225036621]
        z = C._kfilt(C._kfilt(np.asarray(x, dtype=np.float64), b1, a1), b2, a2)
        bs, hop = int(0.4 * sr_), int(0.1 * sr_)
        nb = 1 + (len(z) - bs) // hop
        ms = np.array([np.sum(np.mean(z[i * hop:i * hop + bs] ** 2, axis=0)) for i in range(nb)])
        ll = -0.691 + 10 * np.log10(ms + 1e-20)
        k = ll > -70.0
        rel = -0.691 + 10 * np.log10(np.mean(ms[k])) - 20.0
        v = ll[k & (ll > rel)]
        return float(np.percentile(v, 95) - np.percentile(v, 10))

    tp_final = float(20.0 * np.log10(np.max(np.abs(_sg.resample_poly(mix, 4, 1, axis=0))) + 1e-12))
    out = {
        "lufs": round(C.lufs_integrated(mix), 2),
        "peak_db": round(C.peak_db(mix), 2),
        "true_peak_dbtp": round(tp_final, 2),
        "lra_lu": round(_lra(mix), 2),
        "corr_lr": round(float(np.corrcoef(mix[:, 0], mix[:, 1])[0, 1]), 3),
        "length_sec": round(len(mix) / sr_i, 3),
        "bpm": C.BPM, "bars": 115,
        "sections": {},
        "levels": rep["levels"],
        "margins_before": rep.get("margins_before"),
        "margins_after": rep.get("margins_after"),
        "elapsed_sec": round(time.time() - t_start, 1),
    }
    out["voice_vs_inst"] = {}
    inst_eq = C.eq(inst, ("highpass", 60.0, 0.707))
    for nm, t0, t1 in section_marks():
        s = mix[int(t0 * sr_i): min(len(mix), int(t1 * sr_i))]
        out["sections"][nm] = {"rms": round(C.rms_db(s), 1), "lufs": round(C.lufs_integrated(s), 1),
                               "mid": round(mid_active_db(s), 1)}
        before = rep["sections_before"][nm]
        out["sections"][nm]["mid_delta"] = round(out["sections"][nm]["mid"] - before["mid"], 1)
        # голос vs минус: активная часть голоса в окне секции (mid 300–4000 Гц)
        a, b = int(t0 * sr_i), min(n, int(t1 * sr_i))
        v = nk[a:b]
        nz = np.flatnonzero(np.abs(v).max(axis=1) > 1e-4)
        if len(nz) > 64:
            vm = mid_active_db(v[nz[0]: nz[-1] + 1])
            im = mid_active_db(inst_eq[a:b])
            out["voice_vs_inst"][nm] = {"voice_mid": round(vm, 1), "inst_mid": round(im, 1),
                                        "delta": round(vm - im, 1)}
    (OUT / "mix_v9_report.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    # словарь строк для плеера: тайминги из отчёта стема v6 (report_v6.json)
    lines_json = PREVIEW / "mix_v9_lines.json"
    rep6 = NEKRON_DIR / "report_v6.json"
    if rep6.exists():
        d6 = json.loads(rep6.read_text(encoding="utf-8"))
        lj = dict(track="mix_v6",
                  lines=[dict(t=round(l["t"], 3), e=round(l["end"], 3), text=l["text"], role=l["role"], bar=l["bar"])
                         for l in d6["lines"] if l.get("t") is not None])
        lines_json.write_text(json.dumps(lj, ensure_ascii=False, indent=1), encoding="utf-8")
        print("→", lines_json)
    else:
        print("нет", rep6, "— mix_v9_lines.json не обновлён")

    print(f"mix_v9: {len(mix) / sr_i:.3f} с, LUFS {out['lufs']:.2f}, peak {out['peak_db']:.2f} dBFS, "
          f"TP {out['true_peak_dbtp']:.2f} dBTP, LRA {out['lra_lu']:.1f} LU, {out['elapsed_sec']:.1f} с")
    print("секции (mid 300–4k до → после):")
    for nm, _t0, _t1 in section_marks():
        b, a = rep["sections_before"][nm]["mid"], out["sections"][nm]["mid"]
        print(f"  {nm:8} {b:6.1f} → {a:6.1f}  ({out['sections'][nm]['mid_delta']:+.1f})   LUFS {out['sections'][nm]['lufs']:6.1f}")
    print("запас голоса над минусовкой по полосам (дБ, было → стало):")
    for nm in out["margins_after"]:
        b, a = out["margins_before"][nm], out["margins_after"][nm]
        cells = "  ".join(f"{k}: {b[k]:+.1f}→{a[k]:+.1f}" for k in ("500-1000", "1000-2000", "2000-4000"))
        print(f"  {nm:8} {cells}")
    print("голос − минус (active mid 300–4k):")
    for nm, vv in out["voice_vs_inst"].items():
        print(f"  {nm:8} голос {vv['voice_mid']:6.1f}  минус {vv['inst_mid']:6.1f}  Δ {vv['delta']:+5.1f}")
    print("→", out_wav)
    print("→", mp3)


if __name__ == "__main__":
    main()
