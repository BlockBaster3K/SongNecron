#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""render_v6.py — сборка инструментала **v6 «быт некронов»** → `out/instrumental_v6.wav` + `preview/instrumental_v6.mp3`.

Отличия v6 от v5:
  0) **Слой `lore`** (`engine/arrange_v6.py`): дизайн-эффекты «обихода» Некронов — гаусс-разряды (8, всегда в паузе
     между строками), левитация монолита, жужжание криптеков, стая скарабеев, каменная дверь гробницы, тесла-дуги,
     телепорт-«моргание». Обработка шины `stage_lore`: HPF 30 → −1.5 дБ на 1150 (тело голоса) → +0.8 дБ 3.2 к →
     LPF 13 к, компрессор 2:1 @ −34, и **приседание под голосом** (`A6.vocal_duck`, −4 дБ по таймингам строк).
     Ширина не расширяется (звуки — точечные источники, панорама задана в событиях). У шины своя мягкая
     автоматика по секциям (в бридже −3 вместо −12, чтобы «быт» не проваливался вместе с музыкой).
  Дальше — то, чем v5 отличался от v4:
  0) **Слой «сияние»** (`engine/arrange_v5.py`, отдельная шина `shine`): 22 высоких колокола на сменах аккорда
     (хуки, эхо, аутро), высокий смычковый ореол (квинта аккорда двумя октавами выше, RMS −36), арпеджио-фиоритуры
     на переходах 28.6/74.6/82.6/98.6/103.6, гонги 75/83, хоровой свэлл на входе Hook 2. Шина стейджится отдельно:
     HPF 900, +1.5 дБ на 3.2 к, полка +1.5 на 8 к, компрессор 2:1 @ −30, расширяется вместе с лидом.
     Всё высокое — середина 500–2000 остаётся голосу.
  Дальше — то, чем v4 отличался от v3:
  0) **Мотив-визитка** (`engine/arrange_v4.py`): тема появляется в интро (виолончельный регистр, LP 900, далеко)
     и отвечает колоколом в аутро (104–105); плюс **+1.2 дБ саба** в 50 Гц на шине 808 (низ был на 0.4 дБ ниже
     60–120). Всё остальное — как в v3 (апофеоз, снятие 97–98, обрыв 112.6).
  Дальше — то, чем v3 отличался от v2: (всё остальное — как в v2):
  0) **Апофеоз** (`engine/arrange_v3.py`): возврат смычковой темы Verse 2 в Hook 3 октавой выше (по аккордовым
     тонам Eb|B|Db), педаль-цитата в 99–103, гонги 91/99/112, рисер через снятие, хоровой свэлл в 97–98.
     Плюс **снятие 97–98** (гейт барабанов и 808) и **обрыв в аутро** (сухой микс режется в 112.6 — остаётся
     только хвост зала и лента-шум, «Разбуди…» падает уже в тишину).
  Дальше — то, что было в v2 относительно v1:
  1) **Слой эмоции и эффектов** из `engine/arrange_v2.py`: смычковая контр-линия + «мычание» хора в Verse 2
     (вход Отголоска), музыкальная шкатулка, обратные наезды на переходах, суб-импакты под хуки, броски в дилей,
     лента-шум в Intro/Outro, воздух в Verse 2. Всё это — отдельная шина `strings` + добавки в fx/atmo/send.
  2) **Автоматизация ширины стерео** (`width_curve`): куплеты уже, хуки/бридж шире; расширяется только ВЧ-часть
     side-канала (ниже 180 Гц остаётся моно) — моно-совместимость сохраняется.
  3) **Переходы**: зал «размывается» и барабаны приседают в 66–75 (вдох перед хуком), LP-свёртка в 74.55–74.98
     (эффект «лента останавливается», без питч-артефактов), Then Hook 2 входит на открытом спектре.
  4) Мастер — тот же, что в v1: −3 dBFS → glue 1.5:1 → EQ → soft-clip 1.12 → −13.5 LUFS → лимитер −1.0 dBFS.

Запуск (из track_production/music):
    python -m engine.render_v6            # ~130 с, WAV + MP3 + отчёт
    python -m engine.render_v6 --stats    # только отчёт-сравнение v5/v6 (без рендера)

Выходы:
    out/instrumental_v6.wav, preview/instrumental_v6.mp3, out/instrumental_v6_report.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

from . import core as C
from . import arrange as A
from . import arrange_v2 as A2
from . import arrange_v3 as A3
from . import arrange_v4 as A4
from . import arrange_v5 as A5
from . import arrange_v6 as A6
from . import render as R

try:
    import soundfile as sf
except Exception:  # pragma: no cover
    sf = None

HERE = Path(__file__).resolve().parent.parent
OUT = HERE / "out"
PREVIEW = HERE / "preview"
N = C.N_TOTAL

BUS_GAINS_V2 = dict(R.BUS_GAINS)
BUS_GAINS_V2.update({"strings": 0.0, "shine": 0.0, "lore": 4.0})   # v5: «сияние», v6: «быт» (лорный эмбиент)

# Ширина (множитель side-канала по тактам). Ниже 180 Гц side не расширяется (моно-бас).
WIDTH = [(1, 1.18), (9, 1.06), (25, 1.05), (29, 1.14), (37, 1.22), (41, 1.00), (43, 1.02),
         (75, 1.16), (83, 1.28), (91, 1.12), (104, 1.22), (116, 1.22)]
# Залы/дилеи/атмосферу НЕ расширяем: у них side и так большой, расширение даёт «размытие», а не ясность.
WIDEN_BUSES = ("lead", "pad", "choir", "fx")

SECTIONS = [("Intro", 1, 9), ("V1", 9, 25), ("PreHook", 25, 29), ("Hook1", 29, 37), ("Break", 37, 41),
            ("Stop", 41, 43), ("V2", 43, 75), ("Hook2", 75, 83), ("Bridge", 83, 91), ("Hook3", 91, 104),
            ("Outro", 104, 116)]


# ----------------------------------------------------------------------------- утилиты
def curve_from_points(points: list[tuple[float, float]]) -> np.ndarray:
    """Кусочно-линейная кривая (не в дБ) по (такт 1-based, значение); (N,1) float32."""
    xs = np.array([C.bar_to_sec(p[0]) * C.SR for p in points], dtype=np.float64)
    ys = np.array([p[1] for p in points], dtype=np.float64)
    return np.interp(np.arange(N, dtype=np.float64), xs, ys).astype(np.float32)[:, None]


def widen(x: np.ndarray, k: np.ndarray, split_hz: float = 180.0) -> np.ndarray:
    """Расширить стерео: side × k(t) только выше split_hz; низ остаётся моно."""
    mid = 0.5 * (x[:, 0] + x[:, 1])
    side = 0.5 * (x[:, 0] - x[:, 1])
    s_lf = C.lpf(np.stack([side, side], axis=1).astype(np.float32), split_hz, 0.7, order=2)[:, 0]
    s_hf = side - s_lf
    s2 = s_lf + s_hf * k[:, 0]
    y = np.empty_like(x)
    y[:, 0] = mid + s2
    y[:, 1] = mid - s2
    return y.astype(np.float32)


def section_stats(x: np.ndarray, bar0: int, bar1: int) -> dict:
    a, b = int(C.bar_to_sec(bar0) * C.SR), min(len(x), int(C.bar_to_sec(bar1) * C.SR))
    s = x[a:b]
    if not len(s):
        return {}
    mid = 0.5 * (s[:, 0] + s[:, 1]).astype(np.float64)
    side = 0.5 * (s[:, 0] - s[:, 1]).astype(np.float64)
    m2, sd2 = float(np.mean(mid ** 2)), float(np.mean(side ** 2))
    # спектральный «центр» по 6 полосам
    y = s.astype(np.float32)
    bands, edges = [], ((0, 60), (60, 160), (160, 500), (500, 2000), (2000, 6000), (6000, 20000))
    for lo, hi in edges:
        z = C.hpf(y, lo) if lo > 0 else y
        z = C.lpf(z, hi) if hi < 20000 else z
        bands.append(float(np.mean(z.astype(np.float64) ** 2)))
    bt = sum(bands) + 1e-20
    cen = sum(v * np.sqrt(max(lo, 20) * hi) for v, (lo, hi) in zip(bands, edges)) / bt
    return dict(rms=round(C.rms_db(s), 1), lufs=round(C.lufs_integrated(s), 1), mid=round(10 * np.log10(m2 + 1e-20), 1),
                width=round(sd2 / (m2 + sd2 + 1e-20), 3), centroid=int(round(cen)),
                himid_pct=round(100 * (bands[4] + bands[5]) / bt, 1))


def stage_strings(buses: dict, tick) -> np.ndarray:
    """Обработка новой шины: HPF, «дерево», компрессия, лёгкая сатурация."""
    tick("смычковый слой (strings)…")
    raw = buses.pop("strings")
    st = C.eq(raw, ("highpass", 100.0, 0.7), ("peak", 240.0, 1.0, 1.0), ("peak", 1200.0, 1.5, 1.0),
               ("peak", 2600.0, 1.0, 0.9), ("highshelf", 7000.0, -1.0, 0.7))
    del raw
    st = C.compressor(st, threshold_db=-26.0, ratio=2.0, attack=0.030, release=0.250, knee_db=6.0, makeup_db=2.0)
    st = C.soft_clip(st, 1.2)
    return st


def stage_shine(buses: dict, tick) -> np.ndarray:
    """Обработка «сияния»: убрать низ, подчеркнуть 3.2 к, компрессия, лёгкий воздух."""
    tick("слой «сияние» (shine)…")
    raw = buses.pop("shine")
    sh = C.eq(raw, ("highpass", 900.0, 0.7), ("peak", 3200.0, 1.5, 1.0), ("highshelf", 8000.0, 1.5, 0.7))
    del raw
    sh = C.compressor(sh, threshold_db=-30.0, ratio=2.0, attack=0.020, release=0.250, knee_db=6.0, makeup_db=1.0)
    return sh


def stage_lore(buses: dict, tick) -> np.ndarray:
    """Обработка «быта некронов»: убрать инфраниз, приглушить тело голоса, компрессия, приседание под вокал."""
    tick("слой «быт некронов» (lore)…")
    raw = buses.pop("lore")
    lo = C.eq(raw, ("highpass", 30.0, 0.7), ("peak", 1150.0, -1.5, 1.0), ("peak", 3200.0, 0.8, 1.0),
              ("lowpass", 13000.0, 0.7))
    del raw
    lo = C.compressor(lo, threshold_db=-34.0, ratio=2.0, attack=0.020, release=0.250, knee_db=6.0, makeup_db=1.0)
    dk = A6.vocal_duck(N, depth_db=-4.0)
    lo *= dk
    del dk
    return lo


def impact_dip(depth_db: float = -1.8, attack_s: float = 0.030, release_s: float = 0.420) -> np.ndarray:
    """Микс на мгновение «вздрагивает» под разрядами: −1.8 дБ на 30 мс, отпускание 420 мс.

    Так выстрел читается, не будучи громким: не музыка приседает надолго, а короткий «ах» микса.
    Строится по атакам импульсных событий `lore` (разряды и дуги), не по подложкам.
    """
    from scipy import signal as _sig
    imp = np.zeros(N, dtype=np.float32)
    for (name, bar, _lvl, _pan, _hall, _kw) in A6.EVENTS:
        if name in ("gauss_discharge", "tesla_arc"):
            imp[int(round(C.bar_to_sec(bar) * C.SR))] = 1.0
    ca = float(np.exp(-1.0 / (attack_s * C.SR)))
    cr = float(np.exp(-1.0 / (release_s * C.SR)))
    env = _sig.lfilter([1 - cr], [1, -cr], _sig.lfilter([1 - ca], [1, -ca], imp))
    env = np.clip(env, 0.0, 1.0).astype(np.float32)
    return (1.0 + (C.db(depth_db) - 1.0) * env)[:, None]


# ----------------------------------------------------------------------------- сборка
def build(verbose: bool = True):
    t0 = time.time()
    log = print if verbose else (lambda *a, **k: None)

    def tick(msg):
        log(f"[{time.time() - t0:6.1f}s] {msg}")

    tick("генерирую шины (синтез)…")
    buses = A.build_all()
    tick("  слой v2: смычок, шкатулка, переходы, импакты…")
    extra = A2.add_layers(buses)
    buses.update(extra)
    tick("  слой v3: возврат темы, педаль-цитата, гонги, хор-свэлл…")
    A3.add_layers(buses)
    tick("  слой v4: мотив в интро и ответ в аутро…")
    A4.add_layers(buses)
    tick("  слой v5: «сияние» — колокола, ореол, арпеджио…")
    buses.update(A5.add_layers(buses))
    tick("  слой v6: «быт некронов» — разряды, левитация, криптеки, скарабеи…")
    buses.update(A6.add_layers(buses))
    tick(f"  шины готовы (maxrss {R.mem_mb():.0f} МБ)")

    drums, kick_trig = R.stage_drums(buses, tick)
    b8, bs = R.stage_bass(buses, tick, kick_trig)
    syn = R.stage_synths(buses, tick)
    st = stage_strings(buses, tick)
    sh = stage_shine(buses, tick)
    lo = stage_lore(buses, tick)
    assert not buses, f"остались неиспользованные шины: {list(buses.keys())}"

    # ---------------------------------------------------------------- ширина стерео
    tick("ширина стерео (автоматизация side-канала)…")
    k = curve_from_points(WIDTH)
    drums = widen(drums, k)
    st = widen(st, k)
    k_sh = 1.0 + (k - 1.0) * 0.5      # «сияние» расширяем вполовину: моно-совместимость
    sh = widen(sh, k_sh)
    del k_sh
    for kk in WIDEN_BUSES:
        syn[kk] = widen(syn[kk], k)
    del k

    # ---------------------------------------------------------------- саб: низ был на 0.4 дБ ниже 60–120
    tick("саб +1.2 дБ в 50 Гц (баланс низа)…")
    b8 = C.eq(b8, ("peak", 50.0, 1.2, 0.9))

    # ---------------------------------------------------------------- переход 74 → 75: «вдох»
    tick("вдох перед Hook 2: зал шире, барабаны ниже…")
    i0, i1 = C.pos(66, 1), C.pos(75, 1)
    ramp = np.linspace(0.0, 1.0, i1 - i0, dtype=np.float32)
    syn["hall"][i0:i1] *= (1.0 + 0.42 * ramp)[:, None]
    syn["delay"][i0:i1] *= (1.0 + 0.25 * ramp)[:, None]
    drums[i0:i1] *= (1.0 - 0.22 * ramp)[:, None]          # −2 дБ к 74-му
    b8[i0:i1] *= (1.0 - 0.10 * ramp)[:, None]
    del ramp

    # ---------------------------------------------------------------- баланс шин
    drums *= np.float32(C.db(BUS_GAINS_V2["drums"]))
    b8 *= np.float32(C.db(BUS_GAINS_V2["b808"]))
    bs *= np.float32(C.db(BUS_GAINS_V2["bsaw"]))
    st *= np.float32(C.db(BUS_GAINS_V2["strings"]))
    sh *= np.float32(C.db(BUS_GAINS_V2["shine"]))
    lo *= np.float32(C.db(BUS_GAINS_V2["lore"]))
    for kk in ("lead", "pad", "choir", "fx", "atmo", "hall", "plate", "delay"):
        syn[kk] *= np.float32(C.db(BUS_GAINS_V2[kk]))

    # баланс секций — как в v1 (хук громче, бридж/брейк тише)
    hook_auto = R.section_curve([(1, -6.0), (28.9, -6.0), (29, 0.0), (36.9, 0.0), (37, -10.0),
                                 (42.9, -10.0), (43, -5.0), (74.9, -5.0), (75, 0.4), (82.9, 0.4),
                                 (83, -12.0), (90.9, -12.0), (91, 1.0), (103.9, 1.0), (104, -1.5),
                                 (115, -5.0)])
    drums *= hook_auto
    b8 *= hook_auto
    bs *= hook_auto
    del hook_auto
    # у `lore` своя, мягкая автоматика: в бридже музыка уходит на −12, а «быт» — только на −1
    lo *= R.section_curve([(1, -1.0), (9, -1.0), (25, -1.0), (29, 0.0), (37, 0.0), (41, 0.0), (43, 0.0),
                           (75, 0.0), (83, -1.0), (91, 0.5), (104, -1.0), (116, -1.0)])

    # ---------------------------------------------------------------- снятие 97–98: барабаны и 808 уходят
    tick("снятие 97–98: барабаны и 808 уходят на два такта…")
    drop = R.section_curve([(1, 0.0), (96.86, 0.0), (97.0, -90.0), (98.92, -90.0), (99.02, 0.0), (116, 0.0)])
    drums *= drop
    b8 *= drop
    bs *= drop
    del drop
    # и вся остальная музыка приседает на 2.5 дБ: «снятие» — это шаг назад всего, кроме голоса
    dip = R.section_curve([(1, 0.0), (96.9, 0.0), (97.15, -2.5), (98.85, -2.5), (99.05, 0.0), (116, 0.0)])
    for _b in (st, sh, lo, syn["lead"], syn["pad"], syn["choir"], syn["fx"], syn["atmo"]):
        _b *= dip
    del dip, _b

    # ---------------------------------------------------------------- обрыв в аутро (112.6 → тишина)
    tick("обрыв в аутро: сухой микс режется в 112.6, остаётся хвост зала…")
    cut = R.section_curve([(1, 0.0), (112.55, 0.0), (112.62, -90.0), (116, -90.0)])
    for _buf in (drums, b8, bs, st, sh, lo, syn["lead"], syn["pad"], syn["choir"], syn["fx"]):
        _buf *= cut
    del cut, _buf

    # ---------------------------------------------------------------- сумма
    tick("суммирую…")
    mix = drums
    for buf in (b8, bs, st, sh, lo, syn["lead"], syn["pad"], syn["choir"], syn["fx"], syn["atmo"],
                syn["hall"], syn["plate"], syn["delay"]):
        mix += buf
    del b8, bs, st, syn
    mix = mix[: C.TRACK_N].astype(np.float32)
    # `lore` гейтом «stop-time» НЕ режется: выстрел в паузе 41.5–42 — намеренная деталь,
    # иначе от него остаётся только хвост зала. Всё остальное — как раньше.
    lo_gated = lo[: C.TRACK_N]
    mix -= lo_gated
    mix *= A.make_gate()[: C.TRACK_N, None]
    dip_imp = impact_dip()[: C.TRACK_N]
    mix *= dip_imp
    mix += lo_gated
    del lo_gated, dip_imp

    # ---------------------------------------------------------------- «лента останавливается» в 74.55–74.98
    tick("переход: LP-свёртка перед Hook 2…")
    i0, i1 = int(round(C.bar_to_sec(74.75) * C.SR)), int(round(C.bar_to_sec(74.98) * C.SR))
    w = np.linspace(0.0, 1.0, i1 - i0, dtype=np.float32)[:, None] ** 1.4
    seg = mix[i0:i1]
    mix[i0:i1] = seg * (1.0 - w) + C.lpf(seg, 700.0, 0.7, order=2) * w
    del seg, w

    tick(f"  сумма готова: peak {C.peak_db(mix):.1f} dBFS, maxrss {R.mem_mb():.0f} МБ")

    # ---------------------------------------------------------------- мастер (как v1)
    tick("мастер: glue, EQ, клиппер, LUFS-цикл…")
    pk0 = C.peak_db(mix)
    mix *= np.float32(C.db(-3.0 - pk0))
    mix = C.compressor(mix, threshold_db=-16.0, ratio=2.0, attack=0.03, release=0.18, makeup_db=1.5)
    mix = C.eq(mix, ("highpass", 25.0, 0.7), ("peak", 250.0, -1.2, 1.0),
               ("highshelf", 8000.0, 2.2, 0.7), ("peak", 3000.0, 0.8, 0.8), ("peak", 9000.0, 1.2, 1.0))
    mix = C.soft_clip(mix, 1.12)
    target = -13.5
    for attempt in range(4):
        mix *= np.float32(C.db(target - C.lufs_integrated(mix)))
        pk_before = C.peak_db(mix)
        mix = C.limiter(mix, ceiling_db=-1.0, lookahead=0.004, release=0.09)
        l_now = C.lufs_integrated(mix)
        tick(f"  проход {attempt + 1}: peak до лимитера {pk_before:.2f} dBFS (GR {pk_before + 1.0:.2f} дБ) → LUFS {l_now:.2f}")
        if abs(l_now - target) < 0.12:
            break
    mix = mix[: C.TRACK_N]
    nf = int(0.002 * C.SR)
    mix[-nf:] *= np.linspace(1.0, 0.0, nf, dtype=np.float32)[:, None]
    tick(f"  готово: LUFS {C.lufs_integrated(mix):.2f}, peak {C.peak_db(mix):.2f} dBFS, "
         f"{len(mix) / C.SR:.3f} с, {time.time() - t0:.1f} с")
    return mix


def compare(mix: np.ndarray, v1_path: Path) -> dict:
    """Отчёт по секциям: v5 vs v6 (RMS, LUFS, ширина, спектральный центр)."""
    rep = {"track": "instrumental_v6", "engine": "arrange_v2..v6 + render_v6",
           "lufs": round(C.lufs_integrated(mix), 2), "peak_db": round(C.peak_db(mix), 2),
           "length_sec": round(len(mix) / C.SR, 3), "bpm": C.BPM, "bars": 115,
           "corr_lr": round(float(np.corrcoef(mix[:, 0], mix[:, 1])[0, 1]), 3),
           "width_curve": {str(b): k for b, k in WIDTH}, "sections": {}, "vs_v5": {}}
    old = None
    if v1_path.exists():
        old, _ = sf.read(str(v1_path), dtype="float32")
    for nm, b0, b1 in SECTIONS:
        s2 = section_stats(mix, b0, b1)
        rep["sections"][nm] = s2
        if old is not None:
            s1 = section_stats(old, b0, b1)
            rep["vs_v5"][nm] = {k: round(s2[k] - s1[k], 2) if isinstance(s1[k], (int, float)) else None
                                for k in s2}
    if old is not None:
        rep["corr_lr_v1"] = round(float(np.corrcoef(old[:, 0], old[:, 1])[0, 1]), 3)
    return rep


def lore_stem() -> np.ndarray:
    """Только слой `lore` в том виде, в каком он входит в микс (стейдж + уровень + автоматика)."""
    buses = {"send_hall": np.zeros((N, 2), dtype=np.float32)}
    lo = A6.add_layers(buses)["lore"]
    b = {"send_hall": buses["send_hall"], "lore": lo}
    st = stage_lore(b, lambda m: None)
    st *= np.float32(C.db(BUS_GAINS_V2["lore"]))
    st *= R.section_curve([(1, -1.0), (9, -1.0), (25, -1.0), (29, 0.0), (37, 0.0), (41, 0.0), (43, 0.0),
                           (75, 0.0), (83, -1.0), (91, 0.5), (104, -1.0), (116, -1.0)])
    st += b["send_hall"] * np.float32(C.db(BUS_GAINS_V2["hall"]))
    return st[: C.TRACK_N]


def main(argv: list[str]) -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    PREVIEW.mkdir(parents=True, exist_ok=True)
    if "--stem" in argv:
        st = lore_stem()
        st = st / np.float32(max(1e-6, float(np.max(np.abs(st)))) / 0.8)
        sf.write(str(PREVIEW / "lore_stem_v6.mp3"), np.clip(st, -1, 1), C.SR,
                 format="MP3", subtype="MPEG_LAYER_III")
        print("→", PREVIEW / "lore_stem_v6.mp3", f"peak {C.peak_db(st):.1f} dBFS")
        return 0
    if "--stats" in argv:
        mix, _ = sf.read(str(OUT / "instrumental_v6.wav"), dtype="float32")
        rep = compare(mix, OUT / "instrumental_v5.wav")
        (OUT / "instrumental_v6_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
        print_table(rep)
        return 0
    mix = build()
    if sf is None:
        raise SystemExit("soundfile не установлен")
    wav = OUT / "instrumental_v6.wav"
    sf.write(str(wav), np.clip(mix, -1, 1), C.SR, subtype="PCM_16")
    try:
        sf.write(str(PREVIEW / "instrumental_v6.mp3"), np.clip(mix, -1, 1), C.SR,
                 format="MP3", subtype="MPEG_LAYER_III")
    except Exception as e:  # noqa: BLE001
        print("MP3 не записан:", e)
    rep = compare(mix, OUT / "instrumental_v5.wav")
    (OUT / "instrumental_v6_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print_table(rep)
    print("→", wav)
    print("→", PREVIEW / "instrumental_v6.mp3")
    return 0


def print_table(rep: dict):
    print(f"\nинструментал v6: LUFS {rep['lufs']}, peak {rep['peak_db']} dBFS, {rep['length_sec']} с, "
          f"корреляция {rep['corr_lr']} (v5: {rep.get('corr_lr_v1', '—')})")
    print(f"{'секция':8} {'RMS':>6} {'ΔRMS':>6} {'ширина':>7} {'Δшир':>6} {'центр':>6} {'Δцентр':>7} {'2–6к+%':>7}")
    for nm, _b0, _b1 in SECTIONS:
        s = rep["sections"][nm]
        d = rep["vs_v5"].get(nm, {})
        print(f"{nm:8} {s['rms']:6.1f} {d.get('rms', 0):+6.1f} {s['width']:7.3f} {d.get('width', 0):+6.3f} "
              f"{s['centroid']:6d} {d.get('centroid', 0):+7.0f} {s['himid_pct']:7.1f}")


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
