"""Финальный микс v5: инструментал **v2 «полировка»** + Некроны v6 (живая просодия Piper) + Отголосок + «Разбуди…».

Запуск (из track_production/music):
    python -m engine.mix_v5

Читает:
    out/instrumental_v2.wav                       — минусовка v2 (−13.55 LUFS, 48 кГц, 200.000 с; смычковый слой,
                                                    обратные наезды, импакты, ширина — см. 08_instrumental_v2.md)
    ../voice/assembled_nekron/nekron_grid_stem_v6.wav — Хронист / Царь / толпа / шёпот (build_nekron_grid_v6.py, 69 строк)
    ../voice/assembled/vocal_grid_stem.wav        — Отголосок, гость (build_vocal_grid.py, 44.1 кГц)
    ../voice/gen_otgolosok/adlib_razbudi.wav      — «Разбуди…» в 115 (шёпот Отголоска, Q10)

Отличия v5 от v4:
  * Минусовка — **instrumental_v2** (`engine/arrange_v2.py` + `engine/render_v2.py`): смычковая контр-линия и «мычание»
    хора в Verse 2 (вход Отголоска), музыкальная шкатулка, обратные наезды на переходах, суб-импакты под хуки,
    броски в дилей, лента-шум, автоматизация ширины стерео и «вдох» перед Hook 2 (LP-свёртка 74.55–74.98).
  * Дак минусовки под голосом в Verse 2 — глубже (−2.2 дБ против −1.5): новый слой не должен спорить с гостем.
  * Текст/стем Некронов — те же, что в v4 (`voice/assembled_nekron/nekron_grid_stem_v6.wav`, редакция «Живые звёзды»).
  * Мастер §5 — тот же, что в v1–v4: −3 dBFS → glue 1.5:1 → EQ → soft clip 1.05 → TP-цикл до −14 LUFS.

Экспорт: out/mix_v5.wav (48 кГц PCM16) + preview/mix_v5.mp3 (192k) + out/mix_v5_report.json.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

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


def main():
    t_start = time.time()
    sr_i = C.SR
    inst, sri = sf.read(str(OUT / "instrumental_v2.wav"), dtype="float32")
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
    print(f"загружено: inst/nebula {n / sr_i:.3f} с; некроны/гость выровнены")

    # уровни до мастера
    rep = {"sections_before": {}, "levels": {}}
    for nm, t0, t1 in section_marks():
        rep["sections_before"][nm] = section_lufs_db(inst, t0, t1)

    # 1. гость: полный чейн
    g = guest_chain(guest)
    # активная mid-шкала гостя = −22.5 дБ (как в mix_test v2.1)
    segs = []
    for nm, t0, t1 in section_marks():
        if nm == "V2":
            segs.append(g[int(t0 * sr_i): int(t1 * sr_i)])
    act = np.concatenate(segs, axis=0)
    r = mid_active_db(act)
    g *= np.float32(C.db(-22.5 - r))
    # автоматизация 66–74: −4 дБ (03 §3 п.10)
    i0, i1 = C.pos(66, 1), C.pos(75, 1)
    g[i0:i1] *= np.linspace(1.0, C.db(-4.0), i1 - i0, dtype=np.float32)[:, None]
    rep["levels"]["guest_mid_V2"] = round(mid_active_db(act) + 0.0, 2)

    # 2. дак минусовки под голосом (1–3 кГц, −1.5 дБ) — по огибающей голоса
    trig = np.abs(g).max(axis=1)
    env_std = C.sidechain_env(trig, depth_db=-1.5, hold=0.05, release=0.20, smooth=0.02)
    env_v2 = C.sidechain_env(trig, depth_db=-2.2, hold=0.05, release=0.20, smooth=0.02)
    # в Verse 2 под гостем минусовка приседает глубже (новый смычковый слой не должен спорить с голосом)
    i0, i1 = C.pos(43, 1), C.pos(75, 1)
    env = env_std.copy()
    env[i0:i1] = env_v2[i0:i1]
    del env_std, env_v2
    inst_d = C.duck(inst, env)
    del env, trig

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
    mix = fit_len(mix, n)
    C.mix_into(mix, rz, start115, gain=1.0, pan_=0.0)
    rep["levels"]["mix_mid_hook2_before_master"] = round(mid_active_db(mix[C.pos(75, 1): C.pos(83, 1)]), 1)

    # 5. мастер §5
    pk = C.peak_db(mix)
    if pk > -3.0:
        mix *= np.float32(C.db(-3.0 - pk))
    # glue-комп 1.5:1 (мягко)
    mix = C.compressor(mix, threshold_db=-14.0, ratio=1.5, attack=0.030, release=0.150, knee_db=6.0, makeup_db=1.0)
    mix = C.eq(mix,
               ("highpass", 25.0, 0.707),
               ("peak", 250.0, -1.5, 1.0),
               ("peak", 3000.0, 0.5, 1.0),
               ("highshelf", 8000.0, 1.0, 0.7))
    mix = C.soft_clip(mix, 1.05)
    # Мастер-финал: лимитер с потолком по sample-peak + итерации по True Peak (4× oversampling):
    # если межсэмпловые пики выше −1.0 dBTP — опускаем потолок лимитера, а громкость возвращаем
    # перенормировкой входа к −14.0 LUFS (так LUFS не «уезжает», а TP остаётся ≤ −1.0).
    from scipy import signal as _sg
    pre = mix.astype(np.float32)

    def _tp(y):
        return float(20.0 * np.log10(np.max(np.abs(_sg.resample_poly(y, 4, 1, axis=0))) + 1e-12))

    ceil = -1.0
    g = float(C.db(-14.0 - C.lufs_integrated(pre)))
    for _it in range(6):
        for _j in range(3):                      # перенормировка входа под потолок лимитера
            y = C.limiter(pre * np.float32(g), ceiling_db=ceil, lookahead=0.004, release=0.09)
            l = C.lufs_integrated(y)
            if abs(l + 14.0) < 0.03:
                break
            g *= float(C.db(-14.0 - l))
        tp = _tp(y)
        if tp <= -1.0:
            break
        ceil -= (tp + 1.0) + 0.05                # опустить потолок на величину межсэмплового «вылета»
    mix = y
    # страховка True Peak: если цикл не дожал потолок — добираем микро-гейном (≤0.1 дБ), TP гарантированно ≤ −1.0
    tp_now = _tp(mix)
    if tp_now > -1.0:
        mix = mix * np.float32(C.db(-1.05 - tp_now))
    # жёсткий cut на ровно 200.000 с + микро-фейд (2 мс) на конце, чтобы не было щелчка
    mix = fit_len(mix, n)
    nf = int(0.002 * sr_i)
    mix[-nf:] *= np.linspace(1.0, 0.0, nf, dtype=np.float32)[:, None]

    # 6. экспорт
    OUT.mkdir(parents=True, exist_ok=True)
    PREVIEW.mkdir(parents=True, exist_ok=True)
    out_wav = OUT / "mix_v5.wav"
    sf.write(str(out_wav), np.clip(mix, -1.0, 1.0), sr_i, subtype="PCM_16")
    mp3 = PREVIEW / "mix_v5.mp3"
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
    (OUT / "mix_v5_report.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    # словарь строк для плеера: тайминги из отчёта стема v6 (report_v6.json)
    lines_json = PREVIEW / "mix_v5_lines.json"
    rep6 = NEKRON_DIR / "report_v6.json"
    if rep6.exists():
        d6 = json.loads(rep6.read_text(encoding="utf-8"))
        lj = dict(track="mix_v5",
                  lines=[dict(t=round(l["t"], 3), e=round(l["end"], 3), text=l["text"], role=l["role"], bar=l["bar"])
                         for l in d6["lines"] if l.get("t") is not None])
        lines_json.write_text(json.dumps(lj, ensure_ascii=False, indent=1), encoding="utf-8")
        print("→", lines_json)
    else:
        print("нет", rep6, "— mix_v5_lines.json не обновлён")

    print(f"mix_v5: {len(mix) / sr_i:.3f} с, LUFS {out['lufs']:.2f}, peak {out['peak_db']:.2f} dBFS, "
          f"TP {out['true_peak_dbtp']:.2f} dBTP, LRA {out['lra_lu']:.1f} LU, {out['elapsed_sec']:.1f} с")
    print("секции (mid 300–4k до → после):")
    for nm, _t0, _t1 in section_marks():
        b, a = rep["sections_before"][nm]["mid"], out["sections"][nm]["mid"]
        print(f"  {nm:8} {b:6.1f} → {a:6.1f}  ({out['sections'][nm]['mid_delta']:+.1f})   LUFS {out['sections'][nm]['lufs']:6.1f}")
    print("голос − минус (active mid 300–4k):")
    for nm, vv in out["voice_vs_inst"].items():
        print(f"  {nm:8} голос {vv['voice_mid']:6.1f}  минус {vv['inst_mid']:6.1f}  Δ {vv['delta']:+5.1f}")
    print("→", out_wav)
    print("→", mp3)


if __name__ == "__main__":
    main()
