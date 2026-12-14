"""Аранжировка «Тишина Царя» — инструментал 115 тактов @ 138 BPM (структура 2.0).

Строит шины (kick/snare/hats/perc/808/saw-bass/lead/pad/choir/fx/atmo + 3 сенда),
затем render.py сводит их, применяет автоматизацию, мастеринг и экспорт.

Сетка: такт 1-based; step ∈ [0, 16) — 16-е доли (0 = 1-я доля, 4 = 2-я, 8 = 3-я, 12 = 4-я).
"""
from __future__ import annotations

import numpy as np

from . import core as C
from . import synth as S

N = C.N_TOTAL

# ----------------------------------------------------------------------------- гармония (MIDI)
# 808-корни (низкая октава 32–39 = 52–78 Гц)
R_Eb = 39   # Eb2 77.8 Гц
R_Db = 37   # Db2 69.3
R_B = 35    # B1  61.7
R_Bb = 34   # Bb1 58.3
R_Ab = 32   # Ab1 51.9
R_Gb_W = 42  # Gb2 92.5 (тёплая секция — легче)
R_Gb = 30   # Gb1 46.25

# аккорды для пэдов (MIDI, октава 3–4)
CH = {
    "Eb": [51, 54, 58, 63],        # Eb minor
    "B": [47, 51, 54, 59],         # B major (Cb)
    "Db": [49, 56, 61, 68],        # Db open (без терции — холодно)
    "DbM": [49, 53, 56, 61],       # Db major (тёплый)
    "Gb": [54, 58, 61, 66],        # Gb major
    "Bb": [46, 50, 53, 58],        # Bb
    "Ab": [44, 51, 56, 60],        # Ab
}
CH_HI = {  # хор (октава выше)
    "Eb": [63, 66, 70],
    "B": [59, 63, 66],
    "Db": [61, 65, 68],
    "Gb": [66, 70, 73],
}


# ----------------------------------------------------------------------------- хелперы размещения
def _nrm_pk(x, peak_db):
    p = float(np.max(np.abs(x))) + 1e-12
    return (x * np.float32(C.db(peak_db) / p)).astype(np.float32)


def _nrm_rms(x, target_db):
    x = np.asarray(x, dtype=np.float32)
    p = float(np.max(np.abs(x))) + 1e-12
    act = np.abs(x) > p * 0.02
    r = float(np.sqrt(np.mean(x[act] ** 2))) + 1e-12
    return (x * np.float32(C.db(target_db) / r)).astype(np.float32)


def put(buf, x, bar, step=0.0, peak_db=None, rms_db=None, gain_db=0.0, pan_=0.0):
    """Подмешать звук в шину в позицию (bar, step); нормализация по пику или RMS."""
    if peak_db is not None:
        x = _nrm_pk(x, peak_db)
    elif rms_db is not None:
        x = _nrm_rms(x, rms_db)
    g = C.db(gain_db) if gain_db else 1.0
    C.mix_into(buf, x, C.step_pos(int(bar), float(step)), gain=g, pan_=pan_)


def new_bus():
    return np.zeros((N, 2), dtype=np.float32)


def _scale_pk(buf, peak_db):
    """Нормировать шину по пику (in-place) — тогда относительные уровни внутри шины сохраняются."""
    p = float(np.max(np.abs(buf))) + 1e-12
    buf *= np.float32(C.db(peak_db) / p)
    return buf


def _vel_gain(vel):
    return 20.0 * np.log10(max(1e-3, vel))


# вариации гаусс-тика / хэта (повторяемые seed'ы)
_TICK_VARIANTS = [S.gauss_tick(seed=100 + i, freq=5200 + 400 * i, decay=0.006 + 0.002 * i) for i in range(4)]
_HAT_VARIANTS = [S.hat_metal(seed=200 + i, tone=7800 + 500 * i) for i in range(3)]
_DROP_VARIANTS = [S.gauss_tick(dur=0.18, seed=300 + i, freq=3000 + 300 * i, decay=0.04, q=5.0, bit=10) for i in range(3)]


# =========================================================================== УДАРНЫЕ
def build_drums():
    kick = new_bus()
    snare = new_bus()
    hats = new_bus()
    perc = new_bus()

    # --- звуки
    k_main = S.kick(sub_freq=50.0, start_freq=128.0, pitch_time=0.030, decay=0.26, click=0.55, drive=1.8)
    k_soft = S.kick(sub_freq=50.0, start_freq=104.0, pitch_time=0.030, decay=0.24, click=0.32, drive=1.3)
    k_pre = S.kick(sub_freq=52.0, start_freq=120.0, pitch_time=0.025, decay=0.18, click=0.5, drive=1.5)
    sn_main = S.snare_industrial(seed=31, pitch=182.0, metal=0.62, noise_amt=0.85, bright=4300.0)
    sn_ghost = S.snare_industrial(seed=32, pitch=210.0, metal=0.35, noise_amt=0.7, bright=5200.0, dur=0.2)
    sn_pre = S.snare_industrial(seed=33, pitch=205.0, metal=0.75, noise_amt=0.7, bright=3800.0, dur=0.3)
    clap = S.servo_clap(seed=41)
    clap_soft = C.lpf(C.stereo(clap), 3200.0, 0.8)[:, 0]
    anvil_hi = S.anvil(seed=51, freq=560.0, bright=1.0)
    anvil_lo = S.anvil(seed=52, freq=330.0, bright=0.6)

    def kv(bar, step, vel=1.0, sound=k_main, peak=-3.0):
        put(kick, sound, bar, step, peak_db=peak + _vel_gain(vel))

    def sv(bar, step, vel=1.0, sound=sn_main, peak=-6.0, pan_=0.0):
        put(snare, sound, bar, step, peak_db=peak + _vel_gain(vel), pan_=pan_)

    def tv(bar, step, vel=0.5, pan_=0.0, variant=None):
        s = _TICK_VARIANTS[(int(bar * 7 + step * 3)) % 4] if variant is None else variant
        put(hats, s, bar, step, peak_db=-14.0 + _vel_gain(vel), pan_=pan_)

    def hv(bar, step, vel=0.5, pan_=0.0, variant=None):
        s = _HAT_VARIANTS[(int(bar * 5 + step * 2)) % 3] if variant is None else variant
        put(hats, s, bar, step, peak_db=-17.0 + _vel_gain(vel), pan_=pan_)

    rng = np.random.default_rng(2026)

    # ============================================================ INTRO 1–8: без кика/снейра
    # (только «серво»/дрон/пэд — в atmo/fx)

    # ============================================================ VERSE 1: 9–24
    # --- Блок A (9–12): F1 lockdown — разреженно
    for b in range(9, 13):
        kv(b, 0, 1.0)
        kv(b, 8, 0.85)
        if b in (10, 12):
            kv(b, 14, 0.5)
        sv(b, 8, 0.85)
        put(perc, clap_soft, b, 8, peak_db=-14.0, pan_=0.15)
        for s in (0, 2, 4, 6, 8, 10, 12, 14):
            tv(b, s, vel=float(rng.uniform(0.38, 0.55)), pan_=float(rng.uniform(-0.35, 0.35)))
        if b >= 11:
            hv(b, 4, 0.3, pan_=-0.2)

    # --- Блок B (13–16): F2 triplet ride
    for b in range(13, 17):
        kv(b, 0, 1.0)
        kv(b, 6, 0.55)
        kv(b, 8, 0.9)
        if b == 16:
            kv(b, 11, 0.5)
        sv(b, 8, 0.95)
        sv(b, 15, 0.4, sound=sn_ghost, peak=-10.0)
        put(perc, clap_soft, b, 8, peak_db=-14.0, pan_=0.15)
        # 16-е хэты (лёгкий ролл)
        for s in range(16):
            hv(b, s, vel=float(0.62 if s % 4 == 0 else (0.42 if s % 2 == 0 else 0.3)),
               pan_=float(rng.uniform(-0.3, 0.3)))
        # триольные тики на 2-й и 4-й долях (8-е триоли)
        for base in (4.0, 12.0):
            for k in range(3):
                tv(b, base + k * 4.0 / 3.0, vel=float(rng.uniform(0.42, 0.6)),
                   pan_=float(rng.uniform(-0.45, 0.45)))

    # --- Блок C (17–20): F4 double-time → обрыв
    for b in range(17, 20):
        kv(b, 0, 1.0)
        kv(b, 3, 0.6)
        kv(b, 6, 0.8)
        kv(b, 8, 1.0)
        kv(b, 11, 0.6)
        kv(b, 14, 0.75)
        sv(b, 8, 1.0)
        for s, v in ((10, 0.35), (12, 0.45), (13, 0.4), (14, 0.55), (15, 0.7)):
            sv(b, s, v, sound=sn_ghost, peak=-9.0)
        put(perc, clap_soft, b, 8, peak_db=-13.5, pan_=0.15)
        for s in range(16):
            tv(b, s, vel=float(0.7 if s % 4 == 0 else (0.45 if s % 2 == 0 else 0.3)),
               pan_=float(rng.uniform(-0.4, 0.4)))
        if b in (18, 20):
            put(perc, anvil_hi, b, 4, peak_db=-17.0, pan_=0.2)
    # бар 20: обрыв на «стёртых» — 1–2 доля с роллом, с 3-й доли тишина
    kv(20, 0, 1.0)
    kv(20, 3, 0.6)
    for s, v in ((4, 0.4), (5, 0.5), (6, 0.62), (7, 0.85)):
        sv(20, s, v, sound=sn_ghost, peak=-8.0)
    put(perc, clap_soft, 20, 4, peak_db=-14.0, pan_=0.15)

    # --- Блок D (21–24): F2 → F3/F5
    for b in range(21, 24):
        kv(b, 0, 1.0)
        kv(b, 6, 0.6)
        kv(b, 8, 0.95)
        kv(b, 14, 0.55)
        sv(b, 8, 1.0)
        sv(b, 15, 0.45, sound=sn_ghost, peak=-10.0)
        put(perc, clap_soft, b, 8, peak_db=-14.0, pan_=0.15)
        for s in range(16):
            tv(b, s, vel=float(0.66 if s % 4 == 0 else (0.44 if s % 2 == 0 else 0.3)),
               pan_=float(rng.uniform(-0.35, 0.35)))
        if b in (22,):
            put(perc, anvil_hi, b, 4, peak_db=-18.0, pan_=-0.2)
    # бар 24: обрыв — 1-я доля + ролл во 2-й половине, с 3-й доли пусто (pas 2 доли)
    kv(24, 0, 1.0)
    for s, v in ((9, 0.4), (10, 0.5), (11, 0.62), (12, 0.72), (13, 0.82), (14, 0.9), (15, 1.0)):
        sv(24, s, v, sound=sn_pre, peak=-8.0)

    # ============================================================ PRE-HOOK 25–28: срез НЧ (25–26) → ролл (27–28)
    for b in (25, 26):
        # только «верх»: клик-кик без саба (HPF), снейр-стаб, тики 16-х, хэт-ролл
        kp = C.hpf(C.stereo(k_pre), 220.0, 0.9)[:, 0]
        put(kick, kp, b, 0, peak_db=-8.0)
        put(kick, kp, b, 8, peak_db=-8.5)
        put(snare, sn_pre, b, 8, peak_db=-7.0)
        put(perc, clap, b, 8, peak_db=-14.0, pan_=0.2)
        for s in range(16):
            hv(b, s, vel=float(0.7 if s % 4 == 0 else 0.42), pan_=float(rng.uniform(-0.3, 0.3)))
    for b in (27, 28):
        kv(b, 0, 1.0)
        kv(b, 8, 0.95)
        sv(b, 8, 0.95)
        put(perc, clap_soft, b, 8, peak_db=-14.0, pan_=0.15)
        for s in range(16):
            tv(b, s, vel=float(0.7 if s % 4 == 0 else (0.48 if s % 2 == 0 else 0.34)),
               pan_=float(rng.uniform(-0.4, 0.4)))
            hv(b, s, vel=float(0.75 if s % 4 == 0 else 0.45), pan_=float(rng.uniform(-0.3, 0.3)))
    # ролл 28-го: 8 → 14 (кресчендо), стоп на «и» 4-й доли (step 14)
    for s, v in ((8, 0.55), (9, 0.6), (10, 0.68), (11, 0.78), (12, 0.86), (13, 0.95), (14, 1.05)):
        sv(28, s, v, sound=sn_pre, peak=-7.0)

    # ============================================================ HOOK 1 (29–36)
    def hook_drums(b0, big=False):
        for i in range(8):
            b = b0 + i
            odd = i % 2 == 1
            # кик
            if i == 5:      # предпоследний бар — плотнее
                for s, v in ((0, 1.0), (3, 0.6), (8, 1.0), (10, 0.55), (14, 0.7)):
                    kv(b, s, v)
            elif i == 7:    # филл в Break
                for s, v in ((0, 1.0), (6, 0.65), (8, 0.95)):
                    kv(b, s, v)
            elif odd:
                for s, v in ((0, 1.0), (6, 0.6), (8, 0.95), (14, 0.62)):
                    kv(b, s, v)
            else:
                for s, v in ((0, 1.0), (8, 0.95), (11, 0.5)):
                    kv(b, s, v)
            # снейр
            sv(b, 8, 1.0)
            put(perc, clap, b, 8, peak_db=-13.0, pan_=0.15)
            if odd:
                sv(b, 15, 0.45, sound=sn_ghost, peak=-10.0)
            if i == 7:
                for s, v in ((12, 0.45), (13, 0.55), (14, 0.7), (15, 0.9)):
                    sv(b, s, v, sound=sn_ghost, peak=-9.0)
            # тики 16-х
            for s in range(16):
                tv(b, s, vel=float(0.72 if s % 4 == 0 else (0.5 if s % 2 == 0 else 0.34)),
                   pan_=float(rng.uniform(-0.45, 0.45)))
            # хэты — 8-е с оффбит-акцентами
            for s in range(0, 16, 2):
                hv(b, s + 0.0, vel=float(0.75 if s % 4 == 2 else 0.5), pan_=float(rng.uniform(-0.25, 0.25)))
            # анвил на оффбитах (2 такта из 4)
            if i % 4 == 0:
                put(perc, anvil_hi, b, 2, peak_db=-16.0, pan_=-0.25)
                put(perc, anvil_hi, b, 10, peak_db=-16.0, pan_=0.25)
            elif i % 4 == 2:
                put(perc, anvil_lo, b, 6, peak_db=-15.5, pan_=0.2)
                put(perc, anvil_hi, b, 14, peak_db=-16.0, pan_=-0.2)
            if big:
                put(perc, anvil_lo, b, 4, peak_db=-17.0, pan_=0.0)
                put(perc, anvil_hi, b, 12, peak_db=-17.0, pan_=0.0)

    hook_drums(29, big=False)

    # ============================================================ BREAK 37–40: без ударных

    # ============================================================ VERSE 2 43–74: мягко
    k_warm = S.kick(sub_freq=54.0, start_freq=95.0, pitch_time=0.028, decay=0.22, click=0.22, drive=1.2)
    for b in range(43, 75):
        kv(b, 0, 0.82, sound=k_warm, peak=-5.0)
        if b in (43, 45, 47, 49, 51, 53, 55, 57, 59, 61, 63, 65, 67, 69, 71, 73):
            kv(b, 8, 0.62, sound=k_warm, peak=-5.0)
        # мягкий «клап» на 3-ю долю — тихо, с LP
        if b <= 65:
            put(perc, clap_soft, b, 8, peak_db=-18.0, pan_=0.1, gain_db=-1.0)
        # «капли» (замедленные тики) на оффбитах
        if b <= 65:
            for s in (2, 6, 10, 14):
                if rng.uniform() < 0.75:
                    dv = _DROP_VARIANTS[int(rng.integers(0, 3))]
                    put(hats, dv, b, s, peak_db=-21.0 + _vel_gain(float(rng.uniform(0.6, 1.0))),
                        pan_=float(rng.uniform(-0.5, 0.5)))
        # в круге IV (66–74) капли редеют
        elif b <= 72 and rng.uniform() < 0.5:
            dv = _DROP_VARIANTS[int(rng.integers(0, 3))]
            put(hats, dv, b, 6, peak_db=-23.0, pan_=float(rng.uniform(-0.4, 0.4)))

    # ============================================================ HOOK 2 (75–82): как Hook 1, шире
    hook_drums(75, big=True)

    # ============================================================ BRIDGE 83–90: «сердцебиение» 808
    hb = S.eight08(55.0, 0.26, drive=1.4, attack=0.006, decay=0.07, sustain=0.25, release=0.05)
    hb2 = S.eight08(55.0, 0.22, drive=1.3, attack=0.006, decay=0.06, sustain=0.25, release=0.05)
    for b in range(83, 91):
        put(kick, hb, b, 0.0, peak_db=-9.0)
        put(kick, hb2, b, 1.35, peak_db=-13.0)
        if b in (85, 87):
            put(kick, hb2, b, 9.35, peak_db=-16.0)

    # ============================================================ HOOK 3 (91–98): максимум
    hook_drums(91, big=True)

    # 99–103: эхо-секция — сердцебиение вместо бита
    for b in range(99, 104):
        put(kick, hb, b, 0.0, peak_db=-11.0)
        put(kick, hb2, b, 1.35, peak_db=-15.0)

    # ============================================================ OUTRO 104–115
    # 104–108: «умирающий» хук-бит (тише, мягче)
    k_out = S.kick(sub_freq=50.0, start_freq=110.0, pitch_time=0.03, decay=0.24, click=0.35, drive=1.4)
    for i, b in enumerate(range(104, 109)):
        kv(b, 0, 0.9, sound=k_out)
        kv(b, 8, 0.72, sound=k_out)
        if i % 2 == 1:
            kv(b, 14, 0.4, sound=k_out)
        sv(b, 8, 0.72 if i < 3 else 0.55, sound=sn_main, peak=-8.5)
        put(perc, clap_soft, b, 8, peak_db=-17.0, pan_=0.1)
        for s in range(0, 16, 2):
            tv(b, s, vel=float(0.55 if s % 4 == 2 else 0.36), pan_=float(rng.uniform(-0.35, 0.35)))
    # 109: серво + пэд (эхо «В вашу тишину») — только сердцебиение
    for b in (109,):
        put(kick, hb, b, 0.0, peak_db=-10.0)
        put(kick, hb2, b, 1.35, peak_db=-14.0)
    # 110–111: «Царь встал. Приговор исполнен.» — большие удары
    kv(110, 0, 1.0, sound=k_out)
    put(perc, anvil_lo, 110, 0, peak_db=-9.0)
    sv(110, 8, 0.9)
    kv(111, 0, 1.0, sound=k_out)
    put(perc, anvil_lo, 111, 0, peak_db=-10.0)
    sv(111, 8, 0.85)
    # 112–115: затухание — только сердцебиение
    for b in (112, 113, 114, 115):
        g = -10.0 - (b - 112) * 1.5
        put(kick, hb, b, 0.0, peak_db=g)
        put(kick, hb2, b, 1.35, peak_db=g - 4.0)

    for buf in (kick, snare, hats, perc):
        _scale_pk(buf, -1.5)
    return {"kick": kick, "snare": snare, "hats": hats, "perc": perc}


# =========================================================================== БАС
def build_bass(pos_adlib=None):
    b808 = new_bus()
    bsaw = new_bus()

    def n808(bar, step, root, dur_beats, drive=1.4, peak=-6.0, glide=0.0, gain_db=0.0,
             glide_start=None, sustain=0.75, decay=0.8, vel=1.0):
        f = C.midi(root)
        x = S.eight08(f, dur_beats * C.BEAT, drive=drive, attack=0.006, decay=decay,
                      sustain=sustain, release=0.07, glide_down=glide, glide_time=0.07,
                      glide_start=glide_start, glide_in_time=0.05)
        put(b808, x, bar, step, peak_db=peak + _vel_gain(vel) + gain_db)

    def saw(bar, step, root, dur_beats, peak=-10.0, cutoff=750.0, gain_db=0.0, vel=1.0, drive=2.2):
        # бас-синт дублирует 808 октавой выше
        x = S.saw_bass(C.midi(root + 12), dur_beats * C.BEAT, drive=drive, cutoff=cutoff)
        put(bsaw, x, bar, step, peak_db=peak + _vel_gain(vel) + gain_db)

    # ============================================================ VERSE 1 (9–24): 808 без дисторшна
    # Блок A: Eb | Eb | Eb | Eb (в 12-м — уход в Db на 3-й доле)
    n808(9, 0, R_Eb, 2.6, drive=1.25, peak=-6.0)
    n808(9, 8, R_Eb, 1.5, drive=1.25, peak=-6.0, vel=0.85)
    n808(10, 0, R_Eb, 2.6, drive=1.25, peak=-6.0)
    n808(10, 8, R_Eb, 1.15, drive=1.25, peak=-6.0, vel=0.85, glide=1.5)
    n808(10, 14, R_Eb, 0.45, drive=1.25, peak=-6.0, vel=0.6)
    n808(11, 0, R_Eb, 2.6, drive=1.25, peak=-6.0)
    n808(11, 8, R_Eb, 1.5, drive=1.25, peak=-6.0, vel=0.85)
    n808(12, 0, R_Eb, 1.7, drive=1.25, peak=-6.0)
    n808(12, 8, R_Db, 1.3, drive=1.3, peak=-6.0, glide=1.0)
    n808(12, 14, R_Db, 0.45, drive=1.3, peak=-6.0, vel=0.6)

    # Блок B (13–16): Eb | Eb | Db | Db  + апдбит-пульс на «и» 3-й доли
    for b, r in ((13, R_Eb), (14, R_Eb), (15, R_Db), (16, R_Db)):
        n808(b, 0, r, 2.2, drive=1.3, peak=-6.0)
        n808(b, 6, r, 0.9, drive=1.3, peak=-6.0, vel=0.62)
        n808(b, 8, r, 1.45, drive=1.3, peak=-6.0, vel=0.9)
        if b == 16:
            n808(b, 11, r, 0.45, drive=1.3, peak=-6.0, vel=0.6)

    # Блок C (17–20): Eb | B | Db | Eb (обрыв на 20-м после 2-й доли)
    n808(17, 0, R_Eb, 1.7, drive=1.45, peak=-5.7)
    n808(17, 6, R_Eb, 0.9, drive=1.45, peak=-5.7, vel=0.65)
    n808(17, 8, R_Eb, 1.4, drive=1.45, peak=-5.7, vel=0.9)
    n808(17, 14, R_Eb, 0.45, drive=1.45, peak=-5.7, vel=0.6)
    n808(18, 0, R_B, 1.7, drive=1.45, peak=-5.7)
    n808(18, 6, R_B, 0.9, drive=1.45, peak=-5.7, vel=0.65)
    n808(18, 8, R_B, 1.4, drive=1.45, peak=-5.7, vel=0.9)
    n808(18, 14, R_B, 0.45, drive=1.45, peak=-5.7, vel=0.6)
    n808(19, 0, R_Db, 1.7, drive=1.45, peak=-5.7)
    n808(19, 6, R_Db, 0.9, drive=1.45, peak=-5.7, vel=0.65)
    n808(19, 8, R_Db, 1.4, drive=1.45, peak=-5.7, vel=0.9)
    n808(19, 14, R_Db, 0.45, drive=1.45, peak=-5.7, vel=0.6)
    n808(20, 0, R_Eb, 1.65, drive=1.45, peak=-5.7, glide=2.0)

    # Блок D (21–24): Eb | Eb | B | Db→Eb (обрыв на 24-м после 2-й доли)
    for b, r in ((21, R_Eb), (22, R_Eb), (23, R_B), (24, R_Db)):
        n808(b, 0, r, 1.7, drive=1.4, peak=-5.8)
        n808(b, 6, r, 0.85, drive=1.4, peak=-5.8, vel=0.62)
        n808(b, 8, r, 1.4, drive=1.4, peak=-5.8, vel=0.9)
        if b in (21, 23):
            n808(b, 14, r, 0.45, drive=1.4, peak=-5.8, vel=0.6)

    # ============================================================ PRE-HOOK 25–26: саб срезан (нет 808)
    # 27–28: возврат 808 (Eb долгий)
    n808(27, 0, R_Eb, 3.6, drive=1.5, peak=-5.8)
    n808(27, 8, R_Eb, 1.7, drive=1.5, peak=-5.8, vel=0.9)
    n808(28, 0, R_Eb, 3.3, drive=1.5, peak=-5.8, glide=0.0)
    # (обрыв на 28 step 14 — гейтится в build_gates)

    # ============================================================ HOOK (29–36 / 75–82 / 91–98)
    def hook_bass(b0, octave=False, drive=3.4, peak=-5.5):
        prog = [R_Eb, R_Eb, R_B, R_B, R_Db, R_Db, R_B, R_Db]
        for i in range(8):
            b = b0 + i
            r = prog[i]
            # 808
            n808(b, 0, r, 1.7, drive=drive, peak=peak)
            n808(b, 6, r, 0.85, drive=drive, peak=peak, vel=0.66)
            n808(b, 8, r, 1.4, drive=drive, peak=peak, vel=0.92)
            if i in (1, 3, 5):
                n808(b, 14, r, 0.45, drive=drive, peak=peak, vel=0.62)
            if i == 7:
                n808(b, 14, R_Eb, 0.45, drive=drive, peak=peak, vel=0.7, glide_start=C.midi(R_Eb) * 1.5)
            # saw-бас октавой выше
            saw(b, 0, r, 1.7, peak=-11.0, cutoff=760.0)
            saw(b, 6, r, 0.85, peak=-11.0, cutoff=760.0, vel=0.7)
            saw(b, 8, r, 1.4, peak=-11.0, cutoff=760.0, vel=0.92)
            if i in (1, 3, 5):
                saw(b, 14, r, 0.45, peak=-11.0, cutoff=760.0, vel=0.65)
            if octave:
                # октава 808 вверх (суб-октавный форсаж) — тише
                n808(b, 0, r + 12, 1.7, drive=2.2, peak=peak - 7.5)
                n808(b, 8, r + 12, 1.4, drive=2.2, peak=peak - 7.5, vel=0.9)

    hook_bass(29, octave=False)
    hook_bass(75, octave=False, drive=3.6)
    hook_bass(91, octave=True, drive=3.8, peak=-5.3)

    # ============================================================ VERSE 2 (43–74): мягкий тёплый 808
    # корни по кругам: I: Gb→Db, II: B→Gb, III: Gb→Db→B, IV: Eb→B→Gb→Eb
    v2_roots = {}
    for b in range(43, 47): v2_roots[b] = R_Gb_W
    for b in range(47, 51): v2_roots[b] = R_Db
    for b in range(51, 54): v2_roots[b] = R_B
    for b in range(54, 57): v2_roots[b] = R_Gb_W
    for b in range(57, 60): v2_roots[b] = R_Gb_W
    for b in range(60, 63): v2_roots[b] = R_Db
    for b in range(63, 66): v2_roots[b] = R_B
    for b in range(66, 69): v2_roots[b] = R_Eb
    for b in range(69, 72): v2_roots[b] = R_B
    for b in range(72, 74): v2_roots[b] = R_Gb_W
    v2_roots[74] = R_Eb

    for b in range(43, 75):
        r = v2_roots[b]
        if b <= 65:
            # мягкий 808: 1-я доля (длинно) + 3-я доля (покороче), без дисторшна
            n808(b, 0, r, 1.75, drive=1.15, peak=-6.5, sustain=0.86, decay=1.0, vel=0.9)
            n808(b, 8, r, 1.25, drive=1.15, peak=-6.5, sustain=0.86, decay=1.0, vel=0.72, glide=0.8)
        elif b <= 72:
            n808(b, 0, r, 2.2, drive=1.15, peak=-6.8, sustain=0.86, decay=1.0, vel=0.8)
        else:
            n808(b, 0, r, 2.6, drive=1.1, peak=-7.2, sustain=0.86, decay=1.1, vel=0.7, glide=1.5)

    # ============================================================ BRIDGE (83–90): без 808 (только сердцебиение в kick)

    # ============================================================ HOOK 3 echo (99–103): мягкий 808
    n808(99, 0, R_Gb_W, 2.8, drive=1.15, peak=-7.2, vel=0.8)
    n808(100, 0, R_Gb_W, 2.2, drive=1.15, peak=-7.5, vel=0.7)
    n808(101, 0, R_Db, 2.8, drive=1.15, peak=-7.2, vel=0.8)
    n808(102, 0, R_Db, 2.2, drive=1.15, peak=-7.5, vel=0.7)
    n808(103, 0, R_Eb, 2.6, drive=1.2, peak=-7.5, vel=0.72, glide=1.5)

    # ============================================================ OUTRO (104–115)
    prog_out = {104: R_Eb, 105: R_Eb, 106: R_B, 107: R_Db, 108: R_Db}
    for b, r in prog_out.items():
        n808(b, 0, r, 1.7, drive=1.6, peak=-6.5, vel=0.9)
        n808(b, 8, r, 1.25, drive=1.6, peak=-6.5, vel=0.72)
        saw(b, 0, r, 1.7, peak=-13.0, cutoff=650.0)
    # 110–111: большие удары
    n808(110, 0, R_Eb, 2.6, drive=2.0, peak=-5.8, glide=2.0)
    n808(111, 0, R_Eb, 2.6, drive=2.0, peak=-6.0, glide=2.0)
    # 112–115: тонкий педальный 808 на 1-ю долю (затухает)
    for i, b in enumerate((112, 113, 114, 115)):
        n808(b, 0, R_Eb, 2.8, drive=1.15, peak=-8.5 - i * 1.2, vel=0.7)

    for buf in (b808, bsaw):
        _scale_pk(buf, -2.0)
    return {"b808": b808, "bsaw": bsaw}


# =========================================================================== МЕЛОДИЯ / ПЭДЫ / ХОР
def _riff(chord: str):
    """2-тактовый рифф лида (события: (такт_риффа 0/1, step, dur_beats, midi, gain_db))."""
    if chord == "Eb":
        r0 = [(0, 0.0, 1.5, 63), (0, 6.0, 0.5, 66), (0, 8.0, 0.5, 65), (0, 12.0, 1.0, 70)]
        r1 = [(1, 0.0, 1.5, 63), (1, 6.0, 0.5, 66), (1, 8.0, 0.25, 65), (1, 9.0, 0.25, 63),
              (1, 10.0, 0.5, 61), (1, 12.0, 1.0, 58)]
        return r0, r1
    if chord == "B":
        r0 = [(0, 0.0, 1.5, 59), (0, 6.0, 0.5, 63), (0, 8.0, 0.5, 61), (0, 12.0, 1.0, 66)]
        r1 = [(1, 0.0, 1.5, 59), (1, 6.0, 0.5, 63), (1, 8.0, 0.25, 61), (1, 9.0, 0.25, 59),
              (1, 10.0, 0.5, 56), (1, 12.0, 1.0, 54)]
        return r0, r1
    if chord == "Db":
        r0 = [(0, 0.0, 1.5, 61), (0, 6.0, 0.5, 65), (0, 8.0, 0.5, 63), (0, 12.0, 1.0, 68)]
        r1 = [(1, 0.0, 1.5, 61), (1, 6.0, 0.5, 65), (1, 8.0, 0.25, 63), (1, 9.0, 0.25, 61),
              (1, 10.0, 0.5, 58), (1, 12.0, 1.0, 56)]
        return r0, r1
    raise ValueError(chord)


def build_synths():
    lead = new_bus()
    pad = new_bus()
    choir = new_bus()
    fx = new_bus()
    atmo = new_bus()
    send_hall = new_bus()
    send_plate = new_bus()
    send_delay = new_bus()

    rng = np.random.default_rng(777)

    def lead_note(bar, step, dur_beats, note, peak=-13.0, gain_db=0.0, cutoff=3000.0, bell_mix=0.35,
                  wide=True, send_h=0.0, send_d=0.0):
        dur = dur_beats * C.BEAT
        a = S.lead_saw(C.midi(note), dur * 0.96, cutoff=cutoff, seed=int(note * 7 + bar))
        b = S.lead_bell(C.midi(note + 12), dur=dur * 1.4, ratio=1.41, index=2.4, decay=max(0.25, dur * 0.45))
        if wide:
            a = C.pan(a, -0.18)
        x = a * np.float32(1.0)
        x[: min(len(x), len(b)), :] += C.pan(b, 0.22)[: min(len(x), len(b))] * np.float32(bell_mix)
        if bell_mix > 0:
            # колокол может быть длиннее — добавим хвост
            if len(b) > len(x):
                x = np.concatenate([x, C.pan(b, 0.22)[len(x):] * np.float32(bell_mix)], axis=0)
        put(lead, x, bar, step, peak_db=peak + gain_db)
        if send_h > 0:
            C.mix_into(send_hall, _nrm_pk(x, peak + gain_db), C.step_pos(bar, step), gain=send_h)
        if send_d > 0:
            C.mix_into(send_delay, _nrm_pk(x, peak + gain_db), C.step_pos(bar, step), gain=send_d)

    def bell_note(bar, step, note, peak=-17.0, dur=2.2, gain_db=0.0, pan_=0.0, send_h=0.0):
        x = S.lead_bell(C.midi(note), dur=dur, ratio=1.41, index=2.2, decay=dur * 0.35)
        put(lead, x, bar, step, peak_db=peak + gain_db, pan_=pan_)
        if send_h > 0:
            C.mix_into(send_hall, C.pan(_nrm_pk(x, peak + gain_db), pan_), C.step_pos(bar, step), gain=send_h)

    def pad_chord(bar, nbars, chord, kind="cold", rms=-21.0, gain_db=0.0, send_h=0.0,
                  cutoff=None, attack=None, release=None):
        dur = nbars * C.BAR
        if kind == "cold":
            x = S.pad_cold(CH[chord], dur, cutoff=cutoff or 950.0, attack=attack or 0.9,
                           release=release or 1.6, seed=int(bar * 3 + len(chord)))
        else:
            x = S.pad_warm(CH[chord], dur, attack=attack or 0.4, release=release or 0.9,
                           cutoff=cutoff or 1650.0, seed=int(bar * 5 + len(chord)))
        put(pad, x, bar, 0, rms_db=rms + gain_db)
        if send_h > 0:
            C.mix_into(send_hall, _nrm_rms(x, rms + gain_db), C.step_pos(bar, 0), gain=send_h)

    def choir_chord(bar, nbars, chord, rms=-23.0, gain_db=0.0, vowel="ah", send_h=0.0, attack=0.5):
        x = S.choir_ah(CH_HI[chord], nbars * C.BAR, attack=attack, release=1.2, seed=int(bar * 11), vowel=vowel)
        put(choir, x, bar, 0, rms_db=rms + gain_db)
        if send_h > 0:
            C.mix_into(send_hall, _nrm_rms(x, rms + gain_db), C.step_pos(bar, 0), gain=send_h)

    def fx_riser(bar, step, dur_beats, peak=-12.0, gain_db=0.0, tone=None, push_send=0.0):
        dur = dur_beats * C.BEAT
        x = S.riser(dur, tone=tone)
        put(fx, x, bar, step, peak_db=peak + gain_db)
        if push_send > 0:
            C.mix_into(send_hall, _nrm_pk(x, peak + gain_db), C.step_pos(bar, step), gain=push_send)

    # ============================================================ INTRO (1–8)
    # пэды: 1–4 Eb minor, 5–6 B major, 7–8 Db open
    pad_chord(1, 4, "Eb", "cold", rms=-20.0, send_h=0.35, cutoff=850.0, attack=1.2, release=1.2)
    pad_chord(5, 2, "B", "cold", rms=-20.0, send_h=0.35, cutoff=900.0, attack=0.8, release=1.2)
    pad_chord(7, 2, "Db", "cold", rms=-19.0, send_h=0.35, cutoff=1000.0, attack=0.8, release=1.0)
    # дрон на весь интро
    dr = S.drone(C.bar_to_sec(9) - 0.2, f=38.89, seed=11, bright=0.3)
    put(atmo, dr, 1, 0, rms_db=-22.0)
    # далёкий колокол (мотив)
    bell_note(3, 8, 75, peak=-18.0, dur=2.6, pan_=-0.25, send_h=0.6)   # Eb5
    bell_note(5, 4, 78, peak=-19.0, dur=2.6, pan_=0.3, send_h=0.6)     # Gb5
    bell_note(6, 0, 77, peak=-19.0, dur=2.4, pan_=-0.15, send_h=0.6)   # F5
    bell_note(7, 8, 82, peak=-18.0, dur=2.8, pan_=0.2, send_h=0.65)    # Bb5
    # шёпот-дыхание (без слов) 2–3 такты
    wh = S.whisper_noise(C.bar_to_sec(2) + 0.1, seed=5)
    put(atmo, wh, 2, 4, rms_db=-33.0, pan_=-0.1)
    # серво-движения
    put(fx, S.servo_move(0.7, 88.0, 130.0, seed=21), 5, 10, peak_db=-19.0, pan_=0.3)
    put(fx, S.servo_move(0.5, 100.0, 145.0, seed=22), 7, 0, peak_db=-21.0, pan_=-0.3)
    # рисерзер 7–8 (2 такта = 8 долей)
    fx_riser(7, 0, 8.0, peak=-12.5, tone=110.0, push_send=0.15)

    # ============================================================ VERSE 1 (9–24)
    # пэды тихо
    pad_chord(9, 4, "Eb", "cold", rms=-23.5, send_h=0.3, cutoff=800.0)
    pad_chord(13, 2, "Eb", "cold", rms=-23.0, send_h=0.3, cutoff=850.0)
    pad_chord(15, 2, "Db", "cold", rms=-22.5, send_h=0.3, cutoff=900.0)
    pad_chord(17, 1, "Eb", "cold", rms=-22.0, send_h=0.3, cutoff=950.0)
    pad_chord(18, 1, "B", "cold", rms=-22.0, send_h=0.3, cutoff=950.0)
    pad_chord(19, 1, "Db", "cold", rms=-22.0, send_h=0.3, cutoff=1000.0)
    pad_chord(20, 1, "Eb", "cold", rms=-22.5, send_h=0.3, cutoff=900.0, attack=0.2, release=0.5)
    pad_chord(21, 2, "Eb", "cold", rms=-22.5, send_h=0.3, cutoff=900.0)
    pad_chord(23, 1, "B", "cold", rms=-22.0, send_h=0.3, cutoff=1000.0)
    pad_chord(24, 1, "Db", "cold", rms=-22.0, send_h=0.3, cutoff=1000.0, attack=0.2, release=0.6)
    # дрон-подложка на Verse 1 (до Pre-Hook)
    dr = S.drone(C.bar_to_sec(25) - C.bar_to_sec(9), f=38.89, seed=12, bright=0.15)
    put(atmo, dr, 9, 0, rms_db=-29.0)
    # лид — приглушённые мотивные вставки (колокол)
    bell_note(10, 8, 75, peak=-21.0, dur=2.0, pan_=0.2, send_h=0.5)
    bell_note(12, 6, 70, peak=-22.0, dur=2.0, pan_=-0.2, send_h=0.5)
    bell_note(14, 8, 78, peak=-21.0, dur=2.0, pan_=0.15, send_h=0.5)
    bell_note(16, 4, 73, peak=-22.0, dur=2.0, pan_=-0.15, send_h=0.5)
    bell_note(18, 8, 70, peak=-21.0, dur=2.0, pan_=0.2, send_h=0.5)
    bell_note(20, 0, 75, peak=-21.0, dur=2.2, pan_=-0.2, send_h=0.5)
    bell_note(22, 8, 78, peak=-21.0, dur=2.0, pan_=0.15, send_h=0.5)
    bell_note(24, 0, 75, peak=-20.5, dur=2.4, pan_=0.0, send_h=0.5)
    # тихий серво на 21
    put(fx, S.servo_move(0.5, 95.0, 135.0, seed=23), 21, 8, peak_db=-23.0, pan_=-0.3)

    # ============================================================ PRE-HOOK (25–28)
    pad_chord(25, 2, "Eb", "cold", rms=-22.5, send_h=0.3, cutoff=1100.0, attack=0.3, release=0.4)
    pad_chord(27, 2, "Eb", "cold", rms=-20.5, send_h=0.3, cutoff=1500.0, attack=0.3, release=0.3)
    # рисерзер 27–28 (2 такта до 28 step 14)
    ris = S.riser(2.0 * C.BAR + 14 * C.SIXTEENTH - 2.0 * C.BAR, tone=150.0)  # ровно до step 14 бара 28
    put(fx, ris, 27, 0, peak_db=-11.0)
    C.mix_into(send_hall, _nrm_pk(ris, -11.0), C.step_pos(27, 0), gain=0.1)
    # шёпот-дыхание перед хуком (25–26)
    wh = S.whisper_noise(2 * C.BAR - 0.2, seed=6)
    put(atmo, wh, 25, 0, rms_db=-32.0, pan_=0.15)

    # ============================================================ HOOK 1 (29–36)
    def hook_synths(b0, big=False, rms_pad=-20.0, rms_ch=-21.5):
        # гармония: Eb(1–2) | B(3–4) | Db(5–6) | B(7) | Db(8)
        for i, ch in enumerate(["Eb", "B", "Db"]):
            pad_chord(b0 + i * 2, 2, ch, "cold", rms=rms_pad, send_h=0.32, cutoff=1250.0, attack=0.25, release=0.5)
            choir_chord(b0 + i * 2, 2, ch, rms=rms_ch + (1.0 if big else 0.0), send_h=0.45, vowel="ah", attack=0.35)
        for off, ch in ((6, "B"), (7, "Db")):
            pad_chord(b0 + off, 1, ch, "cold", rms=rms_pad, send_h=0.32, cutoff=1250.0, attack=0.2, release=0.35)
            choir_chord(b0 + off, 1, ch, rms=rms_ch + (1.0 if big else 0.0), send_h=0.45, vowel="ah", attack=0.3)
        # лид-рифф по 2 бара
        seq = ["Eb", "B", "Db"] if True else []
        # 29–30 Eb, 31–32 B, 33–34 Db, 35 B (1 бар), 36 Db (1 бар)
        chords = ["Eb", "B", "Db", "B", "Db"]
        for k, ch in enumerate(chords):
            bar0 = b0 + k * 2 if k < 3 else (b0 + 6 if k == 3 else b0 + 7)
            r0, r1 = _riff(ch)
            evs = r0 if k < 3 else (r0 if k == 3 else r1)
            # для 35 (B) — первый бар риффа B; для 36 (Db) — первый бар риффа Db
            if k == 3:
                evs = r0
            if k == 4:
                evs = r0
            for (rb, st, dur, note) in evs:
                lead_note(bar0 + (rb if k < 3 else 0), st, dur, note, peak=-13.5,
                          bell_mix=0.4, cutoff=3100.0, send_h=0.22, send_d=0.12)
        # дополнительный «звон» колокола в начале хука
        bell_note(b0, 0, 75, peak=-19.0, dur=2.4, pan_=0.25, send_h=0.6)

    hook_synths(29, big=False)

    # ============================================================ BREAK (37–40)
    pad_chord(37, 4, "Eb", "cold", rms=-21.5, send_h=0.35, cutoff=700.0, attack=0.8, release=1.2)
    dr = S.drone(4 * C.BAR, f=38.89, seed=13, bright=0.2)
    put(atmo, dr, 37, 0, rms_db=-24.0)
    put(atmo, S.whisper_noise(2 * C.BAR - 0.3, seed=7), 37, 4, rms_db=-31.0, pan_=-0.2)
    put(fx, S.servo_move(0.9, 80.0, 125.0, seed=31), 37, 6, peak_db=-18.0, pan_=0.35)
    put(fx, S.servo_move(0.6, 105.0, 150.0, seed=32), 38, 10, peak_db=-20.0, pan_=-0.35)
    put(fx, S.gauss_zap(0.5, seed=41), 39, 0, peak_db=-16.0, pan_=0.2)
    C.mix_into(send_hall, _nrm_pk(S.gauss_zap(0.5, seed=41), -16.0), C.step_pos(39, 0), gain=0.3)
    put(fx, S.servo_move(0.7, 90.0, 140.0, seed=33), 39, 10, peak_db=-19.0, pan_=0.3)
    # реверс-свэлл на 40-м → обрезается на 41.0 (стоп-тайм)
    sw = S.riser(1.0 * C.BAR, f_lo=250.0, f_hi=11000.0, seed=55, tone=130.0)
    put(fx, sw, 40, 0, peak_db=-11.0)

    # ============================================================ STOP-TIME (41–42)
    # 41: тишина (гейт в render). 42, 1-я доля: саб-дроп (2 доли) + мягкий пэд с 3-й доли
    sd = S.sub_drop(2.0 * C.BEAT, f_start=62.0, f_end=28.0, drive=2.4)
    put(fx, sd, 42, 0, peak_db=-10.5)
    pad_chord(42, 1, "Gb", "warm", rms=-20.0, send_h=0.3, gain_db=0.0, cutoff=1500.0, attack=0.35, release=0.8)
    put(fx, S.whisper_noise(1.2, seed=8, f1=2400.0, f2=5600.0), 42, 8, rms_db=-31.0, pan_=0.2)

    # ============================================================ VERSE 2 (43–74): тёплые пэды
    # аккорды по тактам
    v2_ch = {}
    for b in range(43, 47): v2_ch[b] = "Gb"
    for b in range(47, 51): v2_ch[b] = "DbM"
    for b in range(51, 54): v2_ch[b] = "B"
    for b in range(54, 57): v2_ch[b] = "Gb"
    for b in range(57, 60): v2_ch[b] = "Gb"
    for b in range(60, 63): v2_ch[b] = "DbM"
    for b in range(63, 66): v2_ch[b] = "B"
    for b in range(66, 69): v2_ch[b] = "Eb"
    for b in range(69, 72): v2_ch[b] = "B"
    for b in range(72, 74): v2_ch[b] = "Gb"
    v2_ch[74] = "Eb"

    # непрерывный тёплый пэд: склеиваем по сменам аккорда
    b = 43
    while b <= 74:
        ch = v2_ch[b]
        b2 = b
        while b2 + 1 <= 74 and v2_ch[b2 + 1] == ch and (b2 + 1 - b) < 4:
            b2 += 1
        nbars = b2 - b + 1
        # к концу (66+) уровень падает и окрас темнее
        if b < 66:
            rms = -20.0
            cut = 1700.0
        elif b < 72:
            rms = -21.5
            cut = 1400.0
        else:
            rms = -23.0
            cut = 1100.0
        pad_chord(b, nbars, ch, "warm", rms=rms, send_h=0.28, cutoff=cut, attack=0.35, release=0.8)
        b = b2 + 1

    # дрон-подложка тёплая? — нет, только шёпот-воздух в начале и в круге IV
    put(atmo, S.whisper_noise(2 * C.BAR, seed=9, f1=2600.0, f2=5800.0), 43, 0, rms_db=-33.0, pan_=-0.15)
    put(atmo, S.whisper_noise(2 * C.BAR, seed=10, f1=2200.0, f2=5000.0), 66, 0, rms_db=-34.0, pan_=0.2)

    # лид-мотив «вверх» с 51-го (мягкие колокола, восходящие арпеджио)
    up_phrases = [
        (51, 0.0, [66, 70, 73, 68]),   # Gb4 Bb4 Db5 Ab4 (над B major — Gb/Bb/Db/Ab: Ab не в B-dur! → заменим на 71?)
        (54, 0.0, [66, 70, 73, 78]),
        (57, 0.0, [66, 70, 73, 78]),
        (60, 0.0, [65, 68, 73, 68]),
        (63, 0.0, [63, 66, 70, 71]),
        (66, 0.0, [63, 66, 70, 75]),
        (69, 0.0, [63, 66, 70, 71]),
    ]
    for (bar_, st, notes) in up_phrases:
        for k, nn in enumerate(notes):
            bell_note(bar_, st + k * 3.0, nn, peak=-19.5 - k * 0.6, dur=2.6, pan_=(-0.25 + 0.17 * k), send_h=0.55)

    # ============================================================ HOOK 2 (75–82): как Hook 1 + шире
    hook_synths(75, big=True, rms_pad=-19.5, rms_ch=-20.5)
    # доп. колокол-звон
    bell_note(75, 0, 75, peak=-18.0, dur=2.6, pan_=-0.25, send_h=0.65)
    bell_note(79, 0, 75, peak=-19.0, dur=2.6, pan_=0.25, send_h=0.65)

    # ============================================================ BRIDGE (83–90): почти сухо, пэд + шёпот
    pad_chord(83, 3, "Eb", "cold", rms=-20.5, send_h=0.25, cutoff=650.0, attack=0.8, release=1.0)
    pad_chord(86, 2, "B", "cold", rms=-21.0, send_h=0.25, cutoff=650.0, attack=0.7, release=1.0)
    pad_chord(88, 2, "Db", "cold", rms=-21.0, send_h=0.25, cutoff=680.0, attack=0.7, release=1.0)
    pad_chord(90, 1, "Eb", "cold", rms=-21.0, send_h=0.25, cutoff=700.0, attack=0.4, release=0.6)
    dr = S.drone(8 * C.BAR, f=38.89, seed=14, bright=0.15)
    put(atmo, dr, 83, 0, rms_db=-25.0)
    put(atmo, S.whisper_noise(2 * C.BAR, seed=15), 84, 8, rms_db=-32.0, pan_=0.2)
    put(atmo, S.whisper_noise(2 * C.BAR, seed=16), 88, 8, rms_db=-33.0, pan_=-0.2)
    # «шёпот лида» — колокол едва слышно (тема) на 84 и 86
    bell_note(84, 8, 63, peak=-23.0, dur=2.4, pan_=0.2, send_h=0.5)
    bell_note(86, 0, 59, peak=-23.0, dur=2.4, pan_=-0.2, send_h=0.5)
    bell_note(89, 0, 61, peak=-23.0, dur=2.4, pan_=0.15, send_h=0.5)
    # «Царь — слушает» (такт 90): низкий гул-подложка; рисерзер в 90 step 12→16 (2 доли)
    put(fx, S.gauss_zap(0.45, seed=42, f_lo=900.0, f_hi=4500.0), 90, 2, peak_db=-18.0, pan_=0.0)
    fx_riser(90, 12, 4.0, peak=-12.0, tone=120.0, push_send=0.1)

    # ============================================================ HOOK 3 (91–103)
    hook_synths(91, big=True, rms_pad=-19.0, rms_ch=-19.5)
    # доп. «толпа»: короткие хоровые стабы на 91, 93, 95, 97 (как gang-vocal)
    bell_note(91, 0, 75, peak=-17.5, dur=2.8, pan_=0.25, send_h=0.65)
    bell_note(95, 0, 75, peak=-18.0, dur=2.8, pan_=-0.25, send_h=0.65)
    # 99–103: эхо-секция — тёплый пэд-«память», как отголосок Verse 2
    pad_chord(99, 2, "Gb", "warm", rms=-21.0, send_h=0.32, cutoff=1600.0, attack=0.35, release=0.7)
    pad_chord(101, 2, "DbM", "warm", rms=-21.0, send_h=0.32, cutoff=1600.0, attack=0.35, release=0.7)
    pad_chord(103, 1, "Eb", "warm", rms=-22.0, send_h=0.32, cutoff=1300.0, attack=0.35, release=0.7)
    # тихие «капли»
    for b_, st in ((99, 2), (99, 10), (100, 6), (100, 14), (101, 2), (101, 10), (102, 6), (102, 14), (103, 6)):
        dv = _DROP_VARIANTS[int(rng.integers(0, 3))]
        put(atmo, dv, b_, st, peak_db=-23.0, pan_=float(rng.uniform(-0.45, 0.45)))
    # мягкий колокол-мотив
    bell_note(99, 4, 66, peak=-21.0, dur=2.6, pan_=-0.2, send_h=0.55)
    bell_note(101, 4, 65, peak=-21.0, dur=2.6, pan_=0.2, send_h=0.55)
    bell_note(103, 0, 63, peak=-20.5, dur=2.6, pan_=0.0, send_h=0.55)

    # ============================================================ OUTRO (104–115)
    pad_chord(104, 2, "Eb", "cold", rms=-21.0, send_h=0.3, cutoff=1100.0, attack=0.4, release=0.6)
    pad_chord(106, 1, "B", "cold", rms=-21.0, send_h=0.3, cutoff=1100.0, attack=0.3, release=0.5)
    pad_chord(107, 2, "Db", "cold", rms=-21.0, send_h=0.3, cutoff=1100.0, attack=0.3, release=0.5)
    pad_chord(109, 1, "Eb", "cold", rms=-20.5, send_h=0.3, cutoff=1000.0, attack=0.4, release=0.5)
    pad_chord(110, 2, "Eb", "cold", rms=-19.5, send_h=0.3, cutoff=1200.0, attack=0.25, release=0.5)
    pad_chord(112, 3, "Eb", "cold", rms=-21.0, send_h=0.35, cutoff=900.0, attack=0.4, release=1.2)
    pad_chord(115, 1, "Eb", "cold", rms=-22.5, send_h=0.35, cutoff=800.0, attack=0.3, release=0.4)
    dr = S.drone(12 * C.BAR, f=38.89, seed=17, bright=0.1)
    put(atmo, dr, 104, 0, rms_db=-26.0)
    # лид-рифф «умирающий»: 2 бара на 104–105, 106, 107–108
    r0, r1 = _riff("Eb")
    for (rb, st, dur, note) in r0 + r1:
        lead_note(104 + rb, st, dur, note, peak=-16.0, gain_db=-1.0, bell_mix=0.45,
                  cutoff=2400.0, send_h=0.25, send_d=0.18)
    r0b, r1b = _riff("B")
    for (rb, st, dur, note) in r0b:
        lead_note(106, st, dur, note, peak=-17.0, bell_mix=0.45, cutoff=2200.0, send_h=0.25, send_d=0.18)
    r0c, r1c = _riff("Db")
    for (rb, st, dur, note) in r0c + r1c:
        lead_note(107 + rb, st, dur, note, peak=-17.0, bell_mix=0.45, cutoff=2000.0, send_h=0.25, send_d=0.18)
    # 109: серво + гул
    put(fx, S.servo_move(0.7, 85.0, 125.0, seed=61), 109, 4, peak_db=-20.0, pan_=0.3)
    # 110–111: удары-«плиты» — низкий гул/звон
    put(fx, S.gauss_zap(0.6, seed=62, f_lo=700.0, f_hi=3200.0), 110, 0, peak_db=-15.0, pan_=-0.2)
    C.mix_into(send_hall, _nrm_pk(S.gauss_zap(0.6, seed=62, f_lo=700.0, f_hi=3200.0), -15.0),
               C.step_pos(110, 0), gain=0.35)
    bell_note(110, 0, 63, peak=-18.0, dur=3.0, pan_=0.0, send_h=0.6)
    bell_note(111, 0, 63, peak=-18.5, dur=3.0, pan_=0.15, send_h=0.6)
    # 112–115: тонкий шёпот-воздух, пэд гаснет
    put(atmo, S.whisper_noise(3 * C.BAR, seed=18), 112, 4, rms_db=-33.0, pan_=0.15)

    for buf in (lead, pad):
        _scale_pk(buf, -3.0)
    _scale_pk(choir, -4.0)
    _scale_pk(fx, -4.0)
    _scale_pk(atmo, -4.0)
    _scale_pk(send_hall, -6.0)
    _scale_pk(send_delay, -8.0)
    return {"lead": lead, "pad": pad, "choir": choir, "fx": fx, "atmo": atmo,
            "send_hall": send_hall, "send_delay": send_delay}


# =========================================================================== ГЕЙТЫ (обрывы)
def make_gate() -> np.ndarray:
    """Огибающая-гейт (N,) для всех жёстких обрывов («стоп-тайм», паузы).

    Применяется ДВАЖДЫ: к шинам (чтобы реверб не рождался из заглушённого)
    и к финальной сумме после эффектов (чтобы хвосты ревербов тоже резались).
    """
    gate = np.ones(N, dtype=np.float32)

    def silence(from_sec, to_sec, fade_sec=0.015):
        i0 = int(round(from_sec * C.SR))
        i1 = min(N, int(round(to_sec * C.SR)))
        nf = C.n_of(fade_sec)
        gate[i0:i1] = 0.0
        if i0 - nf > 0:
            gate[i0 - nf:i0] = np.minimum(gate[i0 - nf:i0], np.linspace(1.0, 0.0, nf, dtype=np.float32))
        if i1 + nf < N:
            gate[i1:i1 + nf] = np.minimum(gate[i1:i1 + nf], np.linspace(0.0, 1.0, nf, dtype=np.float32))

    # Интро: 1 доля тишины в конце 8-го такта (D-1)
    silence(C.bar_to_sec(8) + 3 * C.BEAT, C.bar_to_sec(9))
    # Pre-Hook: стоп на «и» 4-й доли 28-го (step 14) до 29-го (D-2)
    silence(C.bar_to_sec(28) + 14 * C.SIXTEENTH, C.bar_to_sec(29))
    # Обрывы в Verse 1: бар 20 (с 3-й доли до конца бара) — пауза 2 доли
    silence(C.bar_to_sec(20) + 8 * C.SIXTEENTH, C.bar_to_sec(21) - 0.012)
    # бар 24 (с 3-й доли до конца бара)
    silence(C.bar_to_sec(24) + 8 * C.SIXTEENTH, C.bar_to_sec(25) - 0.012)
    # Stop-time: 3.5 доли тишины (с 1.5-й доли 41-го до 1-й доли 42-го = 1.522 с)
    silence(C.bar_to_sec(41) + 0.5 * C.BEAT, C.bar_to_sec(42))
    # Bridge: после «Царь — слушает» (90, 2 доли тишины с 3-й доли)
    silence(C.bar_to_sec(90) + 8 * C.SIXTEENTH, C.bar_to_sec(91))
    # Конец: жёсткий cut на 116-м баре
    silence(C.bar_to_sec(116), C.TOTAL_SEC + 1.0, fade_sec=0.008)
    return gate


def apply_gates(buses):
    """Жёсткие обрывы на уровне шин (до эффектов)."""
    gate = make_gate()
    for k in list(buses.keys()):
        buses[k] = (buses[k] * gate[:, None]).astype(np.float32)
    return buses


def build_all():
    drums = build_drums()
    bass = build_bass()
    syn = build_synths()
    buses = {}
    buses.update(drums)
    buses.update(bass)
    buses.update(syn)
    buses = apply_gates(buses)
    return buses
