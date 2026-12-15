# -*- coding: utf-8 -*-
"""
nekron_sing.py (v4) — «ПОЮЩИЙ Некрон»: тяжёлый, но живой вокал на Piper + Praat.

Идея: голос больше не «читает» строку (TTS-фраза), а **поёт** её по 16-шаговой сетке лист-шита
(`02_lyric_sheet.md`): каждый слог синтезируется отдельно нейро-VITS-голосом Piper (ru_RU-ruslan/dmitri),
затем через Praat (parselmouth) ему задаются тембр (Change gender), длительность по сетке (DurationTier)
и **мелодия** (PitchTier: нота слога + глиссандо + вибрато).

Что даёт «тяжесть без робота»:
  * мелодия в Eb natural minor на баритоновой тесситуре (B♭2–E♭3, 116–156 Гц): в куплетах речитатив-пение,
    в хуке — хорал-чант «Ти-ши-НА — ца-РЯ» (E♭3 E♭3 F3 D♭3 B♭2);
  * вибрато 5.4–5.8 Гц, глубина ~0.35 ст., с задержкой разгона (0.28 с — как у живого певца);
  * лёгкий рандом: ±0.1 ст. дрожания ноты, ±8 мс микро-сдвиги, разная громкость ударных/безударных;
  * «грудной» дубль −5 ст. (форманты ×0.88) — глубина; «толпа» в хуке — 3 дубля с расстройкой ±0.1 ст.;
  * чейн: HPF 75 · тело 130 Гц +2.2 · нос 380 −1.5 · презенс 2.8к +2 · комп 3:1 · мягкая сатурация.

Не входит: минусовка и сведение (`music/engine/mix_v3.py`), Отголосок (`build_vocal_grid.py`).

Запуск (демо):
    python track_production/voice/make_v4_demo.py
Нужно: piper-tts, praat-parselmouth, numpy, scipy, soundfile (+ ONNX-голоса Piper).
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import parselmouth as pm
from piper_tts import PiperVoice, SynthesisConfig
from scipy import signal

BASE = Path(__file__).resolve().parent               # track_production/voice
MUSIC = (BASE.parent / "music").resolve()
if str(MUSIC) not in sys.path:
    sys.path.insert(0, str(MUSIC))
from engine import core as C                         # noqa: E402

# ---------------------------------------------------------------- константы
SR22 = 22050                                         # частота Piper-голосов
SR = C.SR                                            # 48000
BAR = C.BAR                                          # 1.73913 с
SIX = C.SIXTEENTH                                    # 0.108696 с
VOICE_DIR = Path("/tmp/models_probe/voices")        # ru_RU-{ruslan,dmitri}-medium.onnx

VOWELS = set('aeiouyɑɛiɪouʌæɐəɨeɵ')
MODS = set('ʲːʰˤ̩̯̃˞')
SILENT = set(' .,;:!?…—–-«»"„“”()\'ˈˌ:')

_vc: dict = {}


def voice(name: str, vdir: Path | str = VOICE_DIR) -> PiperVoice:
    if name not in _vc:
        _vc[name] = PiperVoice.load(str(Path(vdir) / f"ru_RU-{name}-medium.onnx"))
    return _vc[name]


# ================================================================ сетка лист-шита
def _norm_key(t: str) -> str:
    return re.sub(r'[^а-яёa-z0-9]', '', t.lower().replace('ё', 'е'))


def parse_sheet(path: Path | str | None = None) -> dict:
    """Строки «`такт` · текст» + блоки `шаг:`/`слог:` → {норм_текст: [шаги слогов 1..16]}."""
    path = Path(path) if path else (BASE.parent / "02_lyric_sheet.md")
    lines = path.read_text(encoding="utf-8").split("\n")
    out, cur = {}, None
    i = 0
    while i < len(lines):
        L = lines[i].strip()
        m = re.match(r"^`(\d+)`\s*·\s*(.+?)(?:\s+·\s.*)?$", L)
        if m:
            cur = m.group(2).strip()
        if L.startswith("шаг:") and i + 1 < len(lines) and lines[i + 1].startswith("слог:"):
            st_line, sy_line = L[4:], lines[i + 1][5:]
            steps = [(mt.start(), int(mt.group(0))) for mt in re.finditer(r"\d+", st_line)]
            toks = [(mt.start(), mt.group(0)) for mt in re.finditer(r"\S+", sy_line)]
            steps_seq = [min(steps, key=lambda s: abs(s[0] - c))[1] for c, _ in toks]
            if cur is not None:
                out.setdefault(_norm_key(cur), steps_seq)
            i += 2
            continue
        i += 1
    return out


_SHEET: dict | None = None


def sheet() -> dict:
    global _SHEET
    if _SHEET is None:
        _SHEET = parse_sheet()
    return _SHEET


SPECIAL_STEPS = {                     # нормированные ключи строк плана, которых нет в сетках лист-шита
    "царьнеговорит": [1, 4, 5, 8, 9],     # из сетки 90-го такта (Хронист)
    "царьслушает": [12, 15, 16, 16],      # из сетки 90-го такта (Царь): Царь@12 слу@15 ша@16 ет@16 (4 слога Piper)
    "исполнен": [1, 6, 11],               # эхо «ис-пол-нен» (112–113)
}


def steps_for(text: str):
    k = _norm_key(text)
    if k in sheet():
        return list(sheet()[k])
    return list(SPECIAL_STEPS.get(k, [])) or None


# ================================================================ фонетика Piper → слоги
def split_clauses(text: str):
    t = text.strip()
    out, cur_ = [], ""
    for ch in t:
        if ch in ".?!…:—–,":
            sep = "—" if ch in "—–" else ch
            out.append((cur_.strip(), sep))
            cur_ = ""
        else:
            cur_ += ch
    if cur_.strip():
        out.append((cur_.strip(), ""))
    return out


def is_vowel(u: str) -> bool:
    return (u[0] in VOWELS) and not u.startswith('ɪ^')


def line_syllables(v: PiperVoice, text: str):
    """→ [dict(u=[фонемные юниты слога], stress=bool, clause, sep_after)] по порядку слогов строки."""
    out, pending_cons = [], []
    for ci, (c, sep) in enumerate(split_clauses(text)):
        flat = []
        for s in v.phonemize(c):
            flat += s
        words, cur_ = [], []
        for t in flat:
            if t == ' ':
                words.append(cur_)
                cur_ = []
            else:
                cur_.append(t)
        words.append(cur_)
        units = []
        for w in words:
            wu, st_next, i = [], False, 0
            while i < len(w):
                t = w[i]
                if t == 'ˈ':
                    st_next = True
                    i += 1
                    continue
                if t in SILENT:
                    i += 1
                    continue
                if t == 'ɪ' and i + 1 < len(w) and w[i + 1] == '^':      # «ь» — не слогообразующая
                    if wu:
                        wu[-1][0] += 'ɪ^'
                    i += 2
                    continue
                if t in MODS and wu:
                    wu[-1][0] += t
                    i += 1
                    continue
                if t == 't' and i + 1 < len(w) and w[i + 1] in ('s', 'ʃ'):  # аффрикаты ц/ч
                    uu = t + w[i + 1]
                    i += 2
                    while i < len(w) and w[i] in MODS:
                        uu += w[i]
                        i += 1
                    wu.append([uu, False])
                    continue
                if t in VOWELS:
                    wu.append([t, st_next])
                    st_next = False
                else:
                    wu.append([t, False])
                i += 1
            if not wu:
                continue
            if not any(is_vowel(u[0]) for u in wu):
                pending_cons += [u[0] for u in wu]
                continue
            if pending_cons:
                wu = [[p, False] for p in pending_cons] + wu
                pending_cons = []
            for u, st in wu:
                units.append((u, st))
        vi = [i for i, (u, _) in enumerate(units) if is_vowel(u)]
        out_clause = []
        if vi:
            starts = [0]
            for a, b in zip(vi, vi[1:]):
                k = b - a - 1
                starts.append(b - 1 if k >= 1 else b)      # кластер: последний согласный — в онсет
            starts.append(len(units))
            for s, e in zip(starts, starts[1:]):
                seg = units[s:e]
                out_clause.append(dict(u=[u for u, _ in seg], stress=any(st for u, st in seg if is_vowel(u))))
        for i, s_ in enumerate(out_clause):
            s_['clause'] = ci
            s_['sep_after'] = sep if i == len(out_clause) - 1 else None
        out += out_clause
    return out


def notes_for(text: str, vname: str = "ruslan"):
    assert len(line_syllables(voice(vname), text)) == len(steps_for(text) or []), text
    return True


def check_plan(plan, vname: str = "ruslan"):
    """Проверка: для каждой строки плана число слогов Piper == числу шагов сетки."""
    v = voice(vname)
    bad = []
    for item in plan:
        text = item[-1]
        sy = line_syllables(v, text)
        st = steps_for(text)
        if st is None:
            bad.append((text, "нет сетки"))
        elif len(sy) != len(st):
            bad.append((text, f"слогов {len(sy)} ≠ шагов {len(st)}"))
    return bad


# ================================================================ синтез слога
def trim(x: np.ndarray, thr_db: float = -40.0, pre: float = 0.003, post: float = 0.010) -> np.ndarray:
    e = np.sqrt(np.convolve(x.astype(np.float64) ** 2, np.ones(111) / 111, 'same'))
    pk = e.max()
    if pk <= 0:
        return x
    idx = np.flatnonzero(e > pk * 10 ** (thr_db / 20))
    if len(idx) == 0:
        return x
    a = max(0, idx[0] - int(pre * SR22))
    b = min(len(x), idx[-1] + int(post * SR22))
    y = x[a:b].copy()
    nf = min(32, max(2, len(y) // 6))
    y[:nf] *= np.linspace(0, 1, nf, dtype=np.float32)
    y[-nf:] *= np.linspace(1, 0, nf, dtype=np.float32)
    return y


def synth_syll_raw(vname: str, units, ls: float = 0.85, ns: float = 0.667, nw: float = 0.35,
                   min_dur: float = 0.095) -> np.ndarray:
    """Синтез одного слога; если короче min_dur — пересинтез с большим length_scale (Praat тянет мягче)."""
    v = voice(vname)
    ids = []
    for u in units:
        for ch in u:
            ids += v.phonemes_to_ids([ch])
    x = np.asarray(v.phoneme_ids_to_audio(ids, SynthesisConfig(length_scale=ls, noise_scale=ns, noise_w_scale=nw)),
                   dtype=np.float32)
    x = trim(x)
    tries = 0
    while len(x) / SR22 < min_dur and tries < 3:
        ls *= 1.5
        x2 = np.asarray(v.phoneme_ids_to_audio(ids, SynthesisConfig(length_scale=ls, noise_scale=ns, noise_w_scale=nw)),
                        dtype=np.float32)
        x = trim(x2)
        tries += 1
    return x


def change_timbre(x: np.ndarray, formant: float = 0.92, f0_med: float = 100.0, f0_rng: float = 1.05) -> np.ndarray:
    snd = pm.Sound(np.asarray(x, dtype=np.float64), sampling_frequency=SR22)
    s2 = pm.praat.call(snd, "Change gender", 55, 400, formant, f0_med, f0_rng, 1.0)
    return s2.values[0].astype(np.float32)


def _pitch_tier_points(pt):
    n = int(pm.praat.call(pt, "Get number of points"))
    ts = np.array([pm.praat.call(pt, "Get time from index", i) for i in range(1, n + 1)])
    vs = np.array([pm.praat.call(pt, "Get value at index", i) for i in range(1, n + 1)])
    return ts, vs


def sing_syllable(x: np.ndarray, target_dur: float, f_start: float, f_mid: float, f_end: float,
                  vib=(5.5, 0.35, 0.30), jitter_st: float = 0.0, glide_in: float = 0.050,
                  glide_out: float = 0.055, kmin: float = 0.22, kmax: float = 6.0) -> np.ndarray:
    """Растянуть слог до target_dur (согласный не тянем), провести мелодию f_start→f_mid→f_end + вибрато."""
    snd = pm.Sound(np.asarray(x, dtype=np.float64), sampling_frequency=SR22)
    cur_ = snd.get_total_duration()
    man = pm.praat.call(snd, "To Manipulation", 0.008, 55, 600)
    pt = pm.praat.call(man, "Extract pitch tier")
    ts, vs = _pitch_tier_points(pt)
    if len(ts) >= 2:
        v0 = float(min(max(ts[0], 0.0), cur_ * 0.6))
        k2 = (target_dur - v0) / max(1e-3, cur_ - v0) if cur_ > v0 else target_dur / max(1e-3, cur_)
        k2 = float(np.clip(k2, kmin, kmax))
        dt = pm.praat.call("Create DurationTier", "dur", 0.0, cur_ + 0.05)
        pm.praat.call(dt, "Add point", 0.0, 1.0)
        pm.praat.call(dt, "Add point", float(max(0.0, v0 - 0.002)), 1.0)
        pm.praat.call(dt, "Add point", float(v0 + 0.004), k2)
        pm.praat.call(dt, "Add point", float(cur_ + 0.04), k2)
        pm.praat.call([man, dt], "Replace duration tier")
    pt = pm.praat.call(man, "Extract pitch tier")
    ts, vs = _pitch_tier_points(pt)
    n = len(ts)
    if n >= 3:
        new = np.empty(n)
        t_on = float(ts[0])
        for i, t in enumerate(ts):
            dt_on = t - t_on
            if dt_on < glide_in:
                f = f_start * (f_mid / f_start) ** (dt_on / glide_in)
            elif (cur_ - t) < glide_out:
                f = f_mid * (f_end / f_mid) ** (1.0 - (cur_ - t) / glide_out)
            else:
                f = f_mid
            rate, depth, sf = vib
            wv = float(np.clip((t / cur_ - sf) / max(1e-6, 1.0 - sf), 0, 1))
            f = f * 2.0 ** ((depth * wv * np.sin(2 * np.pi * rate * t)) / 12.0)
            new[i] = f * 2.0 ** (jitter_st / 12.0)
        pt2 = pt.copy()
        for i in range(n, 0, -1):
            pm.praat.call(pt2, "Remove point", i)
        for t_, v_ in zip(ts, new):
            pm.praat.call(pt2, "Add point", float(t_), float(v_))
        pm.praat.call([man, pt2], "Replace pitch tier")
    y = pm.praat.call(man, "Get resynthesis (overlap-add)")
    return y.values[0].astype(np.float32)


def note_hz(m: float) -> float:
    return 440.0 * 2.0 ** ((m - 69.0) / 12.0)


def syll_durations(steps, stress, min_slot: float = 0.42, tail_slot: float = 1.0):
    """Шаги слогов → длительности в 16-х. Группа одинаковых шагов (16,16,16) делит слот пропорционально весам."""
    n = len(steps)
    groups, i = [], 0
    while i < n:
        j = i + 1
        while j < n and steps[j] == steps[i]:
            j += 1
        groups.append((steps[i], list(range(i, j))))
        i = j
    d = [0.0] * n
    for gi, (s, idxs) in enumerate(groups):
        if gi + 1 < len(groups):
            slot = max(groups[gi + 1][0] - s, min_slot * len(idxs))
        else:
            slot = max(17.0 - s, tail_slot * len(idxs))
        if len(idxs) == 1:
            d[idxs[0]] = slot
        else:
            w = []
            for k in idxs:
                wk = 1.35 if stress[k] else 0.85
                if k == n - 1:
                    wk *= 1.7
                w.append(wk)
            tw = sum(w)
            for k, kk in enumerate(idxs):
                d[kk] = max(min_slot * 0.9, slot * w[k] / tw)
    return d


def sing_line(vname: str, text: str, steps=None, melody=None, formant: float = 0.92, f0_med: float = 100.0,
              nw: float = 0.35, ns: float = 0.667, ls: float = 0.85, vib_depth: float = 0.36, jitter: bool = True,
              humanize: float = 0.008, seed: int = 0, pitch_shift: int = 0):
    """Поёт строку по 16-шаговой сетке. → (моно 22050, длительность конца, метаданные)."""
    v = voice(vname)
    sy = line_syllables(v, text)
    if steps is None:
        steps = steps_for(text)
    if steps is None:
        raise KeyError(f"нет сетки для {text!r}")
    if len(sy) != len(steps):
        raise ValueError(f"{text!r}: слогов {len(sy)} ≠ шагов {len(steps)}")
    stress = [s['stress'] for s in sy]
    dstep = syll_durations(steps, stress)
    if melody is None:
        melody = [51] * len(sy)
    if len(melody) != len(sy):
        raise ValueError(f"{text!r}: мелодия {len(melody)} ≠ слогов {len(sy)}")
    rng = np.random.default_rng(seed)
    items, met, t0 = [], [], (steps[0] - 1) * SIX
    for i, (syl, stp, dst, note) in enumerate(zip(sy, steps, dstep, melody)):
        x = synth_syll_raw(vname, syl['u'], ls=ls, ns=ns, nw=nw)
        x = change_timbre(x, formant=formant, f0_med=f0_med, f0_rng=1.05)
        dur = dst * SIX * 0.985
        f_mid = note_hz(note + pitch_shift)
        f_prev = note_hz(melody[i - 1] + pitch_shift) if i > 0 else f_mid * 2 ** (-0.5 / 12)
        f_next = note_hz(melody[i + 1] + pitch_shift) if i + 1 < len(melody) else f_mid * 2 ** (-1.0 / 12)
        vib = (float(5.4 + 0.3 * rng.standard_normal()), vib_depth, 0.28) if dur >= 0.26 else (5.5, 0.0, 0.3)
        jit = float(rng.uniform(-0.10, 0.10)) if jitter else 0.0
        y = sing_syllable(x, dur, f_prev * 2 ** (-0.22 / 12), f_mid, f_next, vib=vib, jitter_st=jit)
        y = y * np.float32((1.0 if stress[i] else 0.86) * (0.97 if i == 0 else 1.0))
        st = max(0.0, t0 + (float(rng.uniform(-humanize, humanize)) if (humanize and i > 0) else 0.0))
        items.append((y, st))
        met.append(dict(u=''.join(syl['u']), stress=bool(stress[i]), step=stp, dur=round(dur, 3), note=int(note + pitch_shift)))
        t0 += dst * SIX
    xf = int(0.012 * SR22)
    end = max(int(round(st * SR22)) + len(s) for s, st in items) + xf
    out = np.zeros(end, dtype=np.float32)
    for sig, st in items:
        i0 = int(round(st * SR22))
        seg = sig[:max(0, end - i0)]
        out[i0:i0 + len(seg)] += seg
    return out, float(t0), met


# ================================================================ мелодии (Eb natural minor)
# ноты MIDI: Eb2=39 F2=41 Gb2=42 Ab2=44 Bb2=46 B2=47 Db3=49 Eb3=51 F3=53 Gb3=54 Ab3=56
MEL_CORE5 = [51, 51, 53, 49, 46]          # «Ти-ши-НА — ца-РЯ»  (E♭3 E♭3 F3 D♭3 B♭2)
MEL_CORE4 = [51, 51, 49, 46]              # «Жи-ВОЙ ме-ТАЛЛ»    (E♭3 E♭3 D♭3 B♭2)
MEL_HOOK_A = [51, 51, 51, 54, 51, 51, 51, 51, 54, 46]        # «Это не милость. Это — приговор.» (10)
MEL_HOOK_B = [51, 51, 51, 54, 51, 51, 51, 51, 51, 54, 46]    # «Это не пауза. Это — приговор.» (11)
MEL_HOOK_C = [51, 51, 51, 51, 51, 51, 51, 49, 51, 56, 51]    # «Это не смерть. Это — возвращение.» (11)
MEL_HOOK_D = [51, 51, 51, 51, 51, 51, 51, 49, 51, 56, 51]    # «Это не сон. Это — пробуждение.» (11)


def melody_for(text: str):
    if text.startswith("Тишина"):
        return list(MEL_CORE5)
    if text.startswith("Живой"):
        return list(MEL_CORE4)
    if "милость" in text:
        return list(MEL_HOOK_A)
    if "пауза" in text:
        return list(MEL_HOOK_B)
    if "смерть" in text:
        return list(MEL_HOOK_C)
    if "сон" in text:
        return list(MEL_HOOK_D)
    return None


def verse_mel(stress, n: int, base: int = 46):
    """Речитатив-пение: ударные слоги чуть выше, каденция −2/−5 ст. (D♭3/B♭2 при base=B♭2)."""
    mel = [base] * n
    for i in range(n):
        if stress[i]:
            frac = i / max(1, n - 1)
            off = 2 if frac < 0.2 else (3 if frac < 0.55 else (0 if frac < 0.8 else -2))
            mel[i] = base + off
    if n >= 3:
        mel[-1] = base - 5
    if n >= 5:
        mel[-2] = base - 2
    return mel


# ================================================================ «тяжёлый» чейн и сборка строки
def to48(x: np.ndarray) -> np.ndarray:
    g = int(np.gcd(SR22, SR))
    return signal.resample_poly(x, SR // g, SR22 // g).astype(np.float32)


def heavy_chain(x48: np.ndarray, drive: float = 1.0, air: float = 1.2, body: float = 2.2) -> np.ndarray:
    """Тяжёлый вокал-чейн: HPF 75 · тело 130 +2.2 · нос 380 −1.5 · презенс 2.8к +2 · де-эсс · комп 3:1 · сатурация."""
    y = C.stereo(x48)
    pk = float(np.max(np.abs(y))) + 1e-12
    y = (y * np.float32(C.db(-3.0) / pk)).astype(np.float32)
    y = C.eq(y, ("highpass", 75.0, 0.707),
             ("lowshelf", 130.0, body, 0.7),
             ("peak", 380.0, -1.5, 1.8),
             ("peak", 2800.0, 2.0, 1.2),
             ("peak", 6400.0, air, 1.5))
    y = C.compressor(y, threshold_db=-18.0, ratio=3.0, attack=0.008, release=0.060, knee_db=6.0, makeup_db=3.5)
    if drive != 1.0:
        y = C.soft_clip(y, drive)
    y = C.eq(y, ("peak", 6500.0, -1.5, 1.5))
    return y.astype(np.float32)


def _overlay(base: np.ndarray, add: np.ndarray, delay: float = 0.0) -> np.ndarray:
    st = C.stereo(add) if add.ndim == 1 else add
    d = int(delay * SR)
    n = max(len(base), len(st) + d)
    buf = np.zeros((n, 2), dtype=np.float32)
    buf[:len(base)] += base
    buf[d:d + len(st)] += st
    return buf


_IR_PLATE = None


def plate_ir():
    global _IR_PLATE
    if _IR_PLATE is None:
        _IR_PLATE = C.make_ir(rt60=0.9, pre_delay=0.010, hpf_freq=200.0, lpf_freq=8000.0, seed=71)
    return _IR_PLATE


def space_plate(x: np.ndarray, wet: float = 0.12, tail: float = 0.45, dly_mix: float = 0.09) -> np.ndarray:
    """Plate 0.9 с + пинг-понг дилей 1/4 (как в стеме v2)."""
    x = C.stereo(x)
    n = x.shape[0]
    nt = max(1, int(round(tail * SR)))
    w = C.convolve_ir(x, plate_ir(), out_len=n + nt)
    y = np.zeros((n + nt, 2), dtype=np.float32)
    y[:n] += x * np.float32(1.0 - wet)
    y += w * np.float32(wet)
    if dly_mix > 0.0:
        src = C.lpf(C.hpf(x, 300.0), 5000.0)
        d = int(round(C.BEAT * SR))
        m = min(n, max(0, y.shape[0] - d))
        if m > 0:
            y[d:d + m, 0] += src[:m, 1] * np.float32(dly_mix)
            y[d:d + m, 1] += src[:m, 0] * np.float32(dly_mix)
    nf = min(int(0.08 * SR), y.shape[0] // 4)
    if nf > 1:
        y[-nf:] *= np.linspace(1.0, 0.0, nf, dtype=np.float32)[:, None]
    return y


def render_sung(vname: str, text: str, role: str = "verse", seed: int = 0, formant: float = 0.92,
                f0_med: float = 100.0, base: int = 46, pitch_shift: int = 0, melody=None, vib_depth: float = 0.36,
                humanize: float = 0.008, nw: float = 0.35, ls: float = 0.85, steps=None):
    if melody is None:
        melody = melody_for(text)
    if melody is None:
        sy = line_syllables(voice(vname), text)
        melody = verse_mel([s['stress'] for s in sy], len(sy), base=base)
    return sing_line(vname, text, steps=steps, melody=melody, formant=formant, f0_med=f0_med, seed=seed,
                     pitch_shift=pitch_shift, vib_depth=vib_depth, humanize=humanize, nw=nw, ls=ls)


def build_line(vname: str, text: str, role: str = "verse", seed: int = 0, low_dub: bool = True,
               crowd: bool = False, steps=None, formant: float = 0.92, base: int = 46, pitch_shift: int = 0,
               melody=None, humanize: float = 0.008, drive: float = 1.0, dry: bool = False):
    """Строка «тяжёлого» поющего голоса: лид (+ грудной дубль, + хор) → чейн → plate.
    → (стерео 48k, метаданные, длительность речи)."""
    x, dur, met = render_sung(vname, text, role=role, seed=seed, formant=formant, base=base,
                              pitch_shift=pitch_shift, melody=melody, humanize=humanize, steps=steps)
    acc = C.stereo(heavy_chain(to48(x), drive=drive))
    if low_dub:
        xl, _, _ = render_sung(vname, text, role=role, seed=seed + 41, formant=0.88, f0_med=78.0, base=base,
                               pitch_shift=pitch_shift - 5, melody=melody, humanize=0.012, vib_depth=0.30, steps=steps)
        ll = heavy_chain(to48(xl), drive=1.0, air=0.5, body=2.6) * np.float32(C.db(-4.5))
        acc = _overlay(acc, ll, 0.009)
    if crowd:
        for dseed, dpst, fmt, gdb, delay in [(11, 0.10, 0.905, -4.5, 0.010), (23, -0.12, 0.935, -4.5, 0.014), (37, 0.05, 0.915, -5.5, 0.018)]:
            xc, _, _ = render_sung(vname, text, role=role, seed=seed + dseed, formant=fmt, base=base,
                                   pitch_shift=pitch_shift + dpst, melody=melody, humanize=0.016, vib_depth=0.32, steps=steps)
            cx = heavy_chain(to48(xc), drive=1.0, air=1.0, body=1.5) * np.float32(C.db(gdb))
            acc = _overlay(acc, cx, delay)
    if dry:
        return acc, met, dur
    return space_plate(acc), met, dur


def build_tsar(vname: str, text: str = "Царь — слушает.", seed: int = 5):
    """Царь: тембр ×0.80, «из груди» (F2–A♭2), сухо, без реверба."""
    sy = line_syllables(voice(vname), text)
    n = len(sy)
    mel = ([41, 41, 44, 39, 39] if n == 5 else [41] * n)[:n]
    x, dur, met = render_sung(vname, text, role="tsar", seed=seed, formant=0.80, f0_med=68.0, melody=mel,
                              humanize=0.006, steps=[12, 15, 16, 16, 16][:n])
    y = heavy_chain(to48(x), drive=1.1, air=0.6, body=3.0)
    return C.stereo(y), met, dur


# ================================================================ план v4 (по строкам v2-PLAN, поёт по сетке)
# Роли: intro_breath (дыхание, без слов) · verse (речитатив-пение, B♭2) · verse_fast (то же, тише/быстрее по смыслу)
# · prehook (вопрос вверх) · hook_core / hook (хорал + толпа) · bridge (тихо, почти без реверба) · tsar (Царь)
# · outro (рубленое пение, E♭3) · echo (дальний хор-ответ) · adlib (короткие «есть»).
# rate-поле v2-PLAN игнорируется (темп задаёт сетка); оттенок роли — h (высота, ст.), lev (уровень речи, дБ), wet.
ROLE_V4 = {
    "intro_whisper":   dict(kind="whisper", lev=-24.0, wet=0.22),
    "verse":           dict(kind="sing",    base=46, lev=-20.5, wet=0.14, formant=0.92, low=True,  vib=0.34),
    "verse_fast":      dict(kind="sing",    base=46, lev=-20.5, wet=0.14, formant=0.92, low=True,  vib=0.34),
    "prehook":         dict(kind="sing",    base=49, lev=-20.0, wet=0.16, formant=0.91, low=True,  vib=0.38, question=True),
    "prehook_whisper": dict(kind="whisper", lev=-25.0, wet=0.20),
    "hook1":           dict(kind="hook",    lev=-16.5, wet=0.13, crowd=True),
    "hook2":           dict(kind="hook",    lev=-15.5, wet=0.13, crowd=True),
    "hook3":           dict(kind="hook",    lev=-15.0, wet=0.13, crowd=True),
    "bridge_whisper":  dict(kind="bridge",  base=44, lev=-22.0, wet=0.10, formant=0.90, low=False, vib=0.22),
    "tsar":            dict(kind="tsar",    lev=-18.5),
    "outro":           dict(kind="sing",    base=49, lev=-18.5, wet=0.10, formant=0.92, low=True,  vib=0.28),
    "outro_big":       dict(kind="sing",    base=49, lev=-17.5, wet=0.12, formant=0.92, low=True,  vib=0.30),
    "echo":            dict(kind="echo",    lev=-25.0),
}


def whisperize(x: np.ndarray, sr: int = SR, nfft: int = 1024, hop: int = 256, seed: int = 0,
               bright: float = 0.45, smooth: int = 5) -> np.ndarray:
    """Шёпот из речи: фазы STFT заменяются сглаженным шумом (огибающая спектра сохраняется)."""
    rng = np.random.default_rng(seed)
    win = np.hanning(nfft).astype(np.float32)
    pad = nfft // 2
    xp = np.pad(np.asarray(x, dtype=np.float32), (pad, pad))
    nfr = 1 + (len(xp) - nfft) // hop
    nf = nfft // 2 + 1
    out = np.zeros(len(xp), dtype=np.float32)
    wsum = np.zeros(len(xp), dtype=np.float32)
    fr = np.arange(nf, dtype=np.float32) / nf
    for i in range(nfr):
        st = i * hop
        mag = np.abs(np.fft.rfft(xp[st:st + nfft] * win)) * (1.0 + fr * bright)
        ph = rng.uniform(0, 2 * np.pi, nf)
        if smooth > 1:
            ph = np.convolve(ph, np.ones(smooth) / smooth, mode="same")
        y = np.fft.irfft(mag * np.exp(1j * ph), nfft).astype(np.float32) * win
        out[st:st + nfft] += y
        wsum[st:st + nfft] += win ** 2
    out /= np.maximum(wsum, 1e-3)
    return out[pad:-pad][:len(x)].astype(np.float32)


def build_whisper(vname: str, text: str, seed: int = 0, base: int = 44, formant: float = 0.91,
                  ghost_db: float = -11.0, wet: float = 0.18):
    """Сценический шёпот v4: поющий слог-движок даёт ритм/акценты → STFT-шёпот + тихий тональный призрак."""
    sy = line_syllables(voice(vname), text)
    n = len(sy)
    mel = verse_mel([True] * n, n, base=base) if n > 2 else [base] * n
    x, dur, met = sing_line(vname, text, melody=mel, formant=formant, f0_med=95.0, seed=seed,
                            vib_depth=0.0, jitter=False, humanize=0.004, nw=0.30)
    w = whisperize(x, sr=SR22, seed=seed + 3)
    rms = lambda a: float(np.sqrt(np.mean(a.astype(np.float64) ** 2)) + 1e-9)
    w = w * (rms(x) / rms(w))
    y = to48(w + x * np.float32(10 ** (ghost_db / 20.0)))
    y = C.stereo(y)
    y = C.eq(y, ("highpass", 140.0, 0.707), ("peak", 3000.0, 2.5, 1.2), ("peak", 6500.0, -2.0, 1.5))
    y = C.compressor(y, threshold_db=-18.0, ratio=2.5, attack=0.008, release=0.070, knee_db=6.0, makeup_db=3.0)
    return space_plate(y, wet=wet, tail=0.55, dly_mix=0.07), met, dur


def _breath(sec: float, seed: int = 0) -> np.ndarray:
    """Дыхание/выдох без слов (шум через формантные полосы), стерео 48k."""
    from engine import synth as S
    x = S.whisper_noise(sec, seed=seed)
    x = C.stereo(x).astype(np.float32)
    pk = float(np.max(np.abs(x))) + 1e-12
    y = (x * np.float32(C.db(-3.0) / pk)).astype(np.float32)
    y = C.eq(y, ("highpass", 160.0, 0.707), ("lowshelf", 220.0, 2.0, 0.7), ("peak", 2800.0, 1.5, 1.2))
    return y


def process_v4(role: str, text: str, seed: int = 0):
    """Строка плана → готовый фрагмент (стерео 48k, с хвостом) + метаданные."""
    rp = ROLE_V4.get(role)
    if rp is None:
        raise KeyError(role)
    kind = rp["kind"]
    if kind == "whisper":
        y, met, dur = build_whisper("ruslan", text, seed=seed + 9, wet=rp.get("wet", 0.2))
        return y, dict(role=role, kind="whisper", lev=rp["lev"], dur=round(dur, 2), met=met)
    if kind == "breath":
        # строка-«дыхание»: шёпот без слов длиной в свой такт (или короткий выдох)
        dur = min(1.2, max(0.35, 0.6 if role == "prehook_whisper" else 0.9))
        seg = _breath(dur, seed=seed + 7)
        seg = space_plate(seg, wet=rp.get("wet", 0.22), tail=0.6, dly_mix=0.05)
        return seg, dict(role=role, kind="breath", lev=rp["lev"], dur=round(dur, 2))
    if kind == "tsar":
        y, met, dur = build_tsar("ruslan", text, seed=seed + 5)
        return y, dict(role=role, kind="tsar", lev=rp["lev"], dur=round(dur, 2), met=met)
    if kind == "echo":
        x, dur, met = render_sung("ruslan", text, seed=seed + 3, formant=0.90, f0_med=100.0, base=46,
                                  melody=verse_mel([True] * len(line_syllables(voice("ruslan"), text)), len(line_syllables(voice("ruslan"), text)), base=46),
                                  humanize=0.010)
        y = C.stereo(heavy_chain(to48(x), drive=1.0, air=0.8, body=1.2))
        # дальний зал 2.2 с (как echo-роль в v2): wet 55 %
        ir = C.make_ir(rt60=2.2, pre_delay=0.020, hpf_freq=300.0, lpf_freq=6000.0, seed=74)
        nt = int(1.0 * SR)
        w = C.convolve_ir(y, ir, out_len=len(y) + nt)
        out = np.zeros((len(y) + nt, 2), dtype=np.float32)
        out[:len(y)] += y * np.float32(0.45)
        out += w * np.float32(0.55)
        nf = min(int(0.10 * SR), len(out) // 4)
        out[-nf:] *= np.linspace(1.0, 0.0, nf, dtype=np.float32)[:, None]
        return out, dict(role=role, kind="echo", lev=rp["lev"], dur=round(dur, 2), met=met)
    if kind == "hook":
        y, met, dur = build_line("ruslan", text, role=role, seed=seed, low_dub=True, crowd=rp.get("crowd", True))
        return y, dict(role=role, kind="hook", lev=rp["lev"], dur=round(dur, 2), met=met)
    if kind == "bridge":
        x, dur, met = render_sung("ruslan", text, seed=seed + 2, formant=rp["formant"], f0_med=95.0, base=rp["base"],
                                  vib_depth=rp["vib"], humanize=0.010, nw=0.30)
        y = C.stereo(heavy_chain(to48(x), drive=1.0, air=0.6, body=1.4))
        out = space_plate(y, wet=rp["wet"], tail=0.35, dly_mix=0.03)
        return out, dict(role=role, kind="bridge", lev=rp["lev"], dur=round(dur, 2), met=met)
    # sing: verse / verse_fast / prehook / outro / outro_big
    mel = None
    if rp.get("question"):
        sy = line_syllables(voice("ruslan"), text)
        n = len(sy)
        mel = [rp["base"]] * n
        if n >= 3:
            mel[-2] = rp["base"] + 4      # «Ты е-ЩЁ» — вверх
            mel[-1] = rp["base"] + 9      # «ДЫ-шишь?» — вопрос вверх
        if n >= 4:
            mel[0] = rp["base"] + 2
    y, met, dur = build_line("ruslan", text, role=role, seed=seed, low_dub=rp.get("low", True), crowd=False,
                             base=rp["base"], melody=mel, humanize=0.008, formant=rp["formant"])
    return y, dict(role=role, kind="sing", lev=rp["lev"], dur=round(dur, 2), met=met)
