# -*- coding: utf-8 -*-
"""
nekron_sing.py (v5) — «ПОЮЩИЙ Некрон»: низкий живой голос на Piper + Praat, разборчиво и по сетке.

Почему v5: слоговый монтаж v4 (каждый слог — отдельная Piper-фраза) ASR-проверкой признан неразборчивым
(vosk-small-ru: CER 0.9–1.0, «ни одного слова»): у моделей VITS короткие слоги без контекста звучат смазанно.
Теперь **поёт КЛАУЗАМИ целыми фразами Piper** (сохранены коартикуляция, согласные, ударения самой модели):
  * каждая клауза строки = окно в 16-шаговой сетке лист-шита; внутри окна клаузы делят время по весу слогов
    (ударные +30 %, финальный слог строки длиннее), но не быстрее max_sps сл/с (ясность);
  * `length_scale` подбирается под окно (0.62–1.10), затем Praat растягивает **гласные** (DurationTier по фонемам:
    согласные k≈0.94, гласные k_v — «легато-пение»), т.к. чистый stretch превращает речь в кашу;
  * мелодия — PitchTier по слогам, границы слогов = кумулятивные веса фонем (гласная 2.2, согласная 1.0):
    нота + портаменто с предыдущей (40–70 мс) + вибрато 5.3±0.3 Гц ≈ 0.28 ст. на длинных долях + лёгкий дрейф;
  * низкий «человечный» голос: Change gender formant ≈ 0.95–1.0, f0_med ≈ 85–90; база — B♭2 (E♭-минор, 93–117 Гц);
  * мелодии Eb natural minor: «Тишина — царя» = B♭2 B♭2 D♭3 A♭2 E♭2 (116→117→139→104→78), хук-развёртки
    «Это не милость. Это — приговор.» = B♭2 B♭2 B♭2 D♭3 B♭2 | B♭2 B♭2 B♭2 A♭2 F2;
  * «тепло и человек»: грудной дубль −4 ст. (форманты 0.95) тихо (−6 дБ), хор в хуке (+0/−3 ст. «толпа»),
    лёгкая компрессия/сатурация, plate wet 0.10–0.12; шёпот — STFT-шёпот клаузы + призрак −11 дБ.
  * метрика разборчивости: `asr_check.py` (vosk-small-ru) → CER/word-acc по каждой роли.

Контроль (демо `make_v4_demo.py`, 8 строк + Царь): CER 0.14, слов 0.68 (v4 было CER ≈0.97, слов ≈0.05).

Не входит: минусовка и сведение (`music/engine/mix_v3.py`), Отголосок (`build_vocal_grid.py`).

Запуск (демо):
    python track_production/voice/make_v4_demo.py
Нужно: piper-tts, praat-parselmouth, numpy, scipy, soundfile (+ ONNX-голоса Piper).
"""
from __future__ import annotations

import os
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
SIX = 60.0 / 138.0 / 4.0                             # 0.108696 с (16-шаг)
VOICE_DIR = Path(os.environ.get("NEKRON_VOICE_DIR", "/tmp/models_probe/voices"))  # ru_RU-{ruslan,dmitri}-medium.onnx
VOICE_FMT = float(os.environ.get("NEKRON_FORMANT", "0.98"))      # форманты лида: ~0.98 ≈ «тот же человек, но ниже/грубее»
F0_MED = float(os.environ.get("NEKRON_F0", "90.0"))              # медиана F0 для Change gender (у ruslan ≈ 110–120)
MAX_SPS = float(os.environ.get("NEKRON_MAX_SPS", "6.8"))         # не быстрее слогов/с (ясность)
TRANSPOSE = int(os.environ.get("NEKRON_TRANSPOSE", "-2"))        # общий сдвиг мелодий вниз, полутоны (низкий голос)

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


# ================================================================ клауза → короткая «речь» + Praat
def trim_clause(x: np.ndarray, thr_db: float = -42.0, pre: float = 0.004, post: float = 0.012) -> np.ndarray:
    """Обрезка тишины по краям фразы, мягкие фейды."""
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
    nf = min(96, max(2, len(y) // 6))
    y[:nf] *= np.linspace(0, 1, nf, dtype=np.float32)
    y[-nf:] *= np.linspace(1, 0, nf, dtype=np.float32)
    return y


def synth_clause_raw(vname: str, text: str, ls: float = 1.0, ns_: float = 0.667, nw: float = 0.35) -> np.ndarray:
    """Фраза Piper целиком (один поток фонемных id — без BOS/EOS на каждой фонеме!)."""
    v = voice(vname)
    flat = [ch for cl in v.phonemize(text) for ch in cl]
    ids = list(v.phonemes_to_ids(flat))
    x = np.asarray(v.phoneme_ids_to_audio(ids, SynthesisConfig(length_scale=ls, noise_scale=ns_, noise_w_scale=nw)),
                   dtype=np.float32)
    return trim_clause(x)


def phrase_natural(vname: str, text: str, nw: float = 0.35) -> float:
    return len(synth_clause_raw(vname, text, ls=1.0, nw=nw)) / SR22


def change_timbre(x: np.ndarray, formant: float = VOICE_FMT, f0_med: float = F0_MED, f0_rng: float = 1.0) -> np.ndarray:
    """Низкий человеческий тембр: Change gender (форманты ~0.98, медиана F0 ~90 Гц — ниже, чем у ruslan)."""
    snd = pm.Sound(np.asarray(x, dtype=np.float64), sampling_frequency=SR22)
    s2 = pm.praat.call(snd, "Change gender", 60, 400, formant, f0_med, f0_rng, 1.0)
    return s2.values[0].astype(np.float32)


def _pt_points(pt):
    n = int(pm.praat.call(pt, "Get number of points"))
    ts = np.array([float(pm.praat.call(pt, "Get time from index", i)) for i in range(1, n + 1)])
    vs = np.array([float(pm.praat.call(pt, "Get value at index", i)) for i in range(1, n + 1)])
    return ts, vs


def note_hz(m: float) -> float:
    return 440.0 * 2.0 ** ((m - 69.0) / 12.0)


_VOW_W, _CONS_W, _MOD_W = 2.2, 1.0, 0.12


def syllable_bounds(text: str, cur: float, vname: str = "ruslan", glides: bool = False):
    """Границы слогов (в секундах) внутри фразы Piper: кумулятивные веса фонем (гласная 2.2 : согласная 1.0).

    → (bounds: [n+1], phonemes: [n_f], is_vowel: [n_f], syl_of_phon: [n_f]). Границы согласованы с
    фонемным потоком `v.phonemize(text)` (пробелы/пунктуация/ударения пропускаются).
    """
    v = voice(vname)
    sigma = [ch for cl in v.phonemize(text) for ch in cl]
    phon = []
    for ch in sigma:
        if ch == 'ˈ' or ch in SILENT:
            continue
        phon.append(ch)
    w = np.array([_VOW_W if ch in VOWELS else (_MOD_W if ch in MODS else _CONS_W) for ch in phon], dtype=np.float64)
    # ь (ɪ + ^): «ɪ^» — не слогообразующая, вес согласной
    for i in range(len(phon) - 1):
        if phon[i] == 'ɪ' and phon[i + 1] == '^':
            w[i] = _CONS_W
            w[i + 1] = _MOD_W
    tot = w.sum()
    bounds = np.concatenate([[0.0], np.cumsum(w)]) / tot * cur
    is_v = np.array([(ch in VOWELS and not (i + 1 < len(phon) and phon[i + 1] == '^' and ch == 'ɪ')) for i, ch in enumerate(phon)])
    return bounds, phon, is_v, w


def clause_syl_edges(text: str, n_syl: int, cur: float, vname: str = "ruslan"):
    """Границы слогов клаузы по числу слогов из line_syllables (единицы = фонемы)."""
    v = voice(vname)
    sy = line_syllables(v, text)
    counts = [sum(len(u) for u in s['u']) for s in sy]
    bounds, phon, is_v, w = syllable_bounds(text, cur, vname)
    if len(phon) != sum(counts):
        # клауза содержит запятые/пунктуацию, которых нет в line_syllables — равные доли
        return np.linspace(0.0, cur, len(sy) + 1), bounds, phon, is_v, w, sy
    cs = np.cumsum([0] + counts)
    return bounds[cs], bounds, phon, is_v, w, sy


def sing_clause(vname: str, text: str, target_dur: float, notes, formant: float = VOICE_FMT,
                f0_med: float = F0_MED, vib_depth: float = 0.26, jitter_st: float = 0.0, ls: float = 1.0,
                seed: int = 0, nw: float = 0.35, kw_max: float = 1.65, cons_k: float = 0.94,
                phrase_fall: float = 0.0, pre_trim_ls: bool = True, split_punct: bool = True):
    """Поёт клаузу: Piper-фраза → низкий тембр → растяжение (гласные ×k_v) → мелодия по слогам.

    → (сигнал 22050, натуральная длительность, фактическая длительность, метаданные).
    """
    rng = np.random.default_rng(seed)
    x = synth_clause_raw(vname, text, ls=ls, nw=nw)
    x = change_timbre(x, formant=formant, f0_med=f0_med, f0_rng=1.0)
    cur = len(x) / SR22
    snd = pm.Sound(np.asarray(x, dtype=np.float64), sampling_frequency=SR22)
    man = pm.praat.call(snd, "To Manipulation", 0.008, 60, 400)
    N = len(notes)
    # ---- слоговые и фонемные границы
    if N > 1:
        syl_b, ph_b, phon, is_v, w, sy = clause_syl_edges(text, N, cur, vname)
        if len(syl_b) != N + 1:
            syl_b = np.linspace(0.0, cur, N + 1)
    else:
        syl_b = np.array([0.0, cur])
        ph_b, phon, is_v, w = syllable_bounds(text, cur, vname)[:4]
    # ---- DurationTier: согласные почти не тянем, гласные тянем до target_dur
    t_cons = float(sum(w[i] for i in range(len(w)) if not is_v[i])) / max(w.sum(), 1e-9) * cur
    t_vow = max(cur - t_cons, 1e-3)
    k_v = float(np.clip((target_dur - t_cons * cons_k) / t_vow, 0.45, kw_max)) if target_dur > 0 else 1.0
    eps = 0.0008
    if k_v > 1.01 or k_v < 0.99:
        dt = pm.praat.call("Create DurationTier", "dur", 0.0, cur + 0.05)
        prev = None
        for i in range(len(phon)):
            val = k_v if is_v[i] else cons_k
            t0, t1 = float(ph_b[i]), float(ph_b[i + 1])
            if t1 - t0 < 0.0015:
                continue
            if prev is None:
                pm.praat.call(dt, "Add point", 0.0, float(val))
            else:
                pm.praat.call(dt, "Add point", max(0.0, t0 - eps), float(prev))
                pm.praat.call(dt, "Add point", t0 + eps, float(val))
            prev = val
        pm.praat.call(dt, "Add point", float(cur), float(prev if prev is not None else k_v))
        pm.praat.call(dt, "Add point", float(cur + 0.04), float(prev if prev is not None else k_v))
        pm.praat.call([man, dt], "Replace duration tier")
    actual = t_cons * cons_k + t_vow * k_v if (k_v > 1.01 or k_v < 0.99) else cur
    # ---- PitchTier: нота слота + портаменто + вибрато + живой дрейф
    pt = pm.praat.call(man, "Extract pitch tier")
    ts, vs = _pt_points(pt)
    npts = len(ts)
    if npts >= 2 and N >= 1:
        rate = float(np.clip(5.3 + 0.5 * rng.standard_normal(), 4.9, 5.9))
        phase = float(rng.uniform(0, 2 * np.pi))
        drift_ph = float(rng.uniform(0, 2 * np.pi))
        drift_rate = float(0.6 + 0.5 * rng.random())
        gl_in = float(rng.uniform(0.040, 0.070))

        def f_at(t: float) -> float:
            j = int(np.searchsorted(syl_b, t, side="right") - 1)
            j = min(max(j, 0), N - 1)
            f = note_hz(notes[j]) * 2.0 ** (jitter_st / 12.0)
            b0, b1 = float(syl_b[j]), float(syl_b[j + 1])
            L = max(b1 - b0, 1e-4)
            if j > 0 and (t - b0) < gl_in:
                f_prev = note_hz(notes[j - 1])
                a = (t - b0) / gl_in
                f = f_prev * (f / f_prev) ** a
            elif j == 0 and t < 0.06:
                f = f * 2.0 ** (-0.45 / 12.0 * (1.0 - max(t, 0.0) / 0.06))
            if vib_depth > 0 and L >= 0.30:
                ramp = float(np.clip(((t - b0) / L - 0.30) / 0.45, 0.0, 1.0))
                f = f * 2.0 ** ((vib_depth * ramp * np.sin(2 * np.pi * rate * (t - b0) + phase)) / 12.0)
            if phrase_fall > 0 and j == N - 1 and t > b1 - 0.35 * L:
                f = f * 2.0 ** (-phrase_fall * ((t - (b1 - 0.35 * L)) / max(0.35 * L, 1e-4)) / 12.0)
            f = f * 2.0 ** (0.09 * np.sin(2 * np.pi * drift_rate * t + drift_ph) / 12.0)
            return float(np.clip(f, 55.0, 400.0))

        new = np.array([f_at(float(t)) for t in ts])
        pt2 = pt.copy()
        for i in range(npts, 0, -1):
            pm.praat.call(pt2, "Remove point", i)
        for t_, v_ in zip(ts, new):
            pm.praat.call(pt2, "Add point", float(t_), float(v_))
        pm.praat.call([man, pt2], "Replace pitch tier")
    y = pm.praat.call(man, "Get resynthesis (overlap-add)").values[0].astype(np.float32)
    meta = dict(nat=round(cur, 3), got=round(len(y) / SR22, 3), k_v=round(k_v, 3), ls=round(ls, 3),
                n_phon=len(phon), syllables=len(syl_b) - 1)
    return y, cur, len(y) / SR22, meta


def to48(x: np.ndarray) -> np.ndarray:
    g = int(np.gcd(SR22, SR))
    return signal.resample_poly(x, SR // g, SR22 // g).astype(np.float32)


# ================================================================ раскладка строки по клаузам
def verse_mel(stress, n: int, base: int = 43, cad: int = -2):
    """Речитатив-пение: ударные слоги чуть выше (+2/+3 ст.), финальный слог ниже (каденция)."""
    mel = [base] * n
    for i in range(n):
        if stress[i]:
            frac = i / max(1, n - 1)
            off = 2 if frac < 0.2 else (3 if frac < 0.55 else (0 if frac < 0.8 else 0))
            mel[i] = base + off
    if n >= 3:
        mel[-1] = base + cad
    return mel


def clause_layout(text: str, steps, dur_line: float, vname: str = "ruslan", gap: float = 0.03,
                  max_sps: float = MAX_SPS, min_clause: float = 0.17, last_hold: float = 1.0):
    """Клаузы строки в окне dur_line: вес слогов (ударные +30 %, последний слог длиннее), ограничение ясности.

    → (sy, clauses) где clauses = [dict(text, idxs, n, dur, ls, target)].
    """
    v = voice(vname)
    sy = line_syllables(v, text)
    texts = [c for c, _ in split_clauses(text)]
    counts = [len(line_syllables(v, c)) for c in texts]
    if sum(counts) != len(sy):
        # запасной путь: одна клауза = вся строка
        texts, counts = [text], [len(sy)]
    ws = np.array([1.0 + (0.30 if s['stress'] else 0.0) for s in sy], dtype=np.float64)
    if last_hold != 1.0 and len(ws):
        ws[-1] *= last_hold
    avail = max(0.20, dur_line - gap * (len(texts) - 1))
    t = avail / ws.sum()
    clauses, i = [], 0
    for k, (tx, cnt) in enumerate(zip(texts, counts)):
        idxs = list(range(i, i + cnt))
        i += cnt
        d = float(ws[idxs].sum() * t)
        d = max(d, cnt / max_sps, min_clause)
        clauses.append(dict(text=tx, idxs=idxs, n=cnt, dur=d))
    total = sum(c['dur'] for c in clauses)
    if total > avail:
        excess = total - avail
        flex = [c for c in clauses if c['n'] / c['dur'] < max_sps * 0.95 and c['dur'] > min_clause]
        room = {id(c): max(0.0, c['dur'] - max(c['n'] / max_sps, min_clause)) for c in flex}
        wsum = sum(room.values())
        if wsum > 1e-6:
            for c in flex:
                c['dur'] -= excess * room[id(c)] / wsum
    for c in clauses:
        nat = phrase_natural(vname, c['text'])
        c['nat'] = nat
        c['ls'] = float(np.clip(c['dur'] / max(nat, 1e-3) * 1.10, 0.62, 1.10))
        # потолок растяжения: клаузу нельзя тянуть бесконечно (иначе гласные «плывут»)
        c['target'] = min(c['dur'], nat * c['ls'] * 1.55)
        c['sps'] = c['n'] / max(c['dur'], 1e-3)
    return sy, clauses


def sing_line(vname: str, text: str, steps=None, melody=None, dur_line: float = 1.68, formant: float = VOICE_FMT,
              f0_med: float = F0_MED, seed: int = 0, gap: float = 0.03, vib_depth: float = 0.26,
              pitch_shift: int = 0, nw: float = 0.35, max_sps: float = MAX_SPS, min_clause: float = 0.17,
              jitter: float = 0.055, last_hold: float = 1.0, **kw):
    """Поёт строку (клаузами, по 16-шаговой сетке). → (сигнал 22050, конец_сек, инфо-клаузы)."""
    if steps is None:
        steps = steps_for(text)
    if steps is None:
        raise KeyError(f"нет сетки для {text!r}")
    v = voice(vname)
    sy = line_syllables(v, text)
    if len(sy) != len(steps):
        raise ValueError(f"{text!r}: слогов {len(sy)} ≠ шагов {len(steps)}")
    if melody is None:
        melody = verse_mel([s['stress'] for s in sy], len(sy), base=43)
    if len(melody) != len(sy):
        raise ValueError(f"{text!r}: мелодия {len(melody)} ≠ слогов {len(sy)}")
    pitch_shift = pitch_shift + TRANSPOSE
    sy2, clauses = clause_layout(text, steps, dur_line, vname=vname, gap=gap, max_sps=max_sps, min_clause=min_clause,
                                 last_hold=last_hold)
    rng = np.random.default_rng(seed)
    t = 0.0
    out_len = int((dur_line + 0.10) * SR22)
    out = np.zeros(out_len, dtype=np.float32)
    info = []
    for c in clauses:
        notes = [m + pitch_shift for m in melody[c['idxs'][0]:c['idxs'][-1] + 1]]
        y, cur, got, meta = sing_clause(vname, c['text'], c['target'], notes, formant=formant, f0_med=f0_med,
                                        vib_depth=vib_depth, ls=c['ls'], seed=int(rng.integers(0, 10 ** 6)),
                                        jitter_st=float(rng.uniform(-jitter, jitter)), nw=nw, **kw)
        i0 = int(round(t * SR22))
        end = min(out_len, i0 + len(y))
        out[i0:end] += y[:end - i0]
        info.append(dict(text=c['text'], t0=round(t, 3), target=round(c['target'], 3), got=round(got, 3),
                         ls=c['ls'], sps=round(c['n'] / max(c['target'], 1e-3), 2), notes=list(notes),
                         nat=meta['nat'], k_v=meta['k_v'], n_phon=meta['n_phon'], syllables=meta['syllables']))
        t += c['target'] + gap
    return out, t - gap, info


# ================================================================ мелодии (Eb natural minor)
# Ноты MIDI: E♭2=39 F2=41 G♭2=42 A♭2=44 B♭2=46 B2=47 D♭3=49 E♭3=51 F3=53 G♭3=54 A♭3=56
# Баритон: куплет — B♭2 (116.5 Гц), финал фразы — A♭2/F2; хук-ядро — B♭2 B♭2 D♭3 A♭2 E♭2 (116→78 Гц)
MEL_CORE5 = [46, 46, 49, 44, 39]          # «Ти-ши-НА — ца-РЯ»
MEL_CORE4 = [46, 46, 44, 39]              # «Жи-ВОЙ ме-ТАЛЛ»
MEL_HOOK_A = [46, 46, 46, 49, 46, 46, 46, 46, 44, 41]          # «Это не милость. Это — приговор.» (10)
MEL_HOOK_B = [46, 46, 46, 49, 44, 46, 46, 46, 46, 44, 41]      # «Это не пауза / не отсрочка. Это — приговор.» (11)
MEL_HOOK_C = [46, 46, 46, 44, 46, 46, 44, 44, 46, 49, 46]      # «Это не смерть. Это — возвращение.» (11)
MEL_HOOK_D = [46, 46, 46, 44, 46, 46, 44, 44, 46, 49, 46]      # «Это не сон. Это — пробуждение.» (11)


def melody_for(text: str):
    if text.startswith("Тишина"):
        return list(MEL_CORE5)
    if text.startswith("Живой"):
        return list(MEL_CORE4)
    if "милость" in text:
        return list(MEL_HOOK_A)
    if "пауза" in text or "отсрочка" in text:
        return list(MEL_HOOK_B)
    if "смерть" in text:
        return list(MEL_HOOK_C)
    if "сон" in text:
        return list(MEL_HOOK_D)
    return None


# ================================================================ «тяжёлый» чейн и сборка строки
def heavy_chain(x48: np.ndarray, drive: float = 1.0, air: float = 1.0, body: float = 2.2) -> np.ndarray:
    """Тяжёлый вокал-чейн: HPF 75 · тело 130 +body · нос 380 −1.5 · презенс 2.8к +2 · комп 3:1 · мягкая сатурация."""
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
_IR_HALL = None


def plate_ir():
    global _IR_PLATE
    if _IR_PLATE is None:
        _IR_PLATE = C.make_ir(rt60=0.85, pre_delay=0.010, hpf_freq=220.0, lpf_freq=7500.0, seed=71)
    return _IR_PLATE


def hall_ir():
    global _IR_HALL
    if _IR_HALL is None:
        _IR_HALL = C.make_ir(rt60=2.1, pre_delay=0.020, hpf_freq=300.0, lpf_freq=6000.0, seed=74)
    return _IR_HALL


def space_plate(x: np.ndarray, wet: float = 0.10, tail: float = 0.40, dly_mix: float = 0.06) -> np.ndarray:
    """Plate 0.85 с + пинг-понг дилей 1/4 (по умолчанию — суше, чем v4: разборчивость)."""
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


def render_sung(vname: str, text: str, role: str = "verse", seed: int = 0, formant: float = VOICE_FMT,
                f0_med: float = F0_MED, base: int = 43, pitch_shift: int = 0, melody=None, vib_depth: float = 0.26,
                humanize: float = 0.055, nw: float = 0.35, ls: float = 1.0, steps=None, dur_line: float = 1.68,
                **kw):
    """Клаузальный движок: мелодия из melody_for, иначе verse_mel по ударениям."""
    if melody is None:
        melody = melody_for(text)
    if melody is None:
        sy = line_syllables(voice(vname), text)
        melody = verse_mel([s['stress'] for s in sy], len(sy), base=base)
    return sing_line(vname, text, steps=steps, melody=melody, dur_line=dur_line, formant=formant, f0_med=f0_med,
                     seed=seed, pitch_shift=pitch_shift, vib_depth=vib_depth, jitter=humanize, nw=nw, **kw)


def build_line(vname: str, text: str, role: str = "verse", seed: int = 0, low_dub: bool = True,
               crowd: bool = False, steps=None, formant: float = VOICE_FMT, base: int = 43, pitch_shift: int = 0,
               melody=None, humanize: float = 0.055, drive: float = 1.0, dry: bool = False, dur_line: float = 1.68,
               crowd_steps=(-3, 0, 2), low_db: float = -6.0, low_st: int = -4, wet: float = 0.10, dly: float = 0.06,
               vib_depth: float = 0.26, tail: float = 0.40, max_sps: float = MAX_SPS, min_clause: float = 0.17):
    """Строка «тяжёлого» поющего голоса: лид + грудной дубль (−4 ст., тихо) + «толпа» (хор) → чейн → plate.
    → (стерео 48k, инфо-клаузы, длительность строки)."""
    x, dur, info = render_sung(vname, text, role=role, seed=seed, formant=formant, base=base,
                               pitch_shift=pitch_shift, melody=melody, humanize=humanize, steps=steps,
                               dur_line=dur_line, vib_depth=vib_depth, max_sps=max_sps, min_clause=min_clause)
    acc = C.stereo(heavy_chain(to48(x), drive=drive))
    if low_dub:
        xl, _, _ = render_sung(vname, text, role=role, seed=seed + 41, formant=min(0.99, formant + 0.01), f0_med=76.0,
                               base=base, pitch_shift=pitch_shift + low_st, melody=melody, humanize=humanize + 0.01,
                               vib_depth=vib_depth * 0.8, steps=steps, dur_line=dur_line)
        ll = heavy_chain(to48(xl), drive=1.0, air=0.5, body=2.6) * np.float32(C.db(low_db))
        acc = _overlay(acc, ll, 0.012)
    if crowd:
        for k, dpst in enumerate(crowd_steps):
            dseed, fmt, gdb, delay = [(11, formant + 0.005, -3.5, 0.010), (23, formant - 0.01, -4.0, 0.014),
                                      (37, formant + 0.01, -5.0, 0.018)][k % 3]
            xc, _, _ = render_sung(vname, text, role=role, seed=seed + dseed, formant=fmt, base=base,
                                   pitch_shift=pitch_shift + dpst, melody=melody, humanize=humanize + 0.01,
                                   vib_depth=vib_depth, steps=steps, dur_line=dur_line)
            cx = heavy_chain(to48(xc), drive=1.0, air=0.8, body=1.5) * np.float32(C.db(gdb))
            acc = _overlay(acc, cx, delay)
    if dry:
        return acc, info, dur
    return space_plate(acc, wet=wet, tail=tail, dly_mix=dly), info, dur


def build_tsar(vname: str, text: str = "Царь — слушает.", seed: int = 5, dur_line: float = 1.68):
    """Царь: тембр ×0.88, «из груди» (F2–A♭2), сухо, без реверба."""
    sy = line_syllables(voice(vname), text)
    n = len(sy)
    mel = ([41, 38, 41, 37] if n == 4 else [41] * n)[:n]
    steps = steps_for(text) or [12, 15, 16, 16][:n]
    x, dur, info = sing_line(vname, text, steps=steps, melody=mel, dur_line=dur_line, formant=max(0.86, VOICE_FMT - 0.06),
                             f0_med=72.0, seed=seed, vib_depth=0.22, jitter=0.04)
    y = heavy_chain(to48(x), drive=1.1, air=0.6, body=3.0)
    return C.stereo(y), info, dur


# ================================================================ шёпот v5 (STFT-шёпот фразы)
def whisperize(x: np.ndarray, sr: int = SR22, nfft: int = 1024, hop: int = 256, seed: int = 0,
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


def rms_of(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.asarray(x, dtype=np.float64) ** 2)) + 1e-9)


def build_whisper(vname: str, text: str, seed: int = 0, dur_line: float = 1.68, formant: float = VOICE_FMT - 0.03,
                  ghost_db: float = -11.0, wet: float = 0.18, f0_med: float = 85.0, base: int = 43,
                  max_sps: float = MAX_SPS):
    """Сценический шёпот v5: клаузальный движок (ритм/акценты/мелодия) → STFT-шёпот + тихий тональный призрак."""
    sy = line_syllables(voice(vname), text)
    n = len(sy)
    mel = verse_mel([True] * n, n, base=base) if n > 2 else [base] * n
    x, dur, info = sing_line(vname, text, melody=mel, dur_line=dur_line, formant=formant, f0_med=f0_med, seed=seed,
                             vib_depth=0.0, jitter=0.0, nw=0.30, last_hold=1.2, max_sps=max_sps)
    w = whisperize(x, sr=SR22, seed=seed + 3)
    w = w * np.float32(rms_of(x) / rms_of(w))
    y = to48(w + x * np.float32(10 ** (ghost_db / 20.0)))
    y = C.stereo(y)
    y = C.eq(y, ("highpass", 140.0, 0.707), ("peak", 3000.0, 2.2, 1.2), ("peak", 6500.0, -2.0, 1.5))
    y = C.compressor(y, threshold_db=-18.0, ratio=2.5, attack=0.008, release=0.070, knee_db=6.0, makeup_db=3.0)
    return space_plate(y, wet=wet, tail=0.5, dly_mix=0.05), info, dur


def _breath(sec: float, seed: int = 0) -> np.ndarray:
    """Дыхание/выдох без слов (шум через формантные полосы), стерео 48k."""
    from engine import synth as S
    x = S.whisper_noise(sec, seed=seed)
    x = C.stereo(x).astype(np.float32)
    pk = float(np.max(np.abs(x))) + 1e-12
    y = (x * np.float32(C.db(-3.0) / pk)).astype(np.float32)
    y = C.eq(y, ("highpass", 160.0, 0.707), ("lowshelf", 220.0, 2.0, 0.7), ("peak", 2800.0, 1.5, 1.2))
    return y


# ================================================================ роли v5 (сетка окна = такт)
ROLE_V5 = {
    "intro_whisper":   dict(kind="whisper", lev=-24.0, wet=0.22, dur=1.60, base=41),
    "verse":           dict(kind="sing",    base=43, lev=-19.5, wet=0.10, formant=VOICE_FMT, low=True,  vib=0.26, dur=1.70),
    "verse_fast":      dict(kind="sing",    base=43, lev=-19.5, wet=0.10, formant=VOICE_FMT, low=True,  vib=0.24, dur=1.70),
    "prehook":         dict(kind="sing",    base=46, lev=-19.0, wet=0.12, formant=VOICE_FMT, low=True,  vib=0.30, dur=1.60, question=True),
    "prehook_whisper": dict(kind="whisper", lev=-25.0, wet=0.20, dur=0.60, base=41),
    "hook1":           dict(kind="hook",    lev=-15.5, wet=0.11, crowd=True, dur=1.70),
    "hook2":           dict(kind="hook",    lev=-14.5, wet=0.11, crowd=True, dur=1.70),
    "hook3":           dict(kind="hook",    lev=-14.0, wet=0.11, crowd=True, dur=1.70),
    "bridge_whisper":  dict(kind="whisper", lev=-22.5, wet=0.14, dur=1.60, base=41),
    "tsar":            dict(kind="tsar",    lev=-18.0, dur=1.68),
    "outro":           dict(kind="sing",    base=46, lev=-18.0, wet=0.08, formant=VOICE_FMT, low=True,  vib=0.22, dur=1.68),
    "outro_big":       dict(kind="sing",    base=46, lev=-17.0, wet=0.10, formant=VOICE_FMT, low=True,  vib=0.24, dur=1.68),
    "echo":            dict(kind="echo",    lev=-25.0, dur=1.60, base=41),
}


def _question_mel(base: int, n: int):
    """Вопрос вверх: «Ты е-ЩЁ ДЫ-шишь?» — последние слоги вверх (+4/+9 ст.)."""
    mel = [base] * n
    if n >= 2:
        mel[-1] = base + 9
    if n >= 3:
        mel[-2] = base + 4
    if n >= 4:
        mel[0] = base + 2
    return mel


def process_v5(role: str, text: str, seed: int = 0, dur_line: float | None = None, max_sps: float | None = None):
    """Строка плана → готовый фрагмент (стерео 48k, с хвостом) + метаданные (lev = целевой mid-dB 300–4k)."""
    rp = ROLE_V5.get(role)
    if rp is None:
        raise KeyError(role)
    dur_line = dur_line or rp["dur"]
    kind = rp["kind"]
    if kind == "whisper":
        y, info, dur = build_whisper("ruslan", text, seed=seed + 9, dur_line=dur_line, wet=rp["wet"], base=rp["base"],
                                     max_sps=max_sps or MAX_SPS)
        return y, dict(role=role, kind="whisper", lev=rp["lev"], dur=round(dur, 2), info=info)
    if kind == "tsar":
        y, info, dur = build_tsar("ruslan", text, seed=seed + 5, dur_line=dur_line)
        return y, dict(role=role, kind="tsar", lev=rp["lev"], dur=round(dur, 2), info=info)
    if kind == "echo":
        sy = line_syllables(voice("ruslan"), text)
        mel = verse_mel([True] * len(sy), len(sy), base=rp["base"])
        x, dur, info = sing_line("ruslan", text, melody=mel, dur_line=dur_line, formant=VOICE_FMT - 0.04, f0_med=85.0,
                                 seed=seed + 3, vib_depth=0.0, jitter=0.0, last_hold=1.2)
        y = C.stereo(heavy_chain(to48(x), drive=1.0, air=0.8, body=1.2))
        nt = int(1.0 * SR)
        w = C.convolve_ir(y, hall_ir(), out_len=len(y) + nt)
        out = np.zeros((len(y) + nt, 2), dtype=np.float32)
        out[:len(y)] += y * np.float32(0.45)
        out += w * np.float32(0.55)
        nf = min(int(0.10 * SR), len(out) // 4)
        out[-nf:] *= np.linspace(1.0, 0.0, nf, dtype=np.float32)[:, None]
        return out, dict(role=role, kind="echo", lev=rp["lev"], dur=round(dur, 2), info=info)
    if kind == "hook":
        mel = melody_for(text)
        base = 43
        if mel is None:
            sy = line_syllables(voice("ruslan"), text)
            mel = verse_mel([s['stress'] for s in sy], len(sy), base=base)
        y, info, dur = build_line("ruslan", text, role=role, seed=seed, low_dub=True, crowd=rp.get("crowd", True),
                                  melody=mel, dur_line=dur_line, wet=rp["wet"], vib_depth=0.28, tail=0.42,
                                  max_sps=max_sps or MAX_SPS)
        return y, dict(role=role, kind="hook", lev=rp["lev"], dur=round(dur, 2), info=info)
    # sing: verse / verse_fast / prehook / outro / outro_big
    sy = line_syllables(voice("ruslan"), text)
    n = len(sy)
    mel = None
    if rp.get("question"):
        mel = _question_mel(rp["base"], n)
    y, info, dur = build_line("ruslan", text, role=role, seed=seed, low_dub=rp.get("low", True), crowd=False,
                              base=rp["base"], melody=mel, humanize=0.055, formant=rp["formant"], dur_line=dur_line, steps=None,
                              wet=rp["wet"], vib_depth=rp["vib"], dly=0.05 if rp["wet"] > 0.09 else 0.03, tail=0.36,
                              max_sps=max_sps or MAX_SPS)
    return y, dict(role=role, kind="sing", lev=rp["lev"], dur=round(dur, 2), info=info)


# ================================================================ v6: живая просодия Piper — клаузы по предложениям
# Что нового против v5 (по итогам замеров 16.12.2026):
#   * строка режется на КЛАУЗЫ-ПРЕДЛОЖЕНИЯ (по «. : ! ? …»): синтез строки с внутренней точкой не даёт паузы
#     между предложениями, поэтому каждая клауза — своя Piper-фраза (ls=1.0: сжатие ls<0.9 убивает паузы «—»/«,»);
#   * МЕЛОДИЯ НЕ ПЕРЕПИСЫВАЕТСЯ В НОТЫ: после Change gender (форманты 0.98, медиана F0 90 Гц) у Piper остаётся
#     живой речевой контур ±4–7 ст. (арка фразы + падение в конце) — в v5 PitchTier заменялся на плоскую ноту
#     (p10/p90 87.2/89.4 Гц = «робот»), в v6 контур сохраняется как есть (shape=1.0);
#   * растяжение — только DurationTier по гласным (согласные ×0.94, гласные ×k_v ∈ [kv_min, kv_max]);
#     длительности клауз делят окно такта по весу слогов (ударные +30 %), но не жёстче kv_min — если окно тесно,
#     строка выходит за такт на величину overflow (флаг OVER в отчёте, как в v5);
#   * ударения: текст для синтеза — с комбинирующим акцентом U+0301 на ударной гласной (espeak/phonemize его
#     принимает и не меняет фонемную цепочку; страховка от неверных ударений вроде «Отдайте»).
V6_KV_MIN = 0.45               # предел сжатия гласных (ниже — «каша»; 0.45 — только для тесных строк V1)
V6_KV_MAX = 1.55               # предел растяжения гласных
V6_CONS_K = 0.94               # согласные почти не трогаем
V6_GAP = 0.06                  # пауза между клаузами-предложениями внутри строки, с
V6_GAP_MIN = 0.02              # мин. зазор между строками при укладке
_SENT_END = ".!?:…"
_CLOSERS = "»\"”)]"


def split_sentences(text: str):
    """Клаузы строки = предложения: режем ПОСЛЕ . ! ? … :, если дальше идёт новое слово (а не закрывающая кавычка).

    «Мы звали звёзды: «Дайте нам бессмертья!»» → [«Мы звали звёзды:», ««Дайте нам бессмертья!»»];
    «И звёзды нас услышали. С небес» → 2 клаузы; «Отдайте плоть — и смерть не страшна вам».» → 1 клауза.
    """
    t = text.strip()
    out, buf = [], []
    i, n = 0, len(t)
    while i < n:
        ch = t[i]
        buf.append(ch)
        i += 1
        if ch in _SENT_END:
            j = i
            while j < n and t[j] in _CLOSERS:
                j += 1
            rest = t[j:].lstrip()
            if rest and rest[0] not in _CLOSERS and rest[0] not in _SENT_END:
                buf.extend(t[i:j])
                out.append("".join(buf).strip())
                buf = []
                i = j
    if "".join(buf).strip():
        out.append("".join(buf).strip())
    return out


def clause_synth_text(clause: str) -> str:
    """Текст клаузы для Piper: без кавычек по краям и хвостовых «. : ; , … —» (? и ! сохраняются)."""
    t = clause.strip()
    while True:
        t2 = t.strip().strip("«»\"“”„").strip().rstrip(".:;,…—–").strip()
        if t2 == t:
            break
        t = t2
    return t or clause.strip()


def clause_vowel_frac(synth_text: str, vname: str = "ruslan") -> float:
    """Доля времени клаузы на гласных (по весам фонем: гласная 2.2, согласная 1.0)."""
    _, phon, is_v, w = syllable_bounds(synth_text, 1.0, vname)
    return float(sum(w[i] for i in range(len(w)) if is_v[i]) / max(float(w.sum()), 1e-9))


_NAT_CACHE: dict = {}


def clause_natural(text: str, vname: str = "ruslan") -> float:
    """Натуральная длительность фразы Piper (ls=1.0, после обрезки); кэш по тексту."""
    st = clause_synth_text(text)
    k = (vname, st)
    if k not in _NAT_CACHE:
        _NAT_CACHE[k] = len(synth_clause_raw(vname, st, ls=1.0)) / SR22
    return _NAT_CACHE[k]


def line6_layout(text: str, dur_line: float, vname: str = "ruslan", gap: float = V6_GAP,
                 kv_min: float = V6_KV_MIN, kv_max: float = V6_KV_MAX, cons_k: float = V6_CONS_K,
                 split: bool = True):
    """Клаузы строки → целевые длительности в окне dur_line (вес — слоги, ударные +30 %).

    У каждой клаузы «паспорт»: nat (натуральная фраза), fv (доля гласных), dmin/dmax (пределы k_v).
    Окно делится по весу слогов с зажимом в [dmin, dmax]; если не хватает даже dmin — строка выходит за окно.
    → (rows, overflow_sec)
    """
    v = voice(vname)
    cls = split_sentences(text) if split else [text]
    rows = []
    for c in cls:
        st = clause_synth_text(c)
        sy = line_syllables(v, st)
        n_syl = len(sy)
        n_st = sum(1 for s in sy if s["stress"])
        nat = clause_natural(st, vname)
        fv = clause_vowel_frac(st, vname)
        dmin = nat * ((1.0 - fv) * cons_k + fv * kv_min)
        dmax = nat * ((1.0 - fv) * cons_k + fv * kv_max)
        rows.append(dict(text=c, synth=st, nat=nat, fv=fv, dmin=dmin, dmax=dmax, n=n_syl, n_st=n_st,
                         w=n_syl + 0.3 * n_st, target=None))
    avail = max(0.2, dur_line - gap * (len(rows) - 1))
    smin = sum(r["dmin"] for r in rows)
    if smin >= avail:
        for r in rows:
            r["target"] = r["dmin"]
        over = smin - avail
    else:
        free = set(range(len(rows)))
        rem = avail
        while free:
            wt = sum(rows[i]["w"] for i in free)
            if wt <= 0:
                for i in free:
                    rows[i]["target"] = rem / max(len(free), 1)
                break
            hi = [i for i in sorted(free) if rem * rows[i]["w"] / wt >= rows[i]["dmax"] - 1e-9]
            if hi and len(hi) < len(free):
                for i in hi:
                    rows[i]["target"] = rows[i]["dmax"]
                    free.discard(i)
                    rem -= rows[i]["dmax"]
                continue
            lo = [i for i in sorted(free) if rem * rows[i]["w"] / wt < rows[i]["dmin"]]
            if lo and len(lo) < len(free):
                for i in lo:
                    rows[i]["target"] = rows[i]["dmin"]
                    free.discard(i)
                    rem -= rows[i]["dmin"]
                continue
            if hi and len(hi) == len(free):           # всё упирается в dmax
                for i in free:
                    rows[i]["target"] = rows[i]["dmax"]
                break
            if lo and len(lo) == len(free):           # всё упирается в dmin
                for i in free:
                    rows[i]["target"] = rows[i]["dmin"]
                break
            for i in free:
                rows[i]["target"] = rem * rows[i]["w"] / wt
            break
        over = 0.0
    for r in rows:
        nat, fv, t = r["nat"], r["fv"], r["target"]
        r["k_v"] = float(np.clip((t - nat * (1.0 - fv) * cons_k) / max(nat * fv, 1e-6), kv_min, kv_max))
    return rows, over


def sing_clause6(vname: str, text: str, target_dur: float, formant: float = VOICE_FMT, f0_med: float = F0_MED,
                 nw: float = 0.35, kv_min: float = V6_KV_MIN, kv_max: float = V6_KV_MAX,
                 cons_k: float = V6_CONS_K, ls: float = 1.0, shape: float = 1.0):
    """Поёт клаузу v6: фраза Piper целиком → низкий тембр → растяжение гласных (DurationTier); мелодия — натур. контур.

    PitchTier не переписывается: после Change gender (форманты 0.98, медиана 90 Гц) остаётся живая арка Piper.
    shape ≠ 1.0 — сжать/расширить контур к медиане (1.0 = не трогать). → (сигнал 22050, длительность, метаданные).
    """
    x = synth_clause_raw(vname, text, ls=ls, nw=nw)
    x = change_timbre(x, formant=formant, f0_med=f0_med, f0_rng=1.0)
    cur = len(x) / SR22
    snd = pm.Sound(np.asarray(x, dtype=np.float64), sampling_frequency=SR22)
    man = pm.praat.call(snd, "To Manipulation", 0.008, 60, 400)
    ph_b, phon, is_v, w = syllable_bounds(text, cur, vname)
    t_cons = float(sum(w[i] for i in range(len(w)) if not is_v[i]) / max(float(w.sum()), 1e-9) * cur)
    t_vow = max(cur - t_cons, 1e-3)
    k_raw = (target_dur - t_cons * cons_k) / t_vow if target_dur > 0 else 1.0
    k_v = float(np.clip(k_raw, kv_min, kv_max))
    stretch = (abs(k_v - 1.0) > 0.01) or (abs(cons_k - 1.0) > 0.01)
    if stretch:
        eps = 0.0008
        dt = pm.praat.call("Create DurationTier", "dur", 0.0, cur + 0.05)
        prev = None
        for i in range(len(phon)):
            val = k_v if is_v[i] else cons_k
            t0, t1 = float(ph_b[i]), float(ph_b[i + 1])
            if t1 - t0 < 0.0015:
                continue
            if prev is None:
                pm.praat.call(dt, "Add point", 0.0, float(val))
            else:
                pm.praat.call(dt, "Add point", max(0.0, t0 - eps), float(prev))
                pm.praat.call(dt, "Add point", t0 + eps, float(val))
            prev = val
        pm.praat.call(dt, "Add point", float(cur), float(prev if prev is not None else k_v))
        pm.praat.call(dt, "Add point", float(cur + 0.04), float(prev if prev is not None else k_v))
        pm.praat.call([man, dt], "Replace duration tier")
        actual = t_cons * cons_k + t_vow * k_v
    else:
        actual = cur
    if abs(shape - 1.0) > 1e-3:
        pt = pm.praat.call(man, "Extract pitch tier")
        ts, vs_ = _pt_points(pt)
        if len(ts) >= 2:
            med = float(np.median(vs_))
            new = [float(np.clip(med * (f_ / med) ** shape, 55.0, 400.0)) for f_ in vs_]
            pt2 = pt.copy()
            for i in range(len(ts), 0, -1):
                pm.praat.call(pt2, "Remove point", i)
            for t_, f2 in zip(ts, new):
                pm.praat.call(pt2, "Add point", float(t_), float(f2))
            pm.praat.call([man, pt2], "Replace pitch tier")
    y = pm.praat.call(man, "Get resynthesis (overlap-add)").values[0].astype(np.float32)
    meta = dict(nat=round(cur, 3), got=round(len(y) / SR22, 3), k_v=round(k_v, 3), k_raw=round(float(k_raw), 3),
                n_phon=len(phon))
    return y, len(y) / SR22, meta


def sing_line6(vname: str, text: str, dur_line: float = 1.70, formant: float = VOICE_FMT, f0_med: float = F0_MED,
               seed: int = 0, nw: float = 0.35, gap: float = V6_GAP, kv_min: float = V6_KV_MIN,
               kv_max: float = V6_KV_MAX, shape: float = 1.0, split: bool = True):
    """Строка v6: клаузы-предложения натур. просодией Piper. → (сигнал 22050, длительность речи, info, overflow)."""
    rows, over = line6_layout(text, dur_line, vname=vname, gap=gap, kv_min=kv_min, kv_max=kv_max, split=split)
    rng = np.random.default_rng(seed)
    t = 0.0
    out = np.zeros(max(int((dur_line + 0.35) * SR22), 64), dtype=np.float32)
    info = []
    for r in rows:
        y, got, meta = sing_clause6(vname, r["synth"], r["target"], formant=formant, f0_med=f0_med, nw=nw,
                                    kv_min=kv_min, kv_max=kv_max, shape=shape)
        i0 = int(round(t * SR22))
        need = i0 + len(y)
        if need > len(out):
            out = np.concatenate([out, np.zeros(need - len(out) + int(0.2 * SR22), dtype=np.float32)])
        out[i0:need] += y
        info.append(dict(text=r["text"], synth=r["synth"], t0=round(t, 3), target=round(r["target"], 3),
                         got=round(got, 3), nat=r["nat"], k_v=meta["k_v"], k_raw=meta["k_raw"], n=r["n"]))
        t += got + gap
    dur = t - gap
    return out[: int((dur + 0.02) * SR22)], dur, info, over


def build_line6(vname: str, text: str, role: str = "verse", seed: int = 0, low_dub: bool = True,
                crowd: bool = False, formant: float = VOICE_FMT, f0_med: float = F0_MED,
                dur_line: float = 1.70, drive: float = 1.0, dry: bool = False, crowd_steps=(-3, 0, 2),
                low_db: float = -6.0, low_st: float = -3.0, wet: float = 0.10, dly: float = 0.06,
                tail: float = 0.40, shape: float = 1.0, kv_min: float = V6_KV_MIN, kv_max: float = V6_KV_MAX):
    """Строка v6 «тяжёлого» голоса: лид + грудной дубль (ниже на low_st) + «толпа» (хук) → чейн → plate.

    → (стерео 48k, info, длительность речи, overflow сек)
    """
    x, dur, info, over = sing_line6(vname, text, dur_line=dur_line, formant=formant, f0_med=f0_med, seed=seed,
                                    shape=shape, kv_min=kv_min, kv_max=kv_max)
    acc = C.stereo(heavy_chain(to48(x), drive=drive))
    if low_dub:
        xl, _, _, _ = sing_line6(vname, text, dur_line=dur_line, formant=min(0.99, formant + 0.01),
                                 f0_med=f0_med * 2.0 ** (low_st / 12.0), seed=seed + 41, shape=shape,
                                 kv_min=kv_min, kv_max=kv_max)
        ll = heavy_chain(to48(xl), drive=1.0, air=0.5, body=2.6) * np.float32(C.db(low_db))
        acc = _overlay(acc, ll, 0.012)
    if crowd:
        for k, dpst in enumerate(crowd_steps):
            dseed, fmt, gdb, delay = [(11, formant + 0.005, -3.5, 0.010), (23, formant - 0.01, -4.0, 0.014),
                                      (37, formant + 0.01, -5.0, 0.018)][k % 3]
            xc, _, _, _ = sing_line6(vname, text, dur_line=dur_line, formant=fmt,
                                     f0_med=f0_med * 2.0 ** (dpst / 12.0), seed=seed + dseed, shape=shape,
                                     kv_min=kv_min, kv_max=kv_max)
            cx = heavy_chain(to48(xc), drive=1.0, air=0.8, body=1.5) * np.float32(C.db(gdb))
            acc = _overlay(acc, cx, delay)
    if dry:
        return acc, info, dur, over
    return space_plate(acc, wet=wet, tail=tail, dly_mix=dly), info, dur, over


def build_whisper6(vname: str, text: str, seed: int = 0, dur_line: float = 1.70, formant: float = VOICE_FMT - 0.03,
                   ghost_db: float = -11.0, wet: float = 0.18, f0_med: float = 85.0,
                   kv_min: float = V6_KV_MIN, kv_max: float = 1.40):
    """Сценический шёпот v6: клаузы натур. просодией → STFT-шёпот + тихий тональный призрак."""
    x, dur, info, over = sing_line6(vname, text, dur_line=dur_line, formant=formant, f0_med=f0_med, seed=seed,
                                    kv_min=kv_min, kv_max=kv_max)
    w = whisperize(x, sr=SR22, seed=seed + 3)
    w = w * np.float32(rms_of(x) / rms_of(w))
    y = to48(w + x * np.float32(10 ** (ghost_db / 20.0)))
    y = C.stereo(y)
    y = C.eq(y, ("highpass", 140.0, 0.707), ("peak", 3000.0, 2.2, 1.2), ("peak", 6500.0, -2.0, 1.5))
    y = C.compressor(y, threshold_db=-18.0, ratio=2.5, attack=0.008, release=0.070, knee_db=6.0, makeup_db=3.0)
    return space_plate(y, wet=wet, tail=0.5, dly_mix=0.05), info, dur, over


def build_tsar6(vname: str, text: str = "Царь — слушает.", seed: int = 5, dur_line: float = 1.0,
                kv_min: float = V6_KV_MIN):
    """Царь v6: тембр ×0.92, медиана F0 72 Гц («из груди»), сухо, без реверба; контур — натур. (низкий, ровный)."""
    x, dur, info, over = sing_line6(vname, text, dur_line=dur_line, formant=max(0.86, VOICE_FMT - 0.06),
                                    f0_med=72.0, seed=seed, kv_min=kv_min, kv_max=1.0)
    y = heavy_chain(to48(x), drive=1.1, air=0.6, body=3.0)
    return C.stereo(y), info, dur, over


def process_v6(role: str, text: str, seed: int = 0, dur_line: float | None = None,
               kv_min: float = V6_KV_MIN, kv_max: float = V6_KV_MAX):
    """Строка плана v6 → готовый фрагмент (стерео 48k, с хвостом) + метаданные (lev — целевой mid-dB 300–4k)."""
    rp = ROLE_V5.get(role)
    if rp is None:
        raise KeyError(role)
    dur_line = dur_line or rp["dur"]
    kind = rp["kind"]
    if kind == "whisper":
        y, info, dur, over = build_whisper6("ruslan", text, seed=seed + 9, dur_line=dur_line, wet=rp["wet"],
                                            f0_med=85.0, kv_min=kv_min, kv_max=min(kv_max, 1.40))
        return y, dict(role=role, kind="whisper", lev=rp["lev"], dur=round(dur, 2), info=info, over=round(over, 3))
    if kind == "tsar":
        y, info, dur, over = build_tsar6("ruslan", text, seed=seed + 5, dur_line=dur_line, kv_min=kv_min)
        return y, dict(role=role, kind="tsar", lev=rp["lev"], dur=round(dur, 2), info=info, over=round(over, 3))
    if kind == "echo":
        x, dur, info, over = sing_line6("ruslan", text, dur_line=dur_line, formant=VOICE_FMT - 0.04, f0_med=85.0,
                                        seed=seed + 3, kv_min=kv_min, kv_max=min(kv_max, 1.35))
        y48 = C.stereo(heavy_chain(to48(x), drive=1.0, air=0.8, body=1.2))
        nt = int(1.0 * SR)
        w = C.convolve_ir(y48, hall_ir(), out_len=len(y48) + nt)
        out = np.zeros((len(y48) + nt, 2), dtype=np.float32)
        out[:len(y48)] += y48 * np.float32(0.45)
        out += w * np.float32(0.55)
        nf = min(int(0.10 * SR), len(out) // 4)
        out[-nf:] *= np.linspace(1.0, 0.0, nf, dtype=np.float32)[:, None]
        return out, dict(role=role, kind="echo", lev=rp["lev"], dur=round(dur, 2), info=info, over=round(over, 3))
    if kind == "hook":
        y, info, dur, over = build_line6("ruslan", text, role=role, seed=seed, low_dub=True,
                                         crowd=rp.get("crowd", True), dur_line=dur_line, wet=rp["wet"], tail=0.42,
                                         kv_min=kv_min, kv_max=kv_max)
        return y, dict(role=role, kind="hook", lev=rp["lev"], dur=round(dur, 2), info=info, over=round(over, 3))
    # sing: verse / prehook / outro / outro_big
    y, info, dur, over = build_line6("ruslan", text, role=role, seed=seed, low_dub=rp.get("low", True), crowd=False,
                                     formant=rp["formant"], dur_line=dur_line, wet=rp["wet"],
                                     dly=0.05 if rp["wet"] > 0.09 else 0.03, tail=0.36, kv_min=kv_min, kv_max=kv_max)
    return y, dict(role=role, kind="sing", lev=rp["lev"], dur=round(dur, 2), info=info, over=round(over, 3))
