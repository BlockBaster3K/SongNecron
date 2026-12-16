#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""asr_check.py — контроль разборчивости голоса Некронов через офлайн-ASR (vosk small-ru).

Зачем: слуховая оценка «неразборчиво» должна быть числом. Скрипт распознаёт стем/демо/микс и считает
CER (доля ошибочных символов) и долю угаданных слов против эталонного текста (лист-шит / план / json).

Установка модели (один раз):
    pip install vosk
    # модель vosk-model-small-ru-0.22 (~88 МБ) — например, из зеркала github.com/Priler/jarvis (resources/vosk/...)
    # или https://alphacephei.com/vosk/models/vosk-model-small-ru-0.22.zip; положить в VOSK_MODEL_DIR
    export VOSK_MODEL_DIR=/path/to/vosk-model-small-ru-0.22

Запуск:
    python asr_check.py <файл.wav|.mp3> [--ref-plan] [--ref-json file.json] [--ref-text "фраза"]
    python asr_check.py --self-test        # демо v5: solo/heavy против voice_v5_lines.json

Числа (15.12.2026, vosk-small-ru, стем v5 69 строк): CER 0.21 / слов 0.66
(для сравнения: espeak-стем v2 — CER 0.62 / слов 0.22; слоговый v4 — CER ≈0.97).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

HERE = Path(__file__).resolve().parent
PREVIEW = HERE.parent / "music" / "preview"


def _model_dir() -> str:
    cands = [os.environ.get("VOSK_MODEL_DIR", ""), "/tmp/vosk_model/vosk-model-small-ru-0.22",
             str(HERE / "vosk-model-small-ru-0.22")]
    for c in cands:
        if c and Path(c).is_dir():
            return c
    raise SystemExit("не найдена модель vosk: задайте VOSK_MODEL_DIR (см. docstring)")


def _load16k(path: str) -> np.ndarray:
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != 16000:
        g = int(np.gcd(int(sr), 16000))
        x = signal.resample_poly(x, 16000 // g, int(sr) // g).astype(np.float32)
    pk = float(np.max(np.abs(x))) + 1e-9
    return (x * (0.8 / pk)).astype(np.float32)


def rec(path: str) -> str:
    import vosk
    model = vosk.Model(_model_dir())
    x = _load16k(path)
    pcm = (x * 32767).astype(np.int16).tobytes()
    rec_ = vosk.KaldiRecognizer(model, 16000)
    out = []
    step = 4000
    for i in range(0, len(pcm), step):
        if rec_.AcceptWaveform(pcm[i:i + step]):
            j = json.loads(rec_.Result())
            out.append(j.get("text", ""))
    j = json.loads(rec_.FinalResult())
    out.append(j.get("text", ""))
    return " ".join(t for t in out if t)


def norm(s: str) -> str:
    s = s.lower().replace("ё", "е")
    s = re.sub(r"[^а-яa-z0-9 ]+", " ", s)
    return " ".join(s.split())


def lev(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = cur
    return prev[-1]


def cer(ref: str, hyp: str) -> float:
    r, h = norm(ref).replace(" ", ""), norm(hyp).replace(" ", "")
    return lev(r, h) / max(1, len(r))


def word_acc(ref: str, hyp: str) -> float:
    cr, ch = Counter(norm(ref).split()), Counter(norm(hyp).split())
    return sum((cr & ch).values()) / max(1, sum(cr.values()))


def ref_from_plan() -> str:
    sys.path.insert(0, str(HERE))
    import build_nekron_grid as bg
    return " ".join(t for _, _, _, t in bg.PLAN)


def ref_from_json(path: str) -> str:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    lines = d.get("lines", d)
    return " ".join(l["text"] for l in lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*")
    ap.add_argument("--ref-plan", action="store_true")
    ap.add_argument("--ref-json", default="")
    ap.add_argument("--ref-text", default="")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        ref = ref_from_json(str(PREVIEW / "voice_v5_lines.json"))
        for f in ("voice_v5_solo.mp3", "voice_v5_heavy.mp3"):
            hyp = rec(str(PREVIEW / f))
            print(f"{f}: CER {cer(ref, hyp):.2f}  слов {word_acc(ref, hyp):.2f}\n   {hyp}")
        return 0
    if a.ref_plan:
        ref = ref_from_plan()
    elif a.ref_json:
        ref = ref_from_json(a.ref_json)
    else:
        ref = a.ref_text
    for f in a.files:
        hyp = rec(f)
        if ref:
            print(f"{Path(f).name}: CER {cer(ref, hyp):.2f}  слов {word_acc(ref, hyp):.2f}")
        else:
            print(f"{Path(f).name}:")
        print("   ", hyp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
