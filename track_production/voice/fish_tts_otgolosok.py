#!/usr/bin/env python3
"""
fish_tts_otgolosok.py — генерация Отголоска (Verse 2, Hook 2 ad-libs, Hook 3 echo)
голосом «Никитос» (Fish Audio model id 7ac8374167604c3288d7841274399f24).

Docs: track_production/voice/01_otgolosok_fish_setup.md
Требуется: переменная окружения FISH_API_KEY (в чат не присылать!).
Зависимостей нет — только стандартная библиотека (urllib).

Примеры:
  python3 fish_tts_otgolosok.py --dry-run
  python3 fish_tts_otgolosok.py --out gen_otgolosok
  python3 fish_tts_otgolosok.py --only 43,44 --speed 0.85 --model s2.1-pro-free
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request
import urllib.error
import wave

VOICE_ID = "7ac8374167604c3288d7841274399f24"  # «Никитос»
API_URL = "https://api.fish.audio/v1/tts"
DEFAULT_MODEL = "s3-pro-free"

# ПЛАН СКОРОСТЕЙ (--plan): сгенерированные на speed 0.84–0.88 фразы оказались в 1.3–2.2 раза
# длиннее своих слотов в такте (138 BPM, такт = 1.739 с). Здесь — скорость под слот:
# доли такта подобраны пропорционально длительности фраз (см. 05_timing_analysis.md).
# 2.0 — верхняя граница prosody.speed у Fish Audio; где нужно больше — допускаем +2–7% на стретч в DAW.
SPEED_PLAN = {
    "v2_43a": 1.67, "v2_43b": 1.68, "v2_44a": 1.78, "v2_44b": 1.78,
    "v2_45": 1.54, "v2_46": 1.46,
    "v2_47a": 1.09, "v2_47b": 1.09, "v2_48a": 1.04, "v2_48b": 1.04,
    "v2_49a": 1.13, "v2_49b": 1.13, "v2_50": 1.31,
    "v2_51a": 1.67, "v2_51b": 1.67, "v2_52a": 1.60, "v2_52b": 1.60,
    "v2_53a": 2.00, "v2_53b": 2.00,
    "v2_54a": 1.64, "v2_54b": 1.60, "v2_54c": 1.60,
    "v2_55": 1.37, "v2_56": 2.00, "v2_57": 1.76, "v2_58": 2.00,
    "hook3_83": 1.82, "hook3_84": 1.73,
    "adlib_razbudi": 1.13, "adlib_pomni": 0.84, "adlib_etobilya": 1.06,
}

# id, такт, текст (с [bracket]-тегами Fish Audio S2/S3), скорость
LINES = [
    ("v2_43a", "43", "[soft voice][nostalgic] Я помню, как дышать.", 0.86),
    ("v2_43b", "43", "[soft voice][nostalgic] Я помню, как болеть.", 0.86),
    ("v2_44a", "44", "[soft voice][nostalgic] Я помню, как смеяться.", 0.86),
    ("v2_44b", "44", "[soft voice][nostalgic] Я помню, как жалеть.", 0.86),
    ("v2_45", "45", "[gentle, with warmth] Я помню: у меня была душа живая.", 0.88),
    ("v2_46", "46", "[with warmth, softly] Она ещё поёт — тихонько, напевая.", 0.88),
    ("v2_47a", "47", "[gentle, hopeful question] Ты помнишь, как смеялся?", 0.88),
    ("v2_47b", "47", "[warmly, certain] Это был я.", 0.88),
    ("v2_48a", "48", "[gentle, hopeful question] Ты помнишь, как любил?", 0.88),
    ("v2_48b", "48", "[warmly, certain] Это был я.", 0.88),
    ("v2_49a", "49", "[gentle, hopeful question] Ты помнишь, как боялся?", 0.88),
    ("v2_49b", "49", "[warmly, certain] Это был я.", 0.88),
    ("v2_50", "50", "[softly, certain] Всё, что в тебе ещё живое, — это я.", 0.88),
    ("v2_51a", "51", "[sad, calm] Я не пришёл судить.", 0.88),
    ("v2_51b", "51", "[sad, soft] Я не умею мстить.", 0.88),
    ("v2_52a", "52", "[sad, calm] Я не пришёл считать,", 0.88),
    ("v2_52b", "52", "[quiet, pleading] кого тебе простить.", 0.88),
    ("v2_53a", "53", "[with warmth] Я — память о тепле.", 0.88),
    ("v2_53b", "53", "[with warmth] Я — свет в твоей груди.", 0.88),
    ("v2_54a", "54", "[pleading, soft] Не хорони меня.", 0.86),
    ("v2_54b", "54", "[very soft, pleading] Не надо.", 0.84),
    ("v2_54c", "54", "[whispering, pleading] Разбуди.", 0.84),
    ("v2_55", "55", "[grave, gentle but firm] Не отдавайте душу за бессмертный век.", 0.88),
    ("v2_56", "56", "[sad, quiet] Я отдал. Я не умер. Я — не человек.", 0.88),
    ("v2_57", "57", "[warm, fading] Цените каждый вдох — он тёплый, он живой.", 0.86),
    ("v2_58", "58", "[whispering, fading] Пока вы дышите — вы живы. Я — пустой.", 0.84),
    # Хук 2: шёпот-эхо Отголоска (ad-lib)
    ("adlib_razbudi", "hook2", "[whispering, distant] разбуди", 0.84),
    ("adlib_pomni", "hook2", "[whispering, distant] помни", 0.84),
    ("adlib_etobilya", "hook2", "[whispering, distant] это был я", 0.84),
    # Хук 3, такты 83–84: эхо-рефрен
    ("hook3_83", "83", "[whispering, nostalgic] Я помню, как смеяться. Это был я.", 0.86),
    ("hook3_84", "84", "[whispering, nostalgic] Я помню, как любить. Это был я.", 0.86),
]


def build_request(text: str, speed: float, model: str, temperature: float,
                  top_p: float, fmt: str, sample_rate: int) -> tuple[bytes, dict]:
    payload = {
        "text": text,
        "reference_id": VOICE_ID,
        "temperature": temperature,
        "top_p": top_p,
        "prosody": {"speed": speed, "volume": 0, "normalize_loudness": True},
        "chunk_length": 200,
        "normalize": True,
        "language": "ru",
        "format": fmt,
        "sample_rate": sample_rate,
    }
    headers = {
        "Authorization": "Bearer " + os.environ.get("FISH_API_KEY", ""),
        "Content-Type": "application/json",
        "model": model,
    }
    return json.dumps(payload, ensure_ascii=False).encode("utf-8"), headers


def wav_duration(path: str) -> float | None:
    """Длительность wav. Fish Audio отдаёт потоковый WAV с data-size = 0xFFFFFFFF — модуль wave
    тогда показывает фантастические 48695 с, поэтому сверяем заголовок с реальным размером файла.
    Если не сходится (или WAV float/24-бит, который wave не читает) — считаем по размеру файла."""
    size = os.path.getsize(path)
    try:
        with wave.open(path, "rb") as w:
            nframes, sr, ch, sw = w.getnframes(), w.getframerate(), w.getnchannels(), w.getsampwidth()
            if sw > 0 and ch > 0 and sr > 0:
                est = nframes * ch * sw + 44
                if abs(est - size) <= max(4096, 0.05 * size):
                    return nframes / float(sr)
    except Exception:
        pass
    try:
        # ищем фактические sample_rate и bits_per_sample в заголовке fmt-чанка
        with open(path, "rb") as f:
            head = f.read(4096)
        sr, bits, ch = 44100, 16, 1
        i = head.find(b"fmt ")
        if i >= 0 and len(head) >= i + 20:
            ch = int.from_bytes(head[i+10:i+12], "little") or 1
            sr = int.from_bytes(head[i+12:i+16], "little") or 44100
            bps = int.from_bytes(head[i+22:i+24], "little")
            bits = bps if bps else 16
        if bits <= 0 or ch <= 0 or sr <= 0:
            return None
        return max(0.0, (size - 44) * 8.0 / (sr * bits * ch))
    except Exception:
        return None


def main() -> int:
    ap = argparse.ArgumentParser(description="Отголосок → Fish Audio TTS (голос «Никитос»)")
    ap.add_argument("--out", default="gen_otgolosok", help="куда сохранять wav")
    ap.add_argument("--only", default="", help="список id через запятую (v2_43a) или тактов (43,44)")
    ap.add_argument("--model", default=DEFAULT_MODEL,
                    help="s3-pro-free | s2.1-pro-free | s3-pro | s2.1-pro | s2-pro | drama-3")
    ap.add_argument("--speed", type=float, default=None, help="переопределить скорость всех строк")
    ap.add_argument("--plan", action="store_true", help="взять скорости из SPEED_PLAN (после анализа таймингов)")
    ap.add_argument("--temperature", type=float, default=0.65)
    ap.add_argument("--top-p", type=float, default=0.7)
    ap.add_argument("--sample-rate", type=int, default=44100)
    ap.add_argument("--dry-run", action="store_true", help="показать запросы, ничего не отправляя")
    ap.add_argument("--report", default="", help="только отчёт по папке с wav (без запросов к API)")
    ap.add_argument("--retries", type=int, default=2)
    args = ap.parse_args()

    if args.report:
        d = args.report
        if not os.path.isdir(d):
            print(f"нет папки {d}", file=sys.stderr); return 2
        total = 0.0
        print(f"# отчёт по папке {d}")
        for lid, bar, text, speed in LINES:
            fp = os.path.join(d, f"{lid}.wav")
            if not os.path.exists(fp):
                continue
            dur = wav_duration(fp)
            size = os.path.getsize(fp)
            total += dur or 0.0
            print(f"{lid}: {dur:.2f} с, {size/1024:.0f} КБ  ← {text}")
        print(f"итого: {total:.1f} с")
        return 0

    sel_ids, sel_bars = set(), set()
    if args.only:
        for token in args.only.split(","):
            token = token.strip()
            if token.startswith(("v2_", "adlib_", "hook3_")):
                sel_ids.add(token)
            else:
                sel_bars.add(token)

    todo = []
    for lid, bar, text, speed in LINES:
        if args.only and not (lid in sel_ids or bar in sel_bars):
            continue
        if args.speed is not None:
            sp = args.speed
        elif args.plan:
            sp = SPEED_PLAN.get(lid, speed)
        else:
            sp = speed
        todo.append((lid, bar, text, sp))

    if args.dry_run:
        print(f"[dry-run] голос {VOICE_ID}; model={args.model}; строк: {len(todo)}")
        for lid, bar, text, speed in todo:
            body, hdr = build_request(text, speed, args.model, args.temperature, args.top_p,
                                      "wav", args.sample_rate)
            print(f"\n# {lid} (такт {bar}) speed={speed}")
            print("POST", API_URL)
            print(" headers:", {"Authorization": "Bearer $FISH_API_KEY", "Content-Type": "application/json", "model": args.model})
            print(" body:", body.decode("utf-8"))
        return 0

    key = os.environ.get("FISH_API_KEY", "").strip()
    if not key:
        print("ОШИБКА: не задана переменная окружения FISH_API_KEY (ключ из личного кабинета Fish Audio).\n"
              "   export FISH_API_KEY=...   # в своём терминале, в чат ключ не присылать", file=sys.stderr)
        return 2

    os.makedirs(args.out, exist_ok=True)
    report = [f"# Отголосок — генерация {time.strftime('%Y-%m-%d %H:%M')} | model={args.model} | voice={VOICE_ID}", ""]
    ok = 0
    for lid, bar, text, speed in todo:
        body, headers = build_request(text, speed, args.model, args.temperature, args.top_p,
                                      "wav", args.sample_rate)
        dest = os.path.join(args.out, f"{lid}.wav")
        last_err = None
        for attempt in range(1, args.retries + 2):
            try:
                req = urllib.request.Request(API_URL, data=body, headers=headers, method="POST")
                with urllib.request.urlopen(req, timeout=180) as resp:
                    data = resp.read()
                if not data:
                    raise RuntimeError("пустой ответ")
                if len(data) < 2048 and data[:1] in (b"{", b"["):
                    raise RuntimeError(f"API вернул текст вместо аудио ({len(data)} байт): {data[:300]!r}")
                if data[:4] != b"RIFF":
                    raise RuntimeError(f"ответ не wav ({len(data)} байт): {data[:120]!r}")
                with open(dest, "wb") as f:
                    f.write(data)
                dur = wav_duration(dest)
                ok += 1
                line = f"{lid}: {dur:.2f} с  ← {text}" if dur else f"{lid}: сохранён ← {text}"
                print(line)
                report.append(f"{lid}\t{bar}\t{dur:.2f}\t{speed}\t{text}" if dur else f"{lid}\t{bar}\t?\t{speed}\t{text}")
                last_err = None
                break
            except urllib.error.HTTPError as e:
                last_err = f"HTTP {e.code}: {e.read()[:300].decode('utf-8', 'replace')}"
            except Exception as e:  # noqa: BLE001
                last_err = repr(e)
            if attempt <= args.retries:
                time.sleep(2 * attempt)
        if last_err is not None:
            print(f"!! {lid}: {last_err}", file=sys.stderr)
            report.append(f"{lid}\t{bar}\tFAIL\t{speed}\t{text}\t{last_err}")
        time.sleep(0.4)

    with open(os.path.join(args.out, "report.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(report) + "\n")
    print(f"\nГотово: {ok}/{len(todo)} файлов в {args.out}/ (report.txt рядом)")
    return 0 if ok == len(todo) else 1


if __name__ == "__main__":
    raise SystemExit(main())
