# SongNecron

> **Рабочий проект:** концептуальный рэп-трек о расе Некронов (Warhammer 40,000)
> **Название:** **«Тишина Царя» / *The King's Silence*** · **138 BPM**, half-time · **115 тактов = 3:20** · структура 2.0 (Verse 2 расширен под голос друга, 43–74)
> **Статус:** ✅ Этапы 1–5 закрыты. **Чистовик** готов (сетка 1–16, рифмы, лор-сверка); текущая редакция — **2.0 «Живые звёзды»**. Гость — **«Отголосок»** (голос друга: утраченная светлая сторона Некронов). **Инструментал v1 синтезирован** — движок `track_production/music/` (см. п. «Музыка» ниже). **Редакция v6 «Живые звёзды» (16.12.2026):** новый текст (53 строки / 392 слога) + поющий движок Некронов v6 (живая речевая просодия, растяжение только гласных) → стем v6 → **инструментал v2 «полировка»** (смычковый слой и арка в Verse 2, переходы, ширина; `track_production/music/08_instrumental_v2.md`) → микс v5 → микс v6 «вокальная полировка» (`music/09_vocal_polish.md`) → микс v7 «дыхание и панч» (`music/10_dynamics_master_v7.md`) → микс v8 «финальный хук-апофеоз» (`music/11_final_hook_v8.md`) → микс v9 «мотив-визитка и детали» (`music/12_motif_details_v9.md`) → микс v10 «сияние» (`music/13_shine_v10.md`) → **микс v11 «быт некронов»** (инструментал v6: 35 событий лорного эмбиента — гаусс-разряды в паузах между строками, левитация монолита, жужжание криптеков, скарабеи, каменные двери гробниц, тесла-дуги, телепорт; всё синтезировано с нуля, без чужих игровых ассетов): **−13.98 LUFS, TP −1.15 dBTP, LRA 9.9 LU, 200.000 с** (`track_production/music/14_lore_v11.md`). Слушать: [`track_production/music/preview/index.html`](track_production/music/preview/index.html) (`mix_v11.mp3` с синхронным текстом, `mix_v10`…`mix_v5` для сравнения, A/B инструментала v6/v5/v4/v3/v2/v1, стем слоя `lore_stem_v6.mp3`, демо v6 solo/heavy/mix); подробности — `track_production/voice/10_singing_baritone_v6.md` и `track_production/music/08_instrumental_v2.md`.

## Что это

Репозиторий-«пресс-кит» для продакшена трека **«Тишина Царя»**.
Внутри — всё, что нужно, чтобы собрать бит, записать вокал и безопасно интегрировать гостевой куплет
под естественный AI-голос друга (**Easter Egg — «Отголосок»**; остальной трек — голос Некрона-Хрониста).

| Раздел | Что там |
|---|---|
| [`docs/necron_lore/`](docs/necron_lore/core_lexicon_and_themes.md) | Лор-архив: канон, персоналии, глоссарий, метафоры, психология расы, факт-чек |
| [`docs/rap_theory/`](docs/rap_theory/00_flow_and_rhyme_system.md) | Теория рэпа: мультисиллабика, внутренние рифмы, флоу-матрица F1–F6, анатомия хука, саунд-дизайн, референсы |
| [`track_production/`](track_production/00_track_bible.md) | Продакшен: библия трека, структура и таймкоды, чистовик 1.0, сведение, бриф на гостя, **выбор голосовых моделей** |

## Карта документов

### Лор (`docs/necron_lore/`)
- [`core_lexicon_and_themes.md`](docs/necron_lore/core_lexicon_and_themes.md) — лексикон, ключевые метафоры, двойные смыслы (D1–D18), темы хуков, материал под «Отголосок» и Хрониста.
- [`lore_canon.md`](docs/necron_lore/lore_canon.md) — хронология: Некронтир → биоперенос → Война в Небесах → раскол К'тан → Великий Сон → пробуждение → Парийский Нексус.
- [`characters_and_dynasties.md`](docs/necron_lore/characters_and_dynasties.md) — личности, династии, титулы, иерархия, «кто кому враг».
- [`glossary_terms.md`](docs/necron_lore/glossary_terms.md) — словарь терминов, произношение, рифм-хвосты, транслит под голосовые модели.
- [`psychology_and_quotes.md`](docs/necron_lore/psychology_and_quotes.md) — 6 слоёв психологии (включая «Отголосок»), голоса трека, манифесты Уничтожителей и Оклеветанных, эмоциональная карта.
- [`lore_fact_check.md`](docs/necron_lore/lore_fact_check.md) — 28 проверенных фактов, 7 полуканонов, 12 фан-мифов (🔴 — чего не писать).

### Теория рэпа (`docs/rap_theory/`)
- [`00_flow_and_rhyme_system.md`](docs/rap_theory/00_flow_and_rhyme_system.md) — уровни рифм (0–4), лесенки, составные рифмы, флоу-матрица F1–F6 (включая F6 Legato-Echo), дыхание, разбор-эталон, чек-лист строфы.
- [`01_hook_anatomy_and_references.md`](docs/rap_theory/01_hook_anatomy_and_references.md) — анатомия хука, «хувер-эффект», схемы H-A…H-D, динамические дропы, аудио-референсы, слои вокала.
- [`02_sound_design_brief.md`](docs/rap_theory/02_sound_design_brief.md) — стек инструментов Некронов, цепочки 808/снейра/тиков/пэда, бит по секциям, мини-спека битмейкеру.

### Продакшен (`track_production/`)
- [`00_track_bible.md`](track_production/00_track_bible.md) — логлайн, роли и голоса, нарративная арка, якоря, зафиксированные решения Продюсера + открытые вопросы Q3, Q5–Q10, список удалённых строк.
- [`01_structure_and_timings.md`](track_production/01_structure_and_timings.md) — **структура 2.0: 115 тактов @ 138 BPM = 3:20** с таймкодами, блоки Verse 1 и 4 круга Отголоска (43–74), карта дропов, DAW-маркеры, пересчёт на другие темпы.
- [`06_structure_v2.md`](track_production/06_structure_v2.md) — **структура 2.0: карта сдвига +16 тактов, старты всех 31 фразы голоса по сетке, маркеры DAW, сборка `assembled/`**.
- [`music/README.md`](track_production/music/README.md) — **музыкальный движок (Python + numpy/scipy): как синтезируется инструментал «Тишина Царя»**, команды запуска, замеры, превью `preview/instrumental_v1.mp3`.
- [`music/14_lore_v11.md`](track_production/music/14_lore_v11.md) — **«быт некронов», инструментал v6 и микс v11**: 35 событий лорного эмбиента, правила «не переборщить», как подложить свои сэмплы.
- [`music/13_shine_v10.md`](track_production/music/13_shine_v10.md) — **«сияние», инструментал v5 и микс v10**: колокола на сменах аккорда, арпеджио на переходах, высокий ореол; правки регистра по замерам.
- [`music/12_motif_details_v9.md`](track_production/music/12_motif_details_v9.md) — **мотив-визитка и детали, инструментал v4 и микс v9**: тема в интро/аутро, саб, де-эссер гостя, телефонная строка, дилей-броски, фикс Царя.
- [`music/11_final_hook_v8.md`](track_production/music/11_final_hook_v8.md) — **финальный хук-апофеоз, инструментал v3 и микс v8**: возврат темы, снятие 97–98, педаль-цитата, обрыв в аутро, октавный дубль голоса.
- [`music/10_dynamics_master_v7.md`](track_production/music/10_dynamics_master_v7.md) — **дыхание и панч, микс v7**: замер «стены», автоматизация секций, 4×-оверсэмпленный лимитер; LRA и контраст до/после.
- [`music/09_vocal_polish.md`](track_production/music/09_vocal_polish.md) — **вокальная полировка, микс v6**: замер маскировки по полосам, динамическая расчистка под речь, вокальный чейн, выравнивание строк; ASR до/после.
- [`music/08_instrumental_v2.md`](track_production/music/08_instrumental_v2.md) — **инструментал v2 «полировка»**: исследование v1 по замерам, смычковый слой и арка Verse 2, эффекты переходов, автоматизация ширины, микс v5.
- [`music/07_instrumental_engine.md`](track_production/music/07_instrumental_engine.md) — **отчёт по инструменталу v1**: чем сделан (19 синтезаторов с нуля, свёрточные ревербы, LUFS-мастеринг), хронология решений, таблица замеров по секциям, контрольная стыковка с голосом.
- [`02_lyric_sheet.md`](track_production/02_lyric_sheet.md) — **ЧИСТОВИК 1.0**: полный текст с 16-шаговыми сетками, рифмами и режиссурой.
- [`03_draft_v0.md`](track_production/03_draft_v0.md) — журнал изменений 0.9 → 1.0, удалённые строки и резервные варианты.
- [`03_mix_and_master_guide.md`](track_production/03_mix_and_master_guide.md) — частотная карта, вокальные чейны (Хронист и Отголосок), бокчейн, мастер-чейн, автоматизация по секциям, A/B-референсы.
- [`05_final_text_clean.md`](track_production/05_final_text_clean.md) — **финальный текст без сеток** (для записи/телесуфлёра).
- [`track_production/voice/10_singing_baritone_v6.md`](track_production/voice/10_singing_baritone_v6.md) — **поющий движок Некронов v6 «Живые звёзды»**: живая речевая просодия вместо нотной мелодии, клаузы-предложения, растяжение только гласных (Praat DurationTier), kv-политика по ролям, стем v6 (`build_nekron_grid_v6.py`), микс v4 (`mix_v4.py`), ASR-приёмка.
- [`track_production/voice/09_singing_baritone_v5.md`](track_production/voice/09_singing_baritone_v5.md) — движок v5 (клаузальный, мелодия по нотам): архив, предыдущая редакция текста.
- [`04_guest_verse_brief.md`](track_production/04_guest_verse_brief.md) — **бриф на «Отголосок» под AI-голос**: режиссура входа, 4 круга, фонетический фильтр, карта пауз, транслит-подсказки, промпт, риски, чек-лист приёмки.
- [`track_production/voice/01_otgolosok_fish_setup.md`](track_production/voice/01_otgolosok_fish_setup.md) — **голос друга найден: Fish Audio «Никитос»** (id `7ac8374167604c3288d7841274399f24`, @BlockBaster3K): режиссура speed/теги, таблица строка→теги, диагностика, скрипт `fish_tts_otgolosok.py`; **пробный прогон 8/8 ✅, звук одобрен, идёт полный прогон 31 фразы — раскладка по тактам в §5a**.
- [`track_production/voice/02_api_key_and_first_generation.md`](track_production/voice/02_api_key_and_first_generation.md) — **как получить API-ключ Fish Audio** (или сделать без ключа в браузере) и как сгенерировать первые фразы Отголоска.
- [`track_production/voice/05_timing_analysis.md`](track_production/voice/05_timing_analysis.md) — **тайминг-анализ загруженных wav**: 27 из 31 фразы не влезают в 1 такт при 138 BPM; три варианта решения (перегенерировать с `--plan` / 2 такта на строку / стретч), таблица нужных скоростей.
- [`track_production/voice/04_upload_and_assembly.md`](track_production/voice/04_upload_and_assembly.md) — **загрузить папку `gen_otgolosok` в репо → я собираю дорожку сам** (`build_vocal_grid.py` → `assembled/`): команды git, что будет сделано, чего я не смогу.
- [`track_production/voice/build_vocal_grid.py`](track_production/voice/build_vocal_grid.py) — сборка голоса Отголоска по сетке 138 BPM: подрезка тишины, выравнивание, `vocal_grid_stem.wav` / `vocal_grid_click.wav` / `report.txt` (влезает ли фраза в такт).
- [`track_production/voice/03_what_to_do_after.md`](track_production/voice/03_what_to_do_after.md) — **простыми словами: что делать после прогона** (проверка файлов, раскладка по тактам в DAW, чейн, минимальный вариант в Audacity).
- [`track_production/voice/otgolosok_phrases.md`](track_production/voice/otgolosok_phrases.md) — **31 фраза с `[тегами]`** для вставки в веб-интерфейс Fish (имя файла · такт · текст).
- [`track_production/voice/fish_tts_otgolosok.py`](track_production/voice/fish_tts_otgolosok.py) — генератор «Отголоска» через Fish Audio API v1 (stdlib-only; `--dry-run`, `--only 43,44`, `--speed`, `--model`).
- [`track_production/voice/00_voice_model_research.md`](track_production/voice/00_voice_model_research.md) — **выбор голосовой модели под Некронов**: Qwen3-TTS (рекомендация, Apache-2.0, русский), Silero, ElevenLabs, Fish; готовые промпты голоса Хрониста/Царя/шёпота, пайплайн, fallback-обработка.

## Предложенная последовательность чтения

1. `track_production/00_track_bible.md` — что за трек, кто говорит и что уже решено.
2. `track_production/02_lyric_sheet.md` — **сам чистовик** (Verse 1 — Хронист, Verse 2 — Отголосок).
3. `track_production/04_guest_verse_brief.md` — как безопасно вставить голос друга.
4. `docs/necron_lore/core_lexicon_and_themes.md` — откуда взяты образы (этап 4).
5. Остальное — по мере надобности (теория, сведение, факт-чек).

## Условные обозначения (используются во всех файлах)

- `(N)` / `(N сл.)` — число слогов в строке (по гласным).
- `→` — рифменная пара (например, `дыша́ли → замолча́ли`).
- `—` — цезура/пауза; `(вдох)` — дыхательное окно.
- `⚠` — требует внимания при записи или решения Продюсера.
- `F1…F6` — режимы флоу (Lockdown / Triplet ride / Stab / Double-time / Chant / Legato-Echo).
- `🟢` — канон (Кодексы 5/8/9 ред., Black Library, Warhammer Community).
- `🟡` — полуканон / разные трактовки (перечислены варианты).
- `🔴` — фан-миф / не использовать как факт.
- `D1…D18` — двойные смыслы (двухслойные панч-концепты) из `core_lexicon_and_themes.md`.
