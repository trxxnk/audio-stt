# Continuity — audio-stt

Handoff между сессиями и устройствами. Обновляй в конце работы (или когда переключаешь ПК).  
Не пиши полные транскрипты — только сжатый контекст, чтобы продолжить без потери нити.

## Текущий фокус

- Lifecycle весов на model-server'ах и в stt-gateway. GigaAM CUDA и шлюз подняты с этим кодом.

## Недавно сделано

- **Связка с audio-tts и хабом** (2026-12-10): README, AGENTS и этот контракт фиксируют совместную разработку. Новый приём переносится в `../audio-tts` (или в CONTINUITY объясняется, почему нет), контракт обновляется, хаб подключает его в `adapters/stt.py`.
- `whisper-server`, `gigaam-server`, `pyannote-server`: `GET /v1/models` со `status` (включая `device` до загрузки весов), `POST /v1/models/{id}/load|unload` с пустым телом. Старт без весов (`PRELOAD=false`). Транскрибация незагруженной модели — 409 `model_not_loaded`.
- `stt-gateway`: статус с upstream, прокси load/unload, композиты `whisper-large-v3+pyannote` и `gigaam-v3-e2e-rnnt+pyannote` (грузятся ASR + `pyannote-diarization`). `diarize-transcribe` не цель load.
- `compose/docker-compose.yml`: проект `audio-stt`, профили `cpu`/`gpu`, алиасы `whisper-server` / `gigaam-server` / `pyannote-server`. Ярлыки `docker-compose.cpu.yml` и `docker-compose.cuda.yml` сохранены.
- Unit-тесты без весов: `tests/test_lifecycle.py`, `tests/test_gateway_lifecycle.py`, `tests/test_servers_boot.py`.

## Открыто / блокеры

- Whisper (`:9410`) и pyannote (`:9412`) не запущены. Образы `:cuda`/`:cpu` уже с load/unload; старт из монитора, затем ▲.
- Полный `docker compose build` этих образов с нуля не делался: в тег доложен текущий `app/` и `stt_common` поверх сборки 2026-12-07. Следующая сборка из Dockerfile подхватит тот же код, но слой `pip` пересоберётся.

## Решения «почему так»

- Устройства в теле `load` нет: его задаёт контейнер (`WHISPER_DEVICE`, `GIGAAM_GPU`, у pyannote — видимость CUDA в torch). `status.device` только показывает это.
- Выгрузка композита гасит и ASR, и pyannote, даже если ASR ещё нужен как отдельная модель. Так записан контракт: unload выгружает компоненты.

## Следующий шаг

- GigaAM CUDA уже прогнан: `POST /v1/models/gigaam-v3-e2e-rnnt/load` → 202, затем `loaded`, `device=cuda`.
- Шлюз: `RES_OPTIONS=timeout:1 attempts:1`, иначе DNS остановленного алиаса держит glibc-лок и гасит запросы к живому серверу. Промах кэшируется на 2 с.

## Ссылки

- План развития: [`ROADMAP.md`](ROADMAP.md)
- Агентский контекст: [`../AGENTS.md`](../AGENTS.md)
- Контракт: [`STT_CONTRACT_v0.1.md`](STT_CONTRACT_v0.1.md)
- Runtime: [`RUNTIME.md`](RUNTIME.md)
