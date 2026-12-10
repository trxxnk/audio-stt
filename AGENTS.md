# AGENTS.md — audio-stt

Контекст для AI-агентов в monorepo локального STT-стека.

Перед работой / при смене устройства читай [`docs/CONTINUITY.md`](docs/CONTINUITY.md). План: [`docs/ROADMAP.md`](docs/ROADMAP.md).  
Контракт API: [`docs/STT_CONTRACT_v0.1.md`](docs/STT_CONTRACT_v0.1.md).  
CPU/CUDA образы: [`docs/RUNTIME.md`](docs/RUNTIME.md).  
Обзор для людей: [`README.md`](README.md).

## Вместе с audio-tts и AI Hub

Этот репозиторий, [`../audio-tts`](../audio-tts) и [`../ai-hub`](../ai-hub) развиваются как один продукт. Шлюз, model servers, пара образов cpu/cuda и lifecycle весов устроены одинаково. Удачный приём (ошибки, health, load/unload, capabilities, сборка, corporate CA) переносится в audio-tts, когда он там уместен, и обратно. Стеки остаются раздельными: TTS в этот контракт не входит, порты 9500–9520 не занимать.

Правка, которую видит клиент, сделана, когда:

1. Обновлены [`docs/STT_CONTRACT_v0.1.md`](docs/STT_CONTRACT_v0.1.md) и, если затронут lifecycle, [`../ai-hub/docs/MODEL_LIFECYCLE_CONTRACT.md`](../ai-hub/docs/MODEL_LIFECYCLE_CONTRACT.md).
2. В audio-tts тот же приём уже есть, либо в его `docs/CONTINUITY.md` записано, почему перенос не нужен.
3. Хаб умеет этим пользоваться: каталог и `models.yaml`, `backend/app/adapters/stt.py`, страницы Транскрибация и Монитор. Поле, которое есть только в этом репозитории, хаб не вызовет.

## Архитектура

```
Клиент (AI Hub, ATS, SDK)
        │
        ▼
  stt-gateway :9400          ← единственная точка входа клиентов
        │
        ├── whisper-server :9410          ASR (faster-whisper)
        ├── gigaam-server  :9411          ASR (onnx_asr / GigaAM)
        └── diarize-transcribe :9413      пайплайн diarize + ASR
                    │
                    ├── pyannote-server :9412   только diarization
                    └── whisper | gigaam
```

| Слой | Путь | Правило |
|------|------|---------|
| Model servers | `servers/*` | Одна задача, тонкий HTTP, свои веса/deps. **Не** вшивать diarize в ASR. |
| Pipeline | `pipelines/diarize-transcribe` | Склейка (`align` / `crop`); можно переписывать без правок ASR. |
| Gateway | `gateway/stt-gateway` | Каталог, capabilities, strict validation, routing. |
| Shared | `packages/stt_common` | audio decode, errors, forms, `models_dir()`. |

## Порты

| Сервис | Порт |
|--------|------|
| stt-gateway | 9400 |
| whisper-server | 9410 |
| gigaam-server | 9411 |
| pyannote-server | 9412 |
| diarize-transcribe | 9413 |

Карта LAN-портов соседних проектов: `D:\mycode\services.md`.

## Веса

- Default roots: `models/whisper`, `models/gigaam`, `models/pyannote/<pipeline>`.
- Первый старт **скачивает** в эти папки, если путь не переопределён (`*_MODEL_PATH` / `AUDIO_STT_MODELS_ROOT`).
- Pyannote требует `HF_TOKEN` (+ принятая лицензия на HF).
- Веса не коммитить (см. `.gitignore`).

## CPU / CUDA

Два режима — отдельные `requirements.cpu.txt` / `requirements.cuda.txt` и `Dockerfile.cpu` / `Dockerfile.cuda`.

```bash
docker compose -f compose/docker-compose.cpu.yml --env-file .env up --build
docker compose -f compose/docker-compose.cuda.yml --env-file .env up --build
# общий файл: профили cpu/gpu, алиасы whisper-server / gigaam-server / pyannote-server
docker compose -f compose/docker-compose.yml --profile cpu up whisper-cpu gigaam-cpu pyannote-cpu
```

Веса model-server'ов грузятся и выгружаются через `POST /v1/models/{id}/load|unload` (пустое тело). `diarize-transcribe` своих весов не имеет.

Маршруты живут в `servers/*`, не в шлюзе. Шлюз их только проксирует. Правка контракта — оба слоя и пересборка их образов (`:cpu` и `:cuda`) вместе. Файл в git при старом теге на порту — контракт не сделан. Проверка и таблица «кто реализует» — в [`../ai-hub/docs/MODEL_LIFECYCLE_CONTRACT.md`](../ai-hub/docs/MODEL_LIFECYCLE_CONTRACT.md).

Теги: `audio-stt/<svc>:cpu|cuda`. Gateway и pipeline — всегда CPU-образы.

Не смешивать в одном venv `onnxruntime` и `onnxruntime-gpu`; для torch — соответствующий index URL.

## Модели в каталоге gateway

| id | Backend |
|----|---------|
| `whisper-large-v3` | whisper-server |
| `gigaam-v3-e2e-rnnt` | gigaam-server |
| `whisper-large-v3+pyannote` | pipeline (`asr=whisper`, align) |
| `gigaam-v3-e2e-rnnt+pyannote` | pipeline (`asr=gigaam`, crop) |

Новая ASR-модель: сервер + запись в `gateway/stt-gateway/app/catalog.py` + (опционально) `*+pyannote` через pipeline.

Новая схема diarize+ASR: менять **только** `pipelines/diarize-transcribe`, не model servers.

## Соглашения

- Клиенты ходят **только** в gateway `:9400`, не напрямую в model ports (кроме отладки).
- Ошибки — JSON по контракту (`error.code`, `param`), strict по умолчанию.
- Код — английский; docs/UI-тексты — русский; sentence case.
- Windows upstream: `127.0.0.1`, не `localhost`.
- Секреты (`.env`, `HF_TOKEN`) не в git.

## Что не делать

- Не добавлять MOCK-режим вместо реальных весов.
- Не класть pyannote внутрь whisper/gigaam.
- Не тащить TTS / realtime WS в этот контракт v0.1 (см. «Вне scope» в STT contract).
- Не дублировать DOCX/UI-экспорт — это AI Hub.

## Проверка после изменений

```powershell
cd D:\mycode\audio-stt
.\.venv\Scripts\python -m compileall servers pipelines gateway packages
# стек поднят:
.\.venv\Scripts\python scripts\smoke.py
curl http://127.0.0.1:9400/health
curl http://127.0.0.1:9400/v1/models
```
