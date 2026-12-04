# audio-stt

Monorepo локального STT-стека: отдельные model-сервисы + пайплайн diarize+ASR + **stt-gateway**.

```
audio-stt/
  docs/STT_CONTRACT_v0.1.md
  packages/stt_common/
  servers/
    whisper-server/             :9410
    gigaam-server/              :9411
    pyannote-server/            :9412
  pipelines/
    diarize-transcribe/         :9413
  gateway/
    stt-gateway/                :9400
  models/                       # веса по умолчанию (автоскачивание при первом старте)
    whisper/
    gigaam/
    pyannote/
  compose/docker-compose.yml
```

## Веса

Если `*_MODEL_PATH` не задан — сервис пишет/читает:

| Сервис | Default path | Что качается |
|--------|--------------|--------------|
| whisper | `models/whisper` | `WHISPER_MODEL_SIZE` → `large-v3` |
| gigaam | `models/gigaam` | `GIGAAM_MODEL` → `gigaam-v3-e2e-rnnt` |
| pyannote | `models/pyannote/<pipeline>` | `PYANNOTE_PIPELINE` (нужен `HF_TOKEN`) |

Уже заполненная папка повторно не качается. Свой каталог: задайте `WHISPER_MODEL_PATH` / `GIGAAM_MODEL_PATH` / `PYANNOTE_MODEL_PATH`.

## CPU / CUDA

Два режима (отдельные deps и образы) — см. [`docs/RUNTIME.md`](docs/RUNTIME.md).

```bash
# CPU
docker compose -f compose/docker-compose.cpu.yml --env-file .env up --build

# CUDA (NVIDIA Container Toolkit)
docker compose -f compose/docker-compose.cuda.yml --env-file .env up --build
```

Теги образов: `audio-stt/whisper-server:cpu|cuda`, то же для `gigaam-server`, `pyannote-server`.

Локально: `pip install -r servers/<svc>/requirements.cpu.txt` **или** `requirements.cuda.txt`.

## Запуск (venv)

```powershell
cd D:\mycode\audio-stt
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e packages\stt_common
# далее requirements.cpu.txt / .cuda.txt каждого сервера — см. README сервиса
```

В `.env` нужен `HF_TOKEN` для pyannote. Клиентам — только gateway `:9400`.

## Модели gateway

| id | Backend |
|----|---------|
| `whisper-large-v3` | whisper-server |
| `gigaam-v3-e2e-rnnt` | gigaam-server |
| `whisper-large-v3+pyannote` | diarize-transcribe (align) |
| `gigaam-v3-e2e-rnnt+pyannote` | diarize-transcribe (crop) |

## Порты

| Сервис | Порт |
|--------|------|
| stt-gateway | 9400 |
| whisper-server | 9410 |
| gigaam-server | 9411 |
| pyannote-server | 9412 |
| diarize-transcribe | 9413 |
