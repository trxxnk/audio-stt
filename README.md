# audio-stt

Monorepo локального STT-стека: отдельные model-сервисы + пайплайн diarize+ASR + **stt-gateway**.

## Вместе с audio-tts и AI Hub

`audio-stt`, [`../audio-tts`](../audio-tts) и [`../ai-hub`](../ai-hub) — один продукт. Удачное решение этого стека переносится в TTS (и обратно), когда оно там уместно. Контракт [`docs/STT_CONTRACT_v0.1.md`](docs/STT_CONTRACT_v0.1.md) и контракт lifecycle в хабе обновляются в том же изменении. Хаб вызывает транскрибацию через gateway `:9400` и `ai-hub/backend/app/adapters/stt.py`. Для агентов — [`AGENTS.md`](AGENTS.md).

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

## Демо-стенд

Gradio-стенд смотрит только в gateway и берёт поля из `GET /v1/models`. В процессе шлюза страница на http://127.0.0.1:9400/ui (`STT_UI=0` выключает). Отдельный процесс: `python gateway/stt-gateway/demo/app.py` → http://127.0.0.1:9420.

**Transcribe** выгружает чужую семью весов и загружает выбранную модель публичными `load` / `unload`, затем вызывает `POST /v1/audio/transcriptions`. Внутри маршрута транскрибации автозагрузки нет. «Use via API» описывает клиент Gradio, не контракт шлюза.

В Status при переключении весов отображается прогресс, а при распознавании — анимация и прошедшее время. Процент и прогноз времени загрузки приблизительные, а не реальные измерения модели.

## Порты

| Сервис | Порт |
|--------|------|
| stt-gateway | 9400 |
| whisper-server | 9410 |
| gigaam-server | 9411 |
| pyannote-server | 9412 |
| diarize-transcribe | 9413 |
| stt demo (Gradio) | 9420 |
