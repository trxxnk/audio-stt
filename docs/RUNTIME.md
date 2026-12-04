# CPU / CUDA runtime

Model servers ship **two images** (как принято у STT/ML-стеков):

| Image tag | Base | Назначение |
|-----------|------|------------|
| `audio-stt/<svc>:cpu` | `python:3.11-slim` | CPU wheels (`onnxruntime`, torch CPU, CTranslate2 CPU) |
| `audio-stt/<svc>:cuda` | `nvidia/cuda:12.4.1-cudnn-runtime` | GPU wheels + NVIDIA runtime |

Gateway и `diarize-transcribe` — всегда CPU (только HTTP-оркестрация).

## Docker Compose

```bash
# CPU (default)
docker compose -f compose/docker-compose.cpu.yml --env-file .env up --build
# или
docker compose -f compose/docker-compose.yml --env-file .env up --build

# CUDA (нужен NVIDIA Container Toolkit)
docker compose -f compose/docker-compose.cuda.yml --env-file .env up --build
```

## Локальный venv

```powershell
pip install -e packages\stt_common

# Whisper
pip install -r servers\whisper-server\requirements.cpu.txt   # или .cuda.txt
$env:WHISPER_DEVICE="cpu"   # или cuda
$env:WHISPER_COMPUTE_TYPE="int8"  # или float16

# GigaAM — onnxruntime XOR onnxruntime-gpu
pip install -r servers\gigaam-server\requirements.cpu.txt
$env:GIGAAM_GPU="off"   # или on / auto

# Pyannote — разные index URL для torch
pip install -r servers\pyannote-server\requirements.cpu.txt
# или requirements.cuda.txt
```

## Env, которые фиксирует образ

| Сервис | CPU image | CUDA image |
|--------|-----------|------------|
| whisper | `WHISPER_DEVICE=cpu`, `int8` | `cuda`, `float16` |
| gigaam | `GIGAAM_GPU=off` | `GIGAAM_GPU=on` |
| pyannote | torch CPU | torch cu124 |
