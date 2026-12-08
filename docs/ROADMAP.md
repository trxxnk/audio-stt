# Roadmap — audio-stt

Планы развития без дневникового шума. Детали текущей сессии — в [`CONTINUITY.md`](CONTINUITY.md).

## Now

- Дождаться, пока хаб переключит STT на `weights: model` и будет ходить в `POST /v1/models/{id}/load|unload` шлюза `:9400`.
- Docker-прогон на свободных портах: `--profile gpu` / `--profile cpu`, `load` без скачивания весов, `unload` освобождает RAM/VRAM, процесс остаётся на `/health`.

## Next

- Проверить реальный `unload` GigaAM (onnx session) и pyannote (torch) на GPU: VRAM падает, повторный `load` снова поднимает модель.

## Later / ideas

-

## Не делаем (пока)

- Свои веса у `diarize-transcribe`.
- Параметр `device` в теле `load`.
