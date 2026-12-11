# stt-gateway

Единая точка входа по [STT_CONTRACT_v0.1](../../docs/STT_CONTRACT_v0.1.md).

Клиенты → `:9400` → whisper / gigaam / diarize-transcribe.

```bash
pip install -e ../../packages/stt_common
pip install -r requirements.txt
uvicorn app.main:app --port 9400
```

## Gradio demo

Поля стенда берутся из `GET /v1/models` и меняются вместе с моделью. **Transcribe** говорит только со шлюзом: выгружает чужую семью весов, загружает выбранный id (`load` / `unload`), затем `POST /v1/audio/transcriptions`. Автозагрузки внутри маршрута транскрибации нет.

```bash
pip install -r demo/requirements.txt
# gateway уже на :9400
python demo/app.py
# → http://127.0.0.1:9420
```

Та же страница на шлюзе: http://127.0.0.1:9400/ui (`STT_UI=0` выключает).

Env: `STT_GATEWAY_URL` (default `http://127.0.0.1:9400`), `STT_DEMO_PORT` (default 9420).
