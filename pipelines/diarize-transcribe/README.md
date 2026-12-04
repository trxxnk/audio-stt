# diarize-transcribe

Составной пайплайн: **pyannote + ASR** без правок whisper/gigaam.

Стратегии (`PIPELINE_STRATEGY` / form `strategy`):
- `align` — полный ASR + назначение speaker по overlap (лучше с word timestamps Whisper)
- `crop` — diarize → crop turns → ASR на кусок (удобно для GigaAM)

```bash
pip install -e ../../packages/stt_common
pip install -r requirements.txt
uvicorn app.main:app --port 9413
```
