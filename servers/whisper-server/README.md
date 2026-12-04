# whisper-server

File ASR на **faster-whisper**. Первый запуск качает `WHISPER_MODEL_SIZE` → `models/whisper`.

## CPU / CUDA

| | CPU | CUDA |
|--|-----|------|
| deps | `requirements.cpu.txt` | `requirements.cuda.txt` |
| image | `Dockerfile.cpu` → `:cpu` | `Dockerfile.cuda` → `:cuda` |
| env | `WHISPER_DEVICE=cpu`, `int8` | `cuda`, `float16` |

```bash
pip install -e ../../packages/stt_common
pip install -r requirements.cpu.txt   # или requirements.cuda.txt
uvicorn app.main:app --host 0.0.0.0 --port 9410
```
