# pyannote-server

Только **диаризация**. Первый запуск качает пайплайн в `models/pyannote/…` (`HF_TOKEN`).

## CPU / CUDA

| | CPU | CUDA |
|--|-----|------|
| deps | torch CPU index (`requirements.cpu.txt`) | torch cu124 (`requirements.cuda.txt`) |
| image | `Dockerfile.cpu` → `:cpu` | `Dockerfile.cuda` → `:cuda` |

```bash
pip install -e ../../packages/stt_common
pip install -r requirements.cpu.txt   # или requirements.cuda.txt
uvicorn app.main:app --port 9412
```
