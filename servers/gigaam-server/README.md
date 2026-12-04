# gigaam-server

File ASR на **onnx_asr**. Первый запуск качает модель в `models/gigaam`.

## CPU / CUDA

| | CPU | CUDA |
|--|-----|------|
| deps | `onnxruntime` (`requirements.cpu.txt`) | `onnxruntime-gpu` (`requirements.cuda.txt`) |
| image | `Dockerfile.cpu` → `:cpu` | `Dockerfile.cuda` → `:cuda` |
| env | `GIGAAM_GPU=off` | `GIGAAM_GPU=on` |

Не ставьте `onnxruntime` и `onnxruntime-gpu` в один venv.

```bash
pip install -e ../../packages/stt_common
pip install -r requirements.cpu.txt   # или requirements.cuda.txt
uvicorn app.main:app --port 9411
```
