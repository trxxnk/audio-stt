# Alias → CPU image. Prefer Dockerfile.cpu / Dockerfile.cuda explicitly.
FROM python:3.11-slim-bookworm

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY packages/stt_common /opt/stt_common
RUN pip install --no-cache-dir /opt/stt_common

COPY servers/whisper-server/requirements.txt servers/whisper-server/requirements.cpu.txt /app/
RUN pip install --no-cache-dir -r /app/requirements.cpu.txt

COPY servers/whisper-server/app /app/app

ENV HOST=0.0.0.0 PORT=9410 \
    WHISPER_DEVICE=cpu \
    WHISPER_COMPUTE_TYPE=int8 \
    RUNTIME=cpu
EXPOSE 9410
LABEL org.audio-stt.runtime=cpu
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "9410"]
