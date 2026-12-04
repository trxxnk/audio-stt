FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY packages/stt_common /opt/stt_common
RUN pip install --no-cache-dir /opt/stt_common

COPY pipelines/diarize-transcribe/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY pipelines/diarize-transcribe/app /app/app

ENV HOST=0.0.0.0 PORT=9413
EXPOSE 9413
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "9413"]
