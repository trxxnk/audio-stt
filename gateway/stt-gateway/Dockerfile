FROM python:3.11-slim

WORKDIR /app
COPY packages/stt_common /opt/stt_common
RUN pip install --no-cache-dir /opt/stt_common

COPY gateway/stt-gateway/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY gateway/stt-gateway/app /app/app

ENV HOST=0.0.0.0 PORT=9400
EXPOSE 9400
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "9400"]
