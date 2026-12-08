FROM python:3.11-slim

# Corporate SSL interception: hub passes CORPORATE_CA_B64 as a build arg.
ARG CORPORATE_CA_B64=""
COPY docker/corporate-ca.sh /opt/corporate-ca.sh
RUN sh /opt/corporate-ca.sh
ENV PIP_CERT=/etc/ssl/certs/ca-certificates.crt \
    SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt \
    REQUESTS_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt

WORKDIR /app
COPY packages/stt_common /opt/stt_common
RUN pip install --no-cache-dir /opt/stt_common

COPY gateway/stt-gateway/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY gateway/stt-gateway/app /app/app
COPY gateway/stt-gateway/demo /app/demo

ENV HOST=0.0.0.0 PORT=9400
EXPOSE 9400
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "9400"]
