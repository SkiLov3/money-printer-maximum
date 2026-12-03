# syntax=docker/dockerfile:1

FROM python:3.11.14-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /build

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip setuptools wheel && \
    pip install --no-cache-dir -r requirements.txt


FROM python:3.11.14-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    MSGPACK_PUREPYTHON=1

RUN groupadd -r appgroup && useradd -r -g appgroup -u 1000 appuser

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv
COPY --chown=root:appgroup . .

RUN mkdir -p /app/logs /app/data /app/config /app/docs /app/reports && \
    chown -R appuser:appgroup /app/logs /app/data /app/config /app/docs /app/reports && \
    chmod -R a-w /app/src /app/scripts /app/dashboard.py /app/main.py 2>/dev/null || true

USER appuser

HEALTHCHECK --interval=30s --timeout=5s --retries=3 --start-period=30s \
  CMD python -c "import os, urllib.request; p = os.getenv('DASHBOARD_PORT', '8765'); urllib.request.urlopen(f'http://127.0.0.1:{p}/healthz', timeout=3)"

CMD ["python", "main.py"]
