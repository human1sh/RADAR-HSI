# Multi-stage Production Dockerfile for RADAR-HSI v2.0
# Stage 1: Build deterministic C++17 ISR engine (integral-image CFAR, Hungarian, ORT)
FROM python:3.11-slim AS builder

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential cmake libgdal-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt fastapi uvicorn websockets

COPY cpp/ cpp/
RUN cmake -S cpp -B cpp/build && cmake --build cpp/build -j$(nproc) && ctest --test-dir cpp/build --output-on-failure

# Stage 2: Clean runtime container (stateless crop-and-evict, <25 MB persistent outputs)
FROM python:3.11-slim AS runtime

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY --from=builder /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin
COPY --from=builder /app/cpp/build/radar_hsi_engine /app/cpp/build/radar_hsi_engine

COPY configs/ configs/
COPY src/ src/
COPY main.py pyproject.toml ./
RUN mkdir -p data/raw data/processed checkpoints outputs

ENV PYTHONUNBUFFERED=1 \
    RADAR_HSI_HOST=0.0.0.0 \
    RADAR_HSI_PORT=8050

EXPOSE 8050

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8050/healthz || exit 1

CMD ["python3", "main.py", "dashboard", "--host", "0.0.0.0", "--port", "8050"]
