FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt fastapi uvicorn httpx websockets

COPY . .

RUN cmake -S cpp -B cpp/build && cmake --build cpp/build -j$(nproc) \
    && ctest --test-dir cpp/build --output-on-failure

CMD ["pytest", "-q"]
