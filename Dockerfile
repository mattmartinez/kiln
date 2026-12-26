# KILN console image. The server binds to loopback inside the container and has
# no user login, so reach it with `kubectl port-forward`, never a Service or Ingress.
FROM python:3.12-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends openssh-client \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --uid 10001 --create-home --home-dir /data kiln

WORKDIR /app
COPY server.py runs.py runpod_gpu.py request_gpu.py index.html VERSION LICENSE ./
COPY bench ./bench

ENV HOME=/data \
    KILN_STATE_DIR=/data/state \
    KILN_BENCH_DIR=/data/bench \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

USER 10001
EXPOSE 3030
CMD ["python3", "server.py", "--host", "127.0.0.1", "--port", "3030"]
