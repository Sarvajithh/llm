# Code-execution sandbox for rewards and evaluation. Build: docker build -t llm-sandbox:py311 -f docker/sandbox.Dockerfile docker/
FROM python:3.11-slim
RUN pip install --no-cache-dir pytest==8.3.4 numpy==2.1.3 sortedcontainers==2.4.0 \
 && useradd -u 65534 -o -M -s /usr/sbin/nologin sandbox || true
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
USER 65534:65534
WORKDIR /work
