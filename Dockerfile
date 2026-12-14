FROM scratch AS bundle
COPY equine/__init__.py equine/service.py equine/onnx_engine.py /app/equine/
COPY serve_breeds.py /app/
COPY artifacts/onnx/ /models/
COPY artifacts/studio/ /studio/

FROM python:3.12-slim-bookworm
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HOME=/tmp \
    OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app
COPY requirements-server.txt .
RUN python -m pip install --no-cache-dir -r requirements-server.txt && python -m pip check
COPY --from=bundle --chown=10001:10001 / /
USER 10001:10001
EXPOSE 8020
HEALTHCHECK --interval=10s --timeout=4s --start-period=30s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8020/api/health', timeout=3).close()"]
CMD ["python", "serve_breeds.py", "--container", "--release", "/models", "--site", "/studio"]
