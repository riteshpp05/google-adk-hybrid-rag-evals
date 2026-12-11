FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    FASTEMBED_CACHE_PATH=/app/.cache/fastembed

WORKDIR /app

# libgomp1 is required by ONNX Runtime (FastEmbed); curl is used for container healthchecks
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system appuser \
    && useradd --system --gid appuser --uid 10001 --home-dir /app --create-home appuser

ENV PIP_DEFAULT_TIMEOUT=180 \
    PIP_RETRIES=15

COPY pyproject.toml ./
RUN python -c "import subprocess, sys, tomllib; cfg=tomllib.load(open('pyproject.toml','rb')); deps=cfg['build-system']['requires']+cfg['project']['dependencies']; subprocess.check_call([sys.executable,'-m','pip','install',*deps])"

COPY --chown=appuser:appuser app ./app
RUN pip install --no-deps --no-build-isolation . \
    && mkdir -p /app/.cache/fastembed \
    && chown -R appuser:appuser /app

USER appuser
EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--timeout-graceful-shutdown", "15"]
