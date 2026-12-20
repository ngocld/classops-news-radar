# ClassOps image – shared by the `api` and `worker` services (different commands).
# Multi-stage: deps (build wheels) -> runtime (slim, non-root) -> test (adds dev tools + tests).

FROM python:3.12-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    GIT_PYTHON_REFRESH=quiet
WORKDIR /app

FROM base AS deps
COPY requirements.txt .
RUN pip install --prefix=/install -r requirements.txt

FROM base AS runtime
COPY --from=deps /install /usr/local
RUN useradd --create-home --uid 1000 app \
 && mkdir -p /app/data /app/models /app/reports \
 && chown -R app:app /app
COPY --chown=app:app src/ ./src/
COPY --chown=app:app config/ ./config/
ENV PYTHONPATH=/app/src \
    DATA_DIR=/app/data \
    MODEL_DIR=/app/models \
    REPORTS_DIR=/app/reports
USER app
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=30s --retries=5 \
  CMD python -c "import urllib.request,sys; urllib.request.urlopen('http://localhost:8000/health', timeout=4)" || exit 1
# One process per container keeps Prometheus counters consistent; scale with replicas.
CMD ["uvicorn", "classops.api.main:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers"]

FROM runtime AS test
USER root
COPY requirements.txt requirements-dev.txt ./
RUN pip install -r requirements-dev.txt
COPY --chown=app:app tests/ ./tests/
COPY --chown=app:app pyproject.toml ./
USER app
CMD ["pytest", "-q", "tests/unit", "tests/integration"]
