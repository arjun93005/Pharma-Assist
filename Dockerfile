FROM ghcr.io/astral-sh/uv:python3.11-bookworm-slim AS build
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy
# Dependencies change less often than code, so they get their own cached layer.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project
COPY README.md ./
COPY src ./src
COPY data ./data
COPY evals ./evals
COPY pipelines ./pipelines
COPY playbooks ./playbooks
RUN uv sync --locked --no-dev

# The PySpark job needs Java, so it gets its own image and the API image stays small.
FROM build AS spark
RUN apt-get update \
  && apt-get install -y --no-install-recommends openjdk-17-jre-headless procps \
  && rm -rf /var/lib/apt/lists/*
RUN uv sync --locked --no-dev --extra spark
ENV PATH="/app/.venv/bin:$PATH"
CMD ["python", "-m", "pipelines.sales_trends", "--output", "/output/trends"]

FROM python:3.11-slim-bookworm AS app
RUN useradd --create-home --uid 1000 app
WORKDIR /app
COPY --from=build --chown=app:app /app /app
RUN mkdir -p /app/data/uploads /app/data/index /app/data/state && chown -R app:app /app/data
USER app
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"]
CMD ["pharma-assist", "serve", "--host", "0.0.0.0"]
