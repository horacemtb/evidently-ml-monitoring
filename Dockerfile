FROM ghcr.io/astral-sh/uv:0.13.1 AS uv
FROM python:3.12-slim

COPY --from=uv /uv /usr/local/bin/uv
WORKDIR /app

COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev

COPY monitoring ./monitoring
COPY data/train.csv ./data/train.csv
RUN mkdir outputs

CMD [".venv/bin/uvicorn", "monitoring.service:app", "--host", "0.0.0.0", "--port", "8000"]
