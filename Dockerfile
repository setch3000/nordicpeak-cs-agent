FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    PORT=8080

WORKDIR /app

RUN pip install --no-cache-dir uv

COPY pyproject.toml README.md ./
COPY cs_agent ./cs_agent
COPY data ./data

RUN uv sync --no-dev

RUN useradd --create-home --shell /bin/bash appuser \
    && mkdir -p /app/.data \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8080

CMD ["uv", "run", "--no-sync", "uvicorn", "cs_agent.server:fastapi_app", "--host", "0.0.0.0", "--port", "8080"]
