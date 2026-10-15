FROM ghcr.io/astral-sh/uv:0.13.15 AS uv
FROM python:3.12-slim
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PATH="/app/.venv/bin:$PATH" HOME=/tmp
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --extra api --no-dev --no-install-project --no-cache
COPY src ./src
RUN uv sync --locked --extra api --no-dev --no-editable --no-cache
USER 10001:10001
EXPOSE 8000
CMD ["uvicorn", "fraud.api:app", "--host", "0.0.0.0", "--port", "8000"]
