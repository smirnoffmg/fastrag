FROM python:3.13-slim

COPY --from=ghcr.io/astral-sh/uv:0.8.14 /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

WORKDIR /app

RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --locked --no-install-project --no-dev

COPY . /app
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev

RUN useradd --create-home --uid 1000 fastrag \
    && mkdir -p /var/lib/fastrag \
    && chown fastrag /var/lib/fastrag
USER fastrag

ENV PATH="/app/.venv/bin:$PATH" \
    INDEX_DIR=/var/lib/fastrag/index \
    MODELS_DIR=/var/lib/fastrag/models \
    CACHE_DIR=/var/lib/fastrag/cache

EXPOSE 8000
ENTRYPOINT ["fastrag"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8000"]
