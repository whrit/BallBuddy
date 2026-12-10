FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.9.15 /uv /bin/uv
ENV PATH="/app/.venv/bin:$PATH" PYTHON_DOTENV_DISABLED=1 BALLBUDDY_LOCKFILE=/app/uv.lock
ARG BALLBUDDY_CODE_COMMIT
ENV BALLBUDDY_CODE_COMMIT=$BALLBUDDY_CODE_COMMIT
WORKDIR /app
COPY pyproject.toml uv.lock .python-version README.md ./
COPY src ./src
RUN uv sync --locked --extra research --no-editable
EXPOSE 8080
CMD ["python","-m","ballbuddy.container_server"]
