FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.11.18 /uv /bin/
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PYTHONUNBUFFERED=1

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-default-groups --no-cache
RUN useradd --system layanan
COPY --chown=layanan asah_ai ./asah_ai
USER layanan
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD ["/app/.venv/bin/python", "-c", "import os,urllib.request as u; u.urlopen(u.Request('http://127.0.0.1:8000/v1/kesehatan', headers={'X-Api-Key': os.environ['AI_API_KEY']}), timeout=4)"]
# Layanan tidak menyimpan status; versi dan metrik dibaca dari asah_ai/model_terpasang.json.
CMD ["/app/.venv/bin/python", "-m", "uvicorn", "--factory", "asah_ai.api:buat_app", "--host", "0.0.0.0", "--port", "8000"]
