FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PORT=5000 \
    DATABASE_PATH=/data/app.db

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt "gunicorn>=22,<24" \
    && useradd --create-home --uid 10001 appuser \
    && mkdir -p /data && chown appuser /data

COPY --chown=appuser:appuser server.py app.py ./
COPY --chown=appuser:appuser public ./public
USER appuser
VOLUME ["/data"]
EXPOSE 5000
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s \
  CMD python -c "import urllib.request,os; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/api/health')"
CMD ["sh", "-c", "gunicorn -w 2 -b 0.0.0.0:${PORT} server:app"]
