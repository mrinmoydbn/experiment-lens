FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    EXPERIMENT_LENS_DB=/var/lib/experiment-lens/audit.sqlite3

WORKDIR /app
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt

RUN groupadd --system --gid 10001 lens \
    && useradd --system --uid 10001 --gid lens --create-home lens \
    && install -d -o lens -g lens /var/lib/experiment-lens
COPY src/ ./src/

USER lens
EXPOSE 8501 8000
CMD ["python", "-m", "streamlit", "run", "src/experiment_lens/ui.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true", "--browser.gatherUsageStats=false"]
