FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    FORGEAI_PROJECT_ROOT=/app

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends curl build-essential cmake git && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./requirements.txt
RUN python -m pip install --upgrade pip && python -m pip install -r requirements.txt

COPY app.py ./app.py
COPY forgeai ./forgeai

RUN mkdir -p /app/runs /app/uploads /app/models

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 CMD python -c "import urllib.request,os; urllib.request.urlopen('http://127.0.0.1:' + os.environ.get('PORT','8501') + '/_stcore/health', timeout=3).read()"

CMD ["sh", "-c", "if [ -n \"$FORGEAI_AGENT_MODEL_URL\" ] && [ ! -f \"$FORGEAI_PROJECT_ROOT/models/worker.gguf\" ]; then curl -fL \"$FORGEAI_AGENT_MODEL_URL\" -o \"$FORGEAI_PROJECT_ROOT/models/worker.gguf\"; fi; if [ -n \"$FORGEAI_JUDGE_MODEL_URL\" ] && [ ! -f \"$FORGEAI_PROJECT_ROOT/models/judge.gguf\" ]; then curl -fL \"$FORGEAI_JUDGE_MODEL_URL\" -o \"$FORGEAI_PROJECT_ROOT/models/judge.gguf\"; fi; if [ -f \"$FORGEAI_PROJECT_ROOT/models/worker.gguf\" ]; then export FORGEAI_AGENT_MODEL=\"$FORGEAI_PROJECT_ROOT/models/worker.gguf\"; fi; if [ -f \"$FORGEAI_PROJECT_ROOT/models/judge.gguf\" ]; then export FORGEAI_JUDGE_MODEL=\"$FORGEAI_PROJECT_ROOT/models/judge.gguf\"; fi; streamlit run app.py --server.address=0.0.0.0 --server.port=${PORT:-8501} --server.headless=true --browser.gatherUsageStats=false"]