# Course2Skill web app and REST API. CPU-only, no build step for the SPA.
#   docker build -t course2skill .
#   docker run --rm -p 8000:8000 -v course2skill-data:/data course2skill
# The /data volume keeps Copilot workspaces, turns, JD reports and learned workflows
# across container restarts.
FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES="" PORT=8000 \
    COURSE2SKILL_DB_PATH=/data/workspaces.sqlite3
WORKDIR /app
COPY pyproject.toml LICENSE ./
COPY src/ src/
COPY schemas/ schemas/
COPY community/ community/
COPY eval/datasets/transfer_diagnostic_pairs.json eval/datasets/
COPY web/ web/
COPY skills/ skills/
RUN pip install --no-cache-dir . && useradd --create-home --uid 10001 course2skill \
    && mkdir -p /data && chown course2skill /data
USER course2skill
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.environ['PORT'] + '/api/health', timeout=3).close()"
CMD ["sh", "-c", "exec uvicorn course2skill.api:app --host 0.0.0.0 --port \"${PORT:-8000}\""]
