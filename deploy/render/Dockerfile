# Memory Assistant public demo, built from this repository (render.yaml at the repo root points here).
# Build context is the repo root:  docker build -f deploy/render/Dockerfile -t memory-assistant-demo .
#
# Demo mode on (see DEPLOY.md, Option C): a page at /, no API key, an offline echo instead of a language model,
# memories deleted after 24 hours. The real embedding model is downloaded at build time, so the first visitor
# after a deploy does not wait for it. Measured on a laptop: about 280 MB of memory at peak, within a 512 MB plan.
#
# TRUST_PROXY_HOPS=3, measured on the live service (2026-12-05): Render's X-Forwarded-For reads
# "<anything the client sent>, <client>, <Cloudflare edge>, <Render load balancer>", so the client is the third
# address from the right, and addresses a visitor makes up sit further left where they are ignored.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    FASTEMBED_CACHE_PATH=/home/appuser/models \
    PORT=8000 \
    DEMO=1 \
    EMBEDDER=fastembed \
    TRUST_PROXY_HOPS=3 \
    DEMO_RETENTION_HOURS=24 \
    DEMO_MAX_MEMORIES=5000 \
    RATE_LIMIT_PER_MINUTE=30

RUN useradd --create-home --uid 10001 appuser
WORKDIR /home/appuser/app

COPY pyproject.toml ./
COPY app ./app
RUN pip install ".[local]"

USER appuser
RUN python -c "from app.embeddings import embedder_from_name; embedder_from_name('fastembed').embed('warm up')"

EXPOSE 8000
# Render sets $PORT; `exec` lets uvicorn receive stop signals.
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT}"]
