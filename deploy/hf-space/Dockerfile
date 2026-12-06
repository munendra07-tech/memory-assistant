# Memory Assistant public demo on Hugging Face Spaces (Docker SDK, CPU basic hardware; needs a PRO account,
# see DEPLOY.md, Option D. The free host is Render: render.yaml and deploy/render/).
#
# Upload this file and README.md (the Space settings) to a new Docker Space. It installs the app from GitHub at
# MEMORY_ASSISTANT_REF (main by default: rebuild the Space to pick up new commits; set a tag or commit to pin it),
# with the real embedding model downloaded at build time so the first visitor does not wait for it.
FROM python:3.15-slim

ARG MEMORY_ASSISTANT_REF=main

# Spaces run the container as user 1000.
RUN useradd --create-home --uid 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    FASTEMBED_CACHE_PATH=/home/user/models \
    PORT=7860 \
    DEMO=1 \
    EMBEDDER=fastembed \
    TRUST_PROXY_HOPS=1 \
    DEMO_RETENTION_HOURS=24 \
    DEMO_MAX_MEMORIES=5000 \
    RATE_LIMIT_PER_MINUTE=30
WORKDIR /home/user

# A GitHub archive needs no git in the image.
RUN pip install --user \
    "memory-assistant[local] @ https://github.com/munendra07-tech/memory-assistant/archive/${MEMORY_ASSISTANT_REF}.zip"

# Download the embedding model now, into the image.
RUN python -c "from app.embeddings import embedder_from_name; embedder_from_name('fastembed').embed('warm up')"

EXPOSE 7860
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT}"]
