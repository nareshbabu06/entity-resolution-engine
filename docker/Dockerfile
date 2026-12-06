# ==============================================================================
# Stage 1: Builder - Compile wheels cleanly for slim runtime image
# ==============================================================================
FROM python:3.11-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /build

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml ./

RUN pip install --upgrade pip wheel && \
    pip wheel --wheel-dir /wheels --index-url https://download.pytorch.org/whl/cpu torch && \
    pip wheel --wheel-dir /wheels --find-links=/wheels --extra-index-url https://download.pytorch.org/whl/cpu .


# ==============================================================================
# Stage 2: Runtime - Slim Python 3.11 image with pre-cached HF embeddings model
# ==============================================================================
FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface \
    SENTENCE_TRANSFORMERS_HOME=/app/.cache/huggingface

WORKDIR /app

# libgomp1 is required by LightGBM & FAISS OpenMP threads; curl enables container healthchecks
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /wheels /wheels
RUN pip install --no-index --find-links=/wheels torch entity-resolution-engine && rm -rf /wheels

# Pre-download all-MiniLM-L6-v2 during image build for instant container startup
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

COPY pyproject.toml ./
COPY src ./src
COPY scripts ./scripts

RUN pip install --no-deps --no-build-isolation -e . && \
    mkdir -p /app/data/raw /app/data/processed /app/data/models

EXPOSE 8000

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
