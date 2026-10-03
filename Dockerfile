# ==============================================================================
# SOV-FEDAML: Dockerfile
# Professional Multi-stage / Lean Production Container for Federated AML & API
# ==============================================================================

FROM python:3.11-slim as base

# Prevents Python from writing pyc files to disc & buffering stdout/stderr
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Install system dependencies (build-essential, postgresql client tools, curl)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    postgresql-client \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python requirements
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Create non-root system user and directories
RUN useradd -m -u 1000 appuser && \
    mkdir -p /app/artifacts /app/app/static /app/app/templates && \
    chown -R appuser:appuser /app

# Copy application source code and scripts
COPY --chown=appuser:appuser . /app

# Make entrypoint executable
RUN chmod +x /app/docker/docker-entrypoint.sh

# Switch to non-root user
USER appuser

# Expose API port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=10s --retries=3 \
    CMD curl -f http://localhost:8000/api/v1/health || exit 1

ENTRYPOINT ["/bin/bash", "/app/docker/docker-entrypoint.sh"]
