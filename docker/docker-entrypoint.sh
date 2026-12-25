#!/bin/bash
set -e
APP_PORT="${PORT:-${APP_PORT:-8000}}"

echo "================================================================================"
echo " Starting SOV-FEDAML Application Container"
echo " Environment: ${APP_ENV:-development}"
echo " Database Host: ${POSTGRES_HOST:-db}:${POSTGRES_PORT:-5432}"
echo "================================================================================"

# Wait for PostgreSQL to become ready
echo "Waiting for PostgreSQL database at ${POSTGRES_HOST}:${POSTGRES_PORT}..."
until pg_isready -h "${POSTGRES_HOST:-db}" -p "${POSTGRES_PORT:-5432}" -U "${POSTGRES_USER:-sov_user}" -d "${POSTGRES_DB:-sov_fedaml_db}"; do
  echo "PostgreSQL is unavailable - sleeping 1s"
  sleep 1
done

echo "PostgreSQL is up and accepting connections!"

# Ensure artifacts directory exists
mkdir -p "${ARTIFACTS_DIR:-/app/artifacts}"

# Run DB table creation / initialization check
echo "Initializing database schema..."
python -c "
import asyncio
from app.db.init_db import init_db
asyncio.run(init_db())
print('Database schema verification complete!')
"

echo "================================================================================"
echo " SOV-FEDAML API & Intelligence Dashboard launching on port ${APP_PORT:-8000}"
echo " Interactive Swagger UI: http://localhost:${APP_PORT:-8000}/docs"
echo " Web Dashboard:          http://localhost:${APP_PORT:-8000}/"
echo "================================================================================"

exec uvicorn app.main:app --host "${APP_HOST:-0.0.0.0}" --port "${APP_PORT:-8000}" --proxy-headers --forwarded-allow-ips='*'
