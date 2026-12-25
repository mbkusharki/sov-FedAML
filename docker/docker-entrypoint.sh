#!/bin/bash
set -e
APP_PORT="${PORT:-${APP_PORT:-8000}}"

# Render injects DATABASE_URL from its managed database. Resolve its host and
# port for pg_isready; POSTGRES_HOST=db is only the Docker Compose default.
if [ -n "${DATABASE_URL:-}" ]; then
  mapfile -t DB_ADDRESS < <(python -c 'import os; from urllib.parse import urlparse; url = urlparse(os.environ["DATABASE_URL"]); print(url.hostname or ""); print(url.port or 5432)')
  if [ -n "${DB_ADDRESS[0]:-}" ]; then
    POSTGRES_HOST="${DB_ADDRESS[0]}"
    POSTGRES_PORT="${DB_ADDRESS[1]}"
  fi
fi
POSTGRES_HOST="${POSTGRES_HOST:-db}"
POSTGRES_PORT="${POSTGRES_PORT:-5432}"

echo "================================================================================"
echo " Starting SOV-FEDAML Application Container"
echo " Environment: ${APP_ENV:-development}"
echo " Database Host: ${POSTGRES_HOST}:${POSTGRES_PORT}"
echo "================================================================================"

# Wait for PostgreSQL to become ready
echo "Waiting for PostgreSQL database at ${POSTGRES_HOST}:${POSTGRES_PORT}..."
until pg_isready -h "${POSTGRES_HOST}" -p "${POSTGRES_PORT}"; do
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
