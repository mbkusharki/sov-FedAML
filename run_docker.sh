#!/usr/bin/env bash
# ==============================================================================
# SOV-FEDAML: 1-Click Docker Startup Script (Bash)
# ==============================================================================
set -e

echo "================================================================================"
echo " Building and Starting SOV-FEDAML Stack (FastAPI + PostgreSQL 16)"
echo "================================================================================"

# Check if Docker is running
if ! docker info > /dev/null 2>&1; then
    echo "Error: Docker daemon is not running. Please start Docker."
    exit 1
fi

# Start Docker Compose
echo "Starting Docker containers in background..."
docker compose up -d --build

echo "Waiting for services to become healthy..."
sleep 5

docker compose ps

echo "================================================================================"
echo " SOV-FEDAML is live and running!"
echo " - Web Intelligence Dashboard : http://localhost:8000/"
echo " - Interactive Swagger API Docs: http://localhost:8000/docs"
echo " - PostgreSQL Database Host    : localhost:5432 (User: sov_user, DB: sov_fedaml_db)"
echo "================================================================================"
echo "To view logs, run:       docker compose logs -f"
echo "To stop the stack, run:  docker compose down"
