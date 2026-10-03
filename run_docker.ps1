# ==============================================================================
# SOV-FEDAML: 1-Click Docker Startup Script (PowerShell)
# ==============================================================================

Write-Host "================================================================================" -ForegroundColor Cyan
Write-Host " Building and Starting SOV-FEDAML Stack (FastAPI + PostgreSQL 16)" -ForegroundColor Cyan
Write-Host "================================================================================" -ForegroundColor Cyan

# Check if Docker is running
docker info > $null 2>&1
if ($LASTEXITCODE -ne 0) {
    Write-Host "Error: Docker daemon is not running. Please start Docker Desktop." -ForegroundColor Red
    exit 1
}

# Start Docker Compose
Write-Host "Starting Docker containers in background..." -ForegroundColor Yellow
docker compose up -d --build

Write-Host "`nWaiting for database and API health checks..." -ForegroundColor Yellow
Start-Sleep -Seconds 5

docker compose ps

Write-Host "`n================================================================================" -ForegroundColor Green
Write-Host " SOV-FEDAML is live and running!" -ForegroundColor Green
Write-Host " - Web Intelligence Dashboard : http://localhost:8000/" -ForegroundColor Green
Write-Host " - Interactive Swagger API Docs: http://localhost:8000/docs" -ForegroundColor Green
Write-Host " - PostgreSQL Database Host    : localhost:5432 (User: sov_user, DB: sov_fedaml_db)" -ForegroundColor Green
Write-Host "================================================================================" -ForegroundColor Green
Write-Host "To view logs, run:       docker compose logs -f"
Write-Host "To stop the stack, run:  docker compose down"
