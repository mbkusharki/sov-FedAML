import os
import logging
from pathlib import Path
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import HTMLResponse

from app.core.config import settings
from app.db.init_db import init_db
from app.api.routes import router as api_router

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("sov_fedaml")

BASE_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = BASE_DIR / "templates"
STATIC_DIR = BASE_DIR / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan manager: sets up DB tables on startup.
    """
    logger.info("Initializing SOV-FEDAML backend services...")
    os.makedirs(settings.ARTIFACTS_DIR, exist_ok=True)
    try:
        await init_db()
        logger.info("PostgreSQL database connection and schemas verified.")
    except Exception as e:
        logger.error(f"Warning: Database initialization encountered an issue: {e}")
        if settings.APP_ENV.lower() == "production":
            raise
    yield
    logger.info("Shutting down SOV-FEDAML backend services...")


app = FastAPI(
    title=settings.APP_NAME,
    description="Sovereign Privacy-Preserving Federated AML/CFT Hub with Differential Privacy & PostgreSQL Storage",
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs" if settings.APP_ENV.lower() != "production" else None,
    redoc_url="/redoc" if settings.APP_ENV.lower() != "production" else None
)

# CORS Middleware
origins = settings.CORS_ORIGINS
if isinstance(origins, str):
    origins = [origins]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(
    TrustedHostMiddleware,
    allowed_hosts=settings.ALLOWED_HOSTS if isinstance(settings.ALLOWED_HOSTS, list) else [settings.ALLOWED_HOSTS],
)


@app.middleware("http")
async def security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    if settings.APP_ENV.lower() == "production":
        response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
    return response

# Ensure static & templates directory exist
STATIC_DIR.mkdir(parents=True, exist_ok=True)
TEMPLATES_DIR.mkdir(parents=True, exist_ok=True)

# Static Files
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# Templates
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

# Include API Router
app.include_router(api_router)


@app.get("/", response_class=HTMLResponse)
async def serve_dashboard(request: Request):
    """
    Renders the interactive SOV-FEDAML Dashboard UI.
    """
    try:
        return templates.TemplateResponse(
            request=request,
            name="dashboard.html",
            context={
                "clerk_publishable_key": settings.CLERK_PUBLISHABLE_KEY,
                "clerk_frontend_api_url": settings.CLERK_FRONTEND_API_URL.rstrip("/"),
                "show_api_docs": settings.APP_ENV.lower() != "production",
            },
        )
    except Exception:
        # Fallback for older/newer template response signatures
        return templates.TemplateResponse("dashboard.html", {"request": request})


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8000,
        reload=False
    )
