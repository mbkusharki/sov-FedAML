import base64
from typing import List, Union
from urllib.parse import urlparse
from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    APP_ENV: str = "development"
    APP_NAME: str = "SOV-FEDAML Intelligence Hub"
    APP_HOST: str = "0.0.0.0"
    APP_PORT: int = 8000
    DEBUG: bool = True

    # PostgreSQL Database Settings
    POSTGRES_USER: str = "sov_user"
    POSTGRES_PASSWORD: str = "sov_secure_password_2026"
    POSTGRES_DB: str = "sov_fedaml_db"
    POSTGRES_HOST: str = "db"
    POSTGRES_PORT: int = 5432

    DATABASE_URL: str = ""
    SYNC_DATABASE_URL: str = ""

    # Security & CORS
    CORS_ORIGINS: Union[List[str], str] = ["*"]
    ALLOWED_HOSTS: Union[List[str], str] = ["*"]
    CLERK_PUBLISHABLE_KEY: str = ""
    CLERK_FRONTEND_API_URL: str = ""
    CLERK_ISSUER: str = ""
    CLERK_JWKS_URL: str = ""

    # Storage Paths
    ARTIFACTS_DIR: str = "artifacts"
    STATIC_DIR: str = "app/static"
    TEMPLATES_DIR: str = "app/templates"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

    @model_validator(mode="after")
    def derive_clerk_endpoints(self):
        """Derive public Clerk endpoints from its publishable key when omitted."""
        key = self.CLERK_PUBLISHABLE_KEY
        if key.startswith(("pk_test_", "pk_live_")):
            encoded_domain = key.split("_", 2)[2].rstrip("$")
            try:
                padded = encoded_domain + "=" * (-len(encoded_domain) % 4)
                domain = base64.b64decode(padded, validate=True).decode("utf-8").rstrip("$")
                frontend_url = domain if domain.startswith(("https://", "http://")) else f"https://{domain}"
                parsed = urlparse(frontend_url)
                if parsed.scheme == "https" and parsed.netloc and not parsed.path:
                    self.CLERK_FRONTEND_API_URL = self.CLERK_FRONTEND_API_URL or frontend_url
                    self.CLERK_ISSUER = self.CLERK_ISSUER or frontend_url
                    self.CLERK_JWKS_URL = self.CLERK_JWKS_URL or f"{frontend_url}/.well-known/jwks.json"
            except (ValueError, UnicodeDecodeError):
                pass
        return self

    @model_validator(mode="after")
    def validate_production_security(self):
        if self.APP_ENV.lower() == "production":
            if self.DEBUG:
                raise ValueError("DEBUG must be false when APP_ENV=production")
            origins = self.CORS_ORIGINS if isinstance(self.CORS_ORIGINS, list) else [self.CORS_ORIGINS]
            if "*" in origins:
                raise ValueError("CORS_ORIGINS must list trusted origins when APP_ENV=production")
            hosts = self.ALLOWED_HOSTS if isinstance(self.ALLOWED_HOSTS, list) else [self.ALLOWED_HOSTS]
            if "*" in hosts:
                raise ValueError("ALLOWED_HOSTS must list trusted hosts when APP_ENV=production")
            if not all((self.CLERK_PUBLISHABLE_KEY, self.CLERK_FRONTEND_API_URL, self.CLERK_ISSUER, self.CLERK_JWKS_URL)):
                raise ValueError("Clerk publishable key, frontend API URL, issuer, and JWKS URL are required in production")
        return self

    def get_database_url(self) -> str:
        if self.DATABASE_URL:
            if self.DATABASE_URL.startswith("postgres://"):
                return self.DATABASE_URL.replace("postgres://", "postgresql+asyncpg://", 1)
            if self.DATABASE_URL.startswith("postgresql://"):
                return self.DATABASE_URL.replace("postgresql://", "postgresql+asyncpg://", 1)
            return self.DATABASE_URL
        return f"postgresql+asyncpg://{self.POSTGRES_USER}:{self.POSTGRES_PASSWORD}@{self.POSTGRES_HOST}:{self.POSTGRES_PORT}/{self.POSTGRES_DB}"

    def get_sync_database_url(self) -> str:
        if self.SYNC_DATABASE_URL:
            if self.SYNC_DATABASE_URL.startswith("postgres://"):
                return self.SYNC_DATABASE_URL.replace("postgres://", "postgresql+psycopg2://", 1)
            if self.SYNC_DATABASE_URL.startswith("postgresql://"):
                return self.SYNC_DATABASE_URL.replace("postgresql://", "postgresql+psycopg2://", 1)
            return self.SYNC_DATABASE_URL
        return f"postgresql+psycopg2://{self.POSTGRES_USER}:{self.POSTGRES_PASSWORD}@{self.POSTGRES_HOST}:{self.POSTGRES_PORT}/{self.POSTGRES_DB}"


settings = Settings()
