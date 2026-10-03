import os
from typing import List, Union
from pydantic import AnyHttpUrl, field_validator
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
    SECRET_KEY: str = "sov_fedaml_super_secret_jwt_key_development_32chars"
    CORS_ORIGINS: Union[List[str], str] = ["*"]

    # Storage Paths
    ARTIFACTS_DIR: str = "artifacts"
    STATIC_DIR: str = "app/static"
    TEMPLATES_DIR: str = "app/templates"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

    def get_database_url(self) -> str:
        if self.DATABASE_URL:
            return self.DATABASE_URL
        return f"postgresql+asyncpg://{self.POSTGRES_USER}:{self.POSTGRES_PASSWORD}@{self.POSTGRES_HOST}:{self.POSTGRES_PORT}/{self.POSTGRES_DB}"

    def get_sync_database_url(self) -> str:
        if self.SYNC_DATABASE_URL:
            return self.SYNC_DATABASE_URL
        return f"postgresql+psycopg2://{self.POSTGRES_USER}:{self.POSTGRES_PASSWORD}@{self.POSTGRES_HOST}:{self.POSTGRES_PORT}/{self.POSTGRES_DB}"


settings = Settings()
