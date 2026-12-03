from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "AI Evaluation Platform"
    environment: str = "local"
    api_v1_prefix: str = "/api/v1"
    log_level: str = "INFO"

    database_url: str = "sqlite+aiosqlite:///./quality_platform.db"
    redis_url: str = "redis://localhost:6379/0"
    celery_broker_url: str = "redis://localhost:6379/1"
    celery_result_backend: str = "redis://localhost:6379/2"

    openai_api_key: str | None = None
    ragas_evaluator_model: str = "gpt-4o-mini"
    ragas_embedding_model: str = "text-embedding-3-small"

    langsmith_api_key: str | None = None
    langsmith_endpoint: str = "https://api.smith.langchain.com"

    target_http_timeout_seconds: float = 90.0
    target_max_concurrency: int = 3


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
