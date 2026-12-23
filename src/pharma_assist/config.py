"""Every setting lives here and can be changed in `.env` with an `APP_` prefix."""

from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class StartupError(RuntimeError):
    """Something the user has to fix before the app can start."""


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="APP_", extra="ignore")

    # Models are written "provider:model", so changing provider needs no code change.
    llm_model: str = "groq:openai/gpt-oss-20b"
    judge_model: str = "groq:openai/gpt-oss-120b"
    llm_timeout_s: float = 30
    llm_max_retries: int = Field(default=2, ge=0)

    # "hash" is an offline embedding for tests; anything else is a FastEmbed model name.
    embedding_model: str = "BAAI/bge-small-en-v1.5"

    data_dir: Path = PROJECT_ROOT / "data"
    qdrant_url: str | None = None  # None stores vectors on disk in data/index
    chunk_size: int = Field(default=700, ge=100, le=4000)
    chunk_overlap: int = Field(default=80, ge=0)
    top_k: int = Field(default=5, ge=1, le=20)

    max_rewrites: int = Field(default=1, ge=0, le=3)
    max_tool_rounds: int = Field(default=5, ge=1, le=10)

    redis_url: str | None = None  # None keeps the cache in memory
    cache_ttl_s: int = 3600
    semantic_cache_threshold: float = Field(default=0.95, ge=0, le=1)

    openfda_mcp_url: str | None = None  # None starts the FDA server as a child process

    playbooks_dir: Path = PROJECT_ROOT / "playbooks"

    api_key: SecretStr | None = None  # when set, callers must send it as X-API-Key
    request_timeout_s: float = 90
    max_concurrent_requests: int = Field(default=8, ge=1)

    @property
    def corpus_dir(self) -> Path:
        return self.data_dir / "corpus"

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def index_dir(self) -> Path:
        return self.data_dir / "index"

    @property
    def state_dir(self) -> Path:
        """Investigations and saved web answers. Mount this folder to keep them in Docker."""
        return self.data_dir / "state"

    @property
    def database_path(self) -> Path:
        return self.data_dir / "analytics.db"


@lru_cache
def get_settings() -> Settings:
    # Provider SDKs read keys such as GROQ_API_KEY from the environment, so load .env into it.
    load_dotenv(PROJECT_ROOT / ".env")
    return Settings()
