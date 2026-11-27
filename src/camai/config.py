"""Application settings, loaded from environment variables or a `.env` file."""

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

Provider = Literal["anthropic", "gemini", "groq", "ollama"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="CAMAI_", extra="ignore")

    # Providers are tried in this order; any without credentials are skipped,
    # and each later one is used as a fallback if an earlier one errors.
    providers: list[Provider] = Field(default=["anthropic", "gemini", "groq", "ollama"])
    # Ollama runs locally and needs no key, so it is opt-in.
    ollama_enabled: bool = False

    # Anthropic (paid)
    anthropic_model: str = "claude-opus-5-5"
    anthropic_effort: Literal["low", "medium", "high", "xhigh", "max"] = "medium"
    # Retry refused requests on a substitute Claude model chosen server-side.
    anthropic_refusal_fallback: bool = True

    # Free-tier providers
    gemini_model: str = "gemini-3.5-flash"  # key: https://aistudio.google.com/apikey
    groq_model: str = "openai/gpt-oss-120b"  # key: https://console.groq.com/keys
    ollama_model: str = "llama3.2"
    ollama_base_url: str = "http://localhost:11434"

    max_tokens: int = 16000
    # Retries (with backoff) when every provider is rate-limited, e.g. free-tier quotas.
    rate_limit_retries: int = 4

    # Storage
    data_dir: Path = Path("data")
    database_url: str | None = None  # defaults to SQLite inside data_dir
    checkpoint_db: str | None = None  # LangGraph conversation memory

    # Agent
    max_agent_steps: int = 12
    job_search_limit: int = 8

    @property
    def resolved_database_url(self) -> str:
        return self.database_url or f"sqlite:///{(self.data_dir / 'camai.db').as_posix()}"

    @property
    def resolved_checkpoint_db(self) -> str:
        return self.checkpoint_db or str(self.data_dir / "checkpoints.db")

    def provider_available(self, provider: Provider) -> bool:
        if provider == "anthropic":
            return bool(os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN"))
        if provider == "gemini":
            return bool(os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"))
        if provider == "groq":
            return bool(os.getenv("GROQ_API_KEY"))
        return self.ollama_enabled


@lru_cache
def get_settings() -> Settings:
    # Make provider keys in .env visible to the SDKs, which read os.environ.
    from dotenv import load_dotenv

    load_dotenv()
    return Settings()
