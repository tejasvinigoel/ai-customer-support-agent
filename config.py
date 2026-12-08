from pathlib import Path

from pydantic import SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_DEV_JWT_SECRET = "dev-only-secret-change-me-0123456789"


class Settings(BaseSettings):
    """All runtime configuration, read from HELIX_* environment variables or .env."""

    model_config = SettingsConfigDict(env_prefix="HELIX_", env_file=".env", extra="ignore")

    env: str = "local"

    # Gemini
    gemini_api_key: SecretStr | None = None
    gemini_api_key_file: str = "gemini_api_key.txt"  # used when HELIX_GEMINI_API_KEY is not set
    gemini_model: str = "gemini-3.5-flash"  # verified with function calling; override with HELIX_GEMINI_MODEL
    gemini_use_vertex: bool = False
    gcp_project: str | None = None
    gcp_location: str = "us-central1"
    llm_timeout_s: float = 30.0
    llm_max_retries: int = 2
    llm_retry_backoff_s: float = 0.5

    # Agent
    max_agent_steps: int = 5
    history_messages: int = 12
    max_tool_errors: int = 2  # this many failed tool calls in one turn -> hand off to a human

    # Auth
    jwt_secret: SecretStr = SecretStr(_DEV_JWT_SECRET)
    jwt_ttl_minutes: int = 30
    login_max_failures: int = 5
    login_window_s: int = 300

    # Data
    database_url: str = "sqlite:///helix.db"
    seed_path: str = "data/customers.json"
    kb_path: str = "data/knowledge_base.md"

    @model_validator(mode="after")
    def _load_key_from_project_file(self) -> "Settings":
        """Treat blank credentials as unset and optionally load the legacy project key file."""
        if self.gemini_api_key is not None and not self.gemini_api_key.get_secret_value():
            self.gemini_api_key = None
        if self.gemini_api_key is None and self.gemini_api_key_file:
            path = Path(self.gemini_api_key_file)
            if path.is_file() and (key := path.read_text().strip()):
                self.gemini_api_key = SecretStr(key)
        if self.env == "local" and not self.jwt_secret.get_secret_value():
            self.jwt_secret = SecretStr(_DEV_JWT_SECRET)
        return self

    @model_validator(mode="after")
    def _require_real_secret_outside_local(self) -> "Settings":
        secret = self.jwt_secret.get_secret_value()
        if self.env != "local" and (secret == _DEV_JWT_SECRET or len(secret) < 32):
            raise ValueError("HELIX_JWT_SECRET must be at least 32 characters when HELIX_ENV is not 'local'")
        return self
