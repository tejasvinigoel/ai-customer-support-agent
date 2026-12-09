from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_DEV_JWT_SECRET = "dev-only-secret-change-me-0123456789"


class Settings(BaseSettings):
    """Runtime configuration from .env, HELIX_* variables, and provider-specific variables."""

    model_config = SettingsConfigDict(env_prefix="HELIX_", env_file=".env", extra="ignore")

    env: str = "local"

    # NVIDIA NIM uses an OpenAI-compatible chat-completions API.
    nvidia_api_key: SecretStr | None = Field(default=None, validation_alias="NVIDIA_API_KEY")
    nvidia_model: str = Field(default="nvidia/nemotron-3.5-bolt-e4b", validation_alias="NVIDIA_MODEL")
    nvidia_base_url: str = "https://integrate.api.nvidia.com/v1"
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
    seed_demo_data: bool = True
    seed_path: str = "data/customers.json"
    kb_path: str = "data/knowledge_base.md"

    @property
    def llm_configured(self) -> bool:
        return bool(self.nvidia_api_key and self.nvidia_api_key.get_secret_value().strip())

    @model_validator(mode="after")
    def _normalize_local_credentials(self) -> "Settings":
        if self.nvidia_api_key is not None and not self.nvidia_api_key.get_secret_value().strip():
            self.nvidia_api_key = None
        if self.env == "local" and not self.jwt_secret.get_secret_value():
            self.jwt_secret = SecretStr(_DEV_JWT_SECRET)
        return self

    @model_validator(mode="after")
    def _require_real_secret_outside_local(self) -> "Settings":
        secret = self.jwt_secret.get_secret_value()
        if self.env != "local" and (secret == _DEV_JWT_SECRET or len(secret) < 32):
            raise ValueError("HELIX_JWT_SECRET must be at least 32 characters when the environment is not local")
        if self.env != "local":
            if not self.llm_configured:
                raise ValueError("NVIDIA_API_KEY must be configured outside the local environment")
            if self.database_url.startswith("sqlite"):
                raise ValueError("HELIX_DATABASE_URL must use PostgreSQL outside the local environment")
        return self
