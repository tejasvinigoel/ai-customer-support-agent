from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_DEV_JWT_SECRET = "dev-only-secret-change-me-0123456789"


class Settings(BaseSettings):
    """Runtime configuration from .env, HELIX_* variables, and provider-specific variables."""

    model_config = SettingsConfigDict(env_prefix="HELIX_", env_file=".env", extra="ignore")

    # -------------------------------------------------------------------------
    # Environment
    # -------------------------------------------------------------------------
    env: str = "local"

    # -------------------------------------------------------------------------
    # LLM Provider Configuration
    # -------------------------------------------------------------------------
    # Ollama (local, free)
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.1:8b"

    # NVIDIA NIM (optional)
    nvidia_api_key: SecretStr | None = Field(default=None, validation_alias="NVIDIA_API_KEY")
    nvidia_model: str = Field(default="nvidia/nemotron-3.5-bolt-e4b", validation_alias="NVIDIA_MODEL")
    nvidia_base_url: str = "https://integrate.api.nvidia.com/v1"

    # Google Vertex AI (optional)
    google_cloud_project: str | None = None
    google_cloud_location: str = "us-central1"
    vertex_ai_model: str = "gemini-1.5-flash"

    # LLM defaults
    llm_timeout_s: float = 30.0
    llm_max_retries: int = 2
    llm_retry_backoff_s: float = 0.5

    # -------------------------------------------------------------------------
    # Agent Configuration
    # -------------------------------------------------------------------------
    max_agent_steps: int = 5
    history_messages: int = 12
    max_tool_errors: int = 2

    # -------------------------------------------------------------------------
    # Authentication
    # -------------------------------------------------------------------------
    jwt_secret: SecretStr = SecretStr(_DEV_JWT_SECRET)
    jwt_ttl_minutes: int = 30
    login_max_failures: int = 5
    login_window_s: int = 300

    # -------------------------------------------------------------------------
    # Data
    # -------------------------------------------------------------------------
    database_url: str = "sqlite:///helix.db"
    seed_demo_data: bool = True
    seed_path: str = "data/customers.json"
    kb_path: str = "data/knowledge_base.md"

    # Data Lake paths
    data_lake_path: str = "./data/lake"
    bronze_path: str = "./data/lake/bronze"
    silver_path: str = "./data/lake/silver"
    gold_path: str = "./data/lake/gold"

    # Dataset size
    dataset_size: str = "small"  # small, medium, large

    # -------------------------------------------------------------------------
    # BigQuery (Optional)
    # -------------------------------------------------------------------------
    bigquery_project_id: str | None = None
    bigquery_dataset: str = "helix_analytics"
    bigquery_location: str = "US"

    # -------------------------------------------------------------------------
    # MLflow
    # -------------------------------------------------------------------------
    mlflow_tracking_uri: str = "sqlite:///mlflow.db"
    mlflow_artifact_root: str = "./mlruns"

    # -------------------------------------------------------------------------
    # Vector Store
    # -------------------------------------------------------------------------
    vector_store_type: str = "faiss"  # faiss, chroma, none
    vector_store_path: str = "./data/vector_store"

    # -------------------------------------------------------------------------
    # Observability
    # -------------------------------------------------------------------------
    otel_exporter_otlp_endpoint: str = "http://localhost:4317"
    prometheus_port: int = 9090

    # -------------------------------------------------------------------------
    # Feature Flags
    # -------------------------------------------------------------------------
    enable_crewai: bool = True
    enable_ml_pipeline: bool = True
    enable_bigquery: bool = False
    enable_vector_retrieval: bool = False
    enable_otel: bool = False

    @property
    def llm_configured(self) -> bool:
        """Check if any LLM provider is configured."""
        return (
            bool(self.nvidia_api_key and self.nvidia_api_key.get_secret_value().strip()) or
            bool(self.google_cloud_project)
        )

    @property
    def ollama_configured(self) -> bool:
        """Check if Ollama is available (assumed available if URL is set)."""
        return bool(self.ollama_base_url)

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
            if not self.llm_configured and not self.ollama_configured:
                raise ValueError("At least one LLM provider (NVIDIA_API_KEY, GOOGLE_CLOUD_PROJECT, or Ollama) must be configured outside the local environment")
            if self.database_url.startswith("sqlite"):
                raise ValueError("HELIX_DATABASE_URL must use PostgreSQL outside the local environment")
        return self
