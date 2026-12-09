import pytest
from pydantic import SecretStr, ValidationError

from config import Settings


def test_empty_local_credentials_use_safe_defaults():
    settings = Settings(
        _env_file=None,
        nvidia_api_key=SecretStr(""),
        jwt_secret=SecretStr(""),
    )

    assert settings.nvidia_api_key is None
    assert settings.jwt_secret.get_secret_value()


@pytest.mark.parametrize("secret", ["", "too-short"])
def test_production_requires_a_long_jwt_secret(secret):
    with pytest.raises(ValidationError, match="HELIX_JWT_SECRET"):
        Settings(
            _env_file=None,
            env="prod",
            jwt_secret=SecretStr(secret),
            nvidia_api_key="test-key",
            database_url="******localhost/db",
        )


def test_production_rejects_sqlite_database():
    with pytest.raises(ValidationError, match="HELIX_DATABASE_URL"):
        Settings(
            _env_file=None,
            env="prod",
            jwt_secret=SecretStr("s" * 40),
            nvidia_api_key="test-key",
        )


def test_production_requires_llm_provider():
    # Production requires at least one LLM provider (NVIDIA, Vertex AI, or Ollama)
    with pytest.raises(ValidationError, match="LLM provider"):
        Settings(
            _env_file=None,
            env="prod",
            jwt_secret=SecretStr("s" * 40),
            database_url="******localhost/db",
            ollama_base_url="",  # No Ollama
        )


def test_production_app_does_not_seed_demo_users(monkeypatch):
    import app as app_module

    class DatabaseStub:
        seeded = False

        def __init__(self, _url):
            pass

        def init(self):
            pass

        def seed(self, *_):
            self.seeded = True

    monkeypatch.setattr(app_module, "Database", DatabaseStub)
    settings = Settings(
        _env_file=None,
        env="prod",
        jwt_secret=SecretStr("s" * 40),
        nvidia_api_key="test-key",
        database_url="******localhost/db",
    )

    application = app_module.create_app(settings)

    assert application.state.db.seeded is False
