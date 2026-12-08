import pytest
from pydantic import SecretStr, ValidationError

from config import Settings


def test_empty_local_credentials_use_safe_defaults():
    settings = Settings(
        _env_file=None,
        gemini_api_key=SecretStr(""),
        jwt_secret=SecretStr(""),
        gemini_api_key_file="",
    )

    assert settings.gemini_api_key is None
    assert settings.jwt_secret.get_secret_value()


@pytest.mark.parametrize("secret", ["", "too-short"])
def test_production_requires_a_long_jwt_secret(secret):
    with pytest.raises(ValidationError, match="HELIX_JWT_SECRET"):
        Settings(_env_file=None, env="prod", jwt_secret=SecretStr(secret), gemini_api_key_file="")
