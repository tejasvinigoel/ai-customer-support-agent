"""Authentication (password login -> JWT) and authorization (role checks).

The authenticated `User` is the only source of the customer identity used by tools; the model never supplies it.
"""
import hashlib
import hmac
import logging
import secrets
import time
from collections.abc import Callable
from dataclasses import dataclass

import jwt
from fastapi import Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from config import Settings

logger = logging.getLogger("helix.auth")
_ITERATIONS = 120_000
_bearer = HTTPBearer(auto_error=False)


@dataclass(frozen=True)
class User:
    customer_id: str
    role: str  # "customer" | "agent"
    name: str = ""


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, _ITERATIONS)
    return f"{salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    salt_hex, digest_hex = stored.split("$", 1)
    candidate = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt_hex), _ITERATIONS)
    return hmac.compare_digest(candidate.hex(), digest_hex)


_DUMMY_HASH = hash_password("not-a-real-password")  # keeps unknown-user logins as slow as wrong-password ones


class LoginThrottle:
    """Per-customer failed-login limiter (in-memory; use Redis if running more than one instance)."""

    def __init__(self, max_failures: int, window_s: int, clock: Callable[[], float] = time.monotonic):
        self._max, self._window, self._clock = max_failures, window_s, clock
        self._failures: dict[str, list[float]] = {}

    def _recent(self, key: str) -> list[float]:
        cutoff = self._clock() - self._window
        self._failures[key] = [t for t in self._failures.get(key, []) if t > cutoff]
        return self._failures[key]

    def blocked(self, key: str) -> bool:
        return len(self._recent(key)) >= self._max

    def record_failure(self, key: str) -> None:
        self._recent(key).append(self._clock())

    def reset(self, key: str) -> None:
        self._failures.pop(key, None)


def authenticate(db, throttle: LoginThrottle, customer_id: str, password: str) -> User:
    if throttle.blocked(customer_id):
        logger.warning("login throttled", extra={"customer_id": customer_id})
        raise HTTPException(429, "Too many failed attempts. Try again later.")
    row = db.get_customer(customer_id)
    valid = verify_password(password, row["password_hash"] if row else _DUMMY_HASH) and row is not None
    if not valid:
        throttle.record_failure(customer_id)
        logger.warning("login failed", extra={"customer_id": customer_id})
        raise HTTPException(401, "Invalid credentials.")
    throttle.reset(customer_id)
    logger.info("login ok", extra={"customer_id": customer_id})
    return User(customer_id=row["customer_id"], role=row["role"], name=row["name"])


def create_token(settings: Settings, user: User, now: float | None = None) -> str:
    now = now if now is not None else time.time()
    claims = {"sub": user.customer_id, "role": user.role, "name": user.name, "iat": now,
              "exp": now + settings.jwt_ttl_minutes * 60}
    return jwt.encode(claims, settings.jwt_secret.get_secret_value(), algorithm="HS256")


def decode_token(settings: Settings, token: str) -> User:
    try:
        claims = jwt.decode(token, settings.jwt_secret.get_secret_value(), algorithms=["HS256"],
                            options={"require": ["exp", "sub", "role"]})
    except jwt.ExpiredSignatureError:
        raise HTTPException(401, "Session expired. Please sign in again.") from None
    except jwt.InvalidTokenError:
        raise HTTPException(401, "Invalid token.") from None
    return User(customer_id=claims["sub"], role=claims["role"], name=claims.get("name", ""))


def get_current_user(request: Request, creds: HTTPAuthorizationCredentials | None = Depends(_bearer)) -> User:
    if creds is None:
        raise HTTPException(401, "Authentication required.")
    return decode_token(request.app.state.settings, creds.credentials)


def require_role(*roles: str):
    def dependency(user: User = Depends(get_current_user)) -> User:
        if user.role not in roles:
            logger.warning("forbidden", extra={"customer_id": user.customer_id, "role": user.role, "needed": roles})
            raise HTTPException(403, "You do not have permission to do that.")
        return user

    return dependency
