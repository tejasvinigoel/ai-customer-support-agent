import os

# Must be set before `app` is imported: app.py builds a default app at import time.
os.environ["HELIX_DATABASE_URL"] = "sqlite://"
os.environ["HELIX_ENV"] = "local"
os.environ["HELIX_GEMINI_API_KEY_FILE"] = ""  # tests must never pick up the real key file

import pytest
from fastapi.testclient import TestClient

from app import create_app
from backend.agent import LLMError, ModelTurn, SupportAgent, ToolCall
from backend.auth import User, hash_password
from backend.database import Database
from backend.knowledge import KnowledgeBase
from backend.tools import ToolContext
from config import Settings


class ScriptedLLM:
    """Stands in for Gemini: replays a fixed script and records what the agent sent it."""

    def __init__(self, *steps: ModelTurn | Exception):
        self.steps = list(steps)
        self.seen: list[list] = []

    def generate(self, system, turns, tools):
        self.seen.append(list(turns))
        step = self.steps.pop(0)
        if isinstance(step, Exception):
            raise step
        return step


def call(name: str, **args) -> ModelTurn:
    return ModelTurn(tool_calls=[ToolCall(name, args)])


def say(text: str) -> ModelTurn:
    return ModelTurn(text=text)


@pytest.fixture
def settings() -> Settings:
    return Settings(_env_file=None, database_url="sqlite://", llm_retry_backoff_s=0, jwt_secret="t" * 40)


@pytest.fixture
def db(settings) -> Database:
    database = Database(settings.database_url)
    database.init()
    database.seed(settings.seed_path, hash_password)
    return database


@pytest.fixture
def kb(settings) -> KnowledgeBase:
    return KnowledgeBase(settings.kb_path)


@pytest.fixture
def alice() -> User:
    return User("CUST-001", "customer", "Asha Verma")


@pytest.fixture
def ben() -> User:
    return User("CUST-002", "customer", "Ben Carter")


@pytest.fixture
def ctx(db, kb, alice) -> ToolContext:
    return ToolContext(user=alice, conversation_id=db.create_conversation(alice.customer_id), db=db, kb=kb)


@pytest.fixture
def make_agent(db, kb, settings):
    def _make(*steps) -> tuple[SupportAgent, ScriptedLLM]:
        llm = ScriptedLLM(*steps)
        return SupportAgent(llm, db, kb, settings), llm

    return _make


@pytest.fixture
def make_client(settings):
    def _make(*steps) -> tuple[TestClient, ScriptedLLM]:
        llm = ScriptedLLM(*steps)
        return TestClient(create_app(settings, llm)), llm

    return _make
