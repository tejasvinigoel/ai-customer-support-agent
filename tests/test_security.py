import logging

import jwt
import pytest
from pydantic import ValidationError

from backend.auth import User, create_token, decode_token
from backend.logging_config import JsonFormatter, mask_pii
from config import Settings
from tests.conftest import say

PASSWORD = "demo-pass"


def login(client, cid="CUST-001", password=PASSWORD):
    return client.post("/auth/login", json={"customer_id": cid, "password": password})


def bearer(client, cid="CUST-001"):
    return {"Authorization": f"Bearer {login(client, cid).json()['access_token']}"}


def test_chat_requires_authentication(make_client):
    client, llm = make_client()
    assert client.post("/chat", json={"message": "hi"}).status_code == 401
    assert client.post("/chat", json={"message": "hi"}, headers={"Authorization": "Bearer junk"}).status_code == 401
    assert llm.seen == []


def test_login_success_and_failure(make_client):
    client, _ = make_client()
    assert login(client).status_code == 200
    assert login(client, password="wrong").status_code == 401
    assert login(client, cid="CUST-404").status_code == 401


def test_login_is_throttled_after_repeated_failures(make_client):
    client, _ = make_client()
    codes = [login(client, password="wrong").status_code for _ in range(7)]
    assert codes == [401] * 5 + [429] * 2
    assert login(client).status_code == 429  # even the right password is refused while throttled
    assert login(client, "CUST-002").status_code == 200  # other customers are unaffected


def test_expired_and_tampered_tokens_rejected(settings):
    user = User("CUST-001", "customer")
    expired = create_token(settings, user, now=1_000_000)
    with pytest.raises(Exception) as e:
        decode_token(settings, expired)
    assert e.value.status_code == 401 and "expired" in e.value.detail
    good = create_token(settings, user)
    with pytest.raises(Exception) as e:
        decode_token(settings, good[:-3] + "abc")
    assert e.value.status_code == 401


def test_token_signed_with_another_key_or_alg_none_rejected(settings):
    for token in (jwt.encode({"sub": "AGENT-001", "role": "agent", "exp": 9_999_999_999}, "k" * 40, algorithm="HS256"),
                  jwt.encode({"sub": "AGENT-001", "role": "agent", "exp": 9_999_999_999}, key=None, algorithm="none")):
        with pytest.raises(Exception) as e:
            decode_token(settings, token)
        assert e.value.status_code == 401


def test_role_cannot_be_escalated_by_a_customer(make_client):
    client, _ = make_client()
    h = bearer(client)
    assert client.get("/escalations", headers=h).status_code == 403
    assert client.get("/metrics", headers=h).status_code == 403


def test_agents_can_read_escalations_but_not_chat(make_client):
    client, _ = make_client()
    h = bearer(client, "AGENT-001")
    assert client.get("/escalations", headers=h).status_code == 200
    assert client.get("/metrics", headers=h).status_code == 200
    assert client.post("/chat", json={"message": "hi"}, headers=h).status_code == 403


def test_customers_cannot_read_each_others_conversations(make_client):
    client, _ = make_client(say("hello"))
    conv = client.post("/chat", json={"message": "hi"}, headers=bearer(client)).json()["conversation_id"]
    assert client.get(f"/conversations/{conv}", headers=bearer(client)).status_code == 200
    assert client.get(f"/conversations/{conv}", headers=bearer(client, "CUST-002")).status_code == 404
    assert client.get(f"/conversations/{conv}", headers=bearer(client, "AGENT-001")).status_code == 200
    assert client.post("/chat", json={"message": "hi", "conversation_id": conv},
                       headers=bearer(client, "CUST-002")).status_code == 404


def test_chat_input_limits(make_client):
    client, _ = make_client()
    h = bearer(client)
    assert client.post("/chat", json={"message": ""}, headers=h).status_code == 422
    assert client.post("/chat", json={"message": "x" * 2001}, headers=h).status_code == 422


def test_chat_degrades_to_human_handoff_without_nvidia_credentials(settings):
    from fastapi.testclient import TestClient

    from app import create_app

    settings.nvidia_api_key = None
    client = TestClient(create_app(settings))
    r = client.post("/chat", json={"message": "hi"}, headers=bearer(client)).json()
    assert r["outcome"] == "escalated"


def test_metrics_reflect_what_happened(make_client):
    from backend.agent import LLMError
    from tests.conftest import call

    client, _ = make_client(call("get_transaction", transaction_id="TXN-12347"), say("It failed."),
                            call("get_transaction", transaction_id="TXN-22001"), say("Not found."), LLMError("down"))
    h = bearer(client)
    for msg in ["what about TXN-12347", "and TXN-22001", "anything"]:
        client.post("/chat", json={"message": msg}, headers=h)
    m = client.get("/metrics", headers=bearer(client, "AGENT-001")).json()
    assert m["conversations"]["total"] == 3 and m["conversations"]["by_outcome"] == {"answered": 2, "escalated": 1}
    assert m["tool_calls"]["total"] == 2 and m["tool_calls"]["failures"] == 1 and m["tool_calls"]["failure_rate"] == 0.5


def test_production_requires_real_jwt_secret():
    with pytest.raises(ValidationError):
        Settings(_env_file=None, env="prod")


def test_logs_mask_pii_and_carry_correlation(caplog):
    assert mask_pii("card 4111 1111 1111 1111, mail asha.verma@example.com") == "card ****1111, mail a***@example.com"
    record = logging.LogRecord("t", logging.INFO, __file__, 1, "pay with 4111111111111111", None, None)
    line = JsonFormatter().format(record)
    assert "4111111111111111" not in line and "request_id" in line and "conversation_id" in line


def test_root_serves_the_chat_ui(make_client):
    client, _ = make_client()
    r = client.get("/")
    assert r.status_code == 200 and "text/html" in r.headers["content-type"] and "Beacon Support" in r.text


def test_health_checks_database(make_client):
    client, _ = make_client()
    assert client.get("/health").json() == {"status": "ok"}
