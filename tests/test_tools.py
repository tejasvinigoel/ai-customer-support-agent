import json

from backend.tools import execute_tool
from backend.auth import User


def audit(db, ctx):
    return db.get_tool_calls(ctx.conversation_id)


def test_account_info_is_scoped_to_the_signed_in_customer(ctx):
    r = execute_tool(ctx, "get_account_info", {})
    assert r["ok"] and r["data"]["account"]["balance"] == "2450.75"
    assert {c["last4"] for c in r["data"]["cards"]} == {"4242", "1881"}


def test_list_transactions_filters(ctx):
    r = execute_tool(ctx, "list_transactions", {"status": "pending"})
    assert [t["transaction_id"] for t in r["data"]["transactions"]] == ["TXN-12346"]
    r = execute_tool(ctx, "list_transactions", {"merchant": "acme", "limit": 1})
    assert r["data"]["count"] == 1


def test_get_transaction_own(ctx):
    r = execute_tool(ctx, "get_transaction", {"transaction_id": "TXN-12347"})
    assert r["data"]["status"] == "failed" and "No money was taken" in r["data"]["note"]


def test_other_customers_transaction_looks_missing_but_is_audited(ctx, db):
    r = execute_tool(ctx, "get_transaction", {"transaction_id": "TXN-22001"})
    missing = execute_tool(ctx, "get_transaction", {"transaction_id": "TXN-99999"})
    assert r["ok"] is False and r["error"] == missing["error"]  # indistinguishable to the model
    assert [c["error_code"] for c in audit(db, ctx)] == ["forbidden_resource", "not_found"]


def test_model_supplied_customer_id_is_rejected_not_ignored(ctx, db):
    r = execute_tool(ctx, "get_transaction", {"transaction_id": "TXN-22001", "customer_id": "CUST-002"})
    assert not r["ok"] and r["error"]["code"] == "invalid_arguments"
    r = execute_tool(ctx, "list_transactions", {"customer_id": "CUST-002"})
    assert not r["ok"] and r["error"]["code"] == "invalid_arguments"


def test_invalid_arguments(ctx):
    for bad in ["12345", "TXN-1", "TXN-12345'; DROP TABLE transactions;--"]:
        assert execute_tool(ctx, "get_transaction", {"transaction_id": bad})["error"]["code"] == "invalid_arguments"
    assert execute_tool(ctx, "list_transactions", {"limit": 500})["error"]["code"] == "invalid_arguments"


def test_unknown_tool(ctx):
    assert execute_tool(ctx, "transfer_money", {"to": "x"})["error"]["code"] == "unknown_tool"


def test_staff_cannot_use_customer_tools(ctx):
    ctx.user = User("AGENT-001", "agent")
    assert execute_tool(ctx, "get_account_info", {})["error"]["code"] == "forbidden"


def test_crash_is_contained_and_not_leaked(ctx, db, monkeypatch):
    def boom(*_):
        raise RuntimeError("connection string postgres://user:s3cret@db")

    monkeypatch.setattr(db, "get_customer", boom)
    r = execute_tool(ctx, "get_account_info", {})
    assert r == {"ok": False, "error": {"code": "internal_error", "message": "The system could not complete this."}}
    assert audit(db, ctx)[-1]["error_code"] == "internal_error"


def test_every_call_is_audited(ctx, db):
    execute_tool(ctx, "get_account_info", {})
    execute_tool(ctx, "get_transaction", {"transaction_id": "bad"})
    rows = audit(db, ctx)
    assert [(r["ok"], r["error_code"]) for r in rows] == [(1, None), (0, "invalid_arguments")]
    assert json.loads(rows[1]["arguments"]) == {"transaction_id": "bad"}


def test_knowledge_search_tool(ctx):
    r = execute_tool(ctx, "search_knowledge_base", {"query": "I was charged twice for the same purchase"})
    assert r["data"]["results"][0]["title"] == "Duplicate charges and pending authorizations"
    nothing = execute_tool(ctx, "search_knowledge_base", {"query": "zxqv blorp"})
    assert nothing["data"]["results"] == []


def test_escalation_builds_a_handoff_package_once(ctx, db):
    db.add_message(ctx.conversation_id, "user", "I want to block my card")
    execute_tool(ctx, "get_account_info", {})
    first = execute_tool(ctx, "escalate_to_human", {"reason": "Customer wants a card blocked"})
    second = execute_tool(ctx, "escalate_to_human", {"reason": "Customer wants a card blocked"})
    assert first["data"]["escalation_id"] == second["data"]["escalation_id"]
    summary = db.get_escalation(ctx.conversation_id)["summary"]
    assert "Asha Verma" in summary and "I want to block my card" in summary and "get_account_info" in summary
