"""Tools the model may call. Every call goes through execute_tool(), which is the security boundary:

- the customer identity comes from the authenticated User, never from model-supplied arguments
  (argument models forbid extra fields, so a model-supplied `customer_id` is rejected);
- ownership is checked per resource; someone else's record looks exactly like a missing one;
- every call is validated, never raises, and is written to the audit log (tool, args, ok, error, latency).
"""
import logging
import time
from dataclasses import dataclass
from typing import Any, Callable, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from backend.auth import User
from backend.database import Database, fmt_cents
from backend.knowledge import KnowledgeBase

logger = logging.getLogger("helix.tools")


class ToolError(Exception):
    """Expected failure. `code`/`message` go back to the model; `audit_code` (if set) is what we log."""

    def __init__(self, code: str, message: str, audit_code: str | None = None):
        super().__init__(message)
        self.code, self.message, self.audit_code = code, message, audit_code or code


@dataclass
class ToolContext:
    user: User
    conversation_id: str
    db: Database
    kb: KnowledgeBase


class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid")


class NoArgs(_Args):
    pass


class ListTransactionsArgs(_Args):
    limit: int = Field(5, ge=1, le=20, description="How many recent transactions to return")
    status: Literal["settled", "pending", "failed", "refund_pending", "refunded"] | None = None
    merchant: str | None = Field(None, max_length=50, description="Filter by merchant name (partial match)")


class GetTransactionArgs(_Args):
    transaction_id: str = Field(pattern=r"^TXN-\d{3,12}$", description="Transaction reference, e.g. TXN-12345")


class SearchKnowledgeArgs(_Args):
    query: str = Field(min_length=2, max_length=300, description="What to look up in the policy knowledge base")


class EscalateArgs(_Args):
    reason: str = Field(min_length=5, max_length=300, description="Short factual reason for the hand-off")


def _txn_view(row: dict[str, Any]) -> dict[str, Any]:
    return {"transaction_id": row["txn_id"], "merchant": row["merchant"], "amount": fmt_cents(row["amount_cents"]),
            "currency": row["currency"], "status": row["status"], "date": row["occurred_at"][:10], "note": row["note"]}


def get_account_info(ctx: ToolContext, _: NoArgs) -> dict[str, Any]:
    c = ctx.db.get_customer(ctx.user.customer_id)
    if c is None:
        raise ToolError("not_found", "Customer record not found.")
    return {"name": c["name"], "tier": c["tier"],
            "account": {"type": c["account_type"], "balance": fmt_cents(c["balance_cents"]), "currency": c["currency"]},
            "cards": [{"card_id": k["card_id"], "last4": k["last4"], "type": k["card_type"], "status": k["status"]}
                      for k in ctx.db.get_cards(ctx.user.customer_id)]}


def list_transactions(ctx: ToolContext, a: ListTransactionsArgs) -> dict[str, Any]:
    rows = ctx.db.list_transactions(ctx.user.customer_id, a.limit, a.status, a.merchant)
    return {"count": len(rows), "transactions": [_txn_view(r) for r in rows]}


def get_transaction(ctx: ToolContext, a: GetTransactionArgs) -> dict[str, Any]:
    row = ctx.db.get_transaction(a.transaction_id)
    if row is None:
        raise ToolError("not_found", "No transaction found with that reference.")
    if row["customer_id"] != ctx.user.customer_id:
        # Same answer as a missing record (no enumeration), but the audit log records the real reason.
        raise ToolError("not_found", "No transaction found with that reference.", audit_code="forbidden_resource")
    return _txn_view(row)


def search_knowledge_base(ctx: ToolContext, a: SearchKnowledgeArgs) -> dict[str, Any]:
    results = ctx.kb.search(a.query)
    if not results:
        return {"results": [], "note": "No relevant article found."}
    return {"results": [{"title": r["title"], "text": r["text"]} for r in results]}


def build_handoff_summary(ctx: ToolContext, reason: str) -> str:
    """Everything a human needs to pick up the case without re-asking the customer."""
    c = ctx.db.get_customer(ctx.user.customer_id) or {}
    lines = [f"Customer: {c.get('name', '?')} ({ctx.user.customer_id}), tier {c.get('tier', '?')}",
             f"Escalation reason: {reason}", "", "Transcript:"]
    lines += [f"  {m['role']}: {m['content']}" for m in ctx.db.get_messages(ctx.conversation_id, limit=20)]
    calls = ctx.db.get_tool_calls(ctx.conversation_id)
    if calls:
        lines += ["", "Investigation (tool calls):"]
        lines += [f"  {t['tool']} {t['arguments']} -> {'ok' if t['ok'] else 'FAILED: ' + str(t['error_code'])}"
                  for t in calls]
    return "\n".join(lines)


def escalate_to_human(ctx: ToolContext, a: EscalateArgs) -> dict[str, Any]:
    esc = ctx.db.create_escalation(ctx.conversation_id, ctx.user.customer_id, a.reason,
                                   build_handoff_summary(ctx, a.reason))
    return {"escalation_id": esc["id"], "status": esc["status"]}


@dataclass(frozen=True)
class ToolSpec:
    description: str
    args: type[_Args]
    handler: Callable[[ToolContext, Any], dict[str, Any]]


REGISTRY: dict[str, ToolSpec] = {
    "get_account_info": ToolSpec("Get the signed-in customer's profile, account balance and cards.", NoArgs,
                                 get_account_info),
    "list_transactions": ToolSpec("List the customer's recent transactions, newest first. Optionally filter by "
                                  "status or merchant.", ListTransactionsArgs, list_transactions),
    "get_transaction": ToolSpec("Get details and settlement status of one transaction by its reference.",
                                GetTransactionArgs, get_transaction),
    "search_knowledge_base": ToolSpec("Search bank policies, fees, timelines and procedures.", SearchKnowledgeArgs,
                                      search_knowledge_base),
    "escalate_to_human": ToolSpec("Hand the conversation to a human agent with a summary.", EscalateArgs,
                                  escalate_to_human),
}


def tool_schemas() -> list[dict[str, Any]]:
    return [{"name": n, "description": s.description, "parameters": s.args.model_json_schema()}
            for n, s in REGISTRY.items()]


def execute_tool(ctx: ToolContext, name: str, raw_args: dict[str, Any] | None) -> dict[str, Any]:
    """Run one tool call. Always returns {"ok": ..., "data"|"error": ...}; never raises."""
    started = time.perf_counter()
    audit_code: str | None = None
    try:
        if ctx.user.role != "customer":
            raise ToolError("forbidden", "Only customers can use these tools.")
        spec = REGISTRY.get(name)
        if spec is None:
            raise ToolError("unknown_tool", f"There is no tool named {name!r}.")
        try:
            args = spec.args.model_validate(raw_args or {})
        except ValidationError as exc:
            problems = "; ".join(f"{'.'.join(map(str, e['loc'])) or 'arguments'}: {e['msg']}" for e in exc.errors())
            raise ToolError("invalid_arguments", problems) from exc
        result: dict[str, Any] = {"ok": True, "data": spec.handler(ctx, args)}
    except ToolError as exc:
        audit_code = exc.audit_code
        result = {"ok": False, "error": {"code": exc.code, "message": exc.message}}
    except Exception:  # a bug or a backend outage: log the details, tell the model only that it failed
        logger.exception("tool crashed", extra={"tool": name})
        audit_code = "internal_error"
        result = {"ok": False, "error": {"code": "internal_error", "message": "The system could not complete this."}}

    latency_ms = (time.perf_counter() - started) * 1000
    try:
        ctx.db.log_tool_call(conversation_id=ctx.conversation_id, customer_id=ctx.user.customer_id, tool=name,
                             arguments=raw_args or {}, ok=result["ok"], error_code=audit_code, latency_ms=latency_ms)
    except Exception:
        logger.exception("failed to write tool audit record")
    log = logger.info if result["ok"] else logger.warning
    log("tool call", extra={"tool": name, "ok": result["ok"], "error_code": audit_code,
                            "latency_ms": round(latency_ms, 1), "customer_id": ctx.user.customer_id})
    return result
