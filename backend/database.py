"""Persistence for customer data and for everything we need to audit: conversations, messages,
tool calls and escalations. SQLite by default, PostgreSQL via HELIX_DATABASE_URL (portable SQL only)."""
import json
import uuid
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

from sqlalchemy import create_engine, text
from sqlalchemy.pool import StaticPool

SCHEMA = [
    """CREATE TABLE IF NOT EXISTS customers (
        customer_id TEXT PRIMARY KEY, name TEXT NOT NULL, email TEXT NOT NULL, password_hash TEXT NOT NULL,
        role TEXT NOT NULL, tier TEXT, account_type TEXT, balance_cents INTEGER, currency TEXT)""",
    """CREATE TABLE IF NOT EXISTS cards (
        card_id TEXT PRIMARY KEY, customer_id TEXT NOT NULL, last4 TEXT NOT NULL, card_type TEXT, status TEXT)""",
    """CREATE TABLE IF NOT EXISTS transactions (
        txn_id TEXT PRIMARY KEY, customer_id TEXT NOT NULL, merchant TEXT, amount_cents INTEGER NOT NULL,
        currency TEXT, status TEXT NOT NULL, occurred_at TEXT NOT NULL, note TEXT)""",
    """CREATE TABLE IF NOT EXISTS conversations (
        id TEXT PRIMARY KEY, customer_id TEXT NOT NULL, started_at TEXT NOT NULL, outcome TEXT,
        latency_ms REAL, error TEXT)""",
    """CREATE TABLE IF NOT EXISTS messages (
        id TEXT PRIMARY KEY, conversation_id TEXT NOT NULL, role TEXT NOT NULL, content TEXT NOT NULL,
        created_at TEXT NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS tool_calls (
        id TEXT PRIMARY KEY, conversation_id TEXT, customer_id TEXT, tool TEXT NOT NULL, arguments TEXT,
        ok INTEGER NOT NULL, error_code TEXT, latency_ms REAL, created_at TEXT NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS escalations (
        id TEXT PRIMARY KEY, conversation_id TEXT NOT NULL, customer_id TEXT NOT NULL, reason TEXT NOT NULL,
        summary TEXT NOT NULL, status TEXT NOT NULL, created_at TEXT NOT NULL)""",
]


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _uid(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:12]}"


def cents(amount: str) -> int:
    return int(Decimal(amount) * 100)


def fmt_cents(value: int) -> str:
    return f"{Decimal(value) / 100:.2f}"


def _percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return round(ordered[min(len(ordered) - 1, int(p * len(ordered)))], 1)


class Database:
    def __init__(self, url: str):
        kwargs: dict[str, Any] = {}
        if url.startswith("sqlite"):
            kwargs["connect_args"] = {"check_same_thread": False}
            if ":memory:" in url or url in ("sqlite://", "sqlite:///"):
                kwargs["poolclass"] = StaticPool  # one shared in-memory DB across threads
        self.engine = create_engine(url, pool_pre_ping=True, **kwargs)

    def init(self) -> None:
        with self.engine.begin() as conn:
            for ddl in SCHEMA:
                conn.execute(text(ddl))

    def check(self) -> None:
        with self.engine.connect() as conn:
            conn.execute(text("SELECT 1"))

    def _all(self, sql: str, **params: Any) -> list[dict[str, Any]]:
        with self.engine.connect() as conn:
            return [dict(r._mapping) for r in conn.execute(text(sql), params)]

    def _one(self, sql: str, **params: Any) -> dict[str, Any] | None:
        rows = self._all(sql, **params)
        return rows[0] if rows else None

    def _exec(self, sql: str, **params: Any) -> None:
        with self.engine.begin() as conn:
            conn.execute(text(sql), params)

    # ---- seed ---------------------------------------------------------------------------------

    def seed(self, path: str, hash_password) -> None:
        if self._one("SELECT customer_id FROM customers LIMIT 1"):
            return
        data = json.loads(Path(path).read_text())
        now = datetime.now(UTC)
        with self.engine.begin() as conn:
            for c in data["customers"]:
                acct = c.get("account", {})
                conn.execute(text(
                    "INSERT INTO customers VALUES (:id,:name,:email,:pw,:role,:tier,:atype,:bal,:cur)"),
                    dict(id=c["customer_id"], name=c["name"], email=c["email"], pw=hash_password(c["password"]),
                         role=c["role"], tier=c.get("tier"), atype=acct.get("type"),
                         bal=cents(acct["balance"]) if acct else None, cur=acct.get("currency")))
                for card in c.get("cards", []):
                    conn.execute(text("INSERT INTO cards VALUES (:id,:cid,:l4,:t,:s)"),
                                 dict(id=card["card_id"], cid=c["customer_id"], l4=card["last4"],
                                      t=card["type"], s=card["status"]))
                for t in c.get("transactions", []):
                    conn.execute(text("INSERT INTO transactions VALUES (:id,:cid,:m,:a,:cur,:s,:at,:n)"),
                                 dict(id=t["id"], cid=c["customer_id"], m=t["merchant"], a=cents(t["amount"]),
                                      cur=acct.get("currency", "USD"), s=t["status"],
                                      at=(now - timedelta(days=t["days_ago"])).isoformat(), n=t.get("note")))

    # ---- customer data ------------------------------------------------------------------------

    def get_customer(self, customer_id: str) -> dict[str, Any] | None:
        return self._one("SELECT * FROM customers WHERE customer_id=:c", c=customer_id)

    def get_cards(self, customer_id: str) -> list[dict[str, Any]]:
        return self._all("SELECT card_id, last4, card_type, status FROM cards WHERE customer_id=:c", c=customer_id)

    def list_transactions(self, customer_id: str, limit: int, status: str | None, merchant: str | None):
        sql, params = "SELECT * FROM transactions WHERE customer_id=:c", {"c": customer_id, "n": limit}
        if status:
            sql, params["s"] = sql + " AND status=:s", status
        if merchant:
            sql, params["m"] = sql + " AND LOWER(merchant) LIKE :m", f"%{merchant.lower()}%"
        return self._all(sql + " ORDER BY occurred_at DESC LIMIT :n", **params)

    def get_transaction(self, txn_id: str) -> dict[str, Any] | None:
        """Unscoped by design: the caller (tools.py) owns the authorization decision and audit."""
        return self._one("SELECT * FROM transactions WHERE txn_id=:t", t=txn_id)

    # ---- conversations ------------------------------------------------------------------------

    def create_conversation(self, customer_id: str) -> str:
        cid = _uid("CONV")
        self._exec("INSERT INTO conversations (id, customer_id, started_at) VALUES (:i,:c,:t)",
                   i=cid, c=customer_id, t=_now())
        return cid

    def get_conversation(self, conversation_id: str) -> dict[str, Any] | None:
        return self._one("SELECT * FROM conversations WHERE id=:i", i=conversation_id)

    def finish_conversation(self, conversation_id: str, outcome: str, latency_ms: float, error: str | None) -> None:
        self._exec("UPDATE conversations SET outcome=:o, latency_ms=:l, error=:e WHERE id=:i",
                   o=outcome, l=latency_ms, e=error, i=conversation_id)

    def add_message(self, conversation_id: str, role: str, content: str) -> None:
        self._exec("INSERT INTO messages VALUES (:i,:c,:r,:t,:ts)",
                   i=_uid("MSG"), c=conversation_id, r=role, t=content, ts=_now())

    def get_messages(self, conversation_id: str, limit: int | None = None) -> list[dict[str, Any]]:
        rows = self._all("SELECT role, content, created_at FROM messages WHERE conversation_id=:c "
                         "ORDER BY created_at DESC, id DESC", c=conversation_id)
        rows = rows[:limit] if limit else rows
        return list(reversed(rows))

    # ---- audit: tool calls and escalations ------------------------------------------------------

    def log_tool_call(self, *, conversation_id: str, customer_id: str, tool: str, arguments: dict[str, Any],
                      ok: bool, error_code: str | None, latency_ms: float) -> None:
        self._exec("INSERT INTO tool_calls VALUES (:i,:c,:cu,:t,:a,:ok,:e,:l,:ts)",
                   i=_uid("TC"), c=conversation_id, cu=customer_id, t=tool, a=json.dumps(arguments, default=str),
                   ok=int(ok), e=error_code, l=round(latency_ms, 2), ts=_now())

    def get_tool_calls(self, conversation_id: str) -> list[dict[str, Any]]:
        return self._all("SELECT tool, arguments, ok, error_code, latency_ms, created_at FROM tool_calls "
                         "WHERE conversation_id=:c ORDER BY created_at, id", c=conversation_id)

    def get_escalation(self, conversation_id: str) -> dict[str, Any] | None:
        return self._one("SELECT * FROM escalations WHERE conversation_id=:c", c=conversation_id)

    def create_escalation(self, conversation_id: str, customer_id: str, reason: str, summary: str) -> dict[str, Any]:
        if existing := self.get_escalation(conversation_id):
            return existing
        esc_id = _uid("ESC")
        self._exec("INSERT INTO escalations VALUES (:i,:c,:cu,:r,:s,'queued',:t)",
                   i=esc_id, c=conversation_id, cu=customer_id, r=reason, s=summary, t=_now())
        return self._one("SELECT * FROM escalations WHERE id=:i", i=esc_id)  # type: ignore[return-value]

    def list_escalations(self, status: str | None = None) -> list[dict[str, Any]]:
        if status:
            return self._all("SELECT * FROM escalations WHERE status=:s ORDER BY created_at DESC", s=status)
        return self._all("SELECT * FROM escalations ORDER BY created_at DESC")

    # ---- metrics (computed from what was actually logged) -----------------------------------------

    def metrics(self) -> dict[str, Any]:
        outcomes = {r["outcome"] or "in_progress": r["n"] for r in
                    self._all("SELECT outcome, COUNT(*) AS n FROM conversations GROUP BY outcome")}
        total = sum(outcomes.values())
        tools = self._all("SELECT tool, COUNT(*) AS calls, SUM(CASE WHEN ok=0 THEN 1 ELSE 0 END) AS failures "
                          "FROM tool_calls GROUP BY tool ORDER BY tool")
        calls = sum(t["calls"] for t in tools)
        failures = sum(t["failures"] or 0 for t in tools)
        latencies = [r["latency_ms"] for r in
                     self._all("SELECT latency_ms FROM conversations WHERE latency_ms IS NOT NULL")]
        return {
            "conversations": {"total": total, "by_outcome": outcomes,
                              "escalation_rate": round(outcomes.get("escalated", 0) / total, 3) if total else None},
            "tool_calls": {"total": calls, "failures": failures,
                           "failure_rate": round(failures / calls, 3) if calls else None,
                           "by_tool": [{**t, "failures": t["failures"] or 0} for t in tools]},
            "latency_ms": {"p50": _percentile(latencies, 0.5), "p95": _percentile(latencies, 0.95)},
        }
