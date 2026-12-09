"""The support agent: a bounded NVIDIA NIM function-calling loop around tools.py.

Reliability rules: LLM calls retry with backoff; the loop is capped; repeated tool failures, LLM outages
and step-limit hits all end in a human hand-off instead of a made-up answer.
"""
import logging
import json
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx

from backend.auth import User
from backend.database import Database
from backend.knowledge import KnowledgeBase
from backend.logging_config import conversation_id_var
from backend.prompts import ESCALATED_REPLY, LLM_UNAVAILABLE_MESSAGE, STEP_LIMIT_MESSAGE, SYSTEM_PROMPT
from backend.tools import ToolContext, build_handoff_summary, execute_tool, tool_schemas
from config import Settings

logger = logging.getLogger("helix.agent")


# ---- provider-neutral conversation types -------------------------------------------------------

@dataclass
class ToolCall:
    name: str
    args: dict[str, Any]
    id: str | None = None


@dataclass
class UserTurn:
    text: str


@dataclass
class ModelTurn:
    text: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)


@dataclass
class ToolTurn:
    name: str
    result: dict[str, Any]
    call_id: str | None = None


Turn = UserTurn | ModelTurn | ToolTurn


class LLMError(Exception):
    pass


class LLM(Protocol):
    def generate(self, system: str, turns: list[Turn], tools: list[dict[str, Any]]) -> ModelTurn: ...


class NvidiaClient:
    """NVIDIA NIM chat-completions client with server-executed function calls."""

    RETRYABLE = {429, 500, 502, 503, 504}

    def __init__(self, settings: Settings, http_client: httpx.Client | None = None):
        self._s = settings
        self._http_client = http_client or httpx.Client(timeout=settings.llm_timeout_s)

    @staticmethod
    def _to_messages(system: str, turns: list[Turn]) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = [{"role": "system", "content": system}]
        pending_calls: list[tuple[str, str]] = []
        for index, turn in enumerate(turns):
            if isinstance(turn, UserTurn):
                messages.append({"role": "user", "content": turn.text})
            elif isinstance(turn, ModelTurn):
                message: dict[str, Any] = {"role": "assistant", "content": turn.text}
                if turn.tool_calls:
                    calls = []
                    for call_index, call in enumerate(turn.tool_calls):
                        call_id = call.id or f"call_{index}_{call_index}"
                        pending_calls.append((call.name, call_id))
                        calls.append({
                            "id": call_id,
                            "type": "function",
                            "function": {"name": call.name, "arguments": json.dumps(call.args)},
                        })
                    message["tool_calls"] = calls
                messages.append(message)
            else:
                matching_index = next(
                    (i for i, (name, _) in enumerate(pending_calls) if name == turn.name),
                    None,
                )
                call_id = turn.call_id
                if matching_index is not None:
                    _, pending_id = pending_calls.pop(matching_index)
                    call_id = call_id or pending_id
                if not call_id:
                    raise LLMError("NVIDIA tool response is missing its call ID")
                messages.append({
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": json.dumps(turn.result),
                })
        return messages

    def generate(self, system: str, turns: list[Turn], tools: list[dict[str, Any]]) -> ModelTurn:
        if not self._s.nvidia_api_key:
            raise LLMError("NVIDIA is not configured (set NVIDIA_API_KEY).")

        payload: dict[str, Any] = {
            "model": self._s.nvidia_model,
            "messages": self._to_messages(system, turns),
        }
        if tools:
            payload["tools"] = [
                {"type": "function", "function": {
                    "name": tool["name"],
                    "description": tool["description"],
                    "parameters": tool["parameters"],
                }}
                for tool in tools
            ]
            payload["tool_choice"] = "auto"

        headers = {
            "Authorization": f"Bearer {self._s.nvidia_api_key.get_secret_value()}",
            "Content-Type": "application/json",
        }
        last: Exception | None = None
        for attempt in range(self._s.llm_max_retries + 1):
            try:
                response = self._http_client.post(
                    f"{self._s.nvidia_base_url.rstrip('/')}/chat/completions",
                    headers=headers,
                    json=payload,
                )
                if response.status_code >= 400:
                    if response.status_code not in self.RETRYABLE:
                        raise LLMError(f"NVIDIA API error {response.status_code}")
                    last = httpx.HTTPStatusError(
                        f"NVIDIA API error {response.status_code}",
                        request=response.request,
                        response=response,
                    )
                    logger.warning("NVIDIA call failed", extra={
                        "attempt": attempt + 1,
                        "status_code": response.status_code,
                    })
                else:
                    data = response.json()
                    choices = data.get("choices") or []
                    if not choices or not isinstance(choices[0].get("message"), dict):
                        raise LLMError("NVIDIA returned no message")
                    message = choices[0]["message"]
                    text = message.get("content")
                    calls = []
                    for call in message.get("tool_calls") or []:
                        function = call.get("function") or {}
                        try:
                            args = json.loads(function.get("arguments") or "{}")
                        except (TypeError, json.JSONDecodeError) as exc:
                            raise LLMError("NVIDIA returned invalid tool arguments") from exc
                        if not isinstance(args, dict):
                            raise LLMError("NVIDIA returned invalid tool arguments")
                        calls.append(ToolCall(function.get("name", ""), args, call.get("id")))
                    if not text and not calls:
                        last = LLMError("NVIDIA returned an empty response")
                        logger.warning("NVIDIA returned an empty response", extra={
                            "attempt": attempt + 1,
                            "finish_reason": choices[0].get("finish_reason"),
                        })
                    else:
                        return ModelTurn(text=text or None, tool_calls=calls)
            except LLMError:
                raise
            except httpx.HTTPError as exc:
                last = exc
                logger.warning("NVIDIA call failed", extra={
                    "attempt": attempt + 1,
                    "error": type(exc).__name__,
                })
            except (ValueError, KeyError, TypeError) as exc:
                raise LLMError("NVIDIA returned an invalid response") from exc

            if attempt < self._s.llm_max_retries:
                time.sleep(self._s.llm_retry_backoff_s * 2**attempt)
        raise LLMError(f"NVIDIA unavailable after {self._s.llm_max_retries + 1} attempts") from last


# ---- the agent ---------------------------------------------------------------------------------

@dataclass
class AgentResult:
    conversation_id: str
    reply: str
    outcome: str  # "answered" | "escalated"
    tool_calls: list[dict[str, Any]]
    latency_ms: float
    error: str | None = None


class ConversationAccessError(Exception):
    pass


class SupportAgent:
    def __init__(self, llm: LLM, db: Database, kb: KnowledgeBase, settings: Settings):
        self.llm, self.db, self.kb, self.s = llm, db, kb, settings

    def handle(self, user: User, message: str, conversation_id: str | None = None) -> AgentResult:
        started = time.perf_counter()
        if conversation_id:
            conv = self.db.get_conversation(conversation_id)
            if conv is None or conv["customer_id"] != user.customer_id:
                raise ConversationAccessError(conversation_id)  # same answer for missing and not-yours
        else:
            conversation_id = self.db.create_conversation(user.customer_id)
        conversation_id_var.set(conversation_id)
        ctx = ToolContext(user=user, conversation_id=conversation_id, db=self.db, kb=self.kb)

        history = self.db.get_messages(conversation_id, limit=self.s.history_messages)
        already_escalated = self.db.get_escalation(conversation_id) is not None
        self.db.add_message(conversation_id, "user", message)

        error: str | None = None
        calls_made: list[dict[str, Any]] = []
        if already_escalated:
            reply = ESCALATED_REPLY
        else:
            turns: list[Turn] = [UserTurn(m["content"]) if m["role"] == "user" else ModelTurn(text=m["content"])
                                 for m in history] + [UserTurn(message)]
            reply, error = self._run_loop(ctx, turns, calls_made)

        self.db.add_message(conversation_id, "assistant", reply)
        outcome = "escalated" if self.db.get_escalation(conversation_id) else "answered"
        latency_ms = round((time.perf_counter() - started) * 1000, 1)
        self.db.finish_conversation(conversation_id, outcome, latency_ms, error)
        logger.info("conversation turn", extra={"outcome": outcome, "latency_ms": latency_ms,
                                                "tools": [c["tool"] for c in calls_made], "error": error})
        return AgentResult(conversation_id, reply, outcome, calls_made, latency_ms, error)

    def _escalate(self, ctx: ToolContext, reason: str) -> None:
        self.db.create_escalation(ctx.conversation_id, ctx.user.customer_id, reason, build_handoff_summary(ctx, reason))

    def _run_loop(self, ctx: ToolContext, turns: list[Turn], calls_made: list[dict[str, Any]]) -> tuple[str, str | None]:
        tool_errors = 0
        schemas = tool_schemas()
        for _ in range(self.s.max_agent_steps):
            try:
                turn = self.llm.generate(SYSTEM_PROMPT, turns, schemas)
            except LLMError as exc:
                logger.error("llm failure, escalating", extra={"error": str(exc)})
                self._escalate(ctx, f"Assistant unavailable: {exc}")
                return LLM_UNAVAILABLE_MESSAGE, str(exc)
            turns.append(turn)
            if not turn.tool_calls:
                if turn.text:
                    return turn.text, None
                self._escalate(ctx, "Assistant returned an empty response")
                return LLM_UNAVAILABLE_MESSAGE, "empty model response"
            for call in turn.tool_calls:
                result = execute_tool(ctx, call.name, call.args)
                calls_made.append({"tool": call.name, "ok": result["ok"]})
                tool_errors += not result["ok"]
                turns.append(ToolTurn(call.name, result, call.id))
            if tool_errors >= self.s.max_tool_errors:
                self._escalate(ctx, f"{tool_errors} tool calls failed in one turn")
                return STEP_LIMIT_MESSAGE, "repeated tool failures"
        self._escalate(ctx, "Agent step limit reached without a final answer")
        return STEP_LIMIT_MESSAGE, "step limit reached"
