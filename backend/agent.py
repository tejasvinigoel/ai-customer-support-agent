"""The support agent: a bounded Gemini function-calling loop around the tools in tools.py.

Reliability rules: LLM calls retry with backoff; the loop is capped; repeated tool failures, LLM outages
and step-limit hits all end in a human hand-off instead of a made-up answer.
"""
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

from google import genai
from google.genai import errors, types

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


@dataclass
class UserTurn:
    text: str


@dataclass
class ModelTurn:
    text: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    raw: Any = None  # provider payload replayed verbatim (keeps Gemini thought signatures intact)


@dataclass
class ToolTurn:
    name: str
    result: dict[str, Any]


Turn = UserTurn | ModelTurn | ToolTurn


class LLMError(Exception):
    pass


class LLM(Protocol):
    def generate(self, system: str, turns: list[Turn], tools: list[dict[str, Any]]) -> ModelTurn: ...


class GeminiClient:
    """Gemini via the google-genai SDK (Developer API key, or Vertex AI with the service account on GCP)."""

    RETRYABLE = {429, 500, 502, 503, 504}

    def __init__(self, settings: Settings, http_client: Any = None):
        self._s = settings
        self._http_client = http_client  # test seam: lets tests capture the exact wire requests
        self._client: genai.Client | None = None

    def _get_client(self) -> genai.Client:
        if self._client is None:
            http = types.HttpOptions(timeout=int(self._s.llm_timeout_s * 1000), httpx_client=self._http_client)
            if self._s.gemini_use_vertex:
                self._client = genai.Client(vertexai=True, project=self._s.gcp_project,
                                            location=self._s.gcp_location, http_options=http)
            elif self._s.gemini_api_key:
                self._client = genai.Client(api_key=self._s.gemini_api_key.get_secret_value(), http_options=http)
            else:
                raise LLMError("Gemini is not configured (set HELIX_GEMINI_API_KEY or HELIX_GEMINI_USE_VERTEX).")
        return self._client

    @staticmethod
    def _to_contents(turns: list[Turn]) -> list[types.Content]:
        contents: list[types.Content] = []
        for turn in turns:
            if isinstance(turn, UserTurn):
                contents.append(types.Content(role="user", parts=[types.Part.from_text(text=turn.text)]))
            elif isinstance(turn, ModelTurn):
                if turn.raw is not None:
                    contents.append(turn.raw)
                else:
                    parts = [types.Part.from_text(text=turn.text)] if turn.text else []
                    parts += [types.Part.from_function_call(name=c.name, args=c.args) for c in turn.tool_calls]
                    contents.append(types.Content(role="model", parts=parts))
            else:  # tool results: all responses to one model turn go into a single user content
                part = types.Part.from_function_response(name=turn.name, response=turn.result)
                if contents and contents[-1].role == "user" and contents[-1].parts and \
                        contents[-1].parts[0].function_response is not None:
                    contents[-1].parts.append(part)
                else:
                    contents.append(types.Content(role="user", parts=[part]))
        return contents

    def generate(self, system: str, turns: list[Turn], tools: list[dict[str, Any]]) -> ModelTurn:
        client = self._get_client()
        config = types.GenerateContentConfig(
            system_instruction=system,
            tools=[types.Tool(function_declarations=[
                types.FunctionDeclaration(name=t["name"], description=t["description"],
                                          parameters_json_schema=t["parameters"]) for t in tools])],
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),  # we run the tools
        )
        contents = self._to_contents(turns)
        last: Exception | None = None
        for attempt in range(self._s.llm_max_retries + 1):
            try:
                resp = client.models.generate_content(model=self._s.gemini_model, contents=contents, config=config)
                break
            except errors.APIError as exc:
                last = exc
                if exc.code not in self.RETRYABLE:
                    raise LLMError(f"Gemini API error {exc.code}") from exc
            except Exception as exc:  # network errors, timeouts
                last = exc
            logger.warning("gemini call failed", extra={"attempt": attempt + 1, "error": type(last).__name__})
            if attempt < self._s.llm_max_retries:
                time.sleep(self._s.llm_retry_backoff_s * 2**attempt)
        else:
            raise LLMError(f"Gemini unavailable after {self._s.llm_max_retries + 1} attempts") from last

        if not resp.candidates or resp.candidates[0].content is None:
            raise LLMError("Gemini returned no content (possibly blocked)")
        content = resp.candidates[0].content
        text = "".join(p.text for p in (content.parts or []) if p.text and not p.thought) or None
        calls = [ToolCall(c.name, dict(c.args or {})) for c in (resp.function_calls or [])]
        return ModelTurn(text=text, tool_calls=calls, raw=content)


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
                turns.append(ToolTurn(call.name, result))
            if tool_errors >= self.s.max_tool_errors:
                self._escalate(ctx, f"{tool_errors} tool calls failed in one turn")
                return STEP_LIMIT_MESSAGE, "repeated tool failures"
        self._escalate(ctx, "Agent step limit reached without a final answer")
        return STEP_LIMIT_MESSAGE, "step limit reached"
