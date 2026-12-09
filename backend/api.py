import logging
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field, SecretStr

from backend.agent import ConversationAccessError
from backend.auth import User, authenticate, create_token, get_current_user, require_role

logger = logging.getLogger("helix.api")
router = APIRouter()


class LoginRequest(BaseModel):
    customer_id: str = Field(max_length=64)
    password: SecretStr


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    conversation_id: str | None = Field(None, max_length=64)


class ChatResponse(BaseModel):
    conversation_id: str
    reply: str
    outcome: str
    tool_calls: list[dict[str, Any]]
    latency_ms: float


@router.get("/health")
def health(request: Request) -> dict[str, str]:
    request.app.state.db.check()
    return {"status": "ok"}


@router.post("/auth/login", response_model=TokenResponse)
def login(body: LoginRequest, request: Request) -> TokenResponse:
    s = request.app.state
    user = authenticate(s.db, s.throttle, body.customer_id, body.password.get_secret_value())
    return TokenResponse(access_token=create_token(s.settings, user), expires_in=s.settings.jwt_ttl_minutes * 60)


@router.post("/chat", response_model=ChatResponse)
def chat(body: ChatRequest, request: Request, user: User = Depends(require_role("customer"))) -> ChatResponse:
    try:
        result = request.app.state.agent.handle(user, body.message, body.conversation_id)
    except ConversationAccessError:
        raise HTTPException(404, "Conversation not found.") from None
    return ChatResponse(conversation_id=result.conversation_id, reply=result.reply, outcome=result.outcome,
                        tool_calls=result.tool_calls, latency_ms=result.latency_ms)


@router.get("/conversations/{conversation_id}")
def get_conversation(conversation_id: str, request: Request, user: User = Depends(get_current_user)) -> dict[str, Any]:
    db = request.app.state.db
    conv = db.get_conversation(conversation_id)
    if conv is None or (user.role != "agent" and conv["customer_id"] != user.customer_id):
        raise HTTPException(404, "Conversation not found.")
    return {"conversation": conv, "messages": db.get_messages(conversation_id),
            "tool_calls": db.get_tool_calls(conversation_id), "escalation": db.get_escalation(conversation_id)}


@router.get("/escalations")
def list_escalations(request: Request, status: str | None = None,
                     _: User = Depends(require_role("agent"))) -> list[dict[str, Any]]:
    return request.app.state.db.list_escalations(status)


@router.get("/metrics")
def metrics(request: Request, _: User = Depends(require_role("agent"))) -> dict[str, Any]:
    return request.app.state.db.metrics()
