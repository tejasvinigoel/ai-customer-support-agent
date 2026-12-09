"""Entry point: `uvicorn app:app`. `create_app` accepts injected parts so tests can use a fake LLM."""
import logging
import uuid
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, FileResponse, Response

from backend.agent import LLM, NvidiaClient, SupportAgent
from backend.api import router
from backend.auth import LoginThrottle, hash_password
from backend.database import Database
from backend.knowledge import KnowledgeBase
from backend.logging_config import request_id_var, setup_logging
from config import Settings

logger = logging.getLogger("helix.app")


def create_app(settings: Settings | None = None, llm: LLM | None = None) -> FastAPI:
    settings = settings or Settings()
    setup_logging()
    db = Database(settings.database_url)
    db.init()
    if settings.env == "local" and settings.seed_demo_data:
        db.seed(settings.seed_path, hash_password)

    app = FastAPI(title="Beacon Support - AI Customer Support Agent", version="0.1.0")
    app.state.settings = settings
    app.state.db = db
    app.state.throttle = LoginThrottle(settings.login_max_failures, settings.login_window_s)
    app.state.agent = SupportAgent(llm or NvidiaClient(settings), db, KnowledgeBase(settings.kb_path), settings)

    @app.middleware("http")
    async def request_id_middleware(request: Request, call_next):
        rid = request.headers.get("x-request-id", "")
        rid = rid if rid.replace("-", "").replace("_", "").isalnum() and 8 <= len(rid) <= 64 else uuid.uuid4().hex
        token = request_id_var.set(rid)
        try:
            response = await call_next(request)
            response.headers["X-Request-ID"] = rid
            logger.info("request", extra={"method": request.method, "path": request.url.path,
                                          "status": response.status_code})
            return response
        finally:
            request_id_var.reset(token)

    @app.exception_handler(Exception)
    async def unhandled(_: Request, exc: Exception) -> JSONResponse:
        logger.exception("unhandled error")
        return JSONResponse(status_code=500, content={"detail": "Internal error.", "request_id": request_id_var.get()})

    @app.get("/", include_in_schema=False)
    def root() -> FileResponse:
        return FileResponse(Path(__file__).parent / "static" / "index.html")

    @app.get("/favicon.ico", include_in_schema=False)
    def favicon() -> Response:
        return Response(status_code=204)

    app.include_router(router)
    return app


app = create_app()
