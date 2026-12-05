"""FastAPI application factory and `python -m wrappers webui` entry point."""

from __future__ import annotations

import asyncio
import atexit
import os
import secrets
import signal
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse

from .context import Preferences, Settings, Workspace, ctx

DIST = Path(__file__).resolve().parent / "dist"
COOKIE = "bv2_token"


def _authorized(request: Request) -> bool:
    token = ctx.settings.token
    if not token:
        return True
    supplied = (request.cookies.get(COOKIE) or request.headers.get("authorization", "").removeprefix("Bearer ").strip()
                or request.query_params.get("token") or "")
    return secrets.compare_digest(supplied, token)


class AuthMiddleware:
    """Pure ASGI (not BaseHTTPMiddleware) so SSE streams still see client disconnects."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            path = scope["path"]
            if path.startswith("/api/") and path not in {"/api/login", "/api/session"} and not _authorized(Request(scope)):
                await JSONResponse({"detail": "Unauthorized"}, status_code=401)(scope, receive, send)
                return
        await self.app(scope, receive, send)


def create_app(settings: Settings, workspace: Path) -> FastAPI:
    from . import batch, dialogue, dictionary, openai_api, pool, projects, synth, system, tasks

    ctx.settings = settings
    ctx.workspace = Workspace(workspace)
    ctx.prefs = Preferences(ctx.workspace.settings_file)
    ctx.tasks = tasks.TaskManager(ctx.workspace.tasks)
    ctx.registry = pool.ModelRegistry()
    ctx.pool = pool.ModelPool()

    @asynccontextmanager
    async def lifespan(_app):
        yield
        ctx.tasks.shutdown()

    app = FastAPI(title="BertVITS2pp Studio", lifespan=lifespan)

    app.add_middleware(AuthMiddleware)

    @app.exception_handler(RequestValidationError)
    async def validation(request: Request, exc: RequestValidationError):
        if request.url.path.startswith("/v1/"):
            error = exc.errors()[0]
            loc = error["loc"]
            return openai_api._error(error["msg"], loc[1] if len(loc) > 1 and isinstance(loc[1], str) else None)
        return JSONResponse({"detail": exc.errors()}, status_code=422)

    @app.get("/api/session")
    def session(request: Request):
        return dict(auth_required=bool(settings.token), authorized=_authorized(request), public=settings.public,
                    workspace=str(ctx.workspace.root))

    @app.post("/api/login")
    def login(body: dict):
        if not settings.token or not secrets.compare_digest(str(body.get("token", "")), settings.token):
            raise HTTPException(401, "Invalid token")
        response = JSONResponse({"ok": True})
        response.set_cookie(COOKIE, settings.token, httponly=True, samesite="strict", max_age=30 * 86400)
        return response

    @app.get("/api/events")
    async def events(request: Request):
        """Global SSE: task list on change and system status every few seconds."""

        async def stream():
            version, models, tick = -1, -1, 0
            while not await request.is_disconnected():
                if ctx.tasks.version != version:
                    version = ctx.tasks.version
                    yield "tasks", [t.to_dict() for t in sorted(ctx.tasks.tasks.values(), key=lambda t: -t.created)][:100]
                    yield "pool", ctx.pool.summary()
                # Only the model list revision is pushed; clients fetch the (large) list when it changes.
                revision = ctx.registry.poll()
                if revision is not None and revision != models:
                    models = revision
                    yield "models", {"revision": models}
                if tick % 10 == 0:
                    yield "system", await asyncio.to_thread(system.status)
                tick += 1
                await asyncio.sleep(0.5)

        return await tasks.sse(stream())

    for module in (system, tasks, pool, synth, batch, dialogue, dictionary, projects):
        app.include_router(module.router)
    app.include_router(openai_api.router)
    app.include_router(openai_api.admin)

    @app.get("/{full_path:path}", include_in_schema=False)
    def frontend(full_path: str):
        if full_path.startswith(("api/", "v1/")):
            raise HTTPException(404)
        target = (DIST / full_path).resolve()
        if full_path and target.is_file() and target.is_relative_to(DIST):
            return FileResponse(target)
        index = DIST / "index.html"
        if not index.is_file():
            return JSONResponse({"detail": "Frontend not built. Run: cd webui/frontend && npm install && npm run build"},
                                status_code=503)
        return FileResponse(index, headers={"Cache-Control": "no-cache"})

    return app


def main(host="127.0.0.1", port=7860, workspace="workspace", token=None, bert_model_path=None):
    import uvicorn

    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")  # match nvidia-smi indices
    settings = Settings(host=host, port=port, token=token, bert_model_path=bert_model_path)
    if settings.public and not settings.token:
        settings.token = secrets.token_urlsafe(18)
    root = Path(workspace).expanduser().resolve()
    os.chdir(settings.repo_root)  # wrappers resolve pretrained/ relative to the repository
    app = create_app(settings, root)

    atexit.register(ctx.tasks.shutdown)
    for sig in (signal.SIGTERM, signal.SIGBREAK if os.name == "nt" else signal.SIGHUP):
        previous = signal.getsignal(sig)

        def handler(signum, frame, previous=previous):
            if callable(previous):
                ctx.tasks.shutdown()
                previous(signum, frame)
            elif signum == signal.SIGTERM:
                raise SystemExit(0)
            else:
                signal.raise_signal(signal.SIGTERM)  # Let Uvicorn drain active requests.

        try:
            signal.signal(sig, handler)
        except ValueError:  # Signal handlers can only be installed from the main thread.
            pass

    shown = "localhost" if host in {"0.0.0.0", "::"} else host
    print(f"\n  BertVITS2pp Studio: http://{shown}:{port}")
    if settings.token:
        print(f"  Access token: {settings.token}\n  (open http://{shown}:{port}/?token={settings.token})")
    print(f"  Workspace: {ctx.workspace.root}\n")
    # Bound the graceful shutdown so open SSE streams cannot delay killing training subprocesses.
    uvicorn.run(app, host=host, port=port, log_level="warning", timeout_graceful_shutdown=3)
