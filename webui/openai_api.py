"""OpenAI-compatible /v1 speech API backed by the shared model pool, switchable at runtime."""

from __future__ import annotations

import secrets
from time import time

from fastapi import APIRouter, HTTPException, Request
from fastapi.concurrency import run_in_threadpool

from wrappers._internal.speech_api import SpeechRequest, _audio_response, _error

from .context import ctx

router = APIRouter()
admin = APIRouter(prefix="/api/openai")


def config() -> dict:
    return ctx.prefs.get("openai")


def _check(request: Request):
    cfg = config()
    if not cfg.get("enabled"):
        return _error("The /v1 API is disabled. Enable it in BertVITS2pp Studio.", status=503, code="disabled")
    key = cfg.get("api_key") or ""
    if ctx.settings.public and not key:
        return _error("An API key is required when the server listens on a public address.", status=503)
    if key:
        supplied = request.headers.get("authorization", "").removeprefix("Bearer ").strip()
        if not secrets.compare_digest(supplied, key):
            return _error("Invalid API key", status=401, code="invalid_api_key")
    return None


def _model_ids() -> list[dict]:
    return [m for m in ctx.registry.listing()[1] if (m.get("meta") or {}).get("ok", True)]


def _resolve(model: str, voice: str):
    """model → checkpoint; voice → speaker name/ID, '<model>:<speaker>' or 'voice:<preset>'."""
    cfg = config()
    if voice and not voice.startswith("voice:") and ":" in voice:
        model, voice = voice.split(":", 1)
    found = ctx.registry.find(model) if model not in {"tts-1", "tts-1-hd", "gpt-4o-mini-tts", ""} else None
    if found is None:
        default = cfg.get("default_model")
        found = ctx.registry.find(default) if default else None
        if found is None and model in {"tts-1", "tts-1-hd", "gpt-4o-mini-tts", ""}:
            loaded = ctx.pool.summary()["models"]
            found = ctx.registry.find(loaded[-1]["id"]) if loaded else None
    if found is None:
        raise HTTPException(404, f"Unknown model '{model}'.")
    if voice in {"alloy", ""}:
        voice = str(cfg.get("default_voice") or "0")
    return found["id"], voice


@router.get("/v1/models")
async def list_models(request: Request):
    if (error := _check(request)) is not None:
        return error
    created = int(time())
    data = [{"id": "tts-1", "object": "model", "created": created, "owned_by": "local"}]
    data += [{"id": m["name"], "object": "model", "created": int(m["mtime"]), "owned_by": "local"}
             for m in _model_ids()]
    return {"object": "list", "data": data}


@router.post("/v1/audio/speech")
async def create_speech(request: Request, body: SpeechRequest):
    from .synth import run_synthesis

    if (error := _check(request)) is not None:
        return error
    cfg = config()
    try:
        model_id, voice = _resolve(body.model, body.voice)
    except HTTPException as exc:
        return _error(str(exc.detail), "model", status=404, code="model_not_found")
    raw = None
    if body.reference_audio is not None or body.reference_weights is not None:
        raw = (body.reference_audio, body.reference_weights)
    params = dict(length_scale=1 / body.speed)
    try:
        waveform, rate, _, _ = await run_in_threadpool(
            run_synthesis, model_id, body.input, voice, body.language or cfg.get("language") or "auto",
            body.exclude_languages if body.exclude_languages is not None else cfg.get("exclude_languages", []),
            params, None, None, None, raw)
    except HTTPException as exc:
        return _error(str(exc.detail), "voice" if "speaker" in str(exc.detail).lower() else None,
                      status=exc.status_code)
    return _audio_response(waveform, rate, body.response_format)


@admin.get("")
def get_config():
    cfg = dict(config())
    key = cfg.get("api_key") or ""
    cfg["api_key_set"] = bool(key)
    cfg["api_key_hint"] = f"{key[:3]}…{key[-4:]}" if len(key) > 8 else ("•" * len(key))
    cfg.pop("api_key", None)
    cfg["public"] = ctx.settings.public
    return cfg


@admin.put("")
def put_config(body: dict):
    updates = {k: body[k] for k in ("enabled", "default_model", "default_voice", "language", "exclude_languages")
               if k in body}
    if body.get("generate_key"):
        updates["api_key"] = "sk-" + secrets.token_urlsafe(24)
    elif "api_key" in body:
        updates["api_key"] = str(body["api_key"] or "").strip()
    merged = config() | updates
    if merged.get("enabled") and ctx.settings.public and not merged.get("api_key"):
        raise HTTPException(400, dict(code="api_key_required"))
    ctx.prefs.update("openai", updates)
    result = get_config()
    if body.get("generate_key"):
        result["api_key"] = updates["api_key"]  # shown once
    return result


@admin.get("/key")
def reveal_key():
    return dict(api_key=config().get("api_key") or "")
