"""OpenAI-compatible speech endpoints for a loaded inference wrapper."""

from io import BytesIO
from threading import Lock
from time import time
from typing import Literal

import av
from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from pydantic import Base64Bytes, BaseModel, Field


class SpeechRequest(BaseModel, extra="forbid"):
    model: str
    input: str = Field(min_length=1, max_length=4096)
    voice: str
    response_format: Literal["mp3", "opus", "aac", "flac", "wav", "pcm"] = "mp3"
    speed: float = Field(default=1.0, ge=0.25, le=4.0)
    stream_format: Literal["audio"] = "audio"
    language: str | None = None
    exclude_languages: list[str] | None = None
    reference_audio: Base64Bytes | list[Base64Bytes] | None = None
    reference_weights: list[float] | None = None


# FFmpeg muxer, media type and output rate (None keeps the checkpoint rate).
_FORMATS = {
    "mp3": ("mp3", "audio/mpeg", None),
    "opus": ("opus", "audio/ogg", 48000),
    "aac": ("adts", "audio/aac", None),
    "flac": ("flac", "audio/flac", None),
    "wav": ("wav", "audio/wav", None),
    "pcm": ("s16le", "application/octet-stream", 24000),
}


def _audio_response(waveform, sample_rate, response_format):
    muxer, media_type, output_rate = _FORMATS[response_format]
    frame = av.AudioFrame.from_ndarray(waveform.numpy(), format="flt", layout="mono")
    frame.sample_rate = sample_rate
    buffer = BytesIO()
    with av.open(buffer, mode="w", format=muxer) as container:
        stream = container.add_stream(container.default_audio_codec, rate=output_rate or sample_rate)
        stream.layout = "mono"
        container.mux(stream.encode(frame))
        container.mux(stream.encode())
    return Response(buffer.getvalue(), media_type=media_type)


def _error(message, param=None, *, status=400, code=None):
    return JSONResponse(
        {"error": {"message": message, "type": "invalid_request_error", "param": param, "code": code}},
        status_code=status,
    )


def create_app(inference, *, served_model_name, speaker_id, language, exclude_languages=()):
    app = FastAPI(title="BertVITS2pp")
    model = {"id": served_model_name, "object": "model", "created": int(time()), "owned_by": "local"}
    default_speaker = inference.resolve_speaker(speaker_id)
    inference_lock = Lock()

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_, exc):
        error = exc.errors()[0]
        loc = error["loc"]
        param = loc[1] if len(loc) > 1 and isinstance(loc[1], str) else None
        return _error(error["msg"], param)

    @app.get("/v1/models")
    async def list_models():
        return {"object": "list", "data": [model]}

    @app.post("/v1/audio/speech", response_class=Response)
    def create_speech(request: SpeechRequest):
        if request.model != served_model_name:
            return _error(f"Unknown model '{request.model}'.", "model", status=404, code="model_not_found")
        if request.reference_audio is not None or request.reference_weights is not None:
            speaker = dict(reference_audio=request.reference_audio, reference_weights=request.reference_weights)
        else:
            try:
                selected = default_speaker if request.voice == "alloy" else inference.resolve_speaker(request.voice)
            except ValueError as exc:
                return _error(str(exc), "voice")
            speaker = dict(speaker_id=selected)
        try:
            with inference_lock:
                waveform, rate = inference.synthesize(
                    request.input,
                    **speaker,
                    language=request.language or language,
                    exclude_languages=(
                        exclude_languages if request.exclude_languages is None else request.exclude_languages
                    ),
                    length_scale=1 / request.speed,
                )
        except ValueError as exc:
            return _error(str(exc))
        return _audio_response(waveform, rate, request.response_format)

    return app
