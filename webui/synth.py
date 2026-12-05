"""Single-utterance synthesis, voice presets, reference audio, history and G2P preview."""

from __future__ import annotations

import hashlib
import json
import random
import shutil
import threading
import time
import uuid
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from . import audio
from .context import check_name, ctx, read_json, write_json

router = APIRouter(prefix="/api")


class Params(BaseModel):
    noise_scale: float = Field(0.6, ge=0)
    noise_scale_w: float = Field(0.8, ge=0)
    sdp_ratio: float = Field(0.5, ge=0, le=1)
    length_scale: float = Field(1.0, gt=0)
    sentence_pause: float = Field(0.2, ge=0)
    clause_pause: float = Field(0.1, ge=0)


class Ref(BaseModel):
    source: str
    weight: float = Field(1.0, ge=0)
    start: float | None = None
    end: float | None = None


class SynthRequest(Params):
    model: str
    text: str = Field(min_length=1, max_length=20000)
    voice: str = "0"
    language: str = "chinese"
    exclude_languages: list[str] = []
    refs: list[Ref] | None = None
    seed: int | None = None
    device: str | None = None  # "cpu", "cuda:N", or None/"auto"
    save: bool = True


PARAM_KEYS = tuple(Params.model_fields)


# ---- reference audio ---------------------------------------------------------------------------
def ref_path(source: str) -> Path:
    kind, _, value = source.partition(":")
    if kind == "upload":
        path = ctx.workspace.uploads / check_name(value, "upload")
    elif kind == "voice":
        name, _, file = value.partition("/")
        path = ctx.workspace.voice(name) / check_name(file, "file")
    elif kind == "path":
        path = Path(value).expanduser()
    else:
        raise HTTPException(400, f"Unknown reference source {source!r}")
    if not path.is_file():
        raise HTTPException(404, f"Reference audio not found: {source}")
    return path.resolve()


def resolve_refs(refs: list[Ref]) -> tuple[list, list[float], list[str]]:
    """Return synthesize() sources, weights and a content signature for cache keys."""
    sources, weights, signature = [], [], []
    for ref in refs:
        if ref.weight <= 0:
            continue
        path = ref_path(ref.source)
        if ref.start is not None or ref.end is not None:
            wave, rate = audio.load(path)
            sources.append(audio.wav_bytes(audio.crop(wave, rate, ref.start, ref.end), rate))
        else:
            sources.append(str(path))
        weights.append(ref.weight)
        signature.append(f"{audio.file_hash(path)}:{ref.weight}:{ref.start}:{ref.end}")
    if not sources:
        raise HTTPException(400, "Reference audio needs at least one clip with a positive weight")
    return sources, weights, signature


def voice_refs(name: str) -> list[Ref]:
    data = read_json(ctx.workspace.voice(name) / "voice.json")
    if not data:
        raise HTTPException(404, f"Unknown voice preset {name!r}")
    return [Ref(source=f"voice:{name}/{clip['file']}", weight=clip.get("weight", 1.0)) for clip in data["clips"]]


def speaker_kwargs(loaded, voice: str, refs: list[Ref] | None):
    """Map a voice string to synthesize() kwargs and a hashable signature."""
    if voice == "ref" or (refs and voice in {"", "ref"}):
        sources, weights, sig = resolve_refs(refs or [])
        return dict(reference_audio=sources, reference_weights=weights), ["ref", *sig]
    if voice.startswith("voice:"):
        sources, weights, sig = resolve_refs(voice_refs(voice.removeprefix("voice:")))
        return dict(reference_audio=sources, reference_weights=weights), ["voice", *sig]
    try:
        speaker = loaded.tts.resolve_speaker(voice)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return dict(speaker_id=speaker), ["spk", speaker]


def run_synthesis(model_id: str, text: str, voice: str, language: str, exclude_languages, params: dict,
                  seed: int | None, refs: list[Ref] | None = None, device: str | None = None, raw_reference=None):
    """raw_reference: (sources, weights) passed straight to synthesize(), e.g. /v1 base64 clips."""
    import torch

    loaded = ctx.pool.get(model_id, device)
    seed = random.randrange(2**31) if seed is None else int(seed)
    if raw_reference is not None:
        kwargs = dict(reference_audio=raw_reference[0], reference_weights=raw_reference[1])
    else:
        kwargs, _ = speaker_kwargs(loaded, voice, refs)
    with ctx.pool.device_lock(loaded.device), loaded.lock:
        if loaded.tts is None:
            raise HTTPException(409, "Model was unloaded during synthesis; try again")
        torch.manual_seed(seed)
        try:
            waveform, rate = loaded.tts.synthesize(text, language=language, exclude_languages=exclude_languages,
                                                   **kwargs, **{k: params[k] for k in PARAM_KEYS if k in params})
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
    loaded.last_used = time.time()
    return waveform, rate, seed, loaded


def signature_base(model_id: str, voice: str, refs) -> dict:
    """The part of a cache signature shared by every line of one role (model file, voice, dictionary)."""
    model = ctx.registry.get(model_id)
    if voice == "ref":
        _, _, sig = resolve_refs(refs or [])
    elif voice.startswith("voice:"):
        _, _, sig = resolve_refs(voice_refs(voice.removeprefix("voice:")))
    else:
        sig = [voice]
    return dict(model=[model["path"], model["mtime"], model["size"]], voice=sig,
                dictionary=audio.file_hash(ctx.workspace.dictionary) if ctx.workspace.dictionary.is_file() else None)


def cache_signature(model_id: str, voice: str, refs, language, exclude, params, seed, text, base=None) -> str:
    """Hash of everything that changes the output, including reference audio content."""
    if base is None:
        base = signature_base(model_id, voice, refs)
    payload = dict(base, language=language, exclude=sorted(exclude or []),
                   params={k: params.get(k) for k in PARAM_KEYS}, seed=seed, text=text)
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:32]


# ---- single synthesis + history ----------------------------------------------------------------
PREVIEW_KEEP = 30  # unsaved previews (e.g. dictionary "listen") kept on disk so their audio URL stays playable


def _preview_dir() -> Path:
    path = ctx.workspace.cache / "previews"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _voice_label(loaded, voice: str) -> str | None:
    """Human-readable speaker name for a numeric speaker voice (None for presets / reference audio)."""
    if voice == "ref" or voice.startswith("voice:"):
        return None
    speakers = getattr(loaded.tts, "speakers", None) or {}
    return speakers.get(str(voice)) or None


@router.post("/synth")
def synth(request: SynthRequest):
    params = request.model_dump(include=set(PARAM_KEYS))
    waveform, rate, seed, loaded = run_synthesis(request.model, request.text, request.voice, request.language,
                                                 request.exclude_languages, params, request.seed, request.refs,
                                                 device=request.device)
    entry_id = time.strftime("%Y%m%d%H%M%S-") + uuid.uuid4().hex[:6]
    entry = dict(id=entry_id, created=time.time(), model=loaded.id, model_name=loaded.name, text=request.text,
                 voice=request.voice, voice_label=_voice_label(loaded, request.voice), language=request.language,
                 exclude_languages=request.exclude_languages, params=params, seed=seed,
                 refs=[r.model_dump() for r in request.refs or []], device=loaded.device,
                 duration=waveform.size(-1) / rate, sample_rate=rate, starred=False, saved=request.save)
    if request.save:
        audio.save_wav(ctx.workspace.history / f"{entry_id}.wav", waveform, rate)
        write_json(ctx.workspace.history / f"{entry_id}.json", entry)
    else:
        previews = _preview_dir()
        audio.save_wav(previews / f"{entry_id}.wav", waveform, rate)
        for old in sorted(previews.glob("*.wav"), reverse=True)[PREVIEW_KEEP:]:
            old.unlink(missing_ok=True)
    return entry


@router.get("/history")
def history(limit: int = 100, offset: int = 0):
    """Newest first. Entry ids start with a timestamp, so file names sort chronologically."""
    entries = []
    for path in sorted(ctx.workspace.history.glob("*.json"), reverse=True)[max(offset, 0):max(offset, 0) + limit]:
        data = read_json(path)
        if data:
            entries.append(data)
    return entries


class HistoryPatch(BaseModel):
    starred: bool | None = None


@router.patch("/history/{entry_id}")
def patch_history(entry_id: str, body: HistoryPatch):
    path = ctx.workspace.history / f"{check_name(entry_id)}.json"
    data = read_json(path)
    if not data:
        raise HTTPException(404)
    if body.starred is not None:
        data["starred"] = body.starred
    write_json(path, data)
    return data


@router.get("/history/{entry_id}/audio")
def history_audio(entry_id: str, download: bool = False):
    name = f"{check_name(entry_id)}.wav"
    path = ctx.workspace.history / name
    if not path.is_file():
        path = _preview_dir() / name
    if not path.is_file():
        raise HTTPException(404)
    return FileResponse(path, media_type="audio/wav", filename=f"{entry_id}.wav" if download else None)


@router.delete("/history/{entry_id}")
def delete_history(entry_id: str):
    for suffix in (".wav", ".json"):
        (ctx.workspace.history / f"{check_name(entry_id)}{suffix}").unlink(missing_ok=True)
    return {"ok": True}


@router.delete("/history")
def clear_history(keep_starred: bool = True):
    removed = 0
    for meta in ctx.workspace.history.glob("*.json"):
        if keep_starred and (read_json(meta) or {}).get("starred"):
            continue
        meta.with_suffix(".wav").unlink(missing_ok=True)
        meta.unlink(missing_ok=True)
        removed += 1
    kept = {p.stem for p in ctx.workspace.history.glob("*.json")}
    for wav in ctx.workspace.history.glob("*.wav"):  # orphans
        if wav.stem not in kept:
            wav.unlink(missing_ok=True)
    return {"ok": True, "removed": removed}


# ---- uploads & server files --------------------------------------------------------------------
@router.post("/uploads")
async def upload(file: UploadFile = File(...)):
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in audio.AUDIO_EXTENSIONS:
        raise HTTPException(400, f"Unsupported audio type {suffix!r}")
    data = await file.read()
    name = hashlib.sha256(data).hexdigest()[:24] + suffix
    path = ctx.workspace.uploads / name
    if not path.exists():
        path.write_bytes(data)
    return dict(source=f"upload:{name}", name=file.filename, duration=audio.duration(path))


@router.get("/files/audio")
def file_audio(source: str | None = None, path: str | None = None):
    target = ref_path(source) if source else Path(path or "").expanduser()
    if target.suffix.lower() not in audio.AUDIO_EXTENSIONS or not target.is_file():
        raise HTTPException(404, "Audio file not found")
    return FileResponse(target)


@router.get("/files/browse")
def browse(path: str = "", audio_only: bool = True):
    """Server-side directory listing for picking local paths."""
    target = Path(path).expanduser() if path else ctx.settings.repo_root
    target = target.resolve()
    picked = None
    if target.is_file():  # a pasted file path: list its folder and report the file so pickers can select it
        picked, target = str(target), target.parent
    if not target.is_dir():
        raise HTTPException(404, "Directory not found")
    entries = []
    try:
        for entry in sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))[:2000]:
            if entry.name.startswith("."):
                continue
            is_dir = entry.is_dir()
            if not is_dir and audio_only and entry.suffix.lower() not in audio.AUDIO_EXTENSIONS | {".jsonl"}:
                continue
            entries.append(dict(name=entry.name, path=str(entry), dir=is_dir))
    except PermissionError as exc:
        raise HTTPException(403, str(exc)) from exc
    return dict(path=str(target), parent=str(target.parent), entries=entries, file=picked)


# ---- voice presets ------------------------------------------------------------------------------
@router.get("/voices")
def list_voices():
    voices = []
    for folder in sorted(ctx.workspace.voices.iterdir()):
        data = read_json(folder / "voice.json")
        if data:
            voices.append(dict(name=folder.name, **data))
    return voices


@router.post("/voices")
def save_voice(body: dict):
    """Save refs (with optional crops) as workspace/voices/<name>/ clips plus voice.json."""
    name = check_name(body["name"], "voice")
    folder = ctx.workspace.voice(name)
    refs = [Ref(**r) for r in body.get("refs", [])]
    if not refs:
        raise HTTPException(400, "A voice preset needs at least one clip")
    staging = folder.with_name(f".{name}.{uuid.uuid4().hex[:6]}")
    staging.mkdir(parents=True)
    clips = []
    try:
        for index, ref in enumerate(refs):
            path = ref_path(ref.source)
            wave, rate = audio.load(path)
            wave = audio.crop(wave, rate, ref.start, ref.end)
            file = f"{index:02d}_{audio.file_hash(path)[:8]}.wav"
            audio.save_wav(staging / file, wave, rate)
            clips.append(dict(file=file, weight=ref.weight, origin=ref.source))
        write_json(staging / "voice.json", dict(clips=clips, note=body.get("note", ""), created=time.time()))
        if folder.exists():
            shutil.rmtree(folder)
        staging.rename(folder)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return dict(name=name, clips=clips)


@router.put("/voices/{name}")
def update_voice(name: str, body: dict):
    path = ctx.workspace.voice(name) / "voice.json"
    data = read_json(path)
    if not data:
        raise HTTPException(404)
    weights = body.get("weights")
    if weights is not None:
        for clip, weight in zip(data["clips"], weights):
            clip["weight"] = max(0.0, float(weight))
    if "note" in body:
        data["note"] = body["note"]
    write_json(path, data)
    return dict(name=name, **data)


@router.delete("/voices/{name}")
def delete_voice(name: str):
    folder = ctx.workspace.voice(name)
    if folder.is_dir():
        shutil.rmtree(folder)
    return {"ok": True}


# ---- G2P preview --------------------------------------------------------------------------------
_tokenizer = None
_tokenizer_lock = threading.Lock()


def tokenizer(with_dictionary=True):
    global _tokenizer
    from tokenizer.gpt_sovits_tokenizer import GptSovitsTokenizer

    with _tokenizer_lock:
        if _tokenizer is None:
            _tokenizer = GptSovitsTokenizer(fast_mode=True)
            reload_tokenizer_dictionary()
    if with_dictionary:
        return _tokenizer
    bare = GptSovitsTokenizer(fast_mode=True)
    bare.language_model_path = _tokenizer.language_model_path
    return bare


_UNSET = object()


def reload_tokenizer_dictionary(pronunciations=_UNSET):
    """Apply the dictionary to the shared tokenizer; pass an already built ``Pronunciations`` (or None) to skip re-reading it."""
    if _tokenizer is None:
        return
    if pronunciations is _UNSET:
        from wrappers._internal.io import json_rows

        pronunciations = None
        if ctx.workspace.dictionary.is_file():
            from tokenizer.gpt_sovits_tokenizer.text.chinese import Pronunciations

            pronunciations = Pronunciations(json_rows(ctx.workspace.dictionary))
    _tokenizer.pronunciations = pronunciations


class G2PRequest(BaseModel):
    text: str = Field(min_length=1, max_length=5000)
    language: str = "auto"
    exclude_languages: list[str] = []


@router.post("/g2p")
def g2p(request: G2PRequest):
    from .dictionary import phones_to_pinyin

    tok = tokenizer()
    try:
        segments = tok.segment(request.text, request.language, exclude_languages=request.exclude_languages)
        result = []
        for segment in segments:
            if not segment.text.strip():
                continue
            tokens = tok.tokenize(segment.text, language=segment.language, ensure_minimum_phones=False)
            result.append(dict(language=segment.language, text=segment.text, norm_text=tokens.norm_text,
                               phones=tokens.phone_symbols,
                               pinyin=phones_to_pinyin(tokens.phone_symbols) if segment.language == "zh" else None))
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return dict(segments=result)
