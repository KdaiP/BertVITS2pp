"""Multi-speaker script (audiobook) mode: parsing, role binding, per-line cache, export.

The browser parses scripts itself for instant highlighting and lint (``frontend/src/lib/script.ts`` mirrors
``parse_script``); the server stays authoritative for cache keys, rendering and export.

Rendered lines live in ``<dialogue>/cache/<key>.wav`` (+ ``<key>.json`` metadata), where ``key`` hashes everything
that changes the audio, so edits never need explicit invalidation. ``<key>.norm.wav`` is the loudness-normalised
variant, made on demand for preview and export.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import random
import re
import shutil
import subprocess
import threading
import time
import uuid
import wave as wavelib
import zipfile
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel
from starlette.background import BackgroundTask

from . import audio
from .context import ctx, read_json, write_json
from .synth import PARAM_KEYS, Ref, cache_signature, run_synthesis, signature_base
from .tasks import ACTIVE

router = APIRouter(prefix="/api/dialogues")

DEFAULT_PAUSE = 0.4
_LANG = {"zh": "chinese", "cn": "chinese", "chinese": "chinese", "中文": "chinese", "en": "english",
         "english": "english", "英文": "english", "ja": "japanese", "jp": "japanese", "japanese": "japanese",
         "日文": "japanese", "ko": "korean", "kr": "korean", "korean": "korean", "韩文": "korean", "auto": "auto"}
_PARAM_ALIASES = {"noise": "noise_scale", "noise_scale": "noise_scale", "noise_w": "noise_scale_w",
                  "noisew": "noise_scale_w", "noise_scale_w": "noise_scale_w", "sdp": "sdp_ratio",
                  "sdp_ratio": "sdp_ratio", "length": "length_scale", "length_scale": "length_scale"}
_LINE = re.compile(r"^\[\s*([^\]]*?)\s*\]\s*(.*)$")
_TRANSLATE = str.maketrans({"【": "[", "】": "]", "［": "[", "］": "]", "　": " ", "＝": "=", "＠": "@",
                            "＃": "#"})
_NEWLINE = re.compile(r"\r\n|\r|\n")  # same line breaks as CodeMirror, so line numbers agree with the editor
_NUMBER = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")
_INTEGER = re.compile(r"[+-]?\d+")
_KEY = re.compile(r"[0-9a-f]{32}")


def _number(value: str, what: str) -> float:
    if not _NUMBER.fullmatch(value):
        raise ValueError(f"invalid {what} {value!r}")
    return float(value)


def _seconds(value: str) -> float:
    number = _number(value.rstrip("s秒"), "pause")
    if not 0 <= number <= 60:
        raise ValueError("pause must be between 0 and 60 seconds")
    return number


def _option(key: str, value: str, params: dict) -> None:
    if key in {"lang", "language"}:
        if value.lower() not in _LANG:
            raise ValueError(f"unknown language {value!r}")
        params["language"] = _LANG[value.lower()]
    elif key == "pause":
        params["pause"] = _seconds(value)
    elif key == "speed":
        speed = _number(value, "speed")
        if not 0.25 <= speed <= 4:
            raise ValueError("speed must be between 0.25 and 4")
        params["length_scale"] = 1 / speed
    elif key in _PARAM_ALIASES:
        name = _PARAM_ALIASES[key]
        number = _number(value, name)
        if name == "sdp_ratio" and not 0 <= number <= 1:
            raise ValueError("sdp_ratio must be between 0 and 1")
        if name == "length_scale" and not 0 < number <= 10:
            raise ValueError("length_scale must be between 0 and 10")
        if name in {"noise_scale", "noise_scale_w"} and not 0 <= number <= 10:
            raise ValueError(f"{name} must be between 0 and 10")
        params[name] = number
    elif key == "seed":
        if not _INTEGER.fullmatch(value):
            raise ValueError(f"invalid seed {value!r}")
        params["seed"] = int(value)
    else:
        raise ValueError(f"unknown option {key!r}")


def parse_script(script: str) -> dict:
    items, errors, roles = [], [], []
    global_pause = None
    for number, raw in enumerate(_NEWLINE.split(script), 1):
        original = raw.strip()
        line = original.translate(_TRANSLATE)  # 1:1 mapping keeps positions aligned with `original`
        if not line or line.startswith("#") or line.startswith("//"):
            continue
        if line.startswith("@"):
            body = line[1:].split("#", 1)[0].split()
            if len(body) == 2 and body[0].lower() in {"pause", "停顿"}:
                try:
                    global_pause = _seconds(body[1])
                except ValueError as exc:
                    errors.append(dict(line=number, message=str(exc)))
                continue
            errors.append(dict(line=number, message="unknown directive"))
            continue
        match = _LINE.match(line)
        if not match:
            errors.append(dict(line=number, message="expected [role] text"))
            continue
        head, text = match.group(1), original[match.start(2):]
        tokens = head.split()
        if not tokens:
            errors.append(dict(line=number, message="missing role"))
            continue
        if tokens[0].lower() in {"pause", "停顿"} and not text:
            try:
                if len(tokens) != 2:
                    raise ValueError("expected [pause seconds]")
                items.append(dict(kind="pause", line=number, seconds=_seconds(tokens[1])))
            except ValueError as exc:
                errors.append(dict(line=number, message=str(exc)))
            continue
        role_parts, params, bad = [], {}, None
        for token in tokens:
            if "=" in token:
                key, _, value = token.partition("=")
                try:
                    _option(key.lower(), value, params)
                except ValueError as exc:
                    bad = str(exc)
            elif params:
                bad = "options must follow the role name"
            else:
                role_parts.append(token)
        if bad:
            errors.append(dict(line=number, message=bad))
            continue
        role = " ".join(role_parts)
        if not role:
            errors.append(dict(line=number, message="missing role"))
            continue
        if not text.strip():
            errors.append(dict(line=number, message="empty line text"))
            continue
        if role not in roles:
            roles.append(role)
        items.append(dict(kind="speech", line=number, role=role, text=text.strip(), params=params))
    return dict(items=items, errors=errors, roles=roles, global_pause=global_pause)


class Project(BaseModel):
    script: str = ""
    roles: dict[str, dict] = {}
    takes: dict[str, int] = {}
    settings: dict = {}


def _line_key(item: dict) -> str:
    raw = json.dumps([item["role"], item["text"], item["params"]], ensure_ascii=False, sort_keys=True)
    return hashlib.sha1(raw.encode()).hexdigest()[:16]


def _prepare(project: Project) -> dict:
    """Parse the script and give every speech item a stable identity.

    ``take_key`` names one occurrence of a line (the n-th repeat of identical role/text/options gets ``.n``), so
    regenerating one "嗯。" no longer re-rolls every other identical line. The first occurrence keeps the bare
    ``line_key`` so takes saved by older versions still apply.
    """
    parsed = parse_script(project.script)
    seen: dict[str, int] = {}
    for item in parsed["items"]:
        if item["kind"] == "speech":
            key = _line_key(item)
            occurrence = seen.get(key, 0)
            seen[key] = occurrence + 1
            item["line_key"] = key
            item["take_key"] = key if occurrence == 0 else f"{key}.{occurrence}"
    return parsed


class _Resolver:
    """Resolves lines to synthesis arguments, computing the per-role part of the cache key once."""

    def __init__(self, project: Project):
        self.project = project
        self._roles: dict[str, tuple] = {}
        # One device per model (the pool keeps a single instance of each): the first role bound to a model with
        # an explicit device decides; otherwise the project-wide device (None = automatic).
        self._devices: dict[str, str] = {}
        for role in project.roles.values():
            if (role or {}).get("model") and role.get("device"):
                self._devices.setdefault(role["model"], role["device"])
        self._default_device = project.settings.get("device") or None

    def _role(self, name: str):
        if name not in self._roles:
            role = self.project.roles.get(name) or {}
            try:
                if not role.get("model"):
                    raise HTTPException(400, f"Role {name!r} has no model/voice binding")
                refs = [Ref(**r) for r in role.get("refs") or []] or None
                voice = str(role.get("voice", "0"))
                self._roles[name] = (role, refs, voice, signature_base(role["model"], voice, refs), None)
            except HTTPException as exc:
                self._roles[name] = (role, None, None, None, exc)
        return self._roles[name]

    def resolve(self, item: dict) -> dict:
        role, refs, voice, base, error = self._role(item["role"])
        if error is not None:
            raise error
        params = {k: v for k, v in (role.get("params") or {}).items() if k in PARAM_KEYS}
        params.update({k: v for k, v in item["params"].items() if k in PARAM_KEYS})
        take_key = item.get("take_key") or _line_key(item)
        seed = item["params"].get("seed", self.project.takes.get(take_key, role.get("seed")))
        if seed is None:
            seed = int((item.get("line_key") or take_key)[:8], 16) & 0x7FFFFFFF
        language = item["params"].get("language", role.get("language") or "chinese")
        exclude = role.get("exclude_languages") or []
        key = cache_signature(role["model"], voice, refs, language, exclude, params, seed, item["text"], base=base)
        return dict(model=role["model"], voice=voice, refs=refs, language=language, exclude=exclude, params=params,
                    seed=seed, key=key, take_key=take_key,
                    device=self._devices.get(role["model"], self._default_device))


# ---- cache -----------------------------------------------------------------------------------------
_meta_memo: dict[tuple[str, str], dict] = {}  # (dialogue, key) → metadata; entries are content-addressed
_memo_lock = threading.Lock()


def _cache_dir(name: str) -> Path:
    folder = ctx.workspace.dialogue(name) / "cache"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _cached_keys(folder: Path) -> set[str]:
    """One directory listing instead of several stat/open calls per line (slow on network filesystems)."""
    with os.scandir(folder) as entries:
        return {e.name[:-4] for e in entries if e.name.endswith(".wav") and _KEY.fullmatch(e.name[:-4])}


def _meta(name: str, folder: Path, key: str) -> dict | None:
    memo = _meta_memo.get((name, key))
    if memo is None:
        memo = read_json(folder / f"{key}.json")
        if memo is not None:
            with _memo_lock:
                _meta_memo[(name, key)] = memo
    return memo


def _forget(name: str) -> None:
    with _memo_lock:
        for entry in [k for k in _meta_memo if k[0] == name]:
            del _meta_memo[entry]


def _save_wav_atomic(path: Path, waveform, rate: int) -> None:
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    audio.save_wav(tmp, waveform, rate)
    tmp.replace(path)


def _normalized(folder: Path, key: str) -> Path:
    path = folder / f"{key}.norm.wav"
    if not path.is_file():
        wave, rate = audio.load(folder / f"{key}.wav")
        _save_wav_atomic(path, audio.loudness_normalize(wave, rate), rate)
    return path


def _render_line(name: str, project: Project, item: dict, resolver: _Resolver | None = None) -> dict:
    resolved = (resolver or _Resolver(project)).resolve(item)
    folder = _cache_dir(name)
    wav = folder / f"{resolved['key']}.wav"
    meta = _meta(name, folder, resolved["key"]) if wav.is_file() else None
    if meta is None:
        waveform, rate, seed, _ = run_synthesis(resolved["model"], item["text"], resolved["voice"],
                                                resolved["language"], resolved["exclude"], resolved["params"],
                                                resolved["seed"], resolved["refs"],
                                                device=resolved["device"])
        _save_wav_atomic(wav, waveform, rate)
        meta = dict(duration=waveform.size(-1) / rate, rate=rate, seed=seed, text=item["text"], role=item["role"],
                    created=time.time())
        write_json(folder / f"{resolved['key']}.json", meta)
        with _memo_lock:
            _meta_memo[(name, resolved["key"])] = meta
    return dict(key=resolved["key"], take_key=resolved["take_key"], seed=resolved["seed"],
                duration=meta.get("duration"), cached=True)


# ---- timeline --------------------------------------------------------------------------------------
def _gaps(parsed: dict, project: Project) -> tuple[float, dict[int, float]]:
    """Silence before the first line and after each speech item (by item index).

    Explicit [pause] lines > line pause= > role pause > global @pause. Nothing follows the last line unless an
    explicit [pause] asks for it.
    """
    items = parsed["items"]
    global_pause = parsed["global_pause"] if parsed["global_pause"] is not None else DEFAULT_PAUSE
    speech = [i for i, it in enumerate(items) if it["kind"] == "speech"]
    lead = sum(it["seconds"] for it in items[:speech[0]] if it["kind"] == "pause") if speech else 0.0
    gaps = {}
    for n, position in enumerate(speech):
        item = items[position]
        following = speech[n + 1] if n + 1 < len(speech) else len(items)
        explicit = [items[i]["seconds"] for i in range(position + 1, following) if items[i]["kind"] == "pause"]
        if explicit:
            gap = sum(explicit)
        elif n + 1 == len(speech):
            gap = 0.0
        elif "pause" in item["params"]:
            gap = item["params"]["pause"]
        elif (project.roles.get(item["role"]) or {}).get("pause") not in (None, ""):
            gap = float(project.roles[item["role"]]["pause"])
        else:
            gap = global_pause
        gaps[position] = gap
    return lead, gaps


def _status(name: str, project: Project) -> dict:
    parsed = _prepare(project)
    folder = _cache_dir(name)
    keys = _cached_keys(folder)
    resolver = _Resolver(project)
    lead, gaps = _gaps(parsed, project)
    lines = []
    for index, item in enumerate(parsed["items"]):
        entry = dict(index=index, **item)
        if item["kind"] == "speech":
            entry["gap"] = gaps.get(index, 0.0)
            try:
                resolved = resolver.resolve(item)
                meta = _meta(name, folder, resolved["key"]) if resolved["key"] in keys else None
                entry.update(key=resolved["key"], seed=resolved["seed"], cached=meta is not None,
                             duration=meta.get("duration") if meta else None)
            except HTTPException as exc:
                entry.update(error=str(exc.detail), cached=False)
        lines.append(entry)
    unbound = [r for r in parsed["roles"] if not (project.roles.get(r) or {}).get("model")]
    return dict(lines=lines, errors=parsed["errors"], roles=parsed["roles"], global_pause=parsed["global_pause"],
                lead=lead, unbound=unbound)


def _active_render(name: str):
    for task in list(ctx.tasks.tasks.values()):
        if task.kind == "dialogue" and task.status in ACTIVE and task.meta.get("dialogue") == name:
            return task
    return None


# ---- routes --------------------------------------------------------------------------------------
@router.get("")
def list_dialogues():
    out = []
    for folder in sorted(ctx.workspace.dialogues.iterdir()):
        path = folder / "project.json"
        if path.is_file():
            out.append(dict(name=folder.name, mtime=path.stat().st_mtime))
    return out


@router.post("/parse")
def parse(body: dict):
    return parse_script(body.get("script", ""))


class RemapTakes(BaseModel):
    before: str
    after: str
    takes: dict[str, int] = {}


@router.post("/remap-takes")
def remap_takes(body: RemapTakes):
    """Carry saved takes (re-rolled seeds) across an edit that keeps every speech item in place, such as renaming a
    role. Take keys hash the role name, so without this the renamed lines would fall back to their default seeds.
    Items are matched by position; when the edit added or removed items the takes are returned unchanged."""
    old = [i for i in _prepare(Project(script=body.before))["items"] if i["kind"] == "speech"]
    new = [i for i in _prepare(Project(script=body.after))["items"] if i["kind"] == "speech"]
    if len(old) != len(new):
        return dict(takes=body.takes)
    takes = dict(body.takes)
    moved = {a["take_key"]: b["take_key"] for a, b in zip(old, new) if a["take_key"] != b["take_key"] and a["take_key"] in body.takes}
    for key in moved:
        takes.pop(key, None)
    for key, target in moved.items():
        takes[target] = body.takes[key]
    return dict(takes=takes)


@router.get("/{name}")
def get_dialogue(name: str):
    data = read_json(ctx.workspace.dialogue(name) / "project.json")
    if data is None:
        raise HTTPException(404)
    return data


@router.put("/{name}")
def save_dialogue(name: str, project: Project):
    write_json(ctx.workspace.dialogue(name) / "project.json", project.model_dump())
    return {"ok": True}


@router.delete("/{name}")
def delete_dialogue(name: str):
    folder = ctx.workspace.dialogue(name)
    if folder.is_dir():
        shutil.rmtree(folder)
    _forget(name)
    return {"ok": True}


@router.post("/{name}/status")
def status(name: str, project: Project):
    result = _status(name, project)
    task = _active_render(name)
    result["task"] = task.id if task else None
    return result


def _locate(parsed: dict, body: dict) -> int:
    """Find the requested line by identity (take_key), falling back to its position for older clients."""
    items = parsed["items"]
    take_key = body.get("take_key")
    if take_key:
        for index, item in enumerate(items):
            if item.get("take_key") == take_key:
                return index
        raise HTTPException(409, "This line changed; it is no longer in the script")
    index = int(body.get("index", -1))
    if not 0 <= index < len(items) or items[index]["kind"] != "speech":
        raise HTTPException(400, "Not a speech line")
    return index


@router.post("/{name}/line")
def render_line(name: str, body: dict):
    project = Project(**body["project"])
    parsed = _prepare(project)
    index = _locate(parsed, body)
    item = parsed["items"][index]
    if body.get("regenerate"):
        project.takes[item["take_key"]] = random.randrange(2**31)
    result = _render_line(name, project, item)
    return dict(result, index=index, line=item["line"], takes=project.takes)


@router.post("/{name}/render")
def render_all(name: str, project: Project):
    running = _active_render(name)
    if running is not None:
        return running.to_dict()
    parsed = _prepare(project)
    # Lines of roles without a voice are skipped (and stay "not rendered") instead of blocking the whole book.
    speech = [item for item in parsed["items"] if item["kind"] == "speech"
              and (project.roles.get(item["role"]) or {}).get("model")]
    resolver = _Resolver(project)
    keys = _cached_keys(_cache_dir(name))
    todo, seen = [], set()
    for item in speech:
        try:
            key = resolver.resolve(item)["key"]
        except HTTPException:
            todo.append(item)  # report the error from inside the task
            continue
        if key not in keys and key not in seen:
            seen.add(key)
            todo.append(item)
    if not todo:
        raise HTTPException(409, "Every line with a bound role is already rendered")

    def job(task):
        failures = 0
        for done, item in enumerate(todo):
            if task.cancelled:
                break
            task.report("render", done, len(todo), failed=failures, line=item["line"])
            try:
                _render_line(name, project, item, resolver)
            except Exception as exc:  # noqa: BLE001 - one bad line must not abort the whole book
                failures += 1
                task.log(f"line {item['line']}: {exc.detail if isinstance(exc, HTTPException) else exc}")
        task.report("render", len(todo) if not task.cancelled else done, len(todo), failed=failures)
        return dict(lines=len(todo), failed=failures)

    return ctx.tasks.submit("dialogue", f"{name} × {len(todo)}", fn=job, meta=dict(dialogue=name)).to_dict()


@router.get("/{name}/cache/{key}.wav")
def cached_audio(name: str, key: str, normalize: bool = False):
    if not _KEY.fullmatch(key):
        raise HTTPException(400)
    folder = _cache_dir(name)
    path = folder / f"{key}.wav"
    if not path.is_file():
        raise HTTPException(404)
    if normalize:
        path = _normalized(folder, key)
    # Content-addressed: the same key always holds the same take, so the browser may keep it.
    return FileResponse(path, media_type="audio/wav", headers={"Cache-Control": "private, max-age=86400"})


@router.delete("/{name}/cache")
def clear_cache(name: str):
    shutil.rmtree(_cache_dir(name), ignore_errors=True)
    _forget(name)
    return {"ok": True}


# ---- export --------------------------------------------------------------------------------------
def _timestamp(seconds: float, srt: bool) -> str:
    if srt:
        ms = round(seconds * 1000)
        return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"
    cs = round(seconds * 100)
    return f"{cs // 6000:02d}:{cs // 100 % 60:02d}.{cs % 100:02d}"


def _subtitles(timeline: list[dict], fmt: str) -> str:
    if fmt == "srt":
        return "\n".join(f"{i}\n{_timestamp(t['start'], True)} --> {_timestamp(t['end'], True)}\n"
                         f"{t['item']['role']}: {t['item']['text']}\n" for i, t in enumerate(timeline, 1))
    return "\n".join(f"[{_timestamp(t['start'], False)}]{t['item']['role']}: {t['item']['text']}"
                     for t in timeline) + "\n"


def _pcm16(path: Path, rate: int) -> bytes:
    """Raw mono 16-bit frames of a cached clip at ``rate`` (cached clips already are; others are converted)."""
    try:
        with wavelib.open(str(path), "rb") as stream:
            if stream.getnchannels() == 1 and stream.getsampwidth() == 2 and stream.getframerate() == rate:
                return stream.readframes(stream.getnframes())
    except (wavelib.Error, EOFError):
        pass
    from wrappers._internal.io import resample

    wave, sr = audio.load(path)
    data = audio.wav_bytes(resample(wave, sr, rate), rate)
    with wavelib.open(io.BytesIO(data), "rb") as stream:
        return stream.readframes(stream.getnframes())


def _attachment(filename: str) -> dict:
    from urllib.parse import quote

    return {"Content-Disposition": f"attachment; filename*=UTF-8''{quote(filename)}"}


def _temp_response(path: Path, media_type: str, filename: str) -> FileResponse:
    return FileResponse(path, media_type=media_type, headers=_attachment(filename),
                        background=BackgroundTask(lambda: path.unlink(missing_ok=True)))


@router.post("/{name}/export")
def export(name: str, body: dict):
    project = Project(**body["project"])
    fmt = body.get("format", "wav")
    if fmt not in {"wav", "mp3", "zip", "srt", "lrc"}:
        raise HTTPException(400, f"Unknown format {fmt!r}")
    normalize = bool(body.get("normalize"))
    parsed = _prepare(project)
    folder = _cache_dir(name)
    keys = _cached_keys(folder)
    resolver = _Resolver(project)
    lead, gaps = _gaps(parsed, project)

    clips = []  # (item index, item, cache key, metadata)
    missing = []
    for index, item in enumerate(parsed["items"]):
        if item["kind"] != "speech":
            continue
        key = resolver.resolve(item)["key"]
        meta = _meta(name, folder, key) if key in keys else None
        if meta is None:
            missing.append(item["line"])
            continue
        clips.append((index, item, key, meta))
    if missing:
        shown = ", ".join(map(str, missing[:10])) + (" …" if len(missing) > 10 else "")
        raise HTTPException(409, f"{len(missing)} line(s) not rendered yet: {shown}")
    if not clips:
        raise HTTPException(400, "Nothing to export")

    rate = int(clips[0][3].get("rate") or 44100)
    timeline, cursor = [], lead
    for index, item, key, meta in clips:
        start = cursor
        cursor += float(meta["duration"])
        timeline.append(dict(item=item, start=start, end=cursor))
        cursor += gaps.get(index, 0.0)

    stem = re.sub(r"[\\/:*?\"<>|]+", "_", name)
    if fmt in {"srt", "lrc"}:
        media = "application/x-subrip" if fmt == "srt" else "text/plain"
        return Response(_subtitles(timeline, fmt), media_type=media, headers=_attachment(f"{stem}.{fmt}"))

    source = (lambda key: _normalized(folder, key)) if normalize else (lambda key: folder / f"{key}.wav")
    tmp = folder.parent / f".export-{uuid.uuid4().hex[:8]}"
    if fmt == "zip":
        path = tmp.with_suffix(".zip")
        with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as zf:
            for i, (index, item, key, meta) in enumerate(clips, 1):
                role = re.sub(r"[\\/:*?\"<>|\s]+", "_", item["role"])
                zf.write(source(key), f"{i:04d}_{role}.wav")
            zf.writestr("subtitles.srt", _subtitles(timeline, "srt"), zipfile.ZIP_DEFLATED)
            zf.writestr("subtitles.lrc", _subtitles(timeline, "lrc"), zipfile.ZIP_DEFLATED)
        return _temp_response(path, "application/zip", f"{stem}.zip")

    # Stream clips straight into the output file instead of decoding the whole book into memory.
    path = tmp.with_suffix(".wav")
    with wavelib.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(b"\0\0" * round(lead * rate))
        for index, item, key, meta in clips:
            out.writeframes(_pcm16(source(key), rate))
            out.writeframes(b"\0\0" * round(gaps.get(index, 0.0) * rate))
    if fmt == "wav":
        return _temp_response(path, "audio/wav", f"{stem}.wav")
    if not shutil.which("ffmpeg"):
        path.unlink(missing_ok=True)
        raise HTTPException(400, "MP3 export needs ffmpeg in PATH")
    mp3 = tmp.with_suffix(".mp3")
    try:
        subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(path), "-codec:a", "libmp3lame",
                        "-q:a", "2", str(mp3)], check=True, capture_output=True)
    except subprocess.CalledProcessError as exc:
        mp3.unlink(missing_ok=True)
        raise HTTPException(500, f"ffmpeg failed: {exc.stderr.decode(errors='replace')[-500:]}") from exc
    finally:
        path.unlink(missing_ok=True)
    return _temp_response(mp3, "audio/mpeg", f"{stem}.mp3")
