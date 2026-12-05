"""Batch synthesis: CSV/JSONL/plain lines in, named WAV files plus a ZIP out."""

from __future__ import annotations

import csv
import io
import json
import re
import string
import zipfile

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from . import audio
from .context import check_name, ctx
from .pool import normalize_device
from .synth import PARAM_KEYS, Params, run_synthesis

router = APIRouter(prefix="/api/batch")
_UNSAFE = re.compile(r"[\\/:*?\"<>|\x00-\x1f]+")
_FIELDS = {"id", "text", "voice", "speaker", "language", "model", "seed", *PARAM_KEYS}


def parse_rows(text: str, fmt: str) -> list[dict]:
    text = text.lstrip("﻿")
    rows = []
    if fmt == "jsonl":
        for number, line in enumerate(text.splitlines(), 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except ValueError as exc:
                    raise HTTPException(400, f"Line {number}: {exc}") from exc
    elif fmt == "csv":
        sample = text[:4096]
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",\t;")
        except csv.Error:
            dialect = csv.excel
        rows = [dict(r) for r in csv.DictReader(io.StringIO(text), dialect=dialect)]
    else:
        rows = [dict(text=line.strip()) for line in text.splitlines() if line.strip()]
    out = []
    for index, row in enumerate(rows):
        row = {str(k).strip().lower(): v for k, v in row.items() if k is not None and v not in (None, "")}
        if "speaker" in row and "voice" not in row:
            row["voice"] = str(row.pop("speaker"))
        if not str(row.get("text", "")).strip():
            continue
        clean = {k: v for k, v in row.items() if k in _FIELDS}
        for key in (*PARAM_KEYS,):
            if key in clean:
                try:
                    clean[key] = float(clean[key])
                except (TypeError, ValueError) as exc:
                    raise HTTPException(400, f"Row {index + 1}: {key} must be a number") from exc
        if "seed" in clean:
            clean["seed"] = int(clean["seed"])
        clean.setdefault("id", str(len(out) + 1))
        out.append(clean)
    return out


class ParseRequest(BaseModel):
    text: str
    format: str = "lines"


@router.post("/parse")
def parse(request: ParseRequest):
    return parse_rows(request.text, request.format)


class _Formatter(string.Formatter):
    def get_value(self, key, args, kwargs):
        if isinstance(key, str) and key not in kwargs:
            raise HTTPException(400, f"Unknown template field {{{key}}}")
        return super().get_value(key, args, kwargs)


def filename(template: str, fields: dict) -> str:
    try:
        name = _Formatter().format(template, **fields)
    except (ValueError, IndexError) as exc:
        raise HTTPException(400, f"Invalid template: {exc}") from exc
    name = _UNSAFE.sub("_", name).strip(" .") or "untitled"
    return name if name.lower().endswith(".wav") else name + ".wav"


def template_fields(index: int, row: dict, voice_label: str, model_name: str) -> dict:
    text = str(row["text"]).strip()
    return dict(index=index, id=row.get("id", index), speaker=voice_label, voice=voice_label,
                text_prefix=_UNSAFE.sub("_", text[:12]).strip(), language=row.get("language", ""),
                model=model_name)


class BatchRequest(Params):
    rows: list[dict]
    model: str
    voice: str = "0"
    language: str = "chinese"
    exclude_languages: list[str] = []
    template: str = "{index:04d}_{speaker}.wav"
    seed: int | None = None
    device: str | None = None  # applies to every model the batch uses
    name: str | None = None


@router.post("/preview-names")
def preview_names(request: BatchRequest):
    model = ctx.registry.get(request.model)
    names = []
    for index, row in enumerate(request.rows[:50]):
        names.append(filename(request.template, template_fields(index, row, str(row.get("voice", request.voice)),
                                                                model["name"])))
    return names


@router.post("")
def start(request: BatchRequest):
    if not request.rows:
        raise HTTPException(400, "No rows to synthesize")
    model = ctx.registry.get(request.model)
    filename(request.template, template_fields(0, request.rows[0], request.voice, model["name"]))  # validate early
    normalize_device(request.device)
    defaults = request.model_dump(include=set(PARAM_KEYS))

    def job(task):
        folder = ctx.workspace.batch / task.id
        folder.mkdir(parents=True, exist_ok=True)
        used, failures = set(), 0
        total = len(request.rows)
        # Entries are appended as rows finish, so the page can list (and play) results while the batch runs.
        manifest = folder / "manifest.jsonl"
        manifest.write_text("", encoding="utf-8")

        def record(entry: dict) -> None:
            with manifest.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(entry, ensure_ascii=False) + "\n")

        task.report("batch", 0, total)
        for index, row in enumerate(request.rows):
            if task.cancelled:
                break
            voice = str(row.get("voice", request.voice))
            model_id = row.get("model", request.model)
            label = voice.split(":", 1)[-1]
            try:
                if ":" in voice and not voice.startswith("voice:"):
                    model_name, voice = voice.split(":", 1)
                    found = ctx.registry.find(model_name)
                    if found is None:
                        raise HTTPException(400, f"Unknown model {model_name!r}")
                    model_id = found["id"]
                    label = voice
                params = defaults | {k: row[k] for k in PARAM_KEYS if k in row}
                waveform, rate, seed, loaded = run_synthesis(
                    model_id, str(row["text"]), voice, row.get("language", request.language),
                    request.exclude_languages, params, row.get("seed", request.seed), device=request.device)
                if not voice.startswith("voice:") and voice.strip().isdecimal():
                    label = loaded.tts.speakers.get(str(int(voice)), voice)
                name = filename(request.template, template_fields(index, row, label, loaded.name))
                stem, number = name[:-4], 1
                while name in used:
                    number += 1
                    name = f"{stem}_{number}.wav"
                used.add(name)
                audio.save_wav(folder / name, waveform, rate)
                record(dict(row, file=name, seed=seed, duration=waveform.size(-1) / rate))
            except HTTPException as exc:
                failures += 1
                task.log(f"[{index}] {row.get('id')}: {exc.detail}")
                record(dict(row, error=str(exc.detail)))
            except Exception as exc:  # noqa: BLE001
                failures += 1
                task.log(f"[{index}] {row.get('id')}: {exc}")
                record(dict(row, error=str(exc)))
            task.report("batch", index + 1, total, failed=failures)
        archive = ctx.workspace.batch / f"{task.id}.zip"
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zf:
            for path in sorted(folder.iterdir()):
                zf.write(path, path.name)
        return dict(folder=str(folder), zip=archive.name, files=len(used), failed=failures)

    task = ctx.tasks.submit("batch", request.name or f"Batch × {len(request.rows)}", fn=job)
    return task.to_dict()


@router.get("/{task_id}/zip")
def download(task_id: str):
    path = ctx.workspace.batch / f"{check_name(task_id)}.zip"
    if not path.is_file():
        raise HTTPException(404)
    return FileResponse(path, media_type="application/zip", filename=f"batch_{task_id}.zip")


@router.get("/{task_id}/manifest")
def manifest(task_id: str, start: int = 0):
    """Entries from `start` on. A running batch may have none yet, or a last line still being written (skipped)."""
    folder = ctx.workspace.batch / check_name(task_id)
    path = folder / "manifest.jsonl"
    if not path.is_file():
        if folder.is_dir() or task_id in ctx.tasks.tasks:
            return []
        raise HTTPException(404)
    lines = path.read_text(encoding="utf-8").split("\n")[:-1]  # only lines terminated by a newline are complete
    return [json.loads(line) for line in lines[max(start, 0):] if line.strip()]


@router.get("/{task_id}/file/{name}")
def batch_file(task_id: str, name: str, download: bool = False):
    # Not check_name: template output (e.g. with {text_prefix} and {model}) may exceed its 64-character limit.
    folder = ctx.workspace.batch / check_name(task_id)
    if _UNSAFE.search(name) or name.startswith("."):
        raise HTTPException(400, f"Invalid file name: {name!r}")
    path = folder / name
    if not path.is_file():
        raise HTTPException(404)
    return FileResponse(path, media_type="audio/wav", filename=name if download else None)
