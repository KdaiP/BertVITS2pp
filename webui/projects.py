"""Training projects: import, auto-labeling, review, statistics, preprocessing, training, checkpoints."""

from __future__ import annotations

import json
import math
import re
import shutil
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from . import audio
from .context import check_name, ctx, read_json, read_jsonl, write_json, write_jsonl

router = APIRouter(prefix="/api")
LANGUAGES = ("chinese", "english", "japanese", "korean")
_STEP = re.compile(r"checkpoint_(\d+)\.pt$")
LETTERS = r"[A-Za-zＡ-Ｚａ-ｚ]"
MANAGED = ("filelist_path", "checkpoint_dir", "speaker_map_path", "device")
RESUME_LOCKED = ("batch_size", "seed", "warmup_steps", "min_lr_ratio")
LANGUAGE_ALIASES = {"zh": "chinese", "cn": "chinese", "en": "english", "ja": "japanese", "jp": "japanese",
                    "ko": "korean", "kr": "korean"}


def _project(name: str) -> Path:
    folder = ctx.workspace.project(name)
    if not (folder / "project.json").is_file():
        raise HTTPException(404, f"Unknown project {name!r}")
    return folder


def _meta(folder: Path) -> dict:
    return read_json(folder / "project.json", {}) or {}


def _speakers(folder: Path) -> dict[str, str]:
    return read_json(folder / "speakers.json", {}) or {}


def _checkpoints(folder: Path) -> list[dict]:
    out = []
    for path in (folder / "checkpoints").glob("checkpoint_*.pt"):
        match = _STEP.search(path.name)
        if match:
            stat = path.stat()
            out.append(dict(name=path.name, path=str(path), step=int(match.group(1)), size=stat.st_size,
                            mtime=stat.st_mtime, model_id=_model_id(path)))
    return sorted(out, key=lambda c: c["step"])


def _model_id(path: Path) -> str:
    from .pool import _rel

    return _rel(path)


def _check_gpu_conflict(devices: list[int], unload: bool):
    conflict = ctx.pool.devices_in_use().intersection(devices)
    if not conflict:
        return
    if unload:
        ctx.pool.unload(devices=conflict)
        return
    models = [m["name"] for m in ctx.pool.summary()["models"]
              if m["device"].startswith("cuda:") and int(m["device"][5:]) in conflict]
    raise HTTPException(409, dict(code="gpu_conflict", devices=sorted(conflict), models=models))


def _device_args(devices: list[int]) -> tuple[list[str], dict[str, str]]:
    if not devices:
        return ["--device", "cpu"], {"CUDA_VISIBLE_DEVICES": ""}
    env = {"CUDA_VISIBLE_DEVICES": ",".join(map(str, devices))}
    if len(devices) == 1:
        return ["--device", "cuda:0"], env
    return ["--devices", *map(str, range(len(devices)))], env


def _wrappers(*args) -> list[str]:
    return [ctx.settings.python, "-m", "wrappers", *map(str, args)]


# ---- projects -------------------------------------------------------------------------------------
def _mtime(path: Path) -> float | None:
    try:
        return path.stat().st_mtime
    except OSError:
        return None


def _listing(folder: Path) -> dict:
    """One row of the project list: what the cards and the table show, without reading any audio."""
    meta = _meta(folder)
    counts = {}
    for file in ("labels.jsonl", "reviewed.jsonl", "train.jsonl"):
        if (folder / file).is_file():
            counts[file] = _file_summary(folder / file, False)[0]
    checkpoints = _checkpoints(folder)
    stamps = [_mtime(folder / f) for f in ("project.json", "speakers.json", "labels.jsonl", "reviewed.jsonl",
                                           "train.jsonl", "train.json")]
    stamps += [c["mtime"] for c in checkpoints[-1:]]
    created = meta.get("created")
    active = ctx.tasks.active(project=folder.name)
    return dict(name=folder.name, title=meta.get("title") or folder.name, note=meta.get("note") or "",
                path=str(folder), pinned=bool(meta.get("pinned")), created=created,
                updated=max([s for s in stamps if s] or [created or 0]),
                speakers=len(_speakers(folder)), sources=len(meta.get("sources", [])),
                labels_origin=meta.get("labels_origin"),
                labels=counts.get("labels.jsonl"), reviewed=counts.get("reviewed.jsonl"), train=counts.get("train.jsonl"),
                checkpoints=len(checkpoints), latest_step=checkpoints[-1]["step"] if checkpoints else None,
                checkpoint_bytes=sum(c["size"] for c in checkpoints),
                active=[t.kind for t in active],
                tasks=[dict(id=t.id, kind=t.kind, status=t.status, progress=t.progress) for t in active])


@router.get("/projects")
def list_projects():
    return [_listing(folder) for folder in sorted(ctx.workspace.projects.iterdir())
            if (folder / "project.json").is_file()]


@router.post("/projects")
def create_project(body: dict):
    name = check_name(body["name"], "project")
    folder = ctx.workspace.projects / name
    if (folder / "project.json").exists():
        raise HTTPException(409, "Project exists")
    for sub in ("raw", "clips", "bert", "checkpoints", "exports"):
        (folder / sub).mkdir(parents=True, exist_ok=True)
    meta = dict(created=time.time(), sources=[])
    meta.update(_edits(body))
    write_json(folder / "project.json", meta)
    write_json(folder / "speakers.json", {})
    return get_project(name)


def _edits(body: dict) -> dict:
    """Editable project fields from a request body. The folder name is the project's id and never changes:
    checkpoints, tasks and model references elsewhere point at it, so renaming changes the display title."""
    out = {}
    if "title" in body:
        title = str(body["title"] or "").strip()
        if len(title) > 64:
            raise HTTPException(400, "Title is longer than 64 characters")
        out["title"] = title
    if "note" in body:
        note = str(body["note"] or "").strip()
        if len(note) > 2000:
            raise HTTPException(400, "Note is longer than 2000 characters")
        out["note"] = note
    if "pinned" in body:
        out["pinned"] = bool(body["pinned"])
    return out


@router.patch("/projects/{name}")
def patch_project(name: str, body: dict):
    folder = _project(name)
    edits = _edits(body)
    if not edits:
        raise HTTPException(400, "Nothing to change")
    meta = _meta(folder)
    for key, value in edits.items():
        if value in ("", False):
            meta.pop(key, None)  # an empty title falls back to the folder name
        else:
            meta[key] = value
    write_json(folder / "project.json", meta)
    return _listing(folder)


_summaries: dict[str, tuple[str, int, dict[str, int]]] = {}


def _file_summary(path: Path, speakers: bool) -> tuple[int, dict[str, int]]:
    """(row count, rows per speaker id) of a jsonl file, cached per file version: the project page asks often."""
    stamp = _stamp(path)
    cached = _summaries.get(str(path))
    if cached and cached[0] == stamp:
        return cached[1], cached[2]
    count, counts = 0, {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            count += 1
            if speakers:
                try:
                    sid = json.loads(line).get("speaker_id")
                except ValueError:
                    continue
                if isinstance(sid, int):
                    counts[str(sid)] = counts.get(str(sid), 0) + 1
    _summaries[str(path)] = (stamp, count, counts)
    return count, counts


@router.get("/projects/{name}")
def get_project(name: str):
    folder = _project(name)
    meta = _meta(folder)
    files = {f: (folder / f).is_file() for f in ("labels.jsonl", "review.jsonl", "reviewed.jsonl", "train.jsonl",
                                                    "train.json")}
    counts = {}
    label_counts: dict[str, int] = {}
    for file in ("labels.jsonl", "reviewed.jsonl", "train.jsonl"):
        if files[file]:
            counts[file], speaker_counts = _file_summary(folder / file, file == "labels.jsonl")
            if file == "labels.jsonl":
                label_counts = speaker_counts
    label_speakers = {int(k) for k in label_counts}
    labels, reviewed = folder / "labels.jsonl", folder / "reviewed.jsonl"
    review_stale = files["reviewed.jsonl"] and files["labels.jsonl"] and labels.stat().st_mtime > reviewed.stat().st_mtime
    checkpoints = _checkpoints(folder)
    return dict(name=name, title=meta.get("title") or name, note=meta.get("note") or "", pinned=bool(meta.get("pinned")),
                created=meta.get("created"), path=str(folder), sources=meta.get("sources", []), speakers=_speakers(folder),
                files=files, counts=counts, settings=meta.get("settings", {}),
                labels_origin=meta.get("labels_origin"), imports=meta.get("imports", []),
                import_keep_missing=bool(meta.get("import_keep_missing")),
                label_speakers=sorted(label_speakers), label_speaker_counts=label_counts, review_stale=bool(review_stale),
                checkpoints=len(checkpoints), checkpoint_bytes=sum(c["size"] for c in checkpoints),
                tasks=[t.to_dict() for t in sorted(ctx.tasks.tasks.values(), key=lambda t: -t.created)
                       if t.project == name][:20])


@router.delete("/projects/{name}")
def delete_project(name: str):
    folder = _project(name)
    if ctx.tasks.active(project=name):
        raise HTTPException(409, "Project has active tasks")
    shutil.rmtree(folder)
    ctx.registry.invalidate()
    return {"ok": True}


@router.put("/projects/{name}/sources")
def put_sources(name: str, body: dict):
    folder = _project(name)
    meta = _meta(folder)
    sources = []
    for source in body.get("sources", []):
        path = Path(source["path"]).expanduser()
        if not path.exists():
            raise HTTPException(400, f"Path not found: {path}")
        sid = int(source.get("speaker_id", 0))
        if sid < 0:
            raise HTTPException(400, "speaker_id must be nonnegative")
        sources.append(dict(path=str(path.resolve()), speaker_id=sid))
    meta["sources"] = sources
    write_json(folder / "project.json", meta)
    if "speakers" in body:
        put_speakers(name, body["speakers"])
    return get_project(name)


def _has_audio(path: Path) -> bool:
    for _, _, files in _walk_limited(path):
        if any(Path(f).suffix.lower() in audio.AUDIO_EXTENSIONS for f in files):
            return True
    return False


def _walk_limited(path: Path, limit=20000):
    import os

    seen = 0
    for root, dirs, files in os.walk(path):
        seen += len(files)
        yield root, dirs, files
        if seen > limit:
            return


@router.post("/projects/{name}/sources/scan")
def scan_source(name: str, body: dict):
    """Propose sources for a server path; with split=True each audio subdirectory becomes a speaker."""
    folder = _project(name)
    path = Path(body["path"]).expanduser().resolve()
    if not path.exists():
        raise HTTPException(400, f"Path not found: {path}")
    existing = _meta(folder).get("sources", [])
    speakers = _speakers(folder)
    next_id = max([s["speaker_id"] for s in existing] + [int(k) for k in speakers] + [-1]) + 1
    proposals = []
    subdirs = sorted(p for p in path.iterdir() if p.is_dir() and not p.name.startswith(".")) if path.is_dir() else []
    if body.get("split") and subdirs:
        for sub in subdirs:
            if _has_audio(sub):
                proposals.append(dict(path=str(sub), speaker_id=next_id, speaker=sub.name))
                next_id += 1
    if not proposals:
        proposals.append(dict(path=str(path), speaker_id=next_id if body.get("new_speaker", True) else 0,
                              speaker=path.stem))
    return proposals


@router.post("/projects/{name}/upload")
async def upload_files(name: str, speaker: str = Form(...), files: list[UploadFile] = File(...)):
    folder = _project(name)
    target = folder / "raw" / check_name(speaker, "speaker")
    saved = 0
    for file in files:
        parts = [p for p in Path(file.filename or "").parts if p not in {"", ".", ".."}]
        if not parts or Path(parts[-1]).suffix.lower() not in audio.AUDIO_EXTENSIONS:
            continue
        dest = target.joinpath(*[check_name(p, "file") for p in parts[-3:]])
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("wb") as out:
            while chunk := await file.read(1 << 20):
                out.write(chunk)
        saved += 1
    return dict(path=str(target), saved=saved)


@router.put("/projects/{name}/speakers")
def put_speakers(name: str, speakers: dict):
    folder = _project(name)
    cleaned, used = {}, set()
    for key, value in speakers.items():
        value = str(value or "").strip()
        if not value:
            continue
        if not str(key).isdecimal():
            raise HTTPException(400, f"Invalid speaker ID {key!r}")
        if value.isdigit() or value == "alloy":
            raise HTTPException(400, f"Reserved speaker name {value!r}")
        if value in used:
            raise HTTPException(400, f"Duplicate speaker name {value!r}")
        used.add(value)
        cleaned[str(int(key))] = value
    write_json(folder / "speakers.json", cleaned)
    return cleaned


def _import_rows(source: Path, audio_root: Path | None, speaker_id: int | None = None, exclude: set[int] = frozenset()):
    """Parse a filelist leniently: returns normalized rows plus per-reason counts of skipped lines.

    Rows of speakers in ``exclude`` (deleted in the UI) are dropped silently.

    Relative audio paths resolve against ``audio_root`` (default: the filelist's folder). Missing audio is
    reported separately so the caller can decide whether to keep those rows.
    """
    root = audio_root or source.parent
    rows, invalid = [], {}
    with source.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError
            except ValueError:
                invalid["json"] = invalid.get("json", 0) + 1
                continue
            reason = None
            if not isinstance(row.get("audio_path"), str) or not row["audio_path"].strip():
                reason = "audio_path"
            elif not isinstance(row.get("text"), str) or not row["text"].strip():
                reason = "text"
            language = str(row.get("language", "")).strip().lower()
            language = LANGUAGE_ALIASES.get(language, language)
            if reason is None and language not in LANGUAGES:
                reason = "language"
            sid = speaker_id if speaker_id is not None else row.get("speaker_id")
            if reason is None and (type(sid) is not int or sid < 0):
                reason = "speaker_id"
            if reason:
                invalid[reason] = invalid.get(reason, 0) + 1
                continue
            if sid in exclude:
                continue
            out = dict(audio_path=str((root / row["audio_path"].strip()).resolve()), text=row["text"].strip(),
                       language=language, speaker_id=sid)
            if isinstance(row.get("duration"), (int, float)):
                out["duration"] = row["duration"]
            rows.append(out)
    exists = list(_duration_pool.map(lambda r: Path(r["audio_path"]).is_file(), rows))
    missing = [r["audio_path"] for r, ok in zip(rows, exists) if not ok]
    return rows, exists, invalid, missing


def _import_file(folder: Path, spec: dict) -> tuple[Path, Path | None]:
    source = Path(str(spec.get("path", ""))).expanduser().resolve()
    if not source.is_file():
        raise HTTPException(400, f"File not found: {source}")
    root = str(spec.get("audio_root") or "").strip()
    audio_root = Path(root).expanduser().resolve() if root else None
    if audio_root and not audio_root.is_dir():
        raise HTTPException(400, f"Folder not found: {audio_root}")
    return source, audio_root


def _excluded(spec: dict) -> set[int]:
    return {int(x) for x in spec.get("exclude_speaker_ids") or []}


def _import_specs(body: dict) -> list[dict]:
    specs = body.get("files") or ([{"path": body["path"]}] if body.get("path") else [])
    if not specs:
        raise HTTPException(400, "No filelist given")
    return specs


@router.post("/projects/{name}/import-labels/upload")
async def upload_filelists(name: str, files: list[UploadFile] = File(...)):
    """Store browser-uploaded filelists in the project so they can be inspected and imported by path."""
    folder = _project(name)
    target = folder / "imports"
    target.mkdir(exist_ok=True)
    out = []
    for file in files:
        base = Path(file.filename or "filelist.jsonl").name
        dest = target / check_name(base, "file")
        with dest.open("wb") as stream:
            while chunk := await file.read(1 << 20):
                stream.write(chunk)
        out.append(dict(path=str(dest), name=base))
    return out


@router.post("/projects/{name}/import-labels/inspect")
def inspect_labels(name: str, body: dict):
    """Dry run of an import: row counts, problems and speaker/language distribution per filelist."""
    folder = _project(name)
    result = []
    for spec in _import_specs(body):
        source, audio_root = _import_file(folder, spec)
        rows, _, invalid, missing = _import_rows(source, audio_root, exclude=_excluded(spec))
        languages, speakers = {}, {}
        for row in rows:
            languages[row["language"]] = languages.get(row["language"], 0) + 1
            speakers[row["speaker_id"]] = speakers.get(row["speaker_id"], 0) + 1
        result.append(dict(path=str(source), name=source.name, stem=source.stem, rows=len(rows) + sum(invalid.values()),
                           valid=len(rows) - len(missing), invalid=invalid, missing=len(missing),
                           missing_examples=missing[:3], languages=languages,
                           speaker_ids=sorted(speakers), speaker_counts={str(k): v for k, v in speakers.items()}))
    return result


@router.post("/projects/{name}/import-labels")
def import_labels(name: str, body: dict):
    """Build labels.jsonl from one or more existing filelists.

    Each file may force a single ``speaker_id`` (to merge per-speaker filelists that all use ID 0) and set
    that speaker's name. ``mode="append"`` adds to the current labels (deduplicated by audio path).
    Previous review data is backed up so preprocessing never silently uses stale review results.
    """
    folder = _project(name)
    if ctx.tasks.active(kind="label", project=name):
        raise HTTPException(409, "Auto labeling is running for this project")
    append = body.get("mode") == "append"
    keep_missing = bool(body.get("keep_missing"))
    rows, skipped, names, imports = [], {}, {}, []
    for spec in _import_specs(body):
        source, audio_root = _import_file(folder, spec)
        sid = spec.get("speaker_id")
        sid = None if sid in (None, "") else int(sid)
        if sid is not None and sid < 0:
            raise HTTPException(400, "speaker_id must be nonnegative")
        exclude = _excluded(spec)
        file_rows, exists, invalid, missing = _import_rows(source, audio_root, sid, exclude)
        for reason, count in invalid.items():
            skipped[reason] = skipped.get(reason, 0) + count
        if missing and not keep_missing:
            skipped["missing_audio"] = skipped.get("missing_audio", 0) + len(missing)
            file_rows = [r for r, ok in zip(file_rows, exists) if ok]
        rows += file_rows
        speaker_name = str(spec.get("speaker_name") or "").strip()
        ids = {r["speaker_id"] for r in file_rows} if sid is None else {sid}
        if speaker_name and len(ids) == 1:
            names[str(next(iter(ids)))] = speaker_name
        # The per-file settings are kept so the imported list can be edited and re-applied later.
        imports.append(dict(path=str(source), rows=len(file_rows), audio_root=str(audio_root) if audio_root else None,
                            speaker_id=sid, speaker_name=speaker_name or None,
                            exclude_speaker_ids=sorted(exclude)))
    if append and (folder / "labels.jsonl").is_file():
        rows = read_jsonl(folder / "labels.jsonl") + rows
    seen, unique = set(), []
    for row in reversed(rows):  # later rows win on duplicate audio paths
        if row["audio_path"] not in seen:
            seen.add(row["audio_path"])
            unique.append(row)
    skipped["duplicate"] = len(rows) - len(unique)
    rows = unique[::-1]
    if not rows:
        raise HTTPException(400, "No valid rows to import")
    if names:
        put_speakers(name, _speakers(folder) | names)
    _backup(folder / "labels.jsonl")
    _invalidate_review(folder)
    write_jsonl(folder / "labels.jsonl", rows)
    meta = _meta(folder)
    meta["labels_origin"] = "import"
    meta["imports"] = (meta.get("imports", []) if append else []) + imports
    meta["import_keep_missing"] = keep_missing
    write_json(folder / "project.json", meta)
    return dict(rows=len(rows), skipped={k: v for k, v in skipped.items() if v})


@router.post("/projects/{name}/import-labels/clear")
def clear_imported_labels(name: str):
    """Drop the imported labels (all filelists removed in the UI). Files are backed up, not deleted."""
    folder = _project(name)
    if ctx.tasks.active(kind="label", project=name):
        raise HTTPException(409, "Auto labeling is running for this project")
    meta = _meta(folder)
    if meta.get("labels_origin") != "import":
        raise HTTPException(400, "The current labels were not imported from a filelist")
    _backup(folder / "labels.jsonl")
    _invalidate_review(folder)
    for key in ("labels_origin", "imports", "import_keep_missing"):
        meta.pop(key, None)
    write_json(folder / "project.json", meta)
    return dict(ok=True)


def _drop_speaker_rows(path: Path, sid: int) -> int:
    """Remove one speaker's rows from a jsonl file (backing up the old file); returns how many were removed."""
    if not path.is_file():
        return 0
    rows = read_jsonl(path)
    kept = [r for r in rows if r.get("speaker_id") != sid]
    if len(kept) == len(rows):
        return 0
    _backup(path)
    if kept:
        write_jsonl(path, kept)
    return len(rows) - len(kept)


@router.post("/projects/{name}/speakers/{sid}/delete")
def delete_speaker(name: str, sid: int):
    """Delete a speaker with everything assigned to it: name, audio sources, label and review rows.

    For imported labels, filelists that only hold this speaker are dropped from the import and the others
    remember to skip it, so re-applying the import does not bring the speaker back.
    """
    folder = _project(name)
    if ctx.tasks.active(kind="label", project=name):
        raise HTTPException(409, "Auto labeling is running for this project")
    meta = _meta(folder)
    # Labels first: review files rewritten afterwards stay newer, so they are not flagged as stale.
    labels = _drop_speaker_rows(folder / "labels.jsonl", sid)
    review = _drop_speaker_rows(folder / "review.jsonl", sid)
    _drop_speaker_rows(folder / "reviewed.jsonl", sid)
    imports = []
    for spec in meta.get("imports", []):
        if spec.get("speaker_id") is not None:
            if spec["speaker_id"] != sid:
                imports.append(spec)
            continue
        exclude = set(spec.get("exclude_speaker_ids") or [])
        try:
            source, audio_root = _import_file(folder, spec)
            ids = {r["speaker_id"] for r in _import_rows(source, audio_root, exclude=exclude)[0]}
        except HTTPException:  # source file gone: leave the entry for the user to remove
            imports.append(spec)
            continue
        if ids <= {sid}:
            continue
        if sid in ids:
            spec = dict(spec, exclude_speaker_ids=sorted(exclude | {sid}))
        imports.append(spec)
    if "imports" in meta:
        meta["imports"] = imports
    sources = [s for s in meta.get("sources", []) if s.get("speaker_id") != sid]
    removed_sources = len(meta.get("sources", [])) - len(sources)
    meta["sources"] = sources
    if not (folder / "labels.jsonl").is_file():
        for key in ("labels_origin", "imports", "import_keep_missing"):
            meta.pop(key, None)
    write_json(folder / "project.json", meta)
    speakers = _speakers(folder)
    speakers.pop(str(sid), None)
    write_json(folder / "speakers.json", speakers)
    return dict(labels=labels, review=review, sources=removed_sources)


def _invalidate_review(folder: Path):
    """New labels make earlier review results stale: back them up instead of letting preprocessing use them."""
    _backup(folder / "reviewed.jsonl")
    _backup(folder / "review.jsonl")


def _backup(path: Path):
    if path.is_file():
        path.replace(path.with_name(f"{path.stem}.{time.strftime('%Y%m%d-%H%M%S')}{path.suffix}"))


# ---- labeling -----------------------------------------------------------------------------------
@router.post("/projects/{name}/label")
def start_label(name: str, body: dict):
    folder = _project(name)
    sources = _meta(folder).get("sources", [])
    if not sources:
        raise HTTPException(400, "Add at least one audio source first")
    if (folder / "labels.jsonl").is_file() and not body.get("force"):
        raise HTTPException(409, dict(code="labels_exist"))
    devices = [int(d) for d in body.get("devices", [])]
    _check_gpu_conflict(devices, bool(body.get("unload")))
    _backup(folder / "labels.jsonl")
    device_args, env = _device_args(devices)
    cmd = _wrappers("label", *[s["path"] for s in sources], "--speaker-id", *[s["speaker_id"] for s in sources],
                    "--output-audio-dir", folder / "clips", "--output-filelist-path", folder / "labels.jsonl",
                    "--max-duration", float(body.get("max_duration", 20.0)),
                    "--batch-size", int(body.get("batch_size", 8)),
                    "--prefetch-workers", int(body.get("prefetch_workers", 2)),
                    "--slice-short-audio" if body.get("slice_short_audio", True) else "--no-slice-short-audio",
                    *device_args)
    if body.get("compile_asr"):
        cmd.append("--compile-asr")
    if body.get("asr_model_path"):
        cmd += ["--asr-model-path", body["asr_model_path"]]
    task = ctx.tasks.submit("label", f"{name} · label", cmd=cmd, devices=devices, project=name, env=env)
    _invalidate_review(folder)
    _save_settings(folder, "label", body)
    meta = _meta(folder)
    meta["labels_origin"] = "label"
    meta.pop("imports", None)
    meta.pop("import_keep_missing", None)
    write_json(folder / "project.json", meta)
    return task.to_dict()


def _save_settings(folder: Path, key: str, body: dict):
    meta = _meta(folder)
    meta.setdefault("settings", {})[key] = {k: v for k, v in body.items() if k not in {"force", "unload"}}
    write_json(folder / "project.json", meta)


# ---- review -------------------------------------------------------------------------------------
_duration_pool = ThreadPoolExecutor(16, thread_name_prefix="duration")


def _with_durations(rows: list[dict]) -> list[dict]:
    missing = [r for r in rows if not isinstance(r.get("duration"), (int, float))]

    def measure(row):
        try:
            row["duration"] = audio.duration(Path(row["audio_path"]))
        except OSError:
            row["duration"] = None

    list(_duration_pool.map(measure, missing))
    return rows


def _rules(folder: Path) -> dict:
    prep = _meta(folder).get("settings", {}).get("preprocess", {})
    return dict(min_duration=float(prep.get("min_duration", 0.5)), max_duration=float(prep.get("max_duration", 20.0)),
                min_train_duration=32 * 512 / 44100, letters=LETTERS, languages=list(LANGUAGES))


def _stamp(path: Path) -> str | None:
    """Identity of a file version. Writes replace the file atomically, so the inode changes on every write."""
    try:
        st = path.stat()
    except OSError:
        return None
    return f"{st.st_ino}:{st.st_mtime_ns}:{st.st_size}"


class _Review:
    """review.jsonl as parsed rows plus their serialized lines (and reviewed.jsonl lines), for one file version.

    A one-row edit then patches two lines and writes the joined text, instead of the browser re-uploading and the
    server re-parsing and re-serializing every row."""

    def __init__(self, stamp: str | None, rows: list[dict]):
        self.stamp = stamp
        self.rows = rows
        self.lines = [_line(r) for r in rows]
        self.kept = [_kept_line(r) for r in rows]

    def set(self, index: int, row: dict):
        self.rows[index] = row
        self.lines[index] = _line(row)
        self.kept[index] = _kept_line(row)

    def write(self, folder: Path):
        _write_text(folder / "review.jsonl", "".join(self.lines))
        _write_text(folder / "reviewed.jsonl", "".join(k for k in self.kept if k))
        self.stamp = _stamp(folder / "review.jsonl")


_reviews: dict[str, _Review] = {}
_review_lock = threading.Lock()


def _line(row: dict) -> str:
    return json.dumps(row, ensure_ascii=False) + "\n"


def _kept_line(row: dict) -> str | None:
    if row["discarded"] or not row["text"]:
        return None
    return _line({k: row[k] for k in ("audio_path", "text", "language", "speaker_id")})


def _write_text(path: Path, text: str):
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _review_row(row: dict) -> dict:
    return dict(audio_path=row["audio_path"], text=str(row.get("text", "")).strip(),
                language=row.get("language", "chinese"), speaker_id=int(row.get("speaker_id", 0)),
                duration=row.get("duration"), discarded=bool(row.get("discarded")))


def _cached_review(folder: Path) -> _Review | None:
    """The cached review for the file on disk now (re-read when anything else wrote it); None if there is none."""
    stamp = _stamp(folder / "review.jsonl")
    if stamp is None:
        _reviews.pop(str(folder), None)
        return None
    cached = _reviews.get(str(folder))
    if cached is None or cached.stamp != stamp:
        rows = read_jsonl(folder / "review.jsonl")
        if not all(r.get("audio_path") for r in rows):  # not written by this server: row indexes may not line up
            return None
        cached = _reviews[str(folder)] = _Review(stamp, [_review_row(r) for r in rows])
    return cached


@router.get("/projects/{name}/review")
def get_review(name: str, source: str = "auto"):
    folder = _project(name)
    review, labels = folder / "review.jsonl", folder / "labels.jsonl"
    revision = None
    if source != "labels" and review.is_file():
        revision = _stamp(review)
        rows = read_jsonl(review)
        origin = "review"
    elif labels.is_file():
        rows = [dict(r, discarded=False) for r in read_jsonl(labels)]
        origin = "labels"
    else:
        rows, origin = [], None
    rows = _with_durations(rows)
    stale = review.is_file() and labels.is_file() and labels.stat().st_mtime > review.stat().st_mtime
    # ``revision`` identifies the review.jsonl these rows came from: PATCH edits apply only to that version.
    return dict(rows=rows, origin=origin, stale=stale, rules=_rules(folder), speakers=_speakers(folder),
                revision=revision)


@router.put("/projects/{name}/review")
def put_review(name: str, body: dict):
    """Replace the whole review (first save, reload from labels, or a client whose copy is out of date)."""
    folder = _project(name)
    rows = [_review_row(row) for row in body.get("rows", []) if row.get("audio_path")]
    with _review_lock:
        review = _Review(None, rows)
        review.write(folder)
        _reviews[str(folder)] = review
    return dict(rows=len(rows), kept=sum(1 for k in review.kept if k), revision=review.stamp)


@router.patch("/projects/{name}/review")
def patch_review(name: str, body: dict):
    """Apply edited rows ``{revision, changes: [{index, row}]}`` to the review.jsonl version ``revision``.

    409 ``review_changed`` when the file is not that version any more (or a row does not match): the client then
    saves its full copy, as before."""
    folder = _project(name)
    with _review_lock:
        review = _cached_review(folder)
        if review is None or review.stamp != body.get("revision"):
            raise HTTPException(409, dict(code="review_changed", message="The review file changed on the server"))
        changes = []
        for change in body.get("changes", []):
            index, row = change.get("index"), change.get("row") or {}
            if not isinstance(index, int) or not 0 <= index < len(review.rows) \
                    or review.rows[index]["audio_path"] != row.get("audio_path"):
                raise HTTPException(409, dict(code="review_changed", message=f"Row {index} does not match"))
            changes.append((index, _review_row(row)))
        try:
            for index, row in changes:
                review.set(index, row)
            if changes or not (folder / "reviewed.jsonl").is_file():
                review.write(folder)
        except Exception:
            _reviews.pop(str(folder), None)  # the cache may now differ from the file
            raise
        return dict(rows=len(review.rows), kept=sum(1 for k in review.kept if k), revision=review.stamp)


@router.post("/projects/{name}/review/discard")
def discard_rows(name: str, body: dict):
    """Mark clips as discarded (or restore them) without opening the review page.

    Either ``audio_paths`` lists the clips, or ``suspects`` ({fast, slow, kind}) selects every speech-rate outlier.
    """
    folder = _project(name)
    discarded = bool(body.get("discarded", True))
    if isinstance(body.get("suspects"), dict):
        sel = body["suspects"]
        fast, slow = _rate_thresholds(folder, sel.get("fast"), sel.get("slow"))
        kind = sel.get("kind", "all")
        paths = {r["audio_path"] for r in _compute_stats(name, fast, slow)["suspects"]["rows"]
                 if kind == "all" or r["kind"] == kind}
    else:
        paths = {str(p) for p in body.get("audio_paths", [])}
    if not paths:
        return dict(changed=0, audio_paths=[])
    rows = get_review(name)["rows"]
    changed = []
    for row in rows:
        row["text"] = row.get("text") or ""
        if row["audio_path"] in paths and bool(row.get("discarded")) != discarded:
            row["discarded"] = discarded
            changed.append(row["audio_path"])
    if changed:
        put_review(name, dict(rows=rows))
    return dict(changed=len(changed), audio_paths=changed)


_SPEECH_CHARS = re.compile(r"[\W_]+")
RATE_FAST, RATE_SLOW = 2.0, 0.2  # default speech-rate outliers, relative to the language's median chars/s
SUSPECT_LIMIT = 200


def _rate_thresholds(folder: Path, fast: float | None = None, slow: float | None = None) -> tuple[float, float]:
    """Outlier thresholds: explicit values are validated and remembered per project, otherwise the saved ones."""
    saved = _meta(folder).get("settings", {}).get("stats", {})
    if fast is None and slow is None:
        return float(saved.get("rate_fast", RATE_FAST)), float(saved.get("rate_slow", RATE_SLOW))
    fast = float(saved.get("rate_fast", RATE_FAST) if fast is None else fast)
    slow = float(saved.get("rate_slow", RATE_SLOW) if slow is None else slow)
    if not (1 < fast <= 100) or not (0 < slow < 1):
        raise HTTPException(400, "Speech-rate thresholds must satisfy fast > 1 and 0 < slow < 1")
    _save_settings(folder, "stats", dict(rate_fast=fast, rate_slow=slow))
    return fast, slow


def _quantiles(values: list[float]) -> dict | None:
    if not values:
        return None
    ordered = sorted(values)

    def q(p: float) -> float:
        pos = (len(ordered) - 1) * p
        low = int(pos)
        high = min(low + 1, len(ordered) - 1)
        return ordered[low] + (ordered[high] - ordered[low]) * (pos - low)

    return dict(min=ordered[0], p10=q(0.1), median=q(0.5), mean=sum(ordered) / len(ordered), p90=q(0.9),
                max=ordered[-1])


def _bin_width(top: float) -> float:
    for width in (0.25, 0.5, 1.0, 2.0, 5.0):
        if top / width <= 40:
            return width
    return float(math.ceil(top / 40))


def _row_issue(row: dict, rules: dict, letters: re.Pattern) -> str | None:
    """Why preprocessing/training would drop a kept row, mirroring the review page's warnings."""
    value = row.get("duration")
    if not isinstance(value, (int, float)):
        return "unreadable"
    if value <= rules["min_train_duration"]:
        return "too_short_train"
    if value < rules["min_duration"]:
        return "too_short"
    if value > rules["max_duration"]:
        return "too_long"
    if row.get("language") != "english" and letters.search(row["text"]):
        return "letters"
    return None


@router.get("/projects/{name}/stats")
def stats(name: str, fast: float | None = None, slow: float | None = None):
    folder = _project(name)
    fast, slow = _rate_thresholds(folder, fast, slow)
    result = _compute_stats(name, fast, slow)
    result["suspects"]["rows"] = result["suspects"]["rows"][:SUSPECT_LIMIT]
    return result


def _compute_stats(name: str, fast: float, slow: float) -> dict:
    data = get_review(name)
    rows, rules = data["rows"], data["rules"]
    letters = re.compile(LETTERS)
    names = data["speakers"]

    def blank():
        return dict(count=0, duration=0.0)

    groups = dict(usable=blank(), filtered=blank(), empty=blank(), discarded=blank())
    issues: dict[str, dict] = {}
    speakers: dict[int, dict] = {}
    languages: dict[str, dict] = {}
    usable, kept_durations = [], []
    for row in rows:
        row["text"] = str(row.get("text") or "").strip()
        value = row["duration"] if isinstance(row.get("duration"), (int, float)) else 0.0
        sid = row.get("speaker_id", 0)
        spk = speakers.setdefault(sid, dict(id=sid, name=names.get(str(sid)), total=0, kept=0, duration=0.0,
                                            usable=0, usable_duration=0.0, filtered=0, languages={}))
        spk["total"] += 1
        if row.get("discarded"):
            group = "discarded"
        elif not row["text"]:
            group = "empty"
        else:
            spk["kept"] += 1
            spk["duration"] += value
            if value:
                kept_durations.append(value)
            issue = _row_issue(row, rules, letters)
            if issue:
                group = "filtered"
                spk["filtered"] += 1
                entry = issues.setdefault(issue, blank())
                entry["count"] += 1
                entry["duration"] += value
            else:
                group = "usable"
                usable.append(row)
                spk["usable"] += 1
                spk["usable_duration"] += value
                lang = row.get("language") or "unknown"
                spk["languages"][lang] = spk["languages"].get(lang, 0) + 1
                entry = languages.setdefault(lang, dict(blank(), chars=0, rates=[]))
                entry["count"] += 1
                entry["duration"] += value
                chars = len(_SPEECH_CHARS.sub("", row["text"]))
                entry["chars"] += chars
                if value >= 1.0 and chars:
                    entry["rates"].append(chars / value)
                    row["_rate"] = chars / value
        groups[group]["count"] += 1
        groups[group]["duration"] += value

    # Speech-rate outliers usually mean the transcript does not match the audio (ASR misses or hallucinations).
    medians = {lang: (_quantiles(e["rates"]) or {}).get("median") for lang, e in languages.items()}
    suspects = []
    for row in usable:
        rate, median = row.get("_rate"), medians.get(row.get("language") or "unknown")
        if not rate or not median:
            continue
        ratio = rate / median
        if ratio >= fast or ratio <= slow:
            suspects.append(dict(audio_path=row["audio_path"], text=row["text"], duration=row["duration"],
                                 speaker_id=row.get("speaker_id", 0), language=row.get("language"),
                                 rate=rate, ratio=ratio, kind="fast" if ratio > 1 else "slow"))
    suspects.sort(key=lambda s: -abs(math.log(s["ratio"])))

    top = max(kept_durations, default=0.0)
    width = _bin_width(top) if top else 1.0
    size = int(top // width) + 1 if kept_durations else 0
    counts, seconds = [0] * size, [0.0] * size
    for value in kept_durations:
        index = min(size - 1, int(value // width))
        counts[index] += 1
        seconds[index] += value

    language_out = {}
    for lang, entry in languages.items():
        rate = _quantiles(entry.pop("rates"))
        language_out[lang] = dict(entry, rate=rate and dict(p10=rate["p10"], median=rate["median"], p90=rate["p90"]))
    kept = groups["usable"]["count"] + groups["filtered"]["count"]
    return dict(
        total=len(rows), kept=kept, discarded=len(rows) - kept, duration=sum(kept_durations),
        usable=groups["usable"], groups=groups, issues=issues,
        out_of_range=sum(issues.get(k, {}).get("count", 0) for k in ("too_short", "too_long", "too_short_train")),
        durations=_quantiles(kept_durations), histogram=dict(width=width, bins=counts, seconds=seconds),
        speakers=sorted(speakers.values(), key=lambda e: e["id"]), languages=language_out,
        suspects=dict(count=len(suspects), fast=fast, slow=slow, default_fast=RATE_FAST, default_slow=RATE_SLOW,
                      fast_count=sum(s["kind"] == "fast" for s in suspects), rows=suspects),
        rules=rules, origin=data["origin"], stale=data["stale"])


# ---- preprocess ---------------------------------------------------------------------------------
@router.post("/projects/{name}/preprocess")
def start_preprocess(name: str, body: dict):
    folder = _project(name)
    choice = body.get("source", "auto")
    if choice == "labels":
        source = folder / "labels.jsonl"
    elif choice == "reviewed":
        source = folder / "reviewed.jsonl"
    else:
        source = folder / "reviewed.jsonl"
        if not source.is_file():
            source = folder / "labels.jsonl"
    if not source.is_file():
        raise HTTPException(400, f"No labels to preprocess ({source.name} not found)")
    if _checkpoints(folder) and not body.get("force"):
        raise HTTPException(409, dict(code="checkpoints_exist"))
    devices = [int(d) for d in body.get("devices", [])]
    _check_gpu_conflict(devices, bool(body.get("unload")))
    device_args, env = _device_args(devices)
    cmd = _wrappers("preprocess", source, "--output-bert-dir", folder / "bert",
                    "--output-filelist-path", folder / "train.jsonl",
                    "--min-duration", float(body.get("min_duration", 0.5)),
                    "--max-duration", float(body.get("max_duration", 20.0)),
                    "--batch-size", int(body.get("batch_size", 32)),
                    "--prefetch-workers", int(body.get("prefetch_workers", 2)), *device_args)
    if ctx.workspace.dictionary.is_file():
        cmd += ["--dictionary-path", str(ctx.workspace.dictionary)]
    if ctx.settings.bert_model_path:
        cmd += ["--bert-model-path", ctx.settings.bert_model_path]
    task = ctx.tasks.submit("preprocess", f"{name} · preprocess", cmd=cmd, devices=devices, project=name, env=env)
    _save_settings(folder, "preprocess", body)
    return task.to_dict()


# ---- training -----------------------------------------------------------------------------------
_schema_cache: tuple[float, list[dict]] | None = None


def train_fields() -> list[dict]:
    """TrainConfig fields read from wrappers/trainer.py source.

    Parsing (instead of importing) keeps numba/tensorboard out of the web process, whose forks
    for task subprocesses would otherwise trip numba's TBB fork warnings. New dataclass fields
    appear in the form automatically.
    """
    import ast

    global _schema_cache
    source = ctx.settings.repo_root / "wrappers" / "trainer.py"
    mtime = source.stat().st_mtime
    if _schema_cache and _schema_cache[0] == mtime:
        return _schema_cache[1]
    from wrappers._internal import io as io_constants

    tree = ast.parse(source.read_text(encoding="utf-8"))
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "TrainConfig")
    out = []
    for item in node.body:
        if not isinstance(item, ast.AnnAssign) or not isinstance(item.target, ast.Name):
            continue
        annotation = ast.unparse(item.annotation).replace(" ", "")
        parts = annotation.split("|")
        optional = "None" in parts or annotation.startswith("Optional[")
        base = next((p for p in parts if p != "None"), "str").removeprefix("Optional[").rstrip("]")
        if item.value is None:
            default = None
        elif isinstance(item.value, ast.Name):
            default = getattr(io_constants, item.value.id, None)
        else:
            try:
                default = ast.literal_eval(item.value)
            except ValueError:
                default = None
        out.append(dict(name=item.target.id, type=base if base in {"int", "float", "bool"} else "str",
                        optional=optional, default=default))
    _schema_cache = (mtime, out)
    return out


@router.get("/train/schema")
def train_schema():
    return [dict(f, managed=f["name"] in MANAGED, locked_on_resume=f["name"] in RESUME_LOCKED) for f in train_fields()]


def _default_config(folder: Path) -> dict:
    config = {f["name"]: f["default"] for f in train_fields()}
    config.update(filelist_path=str(folder / "train.jsonl"), checkpoint_dir=str(folder / "checkpoints"),
                  speaker_map_path=str(folder / "speakers.json"), device="auto")
    if config.get("pretrained_model_path"):
        config["pretrained_model_path"] = str((ctx.settings.repo_root / config["pretrained_model_path"]).resolve())
    return config


def _train_state(folder: Path, config: dict) -> dict:
    checkpoint_dir = Path(config.get("checkpoint_dir") or folder / "checkpoints")
    latest = None
    for path in checkpoint_dir.glob("checkpoint_*.pt"):
        match = _STEP.search(path.name)
        if match and (latest is None or int(match.group(1)) > latest[0]):
            latest = (int(match.group(1)), path)
    if latest:
        meta = ctx.registry._cached(ctx.registry.get(_model_id(latest[1]))) or ctx.registry.read_meta(_model_id(latest[1]))
        locked = dict(meta.get("train_config") or {})
        return dict(mode="resume", step=latest[0], checkpoint=str(latest[1]), locked=locked,
                    world_size=meta.get("world_size"))
    pretrained = config.get("pretrained_model_path")
    if pretrained and Path(pretrained).is_file():
        return dict(mode="finetune", locked={}, world_size=None)
    return dict(mode="scratch", locked={}, world_size=None)


@router.get("/projects/{name}/train")
def get_train(name: str):
    folder = _project(name)
    config = _default_config(folder) | (read_json(folder / "train.json", {}) or {})
    settings = _meta(folder).get("settings", {}).get("train", {})
    return dict(config=config, state=_train_state(folder, config), checkpoints=_checkpoints(folder),
                devices=settings.get("devices"), keep_last=settings.get("keep_last", 0),
                dataset=(folder / "train.jsonl").is_file())


def _dataset_speakers(path: Path) -> int:
    top = -1
    for row in read_jsonl(path):
        if isinstance(row.get("speaker_id"), int):
            top = max(top, row["speaker_id"])
    return top + 1


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _retention(keep: int, checkpoint_dir: Path):
    def hook(task, event):
        if event.get("event") != "checkpoint" or keep <= 0:
            return
        ckpts = sorted((int(m.group(1)), p) for p in checkpoint_dir.glob("checkpoint_*.pt")
                       if (m := _STEP.search(p.name)))
        for _, path in ckpts[:-keep]:
            path.unlink(missing_ok=True)
            task.log(f"[webui] removed old checkpoint {path.name} (keep last {keep})")

    return hook


@router.post("/projects/{name}/train")
def start_train(name: str, body: dict):
    folder = _project(name)
    if ctx.tasks.active(kind="train", project=name):
        raise HTTPException(409, "Training is already running for this project")
    known = {f["name"]: f for f in train_fields()}
    config = _default_config(folder)
    for key, value in (body.get("config") or {}).items():
        if key not in known:
            continue
        kind, optional = known[key]["type"], known[key]["optional"]
        if value in ("", None):
            if not optional:
                raise HTTPException(400, f"{key} is required")
            config[key] = None
            continue
        try:
            config[key] = {"int": int, "float": float, "bool": bool}.get(kind, str)(value)
        except (TypeError, ValueError) as exc:
            raise HTTPException(400, f"{key}: {exc}") from exc
    devices = [int(d) for d in body.get("devices", [])]
    config["device"] = "auto" if devices else "cpu"
    filelist = Path(config["filelist_path"])
    if not filelist.is_file():
        raise HTTPException(400, "Run preprocessing first (train.jsonl not found)")
    state = _train_state(folder, config)
    if state["mode"] == "resume":
        for key, value in state["locked"].items():
            if config.get(key) != value:
                raise HTTPException(400, f"Resume requires the original {key} = {value}")
        if state.get("world_size") and state["world_size"] != max(1, len(devices)):
            raise HTTPException(400, f"Resume requires {state['world_size']} GPU(s)")

    # Disk pre-check: free space vs. threshold and the expected checkpoint footprint.
    usage = shutil.disk_usage(folder)
    keep = int(body.get("keep_last") or 0)
    saves = keep or math.ceil(config["max_steps"] / config["save_interval"])
    estimate = saves * 2.0 * 2**30
    threshold = float(ctx.prefs.get("disk_warn_gb", 20)) * 2**30
    if (usage.free < threshold or usage.free < estimate) and not body.get("force"):
        raise HTTPException(409, dict(code="low_disk", free=usage.free, estimate=estimate))
    _check_gpu_conflict(devices, bool(body.get("unload")))

    # Keep only names for speaker IDs that exist in the dataset (load_speakers rejects others).
    speakers = _speakers(folder)
    count = _dataset_speakers(filelist)
    effective = folder / ".train_speakers.json"
    write_json(effective, {k: v for k, v in speakers.items() if int(k) < count})
    write_json(folder / "train.json", config)
    run_config = dict(config, speaker_map_path=str(effective) if config.get("speaker_map_path") else None)
    write_json(folder / ".train_run.json", run_config)

    env = {"CUDA_VISIBLE_DEVICES": ",".join(map(str, devices))}
    if len(devices) > 1:
        cmd = [ctx.settings.python, "-m", "torch.distributed.run", "--nnodes=1", f"--nproc-per-node={len(devices)}",
               "--master-addr=127.0.0.1", f"--master-port={_free_port()}", "-m", "wrappers", "train",
               "--config", str(folder / ".train_run.json")]
    else:
        cmd = _wrappers("train", "--config", folder / ".train_run.json")
    task = ctx.tasks.submit("train", f"{name} · {state['mode']}", cmd=cmd, devices=devices, project=name, env=env,
                            meta=dict(mode=state["mode"], keep_last=keep, max_steps=config["max_steps"]),
                            hooks=[_retention(keep, Path(config["checkpoint_dir"]))])
    _save_settings(folder, "train", dict(devices=devices, keep_last=keep))
    return task.to_dict()


_accumulators: dict[str, object] = {}
_acc_lock = threading.Lock()
# Per train task: (bytes of events.jsonl consumed, {tag: {step: value}}) parsed from its progress events.
_live: dict[str, tuple[int, dict[str, dict[int, float]]]] = {}


def _tensorboard_scalars(logdir: Path) -> dict[str, dict[int, float]]:
    if not any(logdir.glob("events.out.tfevents.*")):
        return {}
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    acc = _accumulators.get(str(logdir))
    if acc is None:
        acc = _accumulators[str(logdir)] = EventAccumulator(str(logdir), size_guidance={"scalars": 0})
    acc.Reload()
    # Later runs (resume) override purged steps.
    return {tag: {e.step: e.value for e in acc.Scalars(tag)} for tag in acc.Tags().get("scalars", [])}


def _live_scalars(task) -> dict[str, dict[int, float]]:
    """Scalars from a train task's progress events.

    The trainer reports the same averages it writes to TensorBoard, but immediately, while SummaryWriter only
    flushes every two minutes (and loses the tail if the process is killed).
    """
    offset, series = _live.get(task.id, (0, {}))
    try:
        with task.events_path.open("rb") as stream:
            stream.seek(offset)
            chunk = stream.read()
    except OSError:
        return series
    end = chunk.rfind(b"\n") + 1
    for line in chunk[:end].splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if event.get("event") != "progress" or "metrics" not in event:
            continue
        step = int(event["completed"])
        for key, value in event["metrics"].items():
            series.setdefault("train/" + key, {})[step] = value
        if "lr" in event:
            series.setdefault("train/lr", {})[step] = event["lr"]
    _live[task.id] = (offset + end, series)
    return series


def _finite(value: float) -> float | None:
    return value if math.isfinite(value) else None  # NaN / inf are not valid JSON


@router.get("/projects/{name}/metrics")
def metrics(name: str, points: int = 5000, since: int | None = None):
    """Training scalars per tag as [[step, value], ...], sorted by step.

    `since` returns only points after that step (incremental polling); `run` identifies the latest train task, so
    a client holding data from another run knows to fetch everything again.
    """
    folder = _project(name)
    config = _default_config(folder) | (read_json(folder / "train.json", {}) or {})
    logdir = Path(config.get("tensorboard_dir") or config["checkpoint_dir"])
    runs = [t for t in ctx.tasks.tasks.values() if t.kind == "train" and t.project == name]
    latest = max(runs, key=lambda t: t.created, default=None)
    with _acc_lock:
        merged = _tensorboard_scalars(logdir)
        live = _live_scalars(latest) if latest else {}
        for tag, values in live.items():
            # The latest run supersedes whatever TensorBoard holds from its first logged step on.
            start = min(values)
            kept = {s: v for s, v in merged.get(tag, {}).items() if s < start}
            merged[tag] = kept | values
        out = {}
        for tag, values in merged.items():
            series = sorted(values.items())
            if since is not None:
                out[tag] = [[s, _finite(v)] for s, v in series if s > since]
                continue
            stride = max(1, math.ceil(len(series) / points))
            sampled = series[::stride]
            if series and sampled[-1] != series[-1]:
                sampled.append(series[-1])
            out[tag] = [[s, _finite(v)] for s, v in sampled]
    last = max((pts[-1][0] for pts in out.values() if pts), default=since)
    return dict(scalars=out, run=latest.id if latest else None, last=last,
                live=bool(latest and latest.status in {"queued", "running"}))


@router.get("/projects/{name}/checkpoints")
def list_checkpoints(name: str):
    folder = _project(name)
    exports = []
    for path in sorted((folder / "exports").glob("*.pt")):
        stat = path.stat()
        exports.append(dict(name=path.name, path=str(path), size=stat.st_size, mtime=stat.st_mtime,
                            model_id=_model_id(path)))
    return dict(checkpoints=_checkpoints(folder), exports=exports)


@router.post("/projects/{name}/export")
def export_checkpoint(name: str, body: dict):
    folder = _project(name)
    source = folder / "checkpoints" / check_name(body["checkpoint"], "checkpoint")
    if not source.is_file():
        raise HTTPException(404)
    step = _STEP.search(source.name).group(1)
    target = folder / "exports" / f"{name}_{step}.pt"
    cmd = _wrappers("export", source, target)
    speakers = _speakers(folder)
    if speakers:
        effective = folder / f".export_speakers_{step}.json"
        meta = ctx.registry._cached(ctx.registry.get(_model_id(source)))
        limit = meta.get("num_speakers") if meta else None
        write_json(effective, {k: v for k, v in speakers.items() if limit is None or int(k) < limit})
        cmd += ["--speaker-map", str(effective)]
    task = ctx.tasks.submit("export", f"{name} · export {step}", cmd=cmd, project=name, meta=dict(target=str(target)),
                            events=False)
    return task.to_dict()


@router.delete("/projects/{name}/checkpoints/{file}")
def delete_checkpoint(name: str, file: str):
    folder = _project(name)
    for sub in ("checkpoints", "exports"):
        path = folder / sub / check_name(file, "file")
        if path.is_file() and path.suffix == ".pt":
            path.unlink()
            ctx.registry.invalidate()
            return {"ok": True}
    raise HTTPException(404)


@router.get("/projects/{name}/exports/{file}")
def download_export(name: str, file: str):
    path = _project(name) / "exports" / check_name(file, "file")
    if not path.is_file():
        raise HTTPException(404)
    return FileResponse(path, filename=path.name)
