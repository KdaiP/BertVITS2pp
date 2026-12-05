"""Checkpoint discovery and the resident inference model pool."""

from __future__ import annotations

import asyncio
import gc
import gzip
import json
import os
import re
import shutil
import threading
import time
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response

from .context import check_name, ctx, read_json, write_json

router = APIRouter(prefix="/api/models")
_STEP = re.compile(r"checkpoint_(\d+)\.pt$")
_SKIP_DIRS = {"bert", "clips", "raw", "node_modules", ".git", "__pycache__", "history", "uploads", "voices"}


def _rel(path: Path) -> str:
    return _rel_resolved(path.resolve(), ctx.settings.repo_root)


def _rel_resolved(path: Path, repo: Path) -> str:
    try:
        return path.relative_to(repo).as_posix()
    except ValueError:
        return str(path)


def display_name(path: Path) -> str:
    parts = path.parts if path.is_absolute() else path.resolve().parts
    match = _STEP.search(path.name)
    if match:
        parent = path.parent.name
        if parent == "checkpoints" and len(parts) > 2:  # workspace/projects/<p>/checkpoints
            parent = path.parent.parent.name
        return f"{parent}@{match.group(1)}"
    if path.name == "checkpoint.pt":
        return path.parent.name
    return path.stem


class ModelRegistry:
    """Lists *.pt files under the scan roots; reads checkpoint metadata lazily and caches it on disk.

    The listing is cached: ``revision`` increases whenever its content changes (a scan finds different files, or
    a metadata read finishes), and clients refetch only then. ``invalidate()`` schedules a background rescan.
    """

    RESCAN_AFTER = 60.0  # seconds; stale listings are rescanned in the background to pick up files copied in by hand

    def __init__(self):
        self.cache_path = ctx.workspace.cache / "model_meta.json"
        self.meta: dict[str, dict] = read_json(self.cache_path, {}) or {}
        self._lock = threading.Lock()
        self._scan_lock = threading.Lock()
        self._executor = ThreadPoolExecutor(2, thread_name_prefix="model-meta")
        self._scanner = ThreadPoolExecutor(1, thread_name_prefix="model-scan")
        self._pending: set[str] = set()
        self._models: dict[str, dict] = {}
        self._list: list[dict] = []
        self._scanned_paths: set[str] = set()
        self._scanned_at = 0.0
        self._dirty = True
        self._rescan_queued = False
        self.revision = 0
        self._encoded: tuple[tuple, bytes] | None = None  # last GET /api/models body and what it encodes

    def roots(self) -> list[Path]:
        disabled = disabled_roots()
        roots = [p for root in builtin_roots() if root["key"] not in disabled for p in root["paths"]]
        roots += [Path(p) for p in model_dirs()]
        return roots

    def _walk(self, root: Path, depth=3):
        """Yield resolved .pt paths. Only the root and symlinks are resolved (each resolve stats every path
        component, which is slow on network filesystems); scandir entries carry their type without a stat."""
        root = Path(root)
        if root.suffix == ".pt" and root.is_file():  # a single file added as a root
            yield root.resolve()
            return
        if depth < 0 or not root.is_dir():
            return
        yield from self._walk_dir(root.resolve(), depth)

    def _walk_dir(self, folder: Path, depth: int):
        try:
            with os.scandir(folder) as it:
                entries = list(it)
        except OSError:
            return
        for entry in entries:
            try:
                is_dir = entry.is_dir()
                link = entry.is_symlink()
            except OSError:
                continue
            path = Path(entry.path)
            if is_dir:
                if depth > 0 and entry.name not in _SKIP_DIRS and not entry.name.startswith("."):
                    yield from self._walk_dir(path.resolve() if link else path, depth - 1)
            elif entry.name.endswith(".pt"):
                yield path.resolve() if link else path

    def scan(self) -> list[dict]:
        with self._scan_lock:
            return self._scan()

    def _scan(self) -> list[dict]:
        self._dirty = False
        repo = ctx.settings.repo_root.resolve()
        seen: dict[str, dict] = {}
        for root in self.roots():
            for path in self._walk(root):  # already resolved
                try:
                    stat = path.stat()
                except OSError:
                    continue
                key = _rel_resolved(path, repo)
                if key in seen:
                    continue
                match = _STEP.search(path.name)
                seen[key] = dict(id=key, name=display_name(path), path=str(path), size=stat.st_size,
                                 mtime=stat.st_mtime, step=int(match.group(1)) if match else None,
                                 group=_rel_resolved(path.parent, repo))
        # Read metadata for the newest file of each directory; others on demand.
        newest: dict[str, dict] = {}
        for model in seen.values():
            best = newest.get(model["group"])
            if best is None or (model["step"] or 0, model["mtime"]) > (best["step"] or 0, best["mtime"]):
                newest[model["group"]] = model
        missing = []
        for model in seen.values():
            model["meta"] = self._cached(model)
            if model["meta"] is None and (model is newest[model["group"]] or model["step"] is None):
                missing.append(model["id"])
        names: dict[str, int] = {}
        for model in seen.values():
            names[model["name"]] = names.get(model["name"], 0) + 1
        for model in seen.values():
            if names[model["name"]] > 1:
                model["name"] = model["id"]
        listing = sorted(seen.values(), key=lambda m: (m["group"], -(m["step"] or 0), m["name"]))
        with self._lock:
            if listing != self._list:
                self.revision += 1
            self._list = listing
            self._models = seen
            self._scanned_paths = {m["path"] for m in seen.values()}  # excludes ad-hoc ids registered by get()
            self._scanned_at = time.monotonic()
        for model_id in missing:  # after publishing, so a fast read updates the new listing in place
            self.request_meta(model_id)
        return listing

    def listing(self, force: bool = False) -> tuple[int, list[dict]]:
        """(revision, models): the cached listing, rescanned first when forced, invalidated or never scanned."""
        if force or self._dirty or not self._scanned_at:
            self.scan()
        elif time.monotonic() - self._scanned_at > self.RESCAN_AFTER:
            self.invalidate()  # serve the cached listing now; a change shows up as a new revision
        return self.revision, self._list

    def payload(self, pool: dict, packed: bool) -> tuple[int, bytes]:
        """(revision, body) of ``GET /api/models``, JSON-encoded (and gzipped) once per listing and pool state."""
        revision, models = self.listing()
        key = (revision, json.dumps(pool, ensure_ascii=False, sort_keys=True), packed)
        cached = self._encoded
        if cached is None or cached[0] != key:
            body = b'{"revision":%d,"pool":%s,"models":%s}' % (
                revision, key[1].encode(), json.dumps(models, ensure_ascii=False, separators=(",", ":")).encode())
            cached = self._encoded = (key, gzip.compress(body, 5) if packed else body)
        return revision, cached[1]

    def poll(self) -> int | None:
        """Current revision without blocking (None before the first scan); schedules the periodic rescan."""
        if not self._scanned_at:
            return None
        if time.monotonic() - self._scanned_at > self.RESCAN_AFTER:
            self.invalidate()
        return self.revision

    def invalidate(self):
        """Something on disk may have changed (checkpoint saved, task finished): rescan in the background."""
        self._dirty = True
        with self._lock:
            if self._rescan_queued:
                return
            self._rescan_queued = True
        self._scanner.submit(self._background_scan)

    def _background_scan(self):
        with self._lock:
            self._rescan_queued = False
        try:
            self.scan()
        except Exception:  # noqa: BLE001 - the next request rescans and reports
            self._dirty = True

    def _cached(self, model):
        meta = self.meta.get(model["id"])
        if meta and meta.get("mtime") == model["mtime"] and meta.get("size") == model["size"]:
            return meta
        return None

    def request_meta(self, model_id: str):
        with self._lock:
            if model_id in self._pending:
                return
            self._pending.add(model_id)
        self._executor.submit(self._read_meta, model_id)

    def _read_meta(self, model_id: str):
        try:
            self.read_meta(model_id)
        finally:
            with self._lock:
                self._pending.discard(model_id)

    def read_meta(self, model_id: str) -> dict:
        return self.read_path_meta(self.path(model_id))

    def read_path_meta(self, path: Path) -> dict:
        """Read (and cache under the path's model id) the metadata of any .pt file, registered or not."""
        meta = checkpoint_info(path)
        self.store_meta(_rel(path), meta)
        return meta

    def store_meta(self, model_id: str, meta: dict):
        """Cache metadata on disk and update the listed model in place (a new revision, no rescan)."""
        with self._lock:
            self.meta[model_id] = meta
            write_json(self.cache_path, self.meta)
            model = self._models.get(model_id)
            if model is not None and meta.get("mtime") == model["mtime"] and meta.get("size") == model["size"] \
                    and model.get("meta") != meta:
                model["meta"] = meta
                if model["path"] in self._scanned_paths:
                    self.revision += 1

    def get(self, model_id: str) -> dict:
        model = self._models.get(model_id)
        # Rescan for unknown ids at most every few seconds: a role bound to a deleted checkpoint would otherwise
        # walk every scan root (slow on network filesystems) once per script line on each status request.
        if model is None and time.monotonic() - self._scanned_at > 5:
            self.scan()
            model = self._models.get(model_id)
        if model is None:
            path = Path(model_id)
            path = path if path.is_absolute() else ctx.settings.repo_root / path
            if path.suffix == ".pt" and path.is_file():
                key = _rel(path)
                stat = path.stat()
                model = dict(id=key, name=display_name(path), path=str(path.resolve()), size=stat.st_size,
                             mtime=stat.st_mtime, step=None, group=_rel(path.parent), meta=None)
                self._models[key] = model
        if model is None:
            raise HTTPException(404, f"Unknown model {model_id!r}")
        return model

    def path(self, model_id: str) -> Path:
        return Path(self.get(model_id)["path"])

    def find(self, name_or_id: str) -> dict | None:
        if not self._models:
            self.scan()
        if name_or_id in self._models:
            return self._models[name_or_id]
        for model in self._models.values():
            if model["name"] == name_or_id:
                return model
        return None


def checkpoint_info(path: Path) -> dict:
    """Validate a checkpoint and summarize it. ``weights_only`` keeps this safe for uploaded files."""
    import torch

    stat = path.stat()
    meta = dict(mtime=stat.st_mtime, size=stat.st_size)
    try:
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        if not isinstance(state, dict) or "generator" not in state or "model_config" not in state:
            raise ValueError("Not a BertVITS2pp checkpoint (missing 'generator' / 'model_config')")
        spk = state["model_config"].get("speaker_encoder", {})
        meta.update(
            ok=True, num_speakers=int(spk.get("num_speakers", 1)), speakers=dict(state.get("speakers") or {}),
            inference_only=bool(state.get("inference_only")), step=state.get("step"),
            sample_rate=state.get("audio_config", {}).get("sample_rate", 44100),
            world_size=state.get("world_size"),
            train_config={k: state["train_config"][k] for k in ("batch_size", "seed", "warmup_steps",
                                                                 "min_lr_ratio") if k in state.get("train_config", {})},
        )
        del state
    except Exception as exc:  # noqa: BLE001
        meta.update(ok=False, error=str(exc) or type(exc).__name__)
    return meta


@dataclass
class Loaded:
    id: str
    name: str
    path: str
    device: str
    tts: object
    bytes: int
    mtime: float
    loaded_at: float = field(default_factory=time.time)
    last_used: float = field(default_factory=time.time)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def to_dict(self):
        tts = self.tts
        return dict(id=self.id, name=self.name, device=self.device, bytes=self.bytes, loaded_at=self.loaded_at,
                    last_used=self.last_used, num_speakers=tts.num_speakers, speakers=tts.speakers)


_UNSET = object()


class ModelPool:
    """Keeps BertVITS2ppInference instances resident, sharing one TextFrontend (BERT) per device."""

    def __init__(self):
        self.models: OrderedDict[str, Loaded] = OrderedDict()
        self.frontends: dict[str, object] = {}
        self._lock = threading.RLock()
        self._loading: dict[str, threading.Event] = {}
        self._device_locks: dict[str, threading.Lock] = {}

    def device_lock(self, device: str) -> threading.Lock:
        """Serializes synthesis per device: models on one device share a single BERT frontend."""
        with self._lock:
            return self._device_locks.setdefault(device, threading.Lock())

    def limits(self) -> dict:
        return ctx.prefs.get("pool")

    def summary(self) -> dict:
        # Lock-free snapshot so status polling never waits behind a slow checkpoint load.
        models = [m for m in list(self.models.values()) if m.tts is not None]
        frontends = list(self.frontends.items())
        return dict(models=[m.to_dict() for m in models], limits=self.limits(),
                    frontends={d: _module_bytes(f.model) for d, f in frontends}, loading=list(self._loading))

    def devices_in_use(self) -> set[int]:
        with self._lock:
            used = {m.device for m in self.models.values()} | set(self.frontends)
        return {int(d.split(":")[1]) for d in used if d.startswith("cuda:")}

    def _frontend(self, device: str):
        frontend = self.frontends.get(device)
        if frontend is None:
            from wrappers.frontend import TextFrontend

            dictionary = ctx.workspace.dictionary if ctx.workspace.dictionary.is_file() else None
            frontend = TextFrontend(ctx.settings.bert_model_path, device, dictionary_path=dictionary)
            self.frontends[device] = frontend
        return frontend

    @staticmethod
    def default_device() -> str:
        import torch

        if not torch.cuda.is_available():
            return "cpu"
        from .system import gpus

        busy = ctx.tasks.busy_devices()
        stats = [g for g in gpus() if g["index"] not in busy] or gpus()
        if not stats:
            return "cuda:0"
        return f"cuda:{max(stats, key=lambda g: g['total'] - g['used'])['index']}"

    def get(self, model_id: str, device: str | None = None) -> Loaded:
        """Return a loaded model, loading it (and evicting LRU models) when needed.

        ``device`` None/""/"auto" keeps a loaded model where it is (or picks a GPU when loading); an explicit
        device loads the model there, or moves it if it is resident elsewhere.
        """
        device = normalize_device(device)
        model = ctx.registry.get(model_id)
        key = model["id"]
        while True:
            with self._lock:
                loaded = self.models.get(key)
                if loaded is not None and loaded.mtime != model["mtime"]:
                    self._unload(key)  # file changed on disk (e.g. speaker edit)
                    loaded = None
                if loaded is not None:
                    if device and device != loaded.device:
                        self._move(loaded, device)
                    loaded.last_used = time.time()
                    self.models.move_to_end(key)
                    return loaded
                waiter = self._loading.get(key)
                if waiter is None:
                    waiter = self._loading[key] = threading.Event()
                    break
            waiter.wait()
        try:
            return self._load(model, device or self.default_device())
        finally:
            with self._lock:
                self._loading.pop(key).set()
            ctx.tasks.touch()

    def _load(self, model: dict, device: str) -> Loaded:
        from wrappers.inference import BertVITS2ppInference

        device = normalize_device(device)
        with self._lock:
            frontend = self._frontend(device)
        tts = BertVITS2ppInference(model["path"], device=device, frontend=frontend)
        loaded = Loaded(id=model["id"], name=model["name"], path=model["path"], device=device, tts=tts,
                        bytes=_module_bytes(tts.model), mtime=model["mtime"])
        with self._lock:
            self.models[model["id"]] = loaded
            self._enforce_limits(keep=model["id"])
        return loaded

    def _enforce_limits(self, keep: str):
        limits = self.limits()
        max_models = int(limits.get("max_models") or 0)
        vram = float(limits.get("vram_limit_gb") or 0) * 2**30
        while True:
            gpu_bytes = sum(m.bytes for m in self.models.values() if m.device != "cpu")
            gpu_bytes += sum(_module_bytes(f.model) for d, f in self.frontends.items() if d != "cpu")
            over = (max_models and len(self.models) > max_models) or (vram and gpu_bytes > vram)
            victims = [k for k in self.models if k != keep]
            if not over or not victims:
                return
            self._unload(victims[0])  # OrderedDict is kept in LRU order

    def _move(self, loaded: Loaded, device: str):
        device = normalize_device(device)
        if device is None or device == loaded.device:
            return
        with loaded.lock:
            import torch

            loaded.tts.model.to(device)
            loaded.tts.device = torch.device(device)
            loaded.tts.frontend = self._frontend(device)
            loaded.device = device
        self._drop_unused_frontends()

    def move(self, model_id: str, device: str) -> Loaded:
        with self._lock:
            loaded = self.models.get(ctx.registry.get(model_id)["id"])
            if loaded is None:
                raise HTTPException(404, "Model is not loaded")
            self._move(loaded, device)
            return loaded

    def _unload(self, key: str):
        loaded = self.models.pop(key, None)
        if loaded is None:
            return
        with loaded.lock:
            loaded.tts = None
        self._drop_unused_frontends()

    def _drop_unused_frontends(self):
        used = {m.device for m in self.models.values()}
        for device in list(self.frontends):
            if device not in used:
                del self.frontends[device]
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass

    def unload(self, model_id: str | None = None, devices: set[int] | None = None):
        with self._lock:
            keys = list(self.models)
            if model_id is not None:
                keys = [ctx.registry.get(model_id)["id"]]
            if devices is not None:
                keys = [k for k in keys if self.models[k].device in {f"cuda:{d}" for d in devices}]
            for key in keys:
                self._unload(key)
        ctx.tasks.touch()

    def reload_dictionary(self, pronunciations=_UNSET):
        """Hot-swap the dictionary on every loaded frontend.

        Lock-free (like ``summary``): swapping one attribute is atomic, and holding the pool lock here made saving the
        dictionary wait behind a slow model or BERT load. A frontend created concurrently reads the already written file.
        """
        frontends = list(self.frontends.values())
        if not frontends:
            return
        if pronunciations is _UNSET:  # not given: read the saved file
            pronunciations = None
            if ctx.workspace.dictionary.is_file():
                from tokenizer.gpt_sovits_tokenizer.text.chinese import Pronunciations
                from wrappers._internal.io import json_rows

                pronunciations = Pronunciations(json_rows(ctx.workspace.dictionary))
        for frontend in frontends:
            frontend.frontend.pronunciations = pronunciations


def normalize_device(device: str | None) -> str | None:
    """Canonical device string; None for automatic selection. Rejects unknown or absent CUDA devices."""
    device = str(device or "").strip().lower()
    if device in {"", "auto"}:
        return None
    if device == "cuda":
        device = "cuda:0"
    if device == "cpu":
        return device
    if not re.fullmatch(r"cuda:\d+", device):
        raise HTTPException(400, f"Invalid device {device!r}")
    import torch

    count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if int(device[5:]) >= count:
        raise HTTPException(400, f"Device {device} is not available ({count} CUDA device(s) visible)")
    return device


def _module_bytes(module) -> int:
    return sum(p.numel() * p.element_size() for p in module.parameters()) + sum(
        b.numel() * b.element_size() for b in module.buffers())


# ---- extra model folders ---------------------------------------------------------------------------
def model_dirs() -> list[str]:
    return [str(p) for p in ctx.prefs.get("model_dirs") or []]


_WALK_BUDGET = 8.0  # seconds; a folder slower than this to walk would stall every model list refresh


class PathProblem(Exception):
    """A user-entered model path that cannot be used; ``code`` is translated by the UI."""

    def __init__(self, code: str, path: str = "", status: int = 400):
        super().__init__(code)
        self.code, self.path, self.status = code, path, status

    def http(self) -> HTTPException:
        return HTTPException(self.status, dict(code=self.code, path=self.path, message=_PROBLEM_TEXT[self.code].format(
            path=self.path)))


_PROBLEM_TEXT = {
    "empty": "Enter a path",
    "not_found": "Path not found: {path}",
    "not_pt": "Not a .pt file: {path}",
    "no_checkpoints": "No .pt checkpoints in {path} (searched 3 folder levels deep)",
    "too_large": "{path} is too large to scan quickly; choose a more specific folder",
    "permission": "Permission denied: {path}",
    "not_dir": "Not a folder: {path}",
    "not_writable": "Cannot write to {path}",
}


def resolve_user_path(raw: str) -> Path:
    """A pasted path: quotes and whitespace stripped, ~ expanded, relative to the repo root."""
    raw = str(raw or "").strip().strip("\"'").strip()
    if raw.startswith("file://"):
        raw = raw[7:]
    if not raw:
        raise PathProblem("empty")
    path = Path(raw).expanduser()
    return (path if path.is_absolute() else ctx.settings.repo_root / path).resolve()


def _find_checkpoints(path: Path) -> list[Path]:
    """All .pt files a scan root at ``path`` would yield; raises PathProblem when there are none."""
    try:
        exists = path.exists()
    except PermissionError:
        raise PathProblem("permission", str(path), 403) from None
    if not exists:
        raise PathProblem("not_found", str(path), 404)
    if path.is_file() and path.suffix != ".pt":
        raise PathProblem("not_pt", str(path))
    if path.is_dir() and not os.access(path, os.R_OK | os.X_OK):
        raise PathProblem("permission", str(path), 403)
    found, start = [], time.monotonic()
    for item in ctx.registry._walk(path):
        found.append(item.resolve())
        if time.monotonic() - start > _WALK_BUDGET:
            raise PathProblem("too_large", str(path))
    if not found:
        raise PathProblem("no_checkpoints", str(path))
    return found


def _count_under(folders: list[Path]) -> int:
    """Checkpoints of the last scan inside any of ``folders``."""
    prefixes = [str(f.resolve()) for f in folders]
    return sum(1 for p in ctx.registry._scanned_paths if any(p == f or p.startswith(f.rstrip("/") + "/") for f in prefixes))


def dirs_payload() -> dict:
    """Built-in and added scan paths, with how many checkpoints each contributes (from the last scan)."""
    dirs = model_dirs()
    disabled = disabled_roots()
    upload = upload_dir().resolve()
    builtin = [dict(key=r["key"], path=r["label"], enabled=r["key"] not in disabled, locked=_holds(r, upload),
                    count=_count_under(r["paths"]) if r["key"] not in disabled else 0) for r in builtin_roots()]
    return dict(dirs=dirs, counts={d: _count_under([Path(d)]) for d in dirs}, builtin=builtin)


# ---- built-in scan roots -------------------------------------------------------------------------
def builtin_roots() -> list[dict]:
    """Folders scanned by default; each can be switched off from the UI (``disabled_roots`` pref)."""
    repo, ws = ctx.settings.repo_root, ctx.workspace
    projects = sorted([*ws.projects.glob("*/checkpoints"), *ws.projects.glob("*/exports")])
    return [
        dict(key="checkpoints", label=str(repo / "checkpoints"), paths=[repo / "checkpoints"]),
        dict(key="pretrained", label=str(repo / "pretrained"), paths=[repo / "pretrained"]),
        dict(key="outputs", label=str(repo / "outputs"), paths=[repo / "outputs"]),
        dict(key="workspace_models", label=str(ws.models), paths=[ws.models]),
        dict(key="projects", label=str(ws.projects / "*" / "{checkpoints,exports}"), paths=projects),
    ]


def disabled_roots() -> set[str]:
    return set(ctx.prefs.get("disabled_roots") or [])


def _holds(root: dict, folder: Path) -> bool:
    """Is ``folder`` (the upload target) inside this built-in root? Disabling it would hide new uploads."""
    return any(folder == p.resolve() or folder.is_relative_to(p.resolve()) for p in root["paths"])


def set_root_enabled(key: str, enabled: bool) -> dict:
    root = next((r for r in builtin_roots() if r["key"] == key), None)
    if root is None:
        raise HTTPException(404, f"Unknown built-in path {key!r}")
    if not enabled and _holds(root, upload_dir().resolve()):
        raise HTTPException(400, dict(code="root_holds_uploads", message="Uploaded weights are saved here; "
                                      "change the upload folder before disabling this path"))
    disabled = disabled_roots() - {key} if enabled else disabled_roots() | {key}
    ctx.prefs.update("disabled_roots", sorted(disabled))
    ctx.registry.scan()
    return dirs_payload()


def add_model_dir(raw: str) -> dict:
    """Remember a server folder (or single .pt file) as an extra scan root; returns the checkpoints found there.

    One step, no preview: invalid paths come back as a 4xx with a translatable ``code``.
    """
    try:
        path = resolve_user_path(raw)
        found = {str(p) for p in _find_checkpoints(path)}
    except PathProblem as problem:
        raise problem.http() from None
    if not ctx.registry._scanned_at:
        ctx.registry.scan()
    # Already reachable from an existing root: nothing to remember. The last scan is enough to tell.
    added = not found <= ctx.registry._scanned_paths
    if added:
        ctx.prefs.update("model_dirs", [*(d for d in model_dirs() if d != str(path)), str(path)])
    models = [m for m in ctx.registry.scan() if m["path"] in found]
    models.sort(key=lambda m: (m["step"] or 0, m["mtime"]), reverse=True)
    return dict(added=added, path=str(path), kind="file" if path.is_file() else "dir",
                models=[m["id"] for m in models], newest=models[0]["name"] if models else None, **dirs_payload())


def remove_model_dir(raw: str) -> dict:
    dirs = model_dirs()
    if raw not in dirs:
        raise HTTPException(404, f"Not an added model path: {raw}")
    ctx.prefs.update("model_dirs", [d for d in dirs if d != raw])
    ctx.registry.scan()
    return dirs_payload()


# ---- checkpoint upload ---------------------------------------------------------------------------
def upload_dir() -> Path:
    """Where browser uploads are saved: the user's choice, else workspace/models."""
    raw = ctx.prefs.get("upload_dir") or ""
    return Path(raw) if raw else ctx.workspace.models


def _scanned(folder: Path) -> bool:
    """Would a scan find .pt files placed directly in ``folder``? (same depth and skip rules as ``_walk``)"""
    for root in ctx.registry.roots():
        root = root.resolve()
        if folder == root:
            return True
        if folder.is_relative_to(root):
            parts = folder.relative_to(root).parts
            if len(parts) <= 3 and not any(p in _SKIP_DIRS or p.startswith(".") for p in parts):
                return True
    return False


def _ensure_scanned(folder: Path):
    if not _scanned(folder):
        ctx.prefs.update("model_dirs", [*model_dirs(), str(folder)])


def upload_dir_payload() -> dict:
    return dict(upload_dir=str(upload_dir()), upload_dir_custom=bool(ctx.prefs.get("upload_dir")))


def set_upload_dir(raw: str) -> dict:
    """Choose the upload folder (created if missing; "" restores the default) and make sure it is scanned."""
    raw = str(raw or "").strip()
    path = resolve_user_path(raw) if raw else ctx.workspace.models
    try:
        if path.exists() and not path.is_dir():
            raise PathProblem("not_dir", str(path))
        try:
            path.mkdir(parents=True, exist_ok=True)
        except OSError:
            raise PathProblem("not_writable", str(path), 403) from None
        if not os.access(path, os.W_OK | os.X_OK):
            raise PathProblem("not_writable", str(path), 403)
    except PathProblem as problem:
        raise problem.http() from None
    ctx.prefs.update("upload_dir", "" if path == ctx.workspace.models.resolve() else str(path))
    _ensure_scanned(path)
    ctx.registry.scan()
    return dict(**upload_dir_payload(), **dirs_payload())


_UPLOAD_SUFFIXES = {".pt", ".pth", ".ckpt"}
_UPLOAD_HEADROOM = 1 << 30  # keep 1 GiB free on the workspace disk
_WRITE_CHUNK = 8 << 20


def upload_name(raw: str) -> str:
    """Saved file name for an upload: the browser's name, saved with a .pt suffix so the scanner finds it."""
    name = Path(str(raw or "").replace("\\", "/")).name.strip()
    stem, suffix = Path(name).stem.strip(), Path(name).suffix.lower()
    if suffix not in _UPLOAD_SUFFIXES:
        raise HTTPException(400, dict(code="upload_type", message=f"Upload a .pt checkpoint, not {name!r}"))
    return check_name(f"{stem}.pt", "file name")


async def receive_upload(request: Request, raw_name: str, overwrite: bool) -> dict:
    """Stream a request body into <upload dir>/<name>.pt, validating it before it becomes visible."""
    name = upload_name(raw_name)
    folder = upload_dir()
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / name
    if target.exists() and not overwrite:
        raise HTTPException(409, dict(code="exists", name=name, message=f"{name} already exists"))
    size = int(request.headers.get("content-length") or 0)
    free = shutil.disk_usage(folder).free
    if size and size > free - _UPLOAD_HEADROOM:
        raise HTTPException(507, dict(code="disk_full", message=f"Not enough disk space ({free >> 20} MiB free)"))
    tmp = folder / f".{name}.{uuid.uuid4().hex[:8]}.part"  # hidden and not *.pt: never scanned
    try:
        with tmp.open("wb") as out:
            buffer = bytearray()
            async for chunk in request.stream():
                buffer += chunk
                if len(buffer) >= _WRITE_CHUNK:
                    await asyncio.to_thread(out.write, bytes(buffer))
                    buffer.clear()
            if buffer:
                await asyncio.to_thread(out.write, bytes(buffer))
        if size and tmp.stat().st_size != size:
            raise HTTPException(400, dict(code="incomplete", message="Upload was interrupted"))
        meta = await asyncio.to_thread(checkpoint_info, tmp)
        if not meta.get("ok"):
            raise HTTPException(400, dict(code="invalid", message=meta.get("error") or "Invalid checkpoint"))
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)
    stat = target.stat()
    meta.update(mtime=stat.st_mtime, size=stat.st_size)
    ctx.registry.store_meta(_rel(target), meta)
    _ensure_scanned(folder)  # e.g. the user removed the upload folder from the added paths
    await asyncio.to_thread(ctx.registry.scan)
    return dict(id=_rel(target), name=name, path=str(target), num_speakers=meta.get("num_speakers"))


# ---- speaker metadata editing --------------------------------------------------------------------
def save_speakers(model_id: str, speakers: dict[str, str], order: list[int] | None):
    """Rename speakers in place; ``order[new_id] = old_id`` permutes embeddings (exported weights only)."""
    import torch

    from wrappers._internal.checkpoint import load_speakers
    from wrappers._internal.io import atomic_path

    path = ctx.registry.path(model_id)
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    count = int(state["model_config"]["speaker_encoder"]["num_speakers"])
    if order is not None and order != list(range(count)):
        if not state.get("inference_only"):
            raise HTTPException(400, "Reordering speaker IDs is only supported for exported inference weights")
        if sorted(order) != list(range(count)):
            raise HTTPException(400, "order must be a permutation of speaker IDs")
        key = "speaker_encoder.embedding.weight"
        state["generator"][key] = state["generator"][key][torch.tensor(order)].clone()
    try:
        cleaned = load_speakers(count, {str(k): v for k, v in speakers.items() if str(v).strip()})
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    state["speakers"] = cleaned
    state = {k: v for k, v in state.items()}
    with atomic_path(path) as tmp:
        torch.save(state, tmp)
    del state
    ctx.registry.read_meta(_rel(path))
    ctx.registry.scan()
    return cleaned


# ---- routes --------------------------------------------------------------------------------------
@router.get("")
def list_models(request: Request, since: int | None = None, refresh: bool = False):
    """``since``: the revision the client already has; an unchanged listing is not sent again.
    ``refresh``: rescan the folders now (the refresh button) instead of serving the cached listing."""
    if refresh:
        ctx.registry.scan()
    pool = ctx.pool.summary()
    if since is not None and since == ctx.registry.listing()[0]:
        return dict(revision=since, unchanged=True, pool=pool)
    packed = "gzip" in request.headers.get("accept-encoding", "")
    _, body = ctx.registry.payload(pool, packed)
    headers = {"Content-Encoding": "gzip", "Vary": "Accept-Encoding"} if packed else {"Vary": "Accept-Encoding"}
    return Response(body, media_type="application/json", headers=headers)


@router.get("/dirs")
def list_model_dirs():
    if not ctx.registry._scanned_at:
        ctx.registry.scan()
    return dict(**dirs_payload(), **upload_dir_payload())


@router.post("/dirs")
def post_model_dir(body: dict):
    return add_model_dir(body.get("path", ""))


@router.post("/upload/check")
def check_upload(body: dict):
    name = upload_name(body.get("name", ""))
    folder = upload_dir()
    folder.mkdir(parents=True, exist_ok=True)
    return dict(name=name, exists=(folder / name).exists(), free=shutil.disk_usage(folder).free)


@router.put("/upload/dir")
def put_upload_dir(body: dict):
    return set_upload_dir(body.get("path", ""))


@router.put("/upload")
async def upload_model(request: Request, name: str, overwrite: bool = False):
    """Raw request body (not multipart): multi-GB checkpoints stream straight to disk with no temp copy."""
    return await receive_upload(request, name, overwrite)


@router.post("/dirs/remove")
def delete_model_dir(body: dict):
    return remove_model_dir(body.get("path", ""))


@router.post("/roots")
def toggle_builtin_root(body: dict):
    return set_root_enabled(str(body.get("key", "")), bool(body.get("enabled")))


@router.post("/meta")
def model_meta(body: dict):
    model = ctx.registry.get(body["id"])
    return ctx.registry._cached(model) or ctx.registry.read_meta(model["id"])


@router.post("/load")
def load_model(body: dict):
    loaded = ctx.pool.get(body["id"], body.get("device"))
    return loaded.to_dict()


@router.post("/unload")
def unload_model(body: dict):
    ctx.pool.unload(body.get("id"), set(body["devices"]) if body.get("devices") is not None else None)
    return ctx.pool.summary()


@router.post("/move")
def move_model(body: dict):
    return ctx.pool.move(body["id"], body["device"]).to_dict()


@router.put("/pool")
def pool_limits(body: dict):
    limits = {k: float(v) if k == "vram_limit_gb" else int(v) for k, v in body.items()
              if k in {"max_models", "vram_limit_gb"}}
    ctx.prefs.update("pool", limits)
    with ctx.pool._lock:
        if ctx.pool.models:
            ctx.pool._enforce_limits(keep=next(reversed(ctx.pool.models)))
    return ctx.pool.summary()


@router.put("/speakers")
def put_speakers(body: dict):
    with ctx.pool._lock:
        ctx.pool.unload(body["id"])
    return dict(speakers=save_speakers(body["id"], body.get("speakers", {}), body.get("order")))
