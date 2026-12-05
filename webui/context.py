"""Process-wide settings, workspace layout and service singletons."""

from __future__ import annotations

import json
import re
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from fastapi import HTTPException

if TYPE_CHECKING:
    from .pool import ModelPool, ModelRegistry
    from .tasks import TaskManager

LOOPBACK = {"127.0.0.1", "localhost", "::1"}
_NAME = re.compile(r"^[^\\/:*?\"<>|\x00-\x1f]{1,64}$")


def check_name(name: str, what: str = "name") -> str:
    name = (name or "").strip()
    if not _NAME.match(name) or name in {".", ".."} or name.startswith("."):
        raise HTTPException(400, f"Invalid {what}: {name!r}")
    return name


@dataclass
class Workspace:
    root: Path

    def __post_init__(self):
        self.root = self.root.resolve()
        for sub in ("voices", "projects", "dialogues", "history", "batch", "tasks", "uploads", "models", ".cache"):
            (self.root / sub).mkdir(parents=True, exist_ok=True)

    dictionary = property(lambda self: self.root / "dictionary.jsonl")
    voices = property(lambda self: self.root / "voices")
    projects = property(lambda self: self.root / "projects")
    dialogues = property(lambda self: self.root / "dialogues")
    history = property(lambda self: self.root / "history")
    batch = property(lambda self: self.root / "batch")
    tasks = property(lambda self: self.root / "tasks")
    uploads = property(lambda self: self.root / "uploads")
    models = property(lambda self: self.root / "models")
    cache = property(lambda self: self.root / ".cache")
    settings_file = property(lambda self: self.root / "settings.json")

    def project(self, name: str) -> Path:
        return self.projects / check_name(name, "project")

    def voice(self, name: str) -> Path:
        return self.voices / check_name(name, "voice")

    def dialogue(self, name: str) -> Path:
        return self.dialogues / check_name(name, "dialogue")


@dataclass
class Settings:
    host: str = "127.0.0.1"
    port: int = 7860
    token: str | None = None
    bert_model_path: str | None = None
    python: str = sys.executable
    repo_root: Path = field(default_factory=lambda: Path(__file__).resolve().parent.parent)

    @property
    def public(self) -> bool:
        return self.host not in LOOPBACK


class Preferences:
    """Small persistent JSON settings document (pool limits, /v1 state, thresholds)."""

    DEFAULTS: dict[str, Any] = {
        "pool": {"max_models": 4, "vram_limit_gb": 0},
        "disk_warn_gb": 20,
        "model_dirs": [],  # extra folders / .pt files added from the UI, scanned with the built-in roots
        "upload_dir": "",  # where browser-uploaded checkpoints go; "" = workspace/models
        "disabled_roots": [],  # built-in scan roots switched off from the UI (keys of pool.builtin_roots)
        "openai": {"enabled": False, "api_key": "", "default_model": "", "default_voice": "0", "language": "auto",
                   "exclude_languages": []},
    }

    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.Lock()
        self.data = json.loads(json.dumps(self.DEFAULTS))
        if path.is_file():
            try:
                saved = json.loads(path.read_text(encoding="utf-8"))
                for key, value in saved.items():
                    if isinstance(value, dict) and isinstance(self.data.get(key), dict):
                        self.data[key].update(value)
                    else:
                        self.data[key] = value
            except ValueError:
                pass

    def get(self, key, default=None):
        return self.data.get(key, default)

    def update(self, key, value):
        with self._lock:
            if isinstance(value, dict) and isinstance(self.data.get(key), dict):
                self.data[key].update(value)
            else:
                self.data[key] = value
            write_json(self.path, self.data)
        return self.data[key]


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def read_json(path: Path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    count = 0
    with tmp.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    tmp.replace(path)
    return count


class Context:
    settings: Settings
    workspace: Workspace
    prefs: Preferences
    tasks: "TaskManager"
    registry: "ModelRegistry"
    pool: "ModelPool"


ctx = Context()
