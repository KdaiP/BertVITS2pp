"""Heavy-task queue: isolated subprocesses for label/preprocess/train, threads for light jobs.

GPU tasks declare the device indices they occupy. A queued task starts only when none of its
devices is used by a running task or by an earlier queued task, so work on the same GPU runs
strictly in submission order while disjoint GPUs may proceed in parallel. Subprocesses run in
their own session; cancelling kills the whole process group (torchrun workers included), and
the group is also killed when the web process exits or is found orphaned at the next start.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
import traceback
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse

from .context import ctx, read_json, write_json

router = APIRouter(prefix="/api/tasks")
ACTIVE = {"queued", "running"}


def _models_changed():
    registry = getattr(ctx, "registry", None)
    if registry is not None:
        registry.invalidate()


# Exec shim: ask the kernel to SIGTERM the task when the web server dies (PR_SET_PDEATHSIG survives exec),
# then become the real command. Doing this in the child instead of a preexec_fn lets CPython spawn with
# vfork, so fork handlers (numba's TBB warning) never run in the multithreaded server.
_LAUNCHER = (
    "import ctypes,os,signal,sys\n"
    "try: ctypes.CDLL('libc.so.6').prctl(1, signal.SIGTERM)\n"
    "except OSError: pass\n"
    "if os.getppid() == 1: sys.exit(1)\n"
    "os.execvp(sys.argv[1], sys.argv[1:])"
)


def _spawn_command(cmd: list[str]) -> list[str]:
    if os.name == "nt" or not sys.platform.startswith("linux"):
        return cmd
    return [sys.executable, "-c", _LAUNCHER, *cmd]


@dataclass
class Task:
    id: str
    kind: str
    title: str
    dir: Path
    project: str | None = None
    cmd: list[str] | None = None
    env: dict[str, str] = field(default_factory=dict)
    devices: list[int] = field(default_factory=list)
    status: str = "queued"
    created: float = field(default_factory=time.time)
    started: float | None = None
    ended: float | None = None
    returncode: int | None = None
    error: str | None = None
    result: Any = None
    progress: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)
    pid: int | None = None
    # Runtime-only state
    fn: Callable | None = None
    hooks: list[Callable] = field(default_factory=list)
    cancel_event: threading.Event = field(default_factory=threading.Event)
    process: subprocess.Popen | None = None

    log_path = property(lambda self: self.dir / "log.txt")
    events_path = property(lambda self: self.dir / "events.jsonl")

    def to_dict(self) -> dict:
        return dict(id=self.id, kind=self.kind, title=self.title, project=self.project, cmd=self.cmd,
                    devices=self.devices, status=self.status, created=self.created, started=self.started,
                    ended=self.ended, returncode=self.returncode, error=self.error, result=self.result,
                    progress=self.progress, meta=self.meta, pid=self.pid)

    # Helpers for in-process thread tasks
    @property
    def cancelled(self) -> bool:
        return self.cancel_event.is_set()

    def log(self, text: str) -> None:
        with self.log_path.open("a", encoding="utf-8") as stream:
            stream.write(text.rstrip("\n") + "\n")

    def report(self, stage: str, completed, total, **details) -> None:
        self.progress = dict(stage=stage, completed=completed, total=total, **details)
        ctx.tasks.touch()


class TaskManager:
    def __init__(self, root: Path):
        self.root = root
        self.tasks: dict[str, Task] = {}
        self.version = 0
        self._lock = threading.RLock()
        self._wake = threading.Condition(self._lock)
        self._closing = False
        self._load()
        self._scheduler = threading.Thread(target=self._schedule_loop, name="task-scheduler", daemon=True)
        self._scheduler.start()

    # ---- persistence -------------------------------------------------------------------------
    def _load(self):
        records = []
        for path in self.root.glob("*/task.json"):
            data = read_json(path)
            if isinstance(data, dict) and "id" in data:
                records.append((data, path.parent))
        records.sort(key=lambda item: item[0].get("created", 0))
        for data, folder in records[-300:]:
            task = Task(dir=folder, **{k: v for k, v in data.items() if k in Task.__dataclass_fields__
                                       and k not in {"dir", "fn", "hooks", "cancel_event", "process"}})
            if task.status in ACTIVE:
                self._kill_orphan(task)
                task.status, task.ended = "interrupted", task.ended or time.time()
                self._save(task)
            self.tasks[task.id] = task

    @staticmethod
    def _kill_orphan(task: Task):
        if not task.pid or os.name == "nt":
            return
        try:
            cmdline = Path(f"/proc/{task.pid}/cmdline").read_bytes()
        except OSError:
            return
        if b"wrappers" in cmdline:
            try:
                os.killpg(task.pid, signal.SIGKILL)
            except OSError:
                pass

    def _save(self, task: Task):
        write_json(task.dir / "task.json", task.to_dict())

    def touch(self):
        with self._lock:
            self.version += 1

    # ---- public API --------------------------------------------------------------------------
    def submit(self, kind: str, title: str, *, cmd: list[str] | None = None, fn: Callable | None = None,
               devices=(), project=None, env=None, meta=None, hooks=(), events=True) -> Task:
        task_id = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        folder = self.root / task_id
        folder.mkdir(parents=True)
        if cmd and events:  # `python -m wrappers <command> ... --events-file` streams JSONL progress
            cmd = [*cmd, "--events-file", str(folder / "events.jsonl")]
        task = Task(id=task_id, kind=kind, title=title, dir=folder, project=project, cmd=cmd, fn=fn,
                    env=dict(env or {}), devices=sorted(set(devices)), meta=dict(meta or {}), hooks=list(hooks))
        task.log_path.touch()
        with self._lock:
            self.tasks[task_id] = task
            self._save(task)
            self.version += 1
            self._wake.notify_all()
        return task

    def get(self, task_id: str) -> Task:
        task = self.tasks.get(task_id)
        if task is None:
            raise HTTPException(404, "Unknown task")
        return task

    def busy_devices(self) -> set[int]:
        return {d for t in self.tasks.values() if t.status == "running" for d in t.devices}

    def active(self, kind=None, project=None) -> list[Task]:
        return [t for t in self.tasks.values() if t.status in ACTIVE
                and (kind is None or t.kind == kind) and (project is None or t.project == project)]

    def cancel(self, task_id: str):
        with self._lock:
            task = self.get(task_id)
            if task.status == "queued":
                self._finish(task, "cancelled")
                return task
            if task.status != "running":
                return task
            task.cancel_event.set()
            task.meta["cancelling"] = True
            self.version += 1
            process = task.process
        if process is not None:
            self._terminate(process)
        return task

    def delete(self, task_id: str):
        with self._lock:
            task = self.get(task_id)
            if task.status in ACTIVE:
                raise HTTPException(409, "Task is still active")
            del self.tasks[task_id]
            self.version += 1
        for child in task.dir.glob("*"):
            child.unlink(missing_ok=True)
        task.dir.rmdir()

    def shutdown(self):
        with self._lock:
            self._closing = True
            running = [(t, t.process) for t in self.tasks.values() if t.status == "running"]
            self._wake.notify_all()
        for task, process in running:
            task.cancel_event.set()
            if process is not None:
                self._signal(process)
        deadline = time.time() + 5
        for task, process in running:
            if process is not None:
                try:
                    process.wait(max(0.1, deadline - time.time()))
                except subprocess.TimeoutExpired:
                    self._signal(process, force=True)
            with self._lock:
                task.status, task.ended = "interrupted", time.time()
                self._save(task)

    # ---- scheduling --------------------------------------------------------------------------
    def _schedule_loop(self):
        with self._lock:
            while not self._closing:
                reserved = self.busy_devices()
                for task in sorted(self.tasks.values(), key=lambda t: t.created):
                    if task.status != "queued":
                        continue
                    if reserved.intersection(task.devices):
                        reserved.update(task.devices)  # keep FIFO order on these devices
                        continue
                    reserved.update(task.devices)
                    self._start(task)
                self._wake.wait(1.0)

    def _start(self, task: Task):
        task.status, task.started = "running", time.time()
        self.version += 1
        try:
            if task.cmd:
                env = os.environ | {"PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8",
                                    "CUDA_DEVICE_ORDER": "PCI_BUS_ID"} | task.env
                log = task.log_path.open("ab")
                log.write(("$ " + " ".join(task.cmd) + "\n").encode())
                log.flush()
                kwargs = (dict(creationflags=subprocess.CREATE_NEW_PROCESS_GROUP) if os.name == "nt"
                          else dict(start_new_session=True))
                # Spawned from the long-lived scheduler thread: PDEATHSIG tracks the spawning thread.
                task.process = subprocess.Popen(_spawn_command(task.cmd), cwd=ctx.settings.repo_root, env=env,
                                                stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                                **kwargs)
                log.close()
                task.pid = task.process.pid
                threading.Thread(target=self._watch_process, args=(task,), daemon=True).start()
            else:
                threading.Thread(target=self._run_thread, args=(task,), daemon=True).start()
        except Exception as exc:  # noqa: BLE001 - report launch failures on the task
            task.error = str(exc)
            self._finish(task, "failed")
            return
        self._save(task)

    def _finish(self, task: Task, status: str):
        with self._lock:
            if task.status != "interrupted":
                task.status, task.ended = status, time.time()
            task.process = None
            self._save(task)
            self.version += 1
            self._wake.notify_all()
        if task.cmd:  # subprocess tasks (train, export, ...) may have written or removed checkpoints
            _models_changed()

    def _run_thread(self, task: Task):
        try:
            task.result = task.fn(task)
            status = "cancelled" if task.cancelled else "done"
        except Exception as exc:  # noqa: BLE001
            task.error = str(exc) or type(exc).__name__
            task.log(traceback.format_exc())
            status = "cancelled" if task.cancelled else "failed"
        self._finish(task, status)

    def _watch_process(self, task: Task):
        offset = 0
        process = task.process
        while True:
            done = process.poll() is not None
            offset = self._read_events(task, offset)
            if done:
                break
            time.sleep(0.5)
        task.returncode = process.returncode
        if task.cancel_event.is_set():
            status = "cancelled"
        elif process.returncode == 0:
            status = "done"
        else:
            status = "failed"
            task.error = task.error or f"Exit code {process.returncode}"
        self._finish(task, status)

    def _read_events(self, task: Task, offset: int) -> int:
        try:
            with task.events_path.open("rb") as stream:
                stream.seek(offset)
                chunk = stream.read()
        except OSError:
            return offset
        end = chunk.rfind(b"\n") + 1
        for line in chunk[:end].splitlines():
            try:
                event = json.loads(line)
            except ValueError:
                continue
            kind = event.get("event")
            if kind == "progress":
                task.progress = {k: v for k, v in event.items() if k not in {"task", "event"}}
            elif kind == "done":
                task.result = {k: v for k, v in event.items() if k not in {"task", "event"}}
            elif kind == "error":
                task.error = event.get("message")
            for hook in task.hooks:
                try:
                    hook(task, event)
                except Exception:  # noqa: BLE001
                    task.log(traceback.format_exc())
            if kind == "checkpoint":
                _models_changed()
            self.version += 1
        return offset + end

    @staticmethod
    def _signal(process: subprocess.Popen, *, force=False):
        try:
            if os.name != "nt":
                os.killpg(process.pid, signal.SIGKILL if force else signal.SIGTERM)
            elif force:
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(process.pid)], capture_output=True)
            else:
                process.send_signal(signal.CTRL_BREAK_EVENT)
        except OSError:
            pass

    def _terminate(self, process: subprocess.Popen):
        self._signal(process)

        def escalate():
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._signal(process, force=True)

        threading.Thread(target=escalate, daemon=True).start()


def read_log(path: Path, tail: int = 64 * 1024) -> str:
    try:
        size = path.stat().st_size
        with path.open("rb") as stream:
            stream.seek(max(0, size - tail))
            data = stream.read()
    except OSError:
        return ""
    return clean_log(data.decode("utf-8", "replace"))


def clean_log(text: str) -> str:
    """Collapse carriage-return progress redraws (tqdm) to their final state."""
    return "\n".join(line.rsplit("\r", 1)[-1] if "\r" in line.rstrip("\r") else line.rstrip("\r")
                     for line in text.split("\n"))


INITIAL_LINES = 4000  # matches the client's cap


def _stream_cut(data: bytes) -> int:
    """How much of a growing log to send now: up to the last newline, or up to (not past) the last carriage return.

    tqdm redraws one line with "\\r" and rarely ends it, so waiting for "\\n" would freeze the view (and re-read
    an ever-growing line) for the whole run. Stopping before the final "\\r" keeps each sent redraw complete and
    makes the next chunk start with "\\r", which tells the client to overwrite the line.
    """
    newline, carriage = data.rfind(b"\n"), data.rfind(b"\r")
    return carriage if carriage > newline else newline + 1


def compact_redraws(text: str) -> str:
    """Keep only the final state of carriage-return redraws, marked with a leading "\\r" for the client."""
    out = []
    for line in text.split("\n"):
        if "\r" in line.rstrip("\r"):
            segments = [s for s in line.split("\r") if s.strip()]
            line = "\r" + (segments[-1] if segments else "")
        out.append(line)
    return "\n".join(out)


@router.get("")
def list_tasks(project: str | None = None, kind: str | None = None):
    tasks = sorted(ctx.tasks.tasks.values(), key=lambda t: t.created, reverse=True)
    return [t.to_dict() for t in tasks if (project is None or t.project == project) and (kind is None or t.kind == kind)]


@router.get("/{task_id}")
def get_task(task_id: str, tail: int = 64 * 1024):
    task = ctx.tasks.get(task_id)
    return task.to_dict() | {"log": read_log(task.log_path, tail)}


@router.post("/{task_id}/cancel")
def cancel_task(task_id: str):
    return ctx.tasks.cancel(task_id).to_dict()


@router.delete("/{task_id}")
def delete_task(task_id: str):
    ctx.tasks.delete(task_id)
    return {"ok": True}


async def sse(generator):
    async def stream():
        async for name, data in generator:
            yield f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@router.get("/{task_id}/stream")
async def stream_task(task_id: str, request: Request):
    import asyncio

    task = ctx.tasks.get(task_id)

    async def events():
        # Start far back: tqdm redraws can fill megabytes without a newline, so a short byte tail would hide every
        # real line. Redraws compact away and only the last lines go out.
        offset = max(0, task.log_path.stat().st_size - 16 * 2**20) if task.log_path.exists() else 0
        first = True
        last_version = -1

        def read(start: int) -> bytes:
            try:
                with task.log_path.open("rb") as stream:
                    stream.seek(start)
                    return stream.read()
            except OSError:
                return b""

        while not await request.is_disconnected():
            data = await asyncio.to_thread(read, offset) if first else read(offset)
            if data:
                cut = _stream_cut(data) if task.status in ACTIVE else len(data)
                if cut:
                    offset += cut
                    text = compact_redraws(data[:cut].decode("utf-8", "replace"))
                    if first:
                        text = "\n".join(text.split("\n")[-INITIAL_LINES:])
                    first = False
                    yield "log", text
            if ctx.tasks.version != last_version:
                last_version = ctx.tasks.version
                yield "task", task.to_dict()
            if task.status not in ACTIVE and not data:
                yield "end", task.to_dict()
                return
            await asyncio.sleep(0.5)

    return await sse(events())
