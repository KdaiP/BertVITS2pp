"""GPU, disk and runtime environment status."""

from __future__ import annotations

import shutil
import subprocess
import time
from functools import lru_cache

from fastapi import APIRouter

from .context import ctx

router = APIRouter(prefix="/api/system")
_gpu_cache: tuple[float, list] = (0.0, [])


def gpus() -> list[dict]:
    """Device memory from nvidia-smi (avoids creating a CUDA context on every GPU)."""
    global _gpu_cache
    stamp, value = _gpu_cache
    if time.monotonic() - stamp < 2:
        return value
    result = []
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,utilization.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=True,
        ).stdout
        for line in out.strip().splitlines():
            index, name, used, total, util = [part.strip() for part in line.split(",")]
            result.append(dict(index=int(index), name=name, used=int(used) * 2**20, total=int(total) * 2**20,
                               util=int(util) if util.isdigit() else None))
    except (OSError, subprocess.SubprocessError, ValueError):
        result = []
    _gpu_cache = (time.monotonic(), result)
    return result


def gpu_count() -> int:
    return len(gpus())


def disk() -> dict:
    usage = shutil.disk_usage(ctx.workspace.root)
    warn = float(ctx.prefs.get("disk_warn_gb", 20)) * 2**30
    return dict(path=str(ctx.workspace.root), free=usage.free, total=usage.total, warn=usage.free < warn,
                threshold=warn)


@lru_cache(maxsize=1)
def environment() -> dict:
    ffmpeg = dict(ok=False, version=None, error=None)
    path = shutil.which("ffmpeg")
    if path:
        try:
            first = subprocess.run([path, "-version"], capture_output=True, text=True, timeout=10).stdout
            ffmpeg.update(ok=True, version=first.split("\n", 1)[0].removeprefix("ffmpeg version ").split(" ")[0])
        except (OSError, subprocess.SubprocessError) as exc:
            ffmpeg["error"] = str(exc)
    else:
        ffmpeg["error"] = "ffmpeg not found in PATH"
    import torch

    cuda = dict(ok=torch.cuda.is_available(), version=torch.version.cuda, torch=torch.__version__,
                error=None if torch.cuda.is_available() else "CUDA unavailable")
    return dict(ffmpeg=ffmpeg, cuda=cuda)


def status() -> dict:
    return dict(gpus=gpus(), disk=disk(), env=environment(), pool=ctx.pool.summary(), public=ctx.settings.public,
                auth=bool(ctx.settings.token))


@router.get("")
def get_status():
    return status()


@router.put("/settings")
def put_settings(body: dict):
    if "disk_warn_gb" in body:
        ctx.prefs.update("disk_warn_gb", max(0.0, float(body["disk_warn_gb"])))
    return dict(disk_warn_gb=ctx.prefs.get("disk_warn_gb"))
