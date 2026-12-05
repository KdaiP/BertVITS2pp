"""Select a local fastText model and download the optional full model."""

import logging
import os
from functools import cache
from hashlib import sha256
from http.client import HTTPException
from pathlib import Path
from shutil import copyfileobj
from threading import Thread
from time import time
from urllib.request import urlopen

from .resource_paths import DEFAULT_LANGUAGE_MODEL_PATH

_URL = "https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin"
_SHA256 = "7e69ec5451bc261cc7844e49e4792a85d7f09c06789ec800fc4a44aec362764e"
_RETRY_INTERVAL = 60 * 60
logger = logging.getLogger(__name__)


def _verified(path: Path) -> bool:
    digest = sha256()
    try:
        with path.open("rb") as source:
            while block := source.read(1024 * 1024):
                digest.update(block)
    except OSError:
        return False
    return digest.hexdigest() == _SHA256


def _install_model(target: Path) -> None:
    partial = target.with_suffix(".bin.part")
    try:
        with urlopen(_URL, timeout=15) as response, partial.open("wb") as output:
            copyfileobj(response, output)
        if not _verified(partial):
            raise OSError("lid.176.bin SHA-256 校验失败")
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)


def _try_download_lock(fd: int) -> bool:
    """The OS releases this lock when the file closes or the worker exits."""
    try:
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except (BlockingIOError, PermissionError):
        return False
    return True


def _download_model(target: Path) -> None:
    last_failure = target.with_suffix(".bin.last-failure")
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.with_suffix(".bin.lock").open("a+b") as lock:
            lock.seek(0)
            if not _try_download_lock(lock.fileno()) or _verified(target):
                return
            if last_failure.exists() and time() - last_failure.stat().st_mtime < _RETRY_INTERVAL:
                return
            try:
                _install_model(target)
            except (OSError, HTTPException):
                last_failure.touch()
                raise
            last_failure.unlink(missing_ok=True)
    except (OSError, HTTPException) as error:
        logger.warning(
            "AUTO模式语言识别模型下载失败（%s），本进程将使用随包附带的轻量版本，识别效果可能稍差。"
            "若需要使用完整版本，请手动从 %s 下载 lid.176.bin，保存到 %s 后重启进程。",
            error, _URL, target,
        )


@cache
def local_model_path() -> Path:
    """Pin the local model so a download cannot change a running batch."""
    if _verified(DEFAULT_LANGUAGE_MODEL_PATH):
        return DEFAULT_LANGUAGE_MODEL_PATH

    import fast_langdetect

    return Path(fast_langdetect.__file__).parent / "resources" / "lid.176.ftz"


@cache
def default_model_path() -> Path:
    path = local_model_path()
    if path != DEFAULT_LANGUAGE_MODEL_PATH and os.environ.get("BERTVITS2PP_LID_OFFLINE") != "1":
        Thread(target=_download_model, args=(DEFAULT_LANGUAGE_MODEL_PATH,), daemon=True).start()
    return path
