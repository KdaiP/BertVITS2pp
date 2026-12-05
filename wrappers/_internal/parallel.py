"""Ordered batch inference with an independent model process on each selected GPU."""

from collections import deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from itertools import cycle
from multiprocessing import get_context

import torch

from .io import device_for


def processing_devices(device, devices):
    if devices is None:
        return (device_for(device),)
    if device != "auto":
        raise ValueError("Choose either device or devices")
    indices = tuple(devices)
    if not indices or any(type(i) is not int or i < 0 for i in indices):
        raise ValueError("devices must contain nonnegative CUDA indices")
    if len(set(indices)) != len(indices):
        raise ValueError("devices must contain distinct CUDA indices")
    count = torch.cuda.device_count()
    if max(indices) >= count:
        raise ValueError(f"Requested CUDA devices {indices}, but only {count} are visible")
    return tuple(torch.device("cuda", i) for i in indices)


def _init_worker(device, make_worker):
    global _process_batch
    torch.cuda.set_device(device)
    _process_batch = make_worker(device)


def _run_batch(batch):
    return _process_batch(batch)


def gpu_batches(devices, make_worker, batches, *, prepare=None):
    """Yield (original batch, result) in order, with at most two batches in flight per GPU."""
    context = get_context("spawn")
    with ExitStack() as stack:
        pools = [
            stack.enter_context(
                ProcessPoolExecutor(
                    max_workers=1, mp_context=context, initializer=_init_worker, initargs=(device, make_worker)
                )
            )
            for device in devices
        ]
        pending = deque()
        for pool, batch in zip(cycle(pools), batches):
            job = prepare(batch) if prepare is not None else batch
            pending.append((batch, pool.submit(_run_batch, job)))
            if len(pending) == 2 * len(pools):
                original, future = pending.popleft()
                yield original, future.result()
        for original, future in pending:
            yield original, future.result()
