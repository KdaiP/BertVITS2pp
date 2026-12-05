from threading import local

from numpy import int32
import torch

from .core import maximum_path_jit


class _Workspace(local):
    def __init__(self):
        self.capacity = 0
        self.storage = None

    def buffers(self, shape, size):
        if self.storage is None or size > self.capacity:
            self.storage = torch.empty((2, size), dtype=torch.float32, device="cpu",
                                       pin_memory=False)
            self.capacity = size
        return (self.storage[0, :size].view(shape),
                self.storage[1, :size].view(shape))


_workspace = _Workspace()


def maximum_path(neg_cent, mask):
    device = neg_cent.device
    dtype = neg_cent.dtype
    scores, path = _workspace.buffers(neg_cent.shape, neg_cent.numel())
    scores.copy_(neg_cent.detach(), non_blocking=False)
    path.zero_()

    t_t_max = mask.sum(1)[:, 0].detach().cpu().numpy().astype(int32)
    t_s_max = mask.sum(2)[:, 0].detach().cpu().numpy().astype(int32)
    maximum_path_jit(path.numpy(), scores.numpy(), t_t_max, t_s_max)
    return path.to(device=device, dtype=dtype, non_blocking=False, copy=True)
