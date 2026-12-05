from typing import Optional

import torch
from torch import Tensor


def sequence_mask(lengths: Tensor, max_length: int) -> Tensor:
    return torch.arange(max_length, device=lengths.device)[None] < lengths[:, None]


def normalize_sequence_mask(x: Tensor, mask: Optional[Tensor] = None) -> Tensor:
    if mask is None:
        return torch.ones(x.shape[:2], device=x.device, dtype=torch.bool)
    return mask.to(dtype=torch.bool)
