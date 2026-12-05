from typing import Tuple

import torch
from torch import Tensor


def sample_segments(
    z: Tensor, lengths: Tensor, segment_size: int
) -> Tuple[Tensor, Tensor, Tensor]:
    starts = (
        torch.rand(z.size(0), device=z.device)
        * (lengths - segment_size + 1).clamp_min(1)
    ).long()
    indices = starts[:, None] + torch.arange(segment_size, device=z.device)
    valid = indices < lengths[:, None]
    segments = z.gather(
        2, indices.clamp_max(z.size(2) - 1)[:, None].expand(-1, z.size(1), -1)
    )
    return segments.masked_fill(~valid[:, None], 0), starts, valid.sum(-1)
