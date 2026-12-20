"""Device-bound ModernBERT projections and token tables for optimized inference."""

import torch

from .kernels.sm12x.embedding import lookup
from .kernels.sm12x.mxfp4 import MXFP4
from .kernels.sm12x.mxfp8 import project
from .plan import has_b12x


class PackedLinear(torch.nn.Module):
    def __init__(self, codes, scales, smooth):
        super().__init__()
        # The execution plan owns packed GPU tensors outside Module.to(dtype),
        # which would cast both the floating-point codes and their E8M0 scales.
        self.packed = (
            MXFP4(codes, scales, smooth) if codes.dtype == torch.uint8 else (codes, scales, smooth)
        )
        self.b12x = codes.dtype != torch.uint8 and has_b12x()

    def forward(self, x):
        return project(x.contiguous(), self.packed, b12x=self.b12x)


class WeightOnlyLinear(torch.nn.Module):
    def __init__(self, codes, scales, smooth):
        super().__init__()
        self.codes = codes
        self.scales = scales
        self.smooth = smooth

    def forward(self, x):
        from .kernels.sm12x.w4a16 import project as weight_only

        return weight_only(x, self.codes, self.scales, self.smooth)


class PackedEmbedding(torch.nn.Module):
    def __init__(self, codes, scales):
        super().__init__()
        self.codes = codes
        self.scales = scales

    def forward(self, ids):
        return lookup(ids, self.codes, self.scales)
