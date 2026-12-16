# Author: Jinbo Zhu
# Copyright (c) 2026 Jinbo Zhu
"""Convert only the pointwise and symmetric operations to cuEquivariance."""

import torch
from jet_mace.cueq import to_cueq_hybrid
from cuequivariance_torch import Linear, SymmetricContraction


def convert(source):
    """Keep the convolution paths of the source model and its unary residual."""
    p = next(source.parameters())
    # Initializing cuEq layers must not advance the caller's MD random stream.
    with torch.random.fork_rng(devices=[p.device] if p.is_cuda else []):
        target = to_cueq_hybrid(source, p.device).eval().requires_grad_(False)

    if (target.heads != source.heads or not torch.equal(target.atomic_numbers, source.atomic_numbers)
            or len(target.interactions) != 2 or len(target.products) != 2):
        raise ValueError("Converted model does not match MH-1")
    for src, dst, product in zip(source.interactions, target.interactions, target.products):
        cfg = dst.cueq_config
        if (not cfg.enabled or cfg.layout_str != "ir_mul" or cfg.conv_fusion
                or not isinstance(dst.linear_up, Linear)
                or not isinstance(product.symmetric_contractions, SymmetricContraction)
                or src.conv_tp.instructions != dst.conv_tp.instructions):
            raise ValueError("Unsupported cuEquivariance layout for JET")
    return target
