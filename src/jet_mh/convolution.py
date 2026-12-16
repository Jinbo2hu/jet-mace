# Author: Jinbo Zhu
# Copyright (c) 2026 Jinbo Zhu
"""MH-1 adaptation of the original JET indexed convolution."""

import torch
from common.radial_table import interpolate
from jet_mace.convert import MaceTPConv
from jet_mace.table import RadialTable
from jet_mlip import ops

from . import graph, hybrid
from .model import SPECIES
from .tables import N_GRID, load_tables, pair_index


def check_operators():
    required = ("conv_fused", "conv_fused_bwd", "build_csr", "build_csr_masked",
                "cand_build", "mliap_load", "mliap_prep")
    missing = [op for op in required if not ops.has_op(op)]
    if missing:
        raise RuntimeError(f"Rebuild JET for CUDA. Missing operators: {', '.join(missing)}")
    if not hasattr(torch.ops.cuequivariance, "uniform_1d"):
        raise RuntimeError("Missing cuEquivariance uniform_1d. Install the cu12 GPU operators.")


class MHConv(MaceTPConv):
    """Use the same sender/receiver index for tensor weights and density."""

    def __init__(self, source, layer, zz, weights, rho):
        rt = RadialTable(weights, float(source.r_max), zz)
        super().__init__(source, layer, N_GRID, species=SPECIES, prebuilt=rt)
        if self.lin is not None or self.skip or self.table.shape[-1] != 4 * self.cfg.n_weight:
            raise ValueError("Unexpected convolution layout for MH-1")
        if weights.is_cuda:
            ops.config_id(self.cfg)
        self.ir_mul = True
        self.register_buffer("rho_table", rho, persistent=False)

    def forward(self, node_feats, vectors, edge_index, node_attrs):
        if node_feats.dtype != torch.float32 or vectors.dtype != torch.float32:
            raise TypeError("JET requires FP32 features and edge vectors")
        if ops.EDGE_MASK is not None and not graph.active(self):
            raise RuntimeError("Padded edges belong to another graph")
        return super().forward(node_feats, vectors, edge_index, node_attrs)

    def edge_density(self, lengths):
        # The table includes the cutoff. Clamp endpoint rounding on padded edges.
        rho = interpolate(self.rho_table, self.r_max, lengths[:, 0], self._z_cache["idx"])
        return torch.where(lengths < self.r_max, rho.to(lengths.dtype), 0.0)


def attach(source):
    """Derive JET paths from the e3nn source before attaching to the cuEq model."""
    tables = load_tables(source)
    target = hybrid.convert(source)
    zz = pair_index(source.atomic_numbers.device)
    shared = {}
    for i, block in enumerate(target.interactions):
        if not getattr(block, "_macetp_mh_hook", False):
            raise RuntimeError("MH-1 interaction patch missing. Run scripts/install.sh")
        conv = MHConv(source, i, zz, *tables[i]).to(source.atomic_numbers.device)
        conv._z_cache = shared
        block.macetp = conv
    target.macetp_no_sh = target.macetp_all_fused = True
    return target.eval().requires_grad_(False)
