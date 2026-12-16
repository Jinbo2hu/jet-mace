# Author: Jinbo Zhu
# Copyright (c) 2026 Jinbo Zhu
"""Bind JET's ASE graph and the MH-1 readout to one calculator."""

from contextvars import ContextVar
from types import MethodType

import torch
from ase.calculators.calculator import all_changes
from jet_mace import ase_graph, convert
from jet_mlip import ops
from mace.calculators import MACECalculator
from mace.modules import macetp_hook
from mace.modules.blocks import NonLinearReadoutBlock, mask_head

_current = ContextVar("jet_mh_graph", default=None)


def make_table(num_heads, width, *, device, dtype=torch.float32):
    """Evaluate the original MACE mask on CPU once, before CUDA capture."""
    if num_heads < 1 or width < 1 or width % num_heads:
        raise ValueError("Expected equally sized MACE head blocks")
    ones = torch.ones(num_heads, width, device="cpu", dtype=dtype)
    heads = torch.arange(num_heads, device="cpu")
    return mask_head(ones, heads, num_heads).to(device=device, dtype=dtype)


def apply_mask(x, heads, table):
    """Select one mask per node without a host scalar assignment."""
    if (x.ndim != 2 or table.ndim != 2 or table.shape[1] != x.shape[1]
            or heads.shape != (x.shape[0],) or heads.dtype != torch.long
            or x.device != heads.device or x.device != table.device or x.dtype != table.dtype):
        raise ValueError("Incompatible MH head mask inputs")
    return x * table.index_select(0, heads)


def _readout(block, x, heads=None):
    hidden = block.non_linearity(block.linear_1(x))
    if heads is not None:
        hidden = apply_mask(hidden, heads, block._mh_head_masks)
    return block.linear_2(hidden)


def install_mask(model):
    """Use the same capture-safe readout for eager and graph execution."""
    block = model.readouts[-1]
    if (type(block) is not NonLinearReadoutBlock or block.training
            or block.num_heads != len(model.heads) or "forward" in vars(block)):
        raise ValueError("Expected the original MH-1 nonlinear readout in evaluation mode")
    param = next(block.parameters())
    table = make_table(block.num_heads, block.hidden_irreps.dim,
                       device=param.device, dtype=param.dtype)
    block.register_buffer("_mh_head_masks", table, persistent=False)
    block.forward = MethodType(_readout, block)
    return model


def counts(calc):
    """Return CUDA graph captures, replays and neighbor-list updates."""
    g = getattr(calc, "jet_graph", None)
    if g is None:
        return 0, 0, 0
    return g.n_captures, g.n_replays, g.n_lists


def active(module):
    """Recognize the model and convolutions that own JET's shared buffers."""
    g = _current.get()
    if (g is None or ops.EDGE_MASK is None or ops.EDGE_MASK is not g.s_mask
            or convert.CSR is None or convert.CSR[0] is not g.s_rowptr
            or convert.CSR[1] is not g.s_perm or convert.SPECIES is not g.s_types):
        return False
    owner = g.model.model
    return module is owner or any(module is b.macetp for b in owner.interactions)


def attach(calc):
    """Create an instance-local step while leaving MACECalculator unchanged."""
    if getattr(calc, "jet_graph", None) is not None:
        raise RuntimeError("Create a fresh calculator for graph execution")
    if getattr(MACECalculator.calculate, "jet", False):
        raise RuntimeError("A global JET ASE hook is already installed")
    model = calc.models[0]
    if calc.head not in calc.available_heads or tuple(calc.available_heads) != tuple(model.heads):
        raise ValueError("Unknown or inconsistent MH-1 head")
    g = ase_graph._graph(calc, macetp_hook.macetp_nl_device)
    if g is None:
        raise RuntimeError("JET ASE graph requires a supported model and GPU neighbor list")
    install_mask(model)
    g._mh_step = ase_graph.make_step(MACECalculator.calculate)
    g._mh_head = calc.head
    g._mh_precision = calc.convert2fp64
    return calc


def calculate(calc, atoms, properties=None, system_changes=all_changes):
    """Dispatch a serialized ASE call and report what JET actually executed."""
    g = calc.jet_graph
    if (g.model.model is not calc.models[0] or g._mh_head != calc.head
            or g._mh_precision != calc.convert2fp64):
        raise RuntimeError("Model, head or geometry precision changed after graph setup")
    if (_current.get() is not None or ops.EDGE_MASK is not None or convert.CSR is not None
            or (torch.device(calc.device).type == "cuda" and torch.cuda.is_current_stream_capturing())):
        raise RuntimeError("Nested or external CUDA graph capture is unsupported")
    if ase_graph._graph(calc, macetp_hook.macetp_nl_device) is not g:
        raise RuntimeError("The calculator is no longer eligible for JET graph execution")

    captures, replays, _ = counts(calc)
    token = _current.set(g)
    try:
        g._mh_step(calc, atoms, properties, system_changes)
    finally:
        _current.reset(token)
    if calc.jet_graph is not g:
        raise RuntimeError("JET invalidated the active graph")

    # Eager frames may replace the shared pair cache. Keep the captured tensors
    # alive and expose their current contents after each replay.
    cache = g.model.model.interactions[0].macetp._z_cache
    if g.n_captures != captures:
        g._mh_pair_tensors = cache["z"], cache["idx"]
        calc.last_execution = "capture"
    elif g.n_replays != replays:
        cache["z"], cache["idx"] = g._mh_pair_tensors
        calc.last_execution = "replay"
    else:
        calc.last_execution = "eager"
