# Author: Jinbo Zhu
# Copyright (c) 2026 Jinbo Zhu
"""A real MH-1 model and JET's CPU reference math for portable regression tests."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest
from ase.io import read

from jet_mh import JETCalculator, graph
from jet_mh.model import load_model


@pytest.fixture
def atoms():
    return read(Path(__file__).parent / "data/mp-1229033.cif")


@pytest.fixture(scope="module")
def cpu_calc():
    calc = JETCalculator.__new__(JETCalculator)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("cuequivariance_torch.primitives.segmented_polynomial.HAS_CUE_OPS", False)
        calc._initialize(load_model(), "omat_pbe", True, "cpu")
    return calc


@pytest.fixture
def cpu_graph(cpu_calc, monkeypatch):
    """Use JET's actual padded forward/backward with CPU ops, without CUDA capture."""
    import jet_mace
    from mace.modules import macetp_hook
    from jet_mlip import ops

    # A CUDA build also registers device-only ops in CPU test processes.
    monkeypatch.setattr(ops, "_C_PATH", None)
    monkeypatch.setattr(ops, "is_available", lambda: False)

    # No Triton is needed for the unary MH-1 skip. Bind the original ML-IAP
    # forward privately so this fixture cannot change the installed module.
    monkeypatch.setattr(jet_mace, "skip", SimpleNamespace(NODES=None), raising=False)
    path = Path(jet_mace.__file__).with_name("mliap.py")
    spec = importlib.util.spec_from_file_location("jet_mace._cpu_mliap", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setitem(sys.modules, "jet_mace.mliap", module)
    monkeypatch.setattr(macetp_hook, "macetp_nl_device", lambda calc: calc.device)
    calc = cpu_calc
    graph.attach(calc)
    g = calc.jet_graph

    def evaluate(d):
        n = d.nlocal
        g._alloc((n, n, d.npairs + 17, n, 0))
        g._load(d.pair_i, d.pair_j, d.rij, d.npairs, True, d.elems, n)
        g.r_elems.copy_(d.elems)
        g._prep()
        g._step()
        assert int(g.s_rowptr[-1]) == d.npairs
        assert not g.s_mask[d.npairs:].any()
        assert g.o_pair_f[d.npairs:].abs().max().item() < 1e-7
        d.update_pair_forces_gpu(g.o_pair_f[:d.npairs])

    g.compute = g._compute
    g.graph_forces = evaluate
    return calc
