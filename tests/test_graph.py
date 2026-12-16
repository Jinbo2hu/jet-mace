# Author: Jinbo Zhu
# Copyright (c) 2026 Jinbo Zhu
"""Check graph geometry, isolation and the public ASE execution path."""

import os

import numpy as np
import pytest
import torch
from jet_mace import convert
from jet_mlip import ops
from mace.calculators import MACECalculator
from mace.modules.blocks import mask_head

from jet_mh import JETCalculator, graph
from jet_mh.calculator import _inference, _validate
from neighbor_audit import _compare, _pair_ids, audit


@pytest.mark.parametrize("ids", [[h] * 4 for h in range(6)] + [[1, 0, 4, 2, 1, 5, 3]])
def test_mask_and_gradient(ids):
    heads = torch.tensor(ids)
    x = torch.randn(len(ids), 42, requires_grad=True)
    original = mask_head(x, heads, 6)
    new = graph.apply_mask(x, heads, graph.make_table(6, 42, device="cpu"))
    assert torch.equal(new, original)
    grad = torch.randn_like(x)
    assert torch.equal(torch.autograd.grad(new, x, grad)[0], torch.autograd.grad(original, x, grad)[0])


def test_edge_multiplicity():
    x = np.array([[0, 0, 1, 0, 0], [0, 1, 0, 0, 0], [0, 1, 0, 0, 0]])
    assert _compare(x, x[::-1])["multiset_match"]
    with pytest.raises(RuntimeError, match="multiset"):
        _compare(x, x[[0, 0, 1]])


def test_cuda_dependencies(monkeypatch):
    from types import SimpleNamespace
    from jet_mh.convolution import check_operators

    monkeypatch.setattr(ops, "has_op", lambda name: name != "cand_build")
    with pytest.raises(RuntimeError, match="cand_build"):
        check_operators()
    monkeypatch.setattr(ops, "has_op", lambda name: True)
    monkeypatch.setattr(torch.ops, "cuequivariance", SimpleNamespace())
    with pytest.raises(RuntimeError, match="uniform_1d"):
        check_operators()


def test_precision_scope(monkeypatch):
    monkeypatch.setenv("JET_ASE_GRAPH", "0")
    before = torch.get_default_dtype()
    old = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    try:
        torch.set_default_dtype(torch.float64)
        with pytest.raises(ValueError):
            with _inference():
                assert torch.get_default_dtype() == torch.float32
                assert os.environ["JET_ASE_GRAPH"] == "1"
                raise ValueError
        assert os.environ["JET_ASE_GRAPH"] == "0"
        assert torch.get_default_dtype() == torch.float64
        assert old == (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    finally:
        torch.set_default_dtype(before)


def test_invalid_inputs(atoms):
    with pytest.raises(ValueError):
        JETCalculator(head="unknown")
    with pytest.raises(TypeError):
        JETCalculator(convert2fp64="false")
    atoms.numbers[0] = 1
    with pytest.raises(ValueError, match="subset"):
        _validate(atoms)
    atoms.numbers[0] = 8
    atoms.cell[0] = 0
    with pytest.raises(ValueError, match="periodic"):
        _validate(atoms)


def test_graph_math_and_ase(cpu_graph, atoms):
    calc = cpu_graph
    atoms.calc = calc
    original = MACECalculator.calculate
    atoms.get_forces()
    assert calc.jet_graph.key is None
    for frame in (atoms, atoms[::-1]):
        frame.positions[0, 0] += 0.021
        frame.cell[0, 2] += 0.013
        original(calc, frame)
        expected = calc.results.copy()
        calc.calculate(frame)
        g = calc.jet_graph
        for k, atol in (("energy", 2e-5), ("forces", 2e-5), ("stress", 1e-6), ("node_energy", 1e-5)):
            np.testing.assert_allclose(calc.results[k], expected[k], rtol=0, atol=atol)
        z = calc.models[0].atomic_numbers[g.s_types].numpy()
        ids = _pair_ids(z, g.s_ei.numpy()[::-1])
        assert set(ids) == set(range(9))
        for block in calc.models[0].interactions:
            np.testing.assert_array_equal(block.macetp._z_cache["idx"].numpy(), ids)
    assert ops.EDGE_MASK is convert.CSR is convert.SPECIES is None
    assert MACECalculator.calculate is original
    atoms.pbc[0] = False
    with pytest.raises(ValueError, match="periodic"):
        calc.calculate(atoms)
    assert not calc.results


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("high", [True, False])
def test_cuda_capture_and_replay(high, atoms):
    calc = JETCalculator(convert2fp64=high)
    for phase in ("eager", "capture"):
        audit(calc, atoms)
        assert calc.last_execution == phase
    initial = calc.results["forces"].copy()
    atoms.set_cell(atoms.cell.array * 1.002, scale_atoms=True)
    assert audit(calc, atoms)["graph_replay"]
    assert calc.last_execution == "replay"
    assert not np.array_equal(initial, calc.results["forces"])
    atoms.pbc[0] = False
    with pytest.raises(ValueError, match="periodic"):
        calc.calculate(atoms)
    assert not calc.results
