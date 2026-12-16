# Author: Jinbo Zhu
# Copyright (c) 2026 Jinbo Zhu
"""Check the benchmark crystal construction and integration protocol on CPU."""

import csv
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from ase.calculators.lj import LennardJones
from matscipy.neighbours import neighbour_list

path = Path(__file__).resolve().parents[1] / "benchmarks/benchmark.py"
spec = importlib.util.spec_from_file_location("mh1_benchmark", path)
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)


@pytest.mark.parametrize("n", [16, 48, 96, 496, 992])
def test_unstrained_crystal(n):
    primitive = benchmark.structure(16)
    atoms = benchmark.structure(n)
    copies = n // 16
    assert len(atoms) == n and atoms.pbc.all()
    assert round(np.linalg.det(benchmark.MATRICES[n])) == copies
    assert atoms.get_volume() == pytest.approx(copies * primitive.get_volume(), rel=1e-10)
    np.testing.assert_array_equal(atoms.numbers, np.tile(primitive.numbers, copies))
    offsets = atoms.positions - np.tile(primitive.positions, (copies, 1))
    translations = offsets @ np.linalg.inv(primitive.cell.array)
    np.testing.assert_allclose(translations, np.rint(translations), atol=1e-9, rtol=0)
    i, j, distances = neighbour_list("ijd", atoms, 6.0)
    assert len(i) == 1616 * copies
    assert len(set(zip(atoms.numbers[i], atoms.numbers[j]))) == 9
    expected = np.repeat(np.sort(neighbour_list("d", primitive, 6.0)), copies)
    np.testing.assert_allclose(np.sort(distances), expected, atol=1e-9, rtol=0)


def test_nvt_protocol_cpu():
    # A deterministic, inexpensive ASE calculator exercises the MD driver alone.
    atoms = benchmark.structure(16)
    steps = 5
    syncs = []
    md, data = benchmark.integrate(atoms.copy(), LennardJones(), steps, lambda: syncs.append(1))
    assert len(syncs) == steps + 1
    assert md["frames"] == steps + 1 and md["ps"] == 0.005
    assert md["graph"] == {} and md["target_K"] == 300.0 and md["thermostat_fs"] == 100.0
    assert md["wall_s"] * md["ns_day"] == pytest.approx(steps * 0.0864)
    assert data["positions_A"].shape == (steps + 1, 16, 3)
    assert data["stress_eV_A3"].shape == (steps + 1, 6)
    np.testing.assert_array_equal(data["positions_A"][0], atoms.positions)
    np.testing.assert_array_equal(data["time_fs"], np.arange(steps + 1))
    np.testing.assert_allclose(data["initial_momenta"].sum(axis=0), 0.0, atol=1e-12)
    assert not np.array_equal(data["positions_A"][-1], atoms.positions)
    _, repeat = benchmark.integrate(atoms.copy(), LennardJones(), steps, lambda: None)
    np.testing.assert_array_equal(data["initial_momenta"], repeat["initial_momenta"])
    np.testing.assert_allclose(data["positions_A"], repeat["positions_A"], atol=1e-12, rtol=0)


def test_release_timings(tmp_path):
    with path.with_name("results.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    times = {(int(r["atoms"]), r["backend"]): float(r["wall_s"]) for r in rows}
    assert len(rows) == len(times) == len(benchmark.MATRICES) * len(benchmark.MODES)
    cases = {}
    for r in rows:
        n, mode = int(r["atoms"]), r["backend"]
        seconds = times[n, mode]
        assert float(r["ns_day"]) == pytest.approx(864 / seconds)
        for backend in ("mace", "cueq"):
            assert float(r["speedup_vs_" + backend]) == pytest.approx(times[n, backend] / seconds)
        if mode == "jet":
            assert r["source"] == "release_h200_jet"
            cases[n] = {"md": {**r, "wall_s": seconds}}
        else:
            assert r["source"] == "earlier_h200_baselines"

    # Replaying the published times through --jet-only must give unity.
    (tmp_path / "jet").mkdir()
    (tmp_path / "jet/summary.json").write_text(json.dumps({"cases": cases}))
    benchmark.summarize(tmp_path, ("jet",))
    with (tmp_path / "results.csv").open() as stream:
        assert [float(r["speedup_vs_reference_jet"]) for r in csv.DictReader(stream)] == [1.0] * len(cases)
