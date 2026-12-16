# Author: Jinbo Zhu
# Copyright (c) 2026 Jinbo Zhu
"""Compare the full MH-1 path to isolated MACE FP64 and FP32 processes."""

import argparse
import gc
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from ase import Atoms
from ase.io import read

DATA = Path(__file__).resolve().parent / "data"
ROOT = DATA.parents[1]
CELLS = (9516, 9515, 731836, 1229033, 732264, 707135, 1193561, 1103547)


def structures(large):
    cells = [read(DATA / f"mp-{i}.cif") for i in CELLS]
    assert sum(map(len, cells)) == 119
    rounded = [a.copy() for a in cells]
    for a in rounded:
        a.set_cell(a.cell.array.astype("f4").astype("f8"), scale_atoms=False)
        a.positions[:] = a.positions.astype("f4").astype("f8")
    yield "raw", cells
    yield "s3", rounded
    if large:
        for n in (3, 5):
            a = cells[1].repeat((n, n, n))
            yield f"AlSiO{len(a)}", [a]
        for name in ("SiO2", "Al2O3"):
            yield name, [read(DATA / f"{name}.POSCAR", format="vasp")]


def dynamic_frames():
    a = read(DATA / "mp-1229033.cif")
    b = a.copy()
    b.set_cell(1.002 * a.cell.array, scale_atoms=True)
    c = b.copy()
    i = np.flatnonzero(c.numbers != c.numbers[0])[0]
    c.numbers[[0, i]] = c.numbers[[i, 0]]
    yield "pbc", [a, a[::-1], b, c, a]
    yield "cutoff", [Atoms("AlOSi", positions=[[0., 0., 0.], [1.8, 0., 0.], [x, 0., 0.]],
                           cell=[20.] * 3, pbc=True) for x in (5.999, 6.001, 5.999)]
    yield "repeat", [b] * 3


def make_calculator(mode, head, device):
    import mace
    from mace.calculators import MACECalculator
    from jet_mh.model import load_model

    if mode == "jet":
        from jet_mh import JETCalculator, graph

        if device == "cuda":
            return JETCalculator(head=head)
        # CPU tests use the original Torch reference convolution, without capture.
        calc = JETCalculator.__new__(JETCalculator)
        from unittest.mock import patch
        with patch("cuequivariance_torch.primitives.segmented_polynomial.HAS_CUE_OPS", False):
            calc._initialize(load_model(), head, True, "cpu")
        graph.install_mask(calc.models[0])
        return calc
    if not Path(mace.__file__).resolve().is_relative_to(ROOT / "build/upstream/mace"):
        raise RuntimeError("Baseline process must use pristine MACE")
    dtype = "float64" if mode == "fp64" else "float32"
    model = load_model()
    model.double() if mode == "fp64" else model.float()
    return MACECalculator(models=model, head=head, device=device, default_dtype=dtype)


def evaluate(calc, atoms, gpu_jet):
    from mace.calculators import MACECalculator

    if gpu_jet:
        from neighbor_audit import audit

        proof = audit(calc, atoms)
        proof["execution"] = calc.last_execution
    else:
        batches = []

        def record(model, args):
            batch = args[0]
            assert batch["head"].tolist() == [model.heads.index(calc.head)]
            rows = np.column_stack((batch["edge_index"].T.cpu().numpy(),
                                    batch["unit_shifts"].cpu().numpy())).astype("<i8")
            batches.append(dict(edges=len(rows), cpu_ordered_sha256=sha256(rows.tobytes()).hexdigest()))

        with calc.models[0].register_forward_pre_hook(record):
            MACECalculator.calculate(calc, atoms)
        proof, = batches
    values = {k: np.asarray(calc.results[k], dtype=float).tolist()
              for k in ("energy", "forces", "stress")}
    return dict(values, graph=proof)


def profile_replay(calc, atoms):
    """Observe one replay outside the MD timings, including the vector gradient."""
    import torch

    implementations = [type(p.symmetric_contractions.f.m).__name__ for p in calc.models[0].products]
    assert implementations == ["SegmentedPolynomialFromUniform1dJit"] * 2
    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    with torch.profiler.profile(activities=activities) as prof:
        calc.calculate(atoms)
        torch.cuda.synchronize()
    assert calc.last_execution == "replay"
    names = [e.name for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]
    counts = {k: sum("jet_mlip::cf::" + k in n for n in names)
              for k in ("fwd_kernel", "bwd_kernel", "tbwd_vec_kernel")}
    assert min(counts.values()) >= 2, counts
    return dict(kernels=counts, cuEq=implementations,
                graph_launches=sum("GraphLaunch" in e.name for e in prof.events()))


def worker(mode, device, out, large):
    import torch
    from jet_mh.model import HEADS

    if mode == "jet" and device == "cpu":
        # This process only runs the CPU reference, even in a CUDA installation.
        from jet_mlip import ops
        ops._C_PATH = None
        ops.is_available = lambda: False

    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    data = {}
    gpu_jet = device == "cuda" and mode == "jet"
    for head in HEADS:
        print(mode, head, flush=True)
        calc = make_calculator(mode, head, device)
        for label, frames in structures(large and head == "omat_pbe"):
            group = data[f"{head}/{label}"] = []
            for a in frames:
                if gpu_jet:
                    startup = [evaluate(calc, a, True) for _ in range(2)]
                row = evaluate(calc, a, gpu_jet)
                if gpu_jet:
                    assert row["graph"]["execution"] == "replay"
                    row["startup"] = startup
                group.append(row)
        if head == "omat_pbe":
            for part, frames in dynamic_frames():
                if gpu_jet and part == "repeat":
                    # The cutoff probe used three atoms. Capture on the original
                    # nine-atom cell and change it on the very first replay.
                    from jet_mh.graph import counts

                    a = read(DATA / "mp-1229033.cif")
                    before = counts(calc)
                    calc.calculate(a)
                    assert calc.last_execution == "eager"
                    calc.calculate(a)
                    assert calc.last_execution == "capture"
                    forces = calc.results["forces"].copy()
                    changed = evaluate(calc, frames[0], True)
                    assert calc.last_execution == "replay"
                    assert counts(calc)[:2] == (before[0] + 1, before[1] + 1)
                    assert not np.array_equal(forces, calc.results["forces"])
                    data["first_changed_replay"] = changed
                elif gpu_jet:
                    calc.calculate(frames[0])
                    calc.calculate(frames[0])
                seq = [evaluate(calc, a, gpu_jet) for a in frames]
                if gpu_jet:
                    assert all(r["graph"]["graph_replay"] for r in seq)
                if part == "cutoff":
                    assert [r["graph"]["edges"] for r in seq] == [6, 4, 6]
                if part == "pbc":
                    np.testing.assert_allclose(seq[0]["forces"][::-1], seq[1]["forces"], atol=1e-4, rtol=0)
                data["dynamic/" + part] = seq
            if gpu_jet:
                data["profile"] = profile_replay(calc, frames[-1])
        del calc
        gc.collect()
    (out / f"{mode}.json").write_text(json.dumps(data, allow_nan=False))


def errors(actual, ref):
    diff, energy, stress = [], [], []
    for a, b in zip(actual, ref, strict=True):
        assert a["graph"]["cpu_ordered_sha256"] == b["graph"]["cpu_ordered_sha256"]
        diff.append(np.asarray(a["forces"]) - b["forces"])
        energy.append(abs(a["energy"] - b["energy"]) / len(a["forces"]))
        stress.append(np.abs(np.asarray(a["stress"]) - b["stress"]).max())
    f = np.concatenate(diff)
    return dict(rms=float(np.sqrt(np.mean(f * f))), maximum=float(np.abs(f).max()),
                energy_per_atom=max(energy), stress_max=float(max(stress)))


def compare(jet, native, ref):
    base, obs = errors(native, ref), errors(jet, ref)
    return dict(fp32=base, jet=obs, passed=obs["rms"] <= 1.10 * base["rms"]
                and obs["maximum"] <= 1.20 * base["maximum"])


def report(out):
    ref, native, jet = (json.loads((out / f"{mode}.json").read_text())
                        for mode in ("fp64", "fp32", "jet"))
    changed = jet.pop("first_changed_replay", None)
    profile = jet.pop("profile", None)
    assert jet.keys() == native.keys() == ref.keys()
    groups, diagnostics = {}, {}
    for key, obs in jet.items():
        if key.startswith("dynamic/"):
            diagnostics[key] = [compare([a], [b], [c]) for a, b, c in
                                zip(obs, native[key], ref[key], strict=True)]
            continue
        groups[key] = compare(obs, native[key], ref[key])
        if "startup" in obs[0]:
            for i in (0, 1):
                calls = [x["startup"][i] for x in obs]
                groups[f"{key}/call{i+1}"] = dict(compare(calls, native[key], ref[key]),
                                                  phases=[c["graph"]["execution"] for c in calls])
    diagnostics["fixed_reference"] = [
        compare([x], [native["dynamic/pbc"][2]], [ref["dynamic/pbc"][2]])
        for x in jet["dynamic/repeat"]
    ]
    if changed:
        diagnostics["first_changed_replay"] = [
            compare([changed], [native["dynamic/pbc"][2]], [ref["dynamic/pbc"][2]])
        ]
    failed = [k for k, v in groups.items() if not v["passed"]]
    exceptions = {k: [i for i, row in enumerate(v) if not row["passed"]]
                  for k, v in diagnostics.items()}
    summary = dict(groups=groups, failures=failed, diagnostics=diagnostics, exceptions=exceptions,
                   profile=profile)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    print(len(groups), "static and startup groups, failures", failed, "dynamic diagnostics", exceptions)
    if failed:
        raise SystemExit(1)


def test_force_metric():
    def frame(error):
        return dict(forces=[[error, 0, 0]], energy=0, stress=[0]*6,
                    graph={"cpu_ordered_sha256": "same"})
    assert compare([frame(1.09)], [frame(1)], [frame(0)])["passed"]
    assert not compare([frame(1.11)], [frame(1)], [frame(0)])["passed"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--large", action="store_true", help="Include the four larger static structures")
    p.add_argument("--output", type=Path, default=ROOT / "runs/accuracy")
    p.add_argument("--worker", choices=["fp64", "fp32", "jet"], help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.worker:
        worker(args.worker, args.device, args.output, args.large)
        return
    args.output.mkdir(parents=True)
    for mode in ("fp64", "fp32", "jet"):
        env = os.environ.copy()
        if mode != "jet":
            env["PYTHONPATH"] = os.pathsep.join(filter(None, (
                str(ROOT / "build/upstream/mace"), env.get("PYTHONPATH"))))
        subprocess.run([sys.executable, __file__, *sys.argv[1:], "--worker", mode], env=env, check=True)
    report(args.output)


if __name__ == "__main__":
    main()
