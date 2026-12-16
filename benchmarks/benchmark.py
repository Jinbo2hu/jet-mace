# Author: Jinbo Zhu
# Copyright (c) 2026 Jinbo Zhu
"""Compare MH-1 on one GPU with the same fixed-cell NVT protocol in each process."""

import argparse
import csv
import gc
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from contextlib import ExitStack
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import ase
import numpy as np
from ase import units
from ase.build import make_supercell
from ase.io import read
from ase.md.langevinbaoab import LangevinBAOAB
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "build/upstream/mace"
MODES = ("mace", "cueq", "jet")
SEED = 2949879616531693242
TEMP_K, DT_FS, TAU_FS, STEPS = 300.0, 1.0, 100.0, 10_000
WARMUP, REPEATS = 10, 50

# Integer bases minimizing the deviation of the cell metric from simple cubic.
# Preserve the primitive basis and original atom order for the 16-atom case.
MATRICES = {
    16: [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    48: [[0, 1, -1], [1, 1, 1], [2, 1, 0]],
    96: [[0, 1, 1], [1, -1, 1], [2, 2, 0]],
    496: [[0, 3, -1], [2, 1, -2], [-3, -2, -2]],
    992: [[0, 4, -1], [1, 1, -3], [-5, -3, -1]],
}


def structure(n):
    primitive = read(ROOT / "tests/data/mp-9515.cif")
    if n == 16:
        return primitive
    return make_supercell(primitive, np.asarray(MATRICES[n]), wrap=True, order="cell-major")


def integrate(atoms, calc, steps, sync, counts=None):
    """Time only integration, synchronization and in-memory frame observations."""
    atoms.calc = calc
    rng = np.random.default_rng(SEED)
    MaxwellBoltzmannDistribution(atoms, temperature_K=TEMP_K, rng=rng)
    Stationary(atoms, preserve_temperature=True)
    initial_momenta = atoms.get_momenta()
    dyn = LangevinBAOAB(
        atoms, timestep=DT_FS * units.fs, temperature_K=TEMP_K,
        T_tau=TAU_FS * units.fs, externalstress=None, rng=rng,
    )
    n, frames = len(atoms), steps + 1
    cell = atoms.cell.array.copy()
    numbers = atoms.numbers.copy()
    data = dict(
        atomic_numbers=numbers, cell_A=cell, initial_momenta=initial_momenta,
        time_fs=np.arange(frames) * DT_FS, positions_A=np.empty((frames, n, 3)),
        stress_eV_A3=np.empty((frames, 6)), temperature_K=np.empty(frames),
        epot_eV=np.empty(frames), ekin_eV=np.empty(frames),
        max_force_eV_A=np.empty(frames), step_ms=np.empty(steps),
        capture=np.zeros(steps, dtype=bool),
    )

    def observe(i):
        if not np.array_equal(atoms.cell.array, cell) or not np.array_equal(atoms.numbers, numbers):
            raise RuntimeError(f"Cell or atom identities changed at step {i}")
        result = calc.results
        if result["forces"].shape != (n, 3) or result["stress"].shape != (6,):
            raise RuntimeError("Expected per-atom forces and Voigt stress")
        data["positions_A"][i] = atoms.positions
        data["stress_eV_A3"][i] = result["stress"]
        data["temperature_K"][i] = atoms.get_temperature()
        data["epot_eV"][i] = result["energy"]
        data["ekin_eV"][i] = atoms.get_kinetic_energy()
        data["max_force_eV_A"][i] = np.max(np.abs(result["forces"]))
        if not (np.isfinite(data["temperature_K"][i] + data["epot_eV"][i]
                            + data["max_force_eV_A"][i])
                and np.isfinite(data["stress_eV_A3"][i]).all()):
            raise RuntimeError(f"Nonfinite result at step {i}")

    iterator = dyn.irun(steps)
    if next(iterator) or dyn.nsteps != 0:
        raise RuntimeError("Missing initial NVT frame")
    observe(0)
    before = counts(calc) if counts else None
    sync()
    start = perf_counter()
    for i in range(1, frames):
        t0 = perf_counter()
        done = next(iterator)
        sync()
        data["step_ms"][i - 1] = (perf_counter() - t0) * 1000
        if done != (i == steps) or dyn.nsteps != i:
            raise RuntimeError("Unexpected NVT step sequence")
        if counts:
            if calc.last_execution not in ("capture", "replay"):
                raise RuntimeError(f"Graph bypassed at step {i}")
            data["capture"][i - 1] = calc.last_execution == "capture"
        observe(i)
        if i % 1000 == 0:
            print(f"{n} atoms, step {i}, {atoms.get_temperature():.2f} K", flush=True)
    wall = perf_counter() - start
    data["final_momenta"] = atoms.get_momenta()
    if not all(np.isfinite(a).all() for a in data.values()):
        raise RuntimeError("Nonfinite NVT trajectory")
    graph = {}
    if counts:
        captured, replayed, updated = (y - x for x, y in zip(before, counts(calc)))
        if captured + replayed != steps or captured != data["capture"].sum() or not replayed:
            raise RuntimeError("Expected one graph evaluation per MD step")
        graph = dict(captures=captured, replays=replayed, graph_list_updates=updated)
    times = data["step_ms"]
    md = dict(
        steps=steps, frames=frames, dt_fs=DT_FS, ps=steps * DT_FS / 1000,
        seed=SEED, target_K=TEMP_K, thermostat_fs=TAU_FS, graph=graph,
        mean_K=float(data["temperature_K"][1:].mean()), wall_s=wall,
        ns_day=steps * DT_FS * 1e-6 * 86400 / wall,
        median_ms=float(np.median(times)), p90_ms=float(np.percentile(times, 90)),
    )
    return md, data


def calculator(mode):
    if mode == "jet":
        from jet_mh import JETCalculator

        return JETCalculator(model="mh-1", head="omat_pbe", convert2fp64=True)

    import mace
    from mace.calculators import MACECalculator
    from jet_mh.model import load_model

    if not Path(mace.__file__).resolve().is_relative_to(UPSTREAM.resolve()):
        raise RuntimeError(f"Expected unmodified MACE from {UPSTREAM}, got {mace.__file__}")
    return MACECalculator(
        models=load_model().float(), head="omat_pbe", device="cuda",
        default_dtype="float32", enable_cueq=mode == "cueq",
    )


def baseline_audit(calc, atoms):
    """Inspect the graph passed to MACE and both symmetric contraction calls."""
    from mace.data import get_neighborhood

    model = calc.models[0]
    calls, batches = [], []

    def inspect_batch(module, args):
        batch = args[0]
        if batch["head"].tolist() != [model.heads.index("omat_pbe")]:
            raise RuntimeError("Incorrect MH-1 head")
        batches.append(np.column_stack((
            batch["edge_index"].T.cpu().numpy(), batch["unit_shifts"].cpu().numpy(),
        )))

    with ExitStack() as stack:
        stack.callback(model.register_forward_pre_hook(inspect_batch).remove)
        for product in model.products:
            layer = product.symmetric_contractions
            stack.callback(layer.register_forward_pre_hook(lambda mod, args: calls.append(mod)).remove)
        calc.calculate(atoms)
    if calls != [p.symmetric_contractions for p in model.products] or len(batches) != 1:
        raise RuntimeError("Missing MACE layer calls")
    ij, _, shifts, _ = get_neighborhood(
        atoms.positions, calc.r_max, tuple(atoms.pbc), atoms.cell.array.copy()
    )
    expected = np.column_stack((ij.T, shifts)).astype("<i8")
    if not np.array_equal(batches[0], expected):
        raise RuntimeError("MACE input differs from the CPU periodic graph")
    return dict(edges=len(expected), cpu_ordered_sha256=hashlib.sha256(expected.tobytes()).hexdigest())


def start_jet(calc, atoms, audit):
    """Confirm a cold start, capture of both cuEq contractions and an actual replay."""
    import torch
    from jet_mh.graph import active

    model = calc.models[0]
    if not calc.convert2fp64 or any(not b.macetp.rho_table.numel() for b in model.interactions):
        raise RuntimeError("Expected FP64 geometry and tabulated MH-1 density")
    layers = [model.readouts[-1], *(p.symmetric_contractions.f.m for p in model.products)]
    trace = [[] for _ in layers]

    def record(i):
        def hook(module, args):
            if active(model):
                trace[i].append(torch.cuda.is_current_stream_capturing())
        return hook

    startup = {}
    with ExitStack() as stack:
        for i, layer in enumerate(layers):
            stack.callback(layer.register_forward_pre_hook(record(i)).remove)
        for phase in ("eager", "capture"):
            startup[phase] = audit(calc, atoms)
            if calc.last_execution != phase:
                raise RuntimeError(f"Expected {phase}, got {calc.last_execution}")
    if trace != [[False, False, True]] * 3:
        raise RuntimeError(f"Unexpected readout and cuEq capture trace {trace}")
    first = audit(calc, atoms)
    if not first["graph_replay"] or any(
        row["multiset_sha256"] != first["multiset_sha256"] for row in startup.values()
    ):
        raise RuntimeError("Initial neighbor list changed during CUDA graph startup")
    return dict(capture_trace=trace, startup_audits=startup, initial_audit=first)


def run_case(mode, n, out, audit, counts):
    import torch

    sync = torch.cuda.synchronize
    atoms = structure(n)
    t0 = perf_counter()
    calc = calculator(mode)
    sync()
    init = perf_counter() - t0
    model = calc.models[0]
    if (calc.head != "omat_pbe" or calc.r_max != 6.0 or len(model.products) != 2
            or next(model.parameters()).dtype != torch.float32):
        raise RuntimeError("Unexpected MH-1 parameters")
    layers = [type(p.symmetric_contractions).__module__ for p in model.products]
    if any(name.startswith("cuequivariance") != (mode != "mace") for name in layers):
        raise RuntimeError(f"Incorrect contraction modules for {mode}: {layers}")
    t0 = perf_counter()
    if mode == "jet":
        result = start_jet(calc, atoms, audit)
    else:
        if calc._enable_cueq != (mode == "cueq") or any(hasattr(b, "macetp") for b in model.interactions):
            raise RuntimeError("Unexpected baseline backend")
        calc.calculate(atoms)
        result = dict(initial_audit=audit(calc, atoms))
    sync()
    result.update(init_s=init, startup_with_audit_s=perf_counter() - t0, contractions=layers)
    if len(atoms) != n or result["initial_audit"]["edges"] != 1616 * (n // 16):
        raise RuntimeError("Unexpected starting structure")
    before = counts(calc) if counts else None
    for _ in range(WARMUP):
        calc.calculate(atoms)
    sync()
    samples = []
    for _ in range(REPEATS):
        t0 = perf_counter()
        calc.calculate(atoms)
        sync()
        samples.append((perf_counter() - t0) * 1000)
    if counts:
        captures, replays, _ = counts(calc)
        if captures != before[0] or replays - before[1] != WARMUP + REPEATS:
            raise RuntimeError("Expected fixed-structure graph replays")
    torch.cuda.reset_peak_memory_stats()
    md, data = integrate(atoms, calc, STEPS, sync, counts)
    md["peak_MiB"] = torch.cuda.max_memory_allocated() / 2**20
    last = audit(calc, atoms)
    if counts and not last["graph_replay"]:
        raise RuntimeError("Final CUDA graph replay missing")
    if not all(np.isfinite(calc.results[k]).all() for k in ("energy", "forces", "stress")):
        raise RuntimeError("Nonfinite endpoint")
    np.savez(out / f"{n}.npz", **data)
    result.update(matrix=MATRICES[n], static_ms=samples, md=md, final_audit=last)
    print(f"{mode} {n} atoms, {md['wall_s']:.2f} s, {md['ns_day']:.3f} ns/day", flush=True)
    return result


def worker(mode, out):
    import mace
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("The benchmark requires CUDA")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if mode == "jet":
        from jet_mh.graph import counts

        path = ROOT / "tests/neighbor_audit.py"
        spec = importlib.util.spec_from_file_location("jet_neighbor_audit", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        audit = module.audit
    else:
        audit, counts = baseline_audit, None
    out.mkdir()
    report = dict(
        backend=mode, model="mh-1", head="omat_pbe", convert2fp64=mode == "jet",
        ensemble="NVT", integrator="ASE LangevinBAOAB", primitive="mp-9515",
        torch=str(torch.__version__), cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
        mace=mace.__version__, ase=ase.__version__, numpy=np.__version__,
        cueq=version("cuequivariance-torch"),
        warmup=WARMUP, repeats=REPEATS, cases={},
    )
    for n in MATRICES:
        report["cases"][n] = run_case(mode, n, out, audit, counts)
        (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        gc.collect()
        torch.cuda.empty_cache()


def verify_start(out, reports, n):
    first = reports["jet"]["cases"][str(n)]["initial_audit"]
    with np.load(out / "jet" / f"{n}.npz") as reference:
        positions = reference["positions_A"][0]
        for mode in ("mace", "cueq"):
            audit = reports[mode]["cases"][str(n)]["initial_audit"]
            if audit["cpu_ordered_sha256"] != first["cpu_ordered_sha256"]:
                raise RuntimeError(f"Initial CPU neighbor list changed for {mode}, {n} atoms")
            with np.load(out / mode / f"{n}.npz") as data:
                for key in ("cell_A", "atomic_numbers", "initial_momenta", "time_fs"):
                    np.testing.assert_array_equal(data[key], reference[key])
                np.testing.assert_array_equal(data["positions_A"][0], positions)


def summarize(out, modes):
    reports = {m: json.loads((out / m / "summary.json").read_text()) for m in modes}
    jet_only = len(modes) == 1
    if jet_only:
        with Path(__file__).with_name("results.csv").open() as stream:
            reference = {int(r["atoms"]): float(r["wall_s"]) for r in csv.DictReader(stream)
                         if r["backend"] == "jet" and r["source"] == "release_h200_jet"}
    rows = []
    for n in MATRICES:
        if not jet_only:
            verify_start(out, reports, n)
        md = {m: reports[m]["cases"][str(n)]["md"] for m in modes}
        for mode, result in md.items():
            time = result["wall_s"]
            row = dict(atoms=n, backend=mode, wall_s=time, ns_day=result["ns_day"])
            if jet_only:
                row["speedup_vs_reference_jet"] = reference[n] / time
            else:
                row.update(speedup_vs_mace=md["mace"]["wall_s"] / time,
                           speedup_vs_cueq=md["cueq"]["wall_s"] / time)
            row.update({k: result[k] for k in ("median_ms", "p90_ms", "mean_K", "steps", "dt_fs", "ps")})
            rows.append(row)
    with (out / "results.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/benchmark", help="New output directory")
    parser.add_argument("--jet-only", action="store_true", help="Compare JET with the H200 release timings")
    parser.add_argument("--worker", choices=MODES, help=argparse.SUPPRESS)
    args = parser.parse_args()
    out = args.output.resolve()
    if args.worker:
        worker(args.worker, out / args.worker)
        return
    modes = ("jet",) if args.jet_only else MODES
    out.mkdir(parents=True)
    for mode in modes:
        env = dict(os.environ, JET_ASE_SORT="0", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
                   OPENBLAS_NUM_THREADS="4", VECLIB_MAXIMUM_THREADS="4")
        if mode != "jet":
            env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(UPSTREAM), env.get("PYTHONPATH"))))
        subprocess.run([sys.executable, __file__, "--worker", mode, "--output", str(out)],
                       env=env, check=True)
    summarize(out, modes)
    print(out / "results.csv")


if __name__ == "__main__":
    main()
