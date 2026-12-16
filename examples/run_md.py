# Author: Jinbo Zhu
# Copyright (c) 2026 Jinbo Zhu
"""Fixed-cell NVT with ASE Langevin BAOAB and one persistent JET calculator."""

import argparse
from pathlib import Path

import numpy as np
from ase import units
from ase.io import read, write
from ase.md.langevinbaoab import LangevinBAOAB
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary

from jet_mh import JETCalculator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("structure", nargs="?", default=Path(__file__).with_name("POSCAR"))
    parser.add_argument("--output", type=Path, default=Path("runs/md"))
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--temperature", type=float, default=300.0, help="Target temperature (K)")
    parser.add_argument("--timestep", type=float, default=1.0, help="Integration step (fs)")
    parser.add_argument("--tau", type=float, default=100.0, help="Thermostat time constant (fs)")
    parser.add_argument("--interval", type=int, default=10, help="Steps between records")
    parser.add_argument("--seed", type=int, default=2949879616531693242)
    args = parser.parse_args()
    if min(args.steps, args.temperature, args.timestep, args.tau, args.interval) <= 0:
        parser.error("Steps, temperature, timestep, tau and interval must be positive")
    if args.output.exists():
        parser.error("Choose a new output directory")

    atoms = read(args.structure)
    atoms.calc = JETCalculator(model="mh-1", head="omat_pbe", convert2fp64=True)
    rng = np.random.default_rng(args.seed)
    MaxwellBoltzmannDistribution(atoms, temperature_K=args.temperature, rng=rng)
    Stationary(atoms, preserve_temperature=True)
    args.output.mkdir(parents=True)
    with LangevinBAOAB(
        atoms, timestep=args.timestep * units.fs, temperature_K=args.temperature,
        T_tau=args.tau * units.fs, externalstress=None, rng=rng,
        trajectory=str(args.output / "md.traj"), logfile=str(args.output / "md.log"),
        loginterval=args.interval,
    ) as dynamics:
        dynamics.run(args.steps)
    write(args.output / "final.traj", atoms)
    print(f"{args.steps} steps, {args.steps * args.timestep / 1000:g} ps, "
          f"{atoms.get_temperature():.2f} K, output in {args.output}")


if __name__ == "__main__":
    main()
