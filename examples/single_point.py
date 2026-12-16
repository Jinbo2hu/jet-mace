# Author: Jinbo Zhu
# Copyright (c) 2026 Jinbo Zhu
"""Calculate energy, forces and stress for a periodic Al–Si–O cell."""

import argparse
from pathlib import Path

from ase.io import read
from jet_mh import JETCalculator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("structure", nargs="?", default=Path(__file__).with_name("POSCAR"))
    args = parser.parse_args()
    atoms = read(args.structure)
    atoms.calc = JETCalculator(model="mh-1", head="omat_pbe", convert2fp64=True)
    print("Energy (eV)", atoms.get_potential_energy())
    print("Forces (eV/Å)\n", atoms.get_forces())
    print("Stress (eV/Å³, xx yy zz yz xz xy)", atoms.get_stress())


if __name__ == "__main__":
    main()
