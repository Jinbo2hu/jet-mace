# jet-mace

**GPU-accelerated molecular dynamics with MACE-MH-1 and ASE**

`v0.1.0` · `Python 3.10–3.11` · `PyTorch 2.7.1` · `CUDA 12` · `MACE 0.3.16` · [CC BY-NC-SA 4.0](LICENSE)

`jet-mace` evaluates energies, forces and stress for fully periodic Al–Si–O
structures on a single NVIDIA GPU. It uses the
[official MH-1 checkpoint](https://huggingface.co/mace-foundations/mace-mh-1)
without retraining.

This independent adaptation builds on [JET-MLIPs](https://github.com/yanselmo-jk/jet-mlips)
and the [work of Jaekyun Yoo and Suyeon Ju](https://arxiv.org/abs/2611.31865).
It uses the original JET CUDA kernels unchanged. The adapter adds MH-1
weight and density tables, multi-head readout during graph capture and
double-precision periodic geometry.

[Install](#installation) · [Quick start](#quick-start) · [Run MD](#molecular-dynamics) · [Cite](#citation)

**10 ps NVT · Al₂SiO₅ · 300 K · Separate runs on NVIDIA H200 GPUs**

| Atoms | MACE (s) | MACE + cuEq (s) | jet-mace (s) |
| ---: | ---: | ---: | ---: |
| 16 | 274.66 | 368.78 | 55.17 |
| 48 | 288.22 | 382.03 | 55.87 |
| 96 | 332.46 | 426.27 | 57.62 |
| 496 | 831.66 | 634.92 | 78.97 |
| 992 | 1423.98 | 803.22 | 104.11 |

## Features

- **Directed radial tables.** Two tables per interaction layer store weights
  and edge densities for all nine ordered element pairs in Al–Si–O.
- **GPU inference.** JET fuses the convolution and builds periodic neighbor
  lists on the GPU. cuEquivariance handles linear layers and symmetric contractions.
- **CUDA Graphs.** Reuse one ASE calculator through a trajectory to replay
  captured operations. The first call is eager. With a stable atom count
  and sufficient edges, the second captures the graph and later calls replay it.

## Installation

Use Linux, Python 3.10 or 3.11 with `venv`, an NVIDIA GPU, a CUDA 12
toolkit including `nvcc`, a compatible C++ compiler, Bash, curl, tar and patch.
Clone this repository or extract its source archive. From the repository
root, run the following for an H200.

```bash
JET_CUDA_ARCH=90 bash scripts/install.sh
source .venv/bin/activate
jet-mace prepare
jet-mace check
```

The installer creates `.venv`, applies the upstream and local patches to
private copies in `build/`, and compiles JET. Keep the checkout in place.
The target versions are PyTorch 2.7.1, MACE 0.3.16, ASE 3.28.0 and
cuEquivariance 0.9.1. Other GPU architectures need their own build and tests.

Review the [model terms](https://huggingface.co/mace-foundations/mace-mh-1#license)
before running `prepare`. It downloads the [official weights](https://github.com/ACEsuit/mace-foundations/releases/tag/mace_mh_1),
verifies their SHA-256 and builds about 1,009 MiB of tables on CPU.
The same tables serve all supported compositions, sizes and heads.

## Quick start

```python
from ase.io import read
from jet_mh import JETCalculator

atoms = read("examples/POSCAR")
atoms.calc = JETCalculator(model="mh-1", head="omat_pbe", convert2fp64=True)

energy = atoms.get_potential_energy()  # eV
forces = atoms.get_forces()            # eV/Å
stress = atoms.get_stress()            # eV/Å³ in ASE Voigt order
```

The example uses the defaults for all three arguments. Select an output
head with `head`. Set `convert2fp64=True` to form the cell, periodic
shifts and edge vectors in FP64, including the geometry used for strain
and virial calculations. The network, packed tables and fused convolutions
use FP32. Create a new calculator to change the head or precision setting.

## Molecular dynamics

Run 10 ps of fixed-cell Langevin BAOAB with a 100 fs thermostat time.

```bash
python examples/run_md.py examples/POSCAR \
    --temperature 300 --timestep 1 --steps 10000 --output runs/md
```

Choose a new output directory for each run. The example records `md.log`
and `md.traj` every 10 steps and writes `final.traj` at the end.

## Citation

Please cite the [JET-MLIPs software](https://github.com/yanselmo-jk/jet-mlips)
and its original paper by Jaekyun Yoo and Suyeon Ju.

```bibtex
@article{yoo2026jet,
  title   = {Accelerating Equivariant Interatomic Potentials for Molecular
             Dynamics through Radial tabulation and Kernel Fusion},
  author  = {Yoo, Jaekyun and Ju, Suyeon},
  journal = {arXiv preprint arXiv:2611.31865},
  year    = {2026},
  doi     = {10.48550/arXiv.2611.31865}
}
```

For the model and architecture, cite Batatia et al. on
[MACE-MH-1](https://arxiv.org/abs/2510.25380),
[MACE](https://proceedings.neurips.cc/paper_files/paper/2022/hash/4a36c3c51af11ed9f34615b81edb5bbc-Abstract-Conference.html)
and the [design space of equivariant potentials](https://arxiv.org/abs/2205.06643).
We also thank the developers of [ASE](https://ase-lib.org/) and
[NVIDIA cuEquivariance](https://github.com/NVIDIA/cuEquivariance).

To cite this adapter, use [CITATION.cff](CITATION.cff) or the entry below.

```bibtex
@software{zhu2026jetmace,
  author  = {Zhu, Jinbo},
  title   = {jet-mace},
  version = {0.1.0},
  year    = {2026}
}
```

## License

Copyright © 2026 Jinbo Zhu. The adapter uses [CC BY-NC-SA 4.0](LICENSE).
Upstream JET, the MIT-licensed MACE code, the separately licensed MH-1
weights and the supplied structures retain their respective terms.
See [NOTICE](NOTICE) for attribution and data sources.
