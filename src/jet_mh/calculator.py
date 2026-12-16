# Author: Jinbo Zhu
# Copyright (c) 2026 Jinbo Zhu
"""Single-device ASE calculator for periodic MH-1 inference."""

from contextlib import contextmanager
import os
from threading import RLock

import numpy as np
import torch
from ase.calculators.calculator import all_changes
from mace.calculators import MACECalculator

from . import convolution, geometry, graph
from .model import HEADS, SPECIES, load_model


_LOCK = RLock()
_FLAGS = {"JET_ASE_GPU_NL": "1", "JET_ASE_GRAPH": "1", "JET_ASE_SORT": "0",
          "JET_ASE_COMPILE": "-1", "JET_MLIAP_CHECK": "0"}


@contextmanager
def _inference():
    """Serialize JET's shared CSR/mask state and restore caller settings on exit."""
    with _LOCK:
        old = {k: os.environ.get(k) for k in _FLAGS}
        dtype = torch.get_default_dtype()
        matmul, cudnn = torch.backends.cuda.matmul, torch.backends.cudnn
        prior = matmul.allow_tf32, cudnn.allow_tf32
        try:
            os.environ.update(_FLAGS)
            torch.set_default_dtype(torch.float32)
            matmul.allow_tf32 = cudnn.allow_tf32 = False
            yield
        finally:
            matmul.allow_tf32, cudnn.allow_tf32 = prior
            torch.set_default_dtype(dtype)
            for name, value in old.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value


def _validate(atoms):
    if atoms is None or not len(atoms) or not set(atoms.numbers.tolist()).issubset(SPECIES):
        raise ValueError("Expected a nonempty Al, Si, O structure or subset")
    if not atoms.pbc.all() or not np.isfinite(atoms.cell.array).all() or not atoms.cell.volume > 0:
        raise ValueError("A fully periodic cell with nonzero volume is required")
    if not np.isfinite(atoms.positions).all():
        raise ValueError("Nonfinite atom positions")


class JETCalculator(MACECalculator):
    """CUDA MH-1 with W and density tables, cuEq, GPU neighbors and CUDA Graph.

    convert2fp64 controls periodic geometry and strain/virial precision only.
    Reuse one instance for a trajectory. Create a new instance to change heads.
    """

    def __init__(self, model="mh-1", head="omat_pbe", convert2fp64=True):
        if model != "mh-1" or head not in HEADS:
            raise ValueError(f"Expected mh-1 with one of {HEADS}")
        if not isinstance(convert2fp64, bool):
            raise TypeError("convert2fp64 must be a bool")
        if not torch.cuda.is_available():
            raise RuntimeError("JETCalculator requires a CUDA GPU")
        convolution.check_operators()
        with _inference():
            self._initialize(load_model(), head, convert2fp64, "cuda")
            graph.attach(self)

    def _initialize(self, source, head, convert2fp64, device):
        source.to(device=device, dtype=torch.float32)
        super().__init__(models=source, head=head, default_dtype="float32", device=device)
        self._head = head
        self._convert2fp64 = convert2fp64
        self.last_execution = None
        self._failed = False
        self.models[0] = convolution.attach(source)
        if convert2fp64:
            geometry.install(self)

    @property
    def convert2fp64(self):
        return self._convert2fp64

    def _check_model(self):
        model = self.models[0]
        if self._failed:
            raise RuntimeError("Recreate the calculator after a graph failure")
        if self.head != self._head or tuple(model.heads) != HEADS:
            raise RuntimeError("Create a new calculator to change heads")
        if model.training or any(block.training for block in model.interactions):
            raise RuntimeError("MH-1 tables require an evaluation model")

    def get_property(self, name, atoms=None, allow_calculation=True):
        # ASE can return a cached value without calling calculate.
        self._check_model()
        return super().get_property(name, atoms, allow_calculation)

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        with _inference():
            self.results = {}
            self.last_execution = None
            self._check_model()
            atoms = self.atoms if atoms is None else atoms
            _validate(atoms)
            try:
                graph.calculate(self, atoms, properties, system_changes)
                if not all(np.isfinite(self.results[k]).all() for k in ("energy", "forces", "stress")):
                    raise FloatingPointError("Nonfinite energy, forces or stress")
            except BaseException:
                self.results = {}
                self._failed = True
                raise
