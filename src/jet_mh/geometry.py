# Author: Jinbo Zhu
# Copyright (c) 2026 Jinbo Zhu
"""Double-precision periodic geometry for eager MH-1 evaluation."""

from types import FunctionType, MethodType
from weakref import ref

import torch


def install(calc):
    """Keep ASE coordinates and strain derivatives in FP64, then feed FP32 edges to MACE."""
    model = calc.models[0]
    if model.training or "forward" in vars(model):
        raise ValueError("Expected an unmodified MH-1 forward in evaluation mode")
    forward = model.forward.__func__
    original = forward.__globals__["prepare_graph"]
    owner = ref(calc)

    def prepare(data, **kwargs):
        if kwargs.get("lammps_mliap", False):
            # JET's graph step has already assembled the periodic vectors.
            return original(data, **kwargs)
        active = owner()
        if active is None or active.models[0] is not model or active.atoms is None:
            raise RuntimeError("FP64 geometry requires the owning ASE calculator")
        atoms = active.atoms
        if (len(atoms) != len(data["positions"]) or data["ptr"].numel() != 2
                or "displacement" in data or not kwargs.get("compute_stress", False)):
            raise ValueError("Expected a single ASE structure with stress calculation")

        # Recover original ASE precision before forming position differences.
        # Casting MACE's rounded FP32 batch back to FP64 would lose that precision.
        device = data["positions"].device
        inputs = dict(
            data,
            positions=torch.as_tensor(atoms.positions, dtype=torch.float64, device=device),
            cell=torch.as_tensor(atoms.cell.array, dtype=torch.float64, device=device),
            unit_shifts=data["unit_shifts"].double(),
        )
        context = original(inputs, **kwargs)
        vectors = context.vectors.float()
        lengths = torch.linalg.vector_norm(vectors, dim=1, keepdim=True)
        return context._replace(vectors=vectors, lengths=lengths)

    # MACE looks up prepare_graph in the forward function's module namespace.
    # Bind a private namespace to this model so other calculators stay unchanged.
    private = FunctionType(
        forward.__code__, dict(forward.__globals__, prepare_graph=prepare),
        forward.__name__, forward.__defaults__, forward.__closure__,
    )
    private.__kwdefaults__ = forward.__kwdefaults__
    model.forward = MethodType(private, model)
    return calc
