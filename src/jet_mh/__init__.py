# Author: Jinbo Zhu
# Copyright (c) 2026 Jinbo Zhu
"""MACE-MH-1 inference with JET and cuEquivariance."""

__all__ = ["JETCalculator"]


def __getattr__(name):
    # Keep the model loader usable with clean MACE in reference processes.
    if name == "JETCalculator":
        from .calculator import JETCalculator

        return JETCalculator
    raise AttributeError(name)
