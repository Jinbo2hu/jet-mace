# Author: Jinbo Zhu
# Copyright (c) 2026 Jinbo Zhu
"""Prepare MH-1 assets or check the local CUDA installation."""

import argparse
import torch

from .model import CHECKPOINT, TABLES, download, load_model
from .tables import load_tables, prepare


def main():
    parser = argparse.ArgumentParser(prog="jet-mace", description=__doc__)
    parser.add_argument("command", choices=("prepare", "check"))
    args = parser.parse_args()
    if args.command == "prepare":
        download()
        prepare(load_model())
        print(f"MH-1 ready: {CHECKPOINT}\nAl-Si-O tables: {TABLES}")
        return

    from .convolution import check_operators

    check_operators()
    load_tables(load_model())
    print("MH-1 weights, W and density tables, JET and cuEq operators verified.")
    if torch.cuda.is_available():
        from .calculator import JETCalculator

        JETCalculator()
        print(f"Calculator ready on {torch.cuda.get_device_name()}")
    else:
        print("No visible GPU. Runtime verification requires a GPU node.")


if __name__ == "__main__":
    main()
