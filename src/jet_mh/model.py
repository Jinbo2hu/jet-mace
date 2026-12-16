# Author: Jinbo Zhu
# Copyright (c) 2026 Jinbo Zhu
"""Load the published MH-1 checkpoint without modifying its precision."""

import hashlib
import subprocess
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile

import mace
import torch

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT = ROOT / "models" / "mace-mh-1.model"
TABLES = ROOT / "tables" / "mh-1"
URL = ("https://github.com/ACEsuit/mace-foundations/releases/download/"
       "mace_mh_1/mace-mh-1.model")
SHA256 = "a522eb7f59c7879963d41586528f4980baf33e086c94aa92e3eafdeccad3be47"
HEADS = ("matpes_r2scan", "mp_pbe_refit_add", "spice_wB97M",
         "oc20_usemppbe", "omol", "omat_pbe")
SPECIES = (8, 13, 14)


def _verify(blob):
    if hashlib.sha256(blob).hexdigest() != SHA256:
        raise ValueError("Checkpoint does not match the official MACE-MH-1 release")


def download():
    """Stage a verified checkpoint next to the destination for atomic publication."""
    if CHECKPOINT.exists():
        return
    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    blob = subprocess.check_output(["curl", "-fsSL", "--max-time", "120", URL])
    _verify(blob)
    with NamedTemporaryFile(dir=CHECKPOINT.parent, delete=False) as tmp:
        tmp.write(blob)
    Path(tmp.name).replace(CHECKPOINT)


def load_model(path=CHECKPOINT):
    if mace.__version__ != "0.3.16":
        raise RuntimeError("Expected MACE 0.3.16")
    blob = Path(path).read_bytes()
    _verify(blob)
    model = torch.load(BytesIO(blob), map_location="cpu", weights_only=False)
    if tuple(model.heads) != HEADS or float(model.r_max) != 6.0:
        raise ValueError("Unexpected MH-1 head order or cutoff")
    return model.eval().requires_grad_(False)
