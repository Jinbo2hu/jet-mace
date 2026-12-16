# Author: Jinbo Zhu
# Copyright (c) 2026 Jinbo Zhu
"""Two packed Hermite tables per layer for the nine directed MH-1 pairs."""

import hashlib
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from common.radial_table import make_radial_table

from .model import HEADS, SHA256, SPECIES, TABLES

N_GRID = 4096
PAIRS = tuple(product(SPECIES, repeat=2))


def pair_index(device="cpu"):
    index = torch.full((max(SPECIES) + 1,) * 2, -1, dtype=torch.int32)
    for k, pair in enumerate(PAIRS):
        index[pair] = k
    return index.to(device)


def _metadata(model):
    return dict(schema=1, model="mh-1", heads=list(HEADS), checkpoint_sha256=SHA256,
                pairs=list(map(list, PAIRS)), species=list(SPECIES), directed=True,
                density="table", dtype="float32", build_dtype="float64",
                layout="JET-Hermite-v1", radial_table=N_GRID, r_max=float(model.r_max),
                widths=[b.conv_tp.weight_numel for b in model.interactions],
                mace_version="0.3.16")


def _digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _radial(model, block, source, target):
    attrs = (torch.tensor([source, target])[:, None] == model.atomic_numbers).double()
    src = block.source_embedding(attrs[:1])
    dst = block.target_embedding(attrs[1:])
    edge = torch.tensor([[0], [1]])

    def evaluate(r):
        basis, cutoff = model.radial_embedding(
            r[:, None], attrs, edge.expand(2, r.numel()), model.atomic_numbers
        )
        features = torch.cat((basis, src.expand(len(r), -1), dst.expand(len(r), -1)), dim=-1)
        weights = block.conv_tp_weights(features) * cutoff
        density = block.density_fn(features).square().tanh() * cutoff
        return torch.cat((weights, density), dim=-1)

    return evaluate


@torch.no_grad()
def _build_layer(model, block):
    width = block.conv_tp.weight_numel
    weights = torch.empty(len(PAIRS), N_GRID, 4 * width, dtype=torch.float32)
    rho = torch.empty(len(PAIRS), N_GRID, 4, dtype=torch.float32)
    for k, pair in enumerate(PAIRS):
        fn = _radial(model, block, *pair)
        packed = make_radial_table(fn, float(model.r_max), N_GRID, dtype=torch.float32)
        weights[k], rho[k] = packed[:, :-4], packed[:, -4:]
    return weights, rho


def prepare(model, root=TABLES):
    """Build from the original CPU checkpoint. Only publish complete tables."""
    root = Path(root)
    if root.exists():
        load_tables(model, root)
        return
    root.parent.mkdir(parents=True, exist_ok=True)
    model.double()
    meta = _metadata(model)
    files = meta["files"] = {}
    with TemporaryDirectory(dir=root.parent) as stage:
        stage = Path(stage)
        for i, block in enumerate(model.interactions):
            print(f"Tabulating layer {i + 1} of {len(model.interactions)}", flush=True)
            for name, data in zip(("weights", "rho"), _build_layer(model, block)):
                values = data.numpy()
                if not all(np.isfinite(pair).all() for pair in values) or values[:, -1].any():
                    raise ValueError(f"Invalid {name} or nonzero endpoint at layer {i}")
                path = stage / f"{name}_{i}.npy"
                np.save(path, values, allow_pickle=False)
                files[path.name] = dict(shape=list(values.shape), dtype="float32",
                                        bytes=path.stat().st_size, sha256=_digest(path))
        (stage / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
        stage.rename(root)


def load_tables(model, root=TABLES):
    """Validate at model construction, then reuse the same tensors for all steps."""
    root = Path(root)
    manifest = root / "metadata.json"
    if not manifest.is_file():
        raise FileNotFoundError(f"Missing {manifest}. Run jet-mace prepare")
    meta = json.loads(manifest.read_text())
    if any(meta.get(k) != v for k, v in _metadata(model).items()):
        raise ValueError("Radial tables do not match MH-1, its grid or its ordered pairs")

    def read(name, width):
        path = root / name
        record = meta["files"][name]
        if path.stat().st_size != record["bytes"] or _digest(path) != record["sha256"]:
            raise ValueError(f"Damaged table: {path}")
        values = np.load(path, mmap_mode="c", allow_pickle=False)
        if (values.shape != (len(PAIRS), N_GRID, 4 * width)
                or values.dtype != np.float32 or not values.flags.c_contiguous):
            raise ValueError(f"Unexpected table layout: {path}")
        return torch.from_numpy(values).to(model.atomic_numbers.device)

    return [(read(f"weights_{i}.npy", width), read(f"rho_{i}.npy", 1))
            for i, width in enumerate(meta["widths"])]
