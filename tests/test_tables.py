# Author: Jinbo Zhu
# Copyright (c) 2026 Jinbo Zhu
"""Check asset integrity, directed pairs, conversion and recovery from interruptions."""

import json

import pytest
import torch

from jet_mh import model, tables
from jet_mh.model import HEADS, TABLES, load_model


def test_pairs():
    zz = tables.pair_index()
    assert zz.dtype == torch.int32
    for s, src in enumerate([8, 13, 14]):
        for r, dst in enumerate([8, 13, 14]):
            assert zz[src, dst] == 3 * s + r
    assert int((zz >= 0).sum()) == 9


def test_checkpoint_before_deserialization(tmp_path):
    p = tmp_path / "wrong.model"
    p.write_bytes(b"invalid")
    with pytest.raises(ValueError, match="release"):
        load_model(p)


def test_download_verifies_before_publishing(tmp_path, monkeypatch):
    target = tmp_path / "mh-1.model"
    monkeypatch.setattr(model, "CHECKPOINT", target)
    monkeypatch.setattr(model.subprocess, "check_output", lambda cmd: b"truncated")
    with pytest.raises(ValueError, match="official"):
        model.download()
    assert not target.exists()


def test_table_recovery(tmp_path, monkeypatch):
    root = tmp_path / "tables"
    model = load_model()

    def fail(*args):
        raise RuntimeError("interrupted")

    monkeypatch.setattr(tables, "_build_layer", fail)
    with pytest.raises(RuntimeError, match="interrupted"):
        tables.prepare(model, root)
    assert not root.exists()
    root.mkdir()
    meta = json.loads((TABLES / "metadata.json").read_text())
    meta["pairs"].reverse()
    (root / "metadata.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="ordered pairs"):
        tables.load_tables(model, root)


def test_conversion(cpu_calc):
    source = load_model().float()
    target = cpu_calc.models[0]
    assert tuple(target.heads) == HEADS
    expected = dict(source.named_parameters())
    for i, count in enumerate((2, 1)):
        prefix = f"products.{i}.symmetric_contractions"
        parts = [expected.pop(f"{prefix}.contractions.{k}.weights{suffix}")
                 for k in range(count) for suffix in ("_max", ".0", ".1")]
        expected[f"{prefix}.weight"] = torch.cat(parts, dim=1)
    actual = dict(target.named_parameters())
    assert expected.keys() == actual.keys()
    for key, ref in expected.items():
        assert torch.equal(actual[key].view_as(ref), ref), key
    for i, block in enumerate(target.interactions):
        conv = block.macetp
        assert conv.table.dtype == conv.rho_table.dtype == torch.float32
        assert conv.rho_table.shape == (9, 4096, 4)
        assert conv.table.shape == (9, 4096, (2048, 5120)[i])
        assert conv._make_table is None
        assert torch.count_nonzero(conv.table[:, -1]) == 0
        assert torch.count_nonzero(conv.rho_table[:, -1]) == 0
