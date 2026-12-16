# Author: Jinbo Zhu
# Copyright (c) 2026 Jinbo Zhu
"""Audit directed periodic neighbors, image shifts and table indices outside timing."""
from contextlib import ExitStack
from hashlib import sha256
from unittest.mock import patch

import numpy as np


def _require(ok, message):
    if not ok:
        raise RuntimeError(message)


def _edges(i, j, shifts):
    rows = np.column_stack((i, j, shifts))
    _require(rows.shape == (len(i), 5) and np.isfinite(rows).all() and np.array_equal(rows, np.rint(rows)),
             "Invalid directed edges or nonintegral unit shifts")
    return rows.astype("<i8", copy=False)


def _compare(cpu, gpu):
    # Keep all copies of a given (i, j, Sx, Sy, Sz), including periodic self-images.
    a, b = (x[np.lexsort(x.T[::-1])] for x in (cpu, gpu))
    _require(np.array_equal(a, b), f"Directed PBC multiset mismatch (CPU {len(cpu)}, GPU {len(gpu)})")
    _require(np.array_equal(cpu[:, 0], gpu[:, 0]), "Center groups changed")
    return dict(edges=len(cpu), ordered_match=np.array_equal(cpu, gpu),
                cpu_ordered_sha256=sha256(cpu.tobytes()).hexdigest(),
                gpu_ordered_sha256=sha256(gpu.tobytes()).hexdigest(),
                multiset_match=True, multiset_sha256=sha256(a.tobytes()).hexdigest())


def _pair_ids(numbers, edge_index):
    z = np.asarray(numbers)
    _require(np.isin(z, [8, 13, 14]).all(), "Unsupported atomic number")
    _require(((edge_index >= 0) & (edge_index < len(z))).all(), "Atom index outside input")
    sender, receiver = np.searchsorted([8, 13, 14], z)[edge_index]
    return 3 * sender + receiver


def _graph_pairs(g, gpu, n_atoms):
    # No spatial permutation. The author's graph stores (i,j) but passes (j,i)
    # to MACE. Only real edges may appear in the receiver-grouped CSR.
    n = len(gpu)
    mask = g.s_mask.cpu().numpy()
    ij = g.s_ei.cpu().numpy()
    _require(np.array_equal(mask, np.arange(len(mask)) < n)
             and np.array_equal(ij[:, :n].T, gpu[:, :2]), "Stale graph edges or padding")
    ptr, order = g.s_rowptr.cpu().numpy(), g.s_perm[:n].cpu().numpy()
    _require(np.array_equal(np.sort(order), np.arange(n))
             and np.array_equal(ptr, np.r_[0, np.bincount(ij[0, :n], minlength=n_atoms).cumsum()])
             and np.array_equal(ij[0, order], np.sort(ij[0, :n])), "Invalid masked graph CSR")
    return ij[::-1]


def check_list(calc, atoms, pairs):
    from mace.data import get_neighborhood
    _require(all(t.is_cuda for t in pairs), "Expected CUDA list")
    gpu = _edges(*(t.cpu().numpy() for t in pairs))
    ij, _, shifts, cell = get_neighborhood(atoms.positions, calc.r_max, tuple(atoms.pbc),
                                            np.array(atoms.cell), device=None)
    return _compare(_edges(*ij, shifts), gpu), gpu, cell


def audit(calc, atoms):
    """Call once after warm-up. Use graph_replay to distinguish replay from capture or eager."""
    import torch
    from jet_mlip import neighbors, ops

    model = calc.models[0]
    convs = [b.macetp for b in model.interactions]
    _require(len(convs) == 2, "Expected two MH-1 layers")
    g0 = getattr(calc, "jet_graph", None)
    replay0, capture0 = getattr(g0, "n_replays", 0), getattr(g0, "n_captures", 0)
    lists, batches, calls = [], [], []
    warmup_indices = {}
    original = neighbors.neighbor_list

    def observe(*args, **kw):
        # The calculator sets JET_ASE_GPU_NL only inside calculate().
        _require(neighbors.available(calc.device), "GPU neighbor list unavailable")
        result = original(*args, **kw)
        lists.append(result)
        return result

    def batch_hook(module, args):
        if "unit_shifts" in args[0]:
            b = args[0]
            _require(b["head"].tolist() == [model.heads.index(calc.head)], "Wrong batch head")
            for key,ref in (("positions",atoms.positions),("cell",atoms.cell.array)):
                _require(b[key].is_cuda and b[key].dtype == torch.float32 and
                         torch.equal(b[key].cpu(),torch.as_tensor(ref,dtype=torch.float32)), key)
            batches.append(dict(b))

    def layer_hook(module, args, output):
        if ops.EDGE_MASK is None:  # Python hooks do not run on graph replay
            calls.append((module, args[2], module._z_cache["idx"]))
        elif not torch.cuda.is_current_stream_capturing():
            # Capture records kernels without running them. Its first output
            # comes from the last warm-up, whose indices are already populated.
            warmup_indices[module] = module._z_cache["idx"]

    with ExitStack() as stack:
        stack.enter_context(patch.object(neighbors, "neighbor_list", observe))
        cand = stack.enter_context(patch.object(ops, "cand_build", wraps=ops.cand_build))
        stack.callback(model.register_forward_pre_hook(batch_hook).remove)
        for conv in convs:
            stack.callback(conv.register_forward_hook(layer_hook).remove)
        calc.calculate(atoms)

    _require(len(lists) == cand.call_count == 1 and cand.call_args.args[0].is_cuda
             and all(t.is_cuda for t in lists[0]), "Expected one CUDA cand_build and GPU neighbor list")
    report, gpu, cell = check_list(calc, atoms, lists[0])
    g = getattr(calc, "jet_graph", None)
    replay = g is not None and g.n_replays > (replay0 if g is g0 else 0)
    capture = g is not None and g.n_captures > (capture0 if g is g0 else 0)
    if replay or capture:
        _require(not batches, "Unexpected sorting or eager input")
        actual = _graph_pairs(g, gpu, len(atoms))
        i, j, shift = lists[0]
        dtype = torch.float64 if calc.convert2fp64 else g.s_vec.dtype
        pos = torch.as_tensor(atoms.positions, device=i.device, dtype=dtype)
        vec = pos[j] - pos[i] + shift.to(pos.dtype) @ torch.as_tensor(cell, device=i.device, dtype=pos.dtype)
        _require(torch.equal(g.s_vec[:len(i)], vec.to(g.s_vec.dtype)), "Stale graph vectors or PBC images")
        z = model.atomic_numbers[g.s_types].cpu().numpy()
        _require(g.model.head.tolist() == [model.heads.index(calc.head)], "Wrong replay head")
        indices = [warmup_indices[c] if capture else c._z_cache["idx"] for c in convs]
    else:
        _require(len(batches) == 1 and [c[0] for c in calls] == convs, "Missing eager layer call")
        b = batches[0]
        actual = b["edge_index"].cpu().numpy()
        z = model.atomic_numbers[b["node_attrs"].argmax(1)].cpu().numpy()
        _require(np.array_equal(_edges(*actual, b["unit_shifts"].cpu().numpy()), gpu)
                 and all(np.array_equal(e.cpu().numpy(), actual) for _, e, _ in calls),
                 "Model did not receive the GPU neighbor list")
        indices = [idx for _, _, idx in calls]
    _require(np.array_equal(z, atoms.numbers), "Atom order or species mismatch")
    expected = _pair_ids(z, actual)
    for layer, idx in enumerate(indices):
        _require(idx.is_cuda and np.array_equal(idx.cpu().numpy(), expected),
                 f"Wrong directed MH-1 table index at layer {layer}")
    return dict(report, graph_replay=replay, graph_capture=capture, cand_build_calls=cand.call_count)
