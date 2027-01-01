"""Inference bridge for the packaged SM120a Sol-Attn2 kernels."""
import sys
from threading import Lock

import torch

from .cuda_toolkit import find_nvcc
from .provenance import SOL2_CONTRACT, verify_sol2_source

_MOMENTS_LOCK = Lock()


def gate_passes(metrics):
    # FP4 quantizes even all-selected blocks. Require a smaller L2 error
    # than predicting zero, and retain the independent peak-error guard.
    return (metrics["finite"] and metrics["rel_l2"] < 1.0
            and metrics["max_abs"] <= metrics["catastrophic_max_abs_limit"])


def packed_input(x):
    if x.is_contiguous() and x.data_ptr() % 16 == 0:
        return x
    return x.clone(memory_format=torch.contiguous_format)


class Full4:
    backend_name = "sol_attn2_sm120a"
    source_tree_verified = True
    contract = SOL2_CONTRACT

    def __init__(self, device, beta):
        from .sparse import KernelUnavailable
        if sys.platform != "linux" or torch.cuda.get_device_capability(device) != (12, 0):
            raise KernelUnavailable("Sol-Attn2 requires Linux/WSL2 SM120a")
        if not find_nvcc():
            raise KernelUnavailable("Sol-Attn2 requires nvcc")
        verify_sol2_source()
        from ._vendor.sol_attn2.sm120 import api
        with torch.cuda.device(device):
            api.load()
        self.api = api
        self.beta = beta

    def prepare_kv(self, k, v):
        # The first Q launch populates this invocation-owned cache.
        return {}

    def __call__(self, q, k, v, *, tau, thresh_type, kv_splits, sink_start, sink_tokens,
                 key_bias, mapped_neighbor_intervals, prepared_kv, query_start=0):
        if key_bias is not None or sink_start or kv_splits != 1 or query_start % 128:
            raise RuntimeError("Unsupported Sol-Attn2 routing contract")
        api = self.api
        api._arguments(self.beta, sink_tokens, k.shape[1])
        shape = api._check(q, k, v)
        with torch.cuda.device(q.device), torch.no_grad(), torch.autocast("cuda", enabled=False):
            # Upstream temporarily changes process-wide TF32 policy for FP32 moments.
            with _MOMENTS_LOCK:
                packed = api._prepare(q, k, v, shape=shape, cache=prepared_kv)
            return api._launch(packed, self.beta, sink_tokens, api._output(packed),
                               origin=query_start // 64, neighbors=mapped_neighbor_intervals)


def repair_heads(q, k, v, out, first, dense):
    """Check each Q64 half tile and replace failing heads over the entire local domain.

    Inputs are BHQD/BHKD, output is BQHD. No K/V gather, full score matrix
    or full second output. The reference always sees the original BF16 K/V.
    """
    end = q.size(2)
    if first >= end:
        return 0
    # Cover short tails and a partially backfilled first tile. Midpoints
    # avoid systematically sampling only the first spatial token.
    bounds = range(first // 64 * 64, end, 64)
    rows = [(max(first, i) + min(end, i + 64)) // 2 for i in bounds]
    ids = torch.tensor(rows, device=q.device, dtype=torch.long)
    ref = dense(q.index_select(2, ids), k, v, None).float()
    diff = out.index_select(1, ids).float().sub_(ref)
    err = diff.square_().sum(-1)
    power = ref.square().sum(-1).clamp_min_(1e-12)
    # A head can fail locally even when its global RMS error is small.
    bad = (~torch.isfinite(err) | ~torch.isfinite(power) | (err > 0.25**2 * power)).any(1)
    bad |= err.sum(1) > 0.10**2 * power.sum(1)
    failed = bad[0].tolist()
    del ref, diff, err, power
    # Group consecutive failures to avoid a launch per head when an entire
    # domain needs repair. Keep the output scratch bounded to 1024 rows.
    start = 0
    while start < len(failed):
        if not failed[start]:
            start += 1
            continue
        stop = start + 1
        while stop < len(failed) and failed[stop]:
            stop += 1
        for i in range(first, end, 1024):
            j = min(i + 1024, end)
            out[:, i:j, start:stop].copy_(dense(
                q[:, start:stop, i:j], k[:, start:stop], v[:, start:stop], None))
        start = stop
    return sum(failed)
