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

    def __init__(self, device, beta, min_density_pct=20):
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
        self.min_density_pct = min_density_pct

    def prepare_kv(self, k, v):
        # The first Q launch populates this invocation-owned cache.
        return {}

    def __call__(self, q, k, v, *, tau, thresh_type, kv_splits, sink_start, sink_tokens,
                 key_bias, mapped_neighbor_intervals, prepared_kv, query_start=0, route_beta=None):
        if key_bias is not None or sink_start or kv_splits != 1 or query_start % 128:
            raise RuntimeError("Unsupported Sol-Attn2 routing contract")
        api = self.api
        beta = self.beta if route_beta is None else route_beta
        api._arguments(beta, sink_tokens, k.shape[1])
        shape = api._check(q, k, v)
        with torch.cuda.device(q.device), torch.no_grad(), torch.autocast("cuda", enabled=False):
            # Upstream temporarily changes process-wide TF32 policy for FP32 moments.
            with _MOMENTS_LOCK:
                packed = api._prepare(q, k, v, shape=shape, cache=prepared_kv)
            return api._launch(packed, beta, sink_tokens, api._output(packed),
                               origin=query_start // 64, neighbors=mapped_neighbor_intervals,
                               min_density_pct=self.min_density_pct)


def choose_beta(beta, selected, measure):
    """Prefer the sparsest trial within twice the all-selected squared error."""
    target = 2 * selected["rel_l2"] ** 2
    best, error = None, float("inf")
    trials = []
    for value in (beta, beta / 2, 0.0):
        metrics = measure(value)
        valid = gate_passes(metrics)
        trials.append({"beta": value, "rel_l2": metrics["rel_l2"] if valid else None})
        if valid and metrics["rel_l2"] < error:
            best, error = value, metrics["rel_l2"]
            if error ** 2 <= target:
                break
    if best is None:
        raise RuntimeError(f"Sol-Attn2 mapped calibration failed: {trials}")
    return best, trials
