from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from sol_h3 import sol2, sparse
from sol_h3.contracts import Config
from sol_h3.nodes import SolH3Experimental
from sol_h3.provenance import verify_sol2_source, SOL2_CONTRACT
from sol_h3.runtime import Request, merge_config
from sol_h3.streamed import QueryStream


CFG = Config(backend="sol", sol_version="sol_attn2")


def test_policy_and_source():
    from sol_h3._vendor.sol_attn2.sm120 import build
    build.verify()
    assert verify_sol2_source()["contract"] == SOL2_CONTRACT
    schema = SolH3Experimental.INPUT_TYPES()["optional"]
    assert schema["sol_version"][0][0] == "sol"
    assert schema["beta"][1]["default"] == CFG.beta
    assert schema["min_density_pct"][1]["default"] == CFG.min_density_pct == 20
    assert replace(CFG, min_density_pct=0).metadata()["fingerprint"] != CFG.metadata()["fingerprint"]
    old = Config(backend="sol")
    assert "min_density_pct" not in old.metadata()
    assert "sol_version" not in old.metadata()
    assert len({c.metadata()["fingerprint"] for c in (old, CFG, replace(CFG, beta=1.2))}) == 3
    assert merge_config(Config(), CFG) == CFG
    with pytest.raises(ValueError, match="Conflicting"):
        merge_config(old, CFG)


@pytest.mark.parametrize("kwargs", [dict(beta=float("nan")), dict(beta=True), dict(beta=5),
                                    dict(min_density_pct=-1), dict(min_density_pct=101),
                                    dict(min_density_pct=True), dict(min_density_pct=0.1),
                                    dict(qkv_chunk_size=64), dict(sol_version="other")])
def test_bad_policy(kwargs):
    with pytest.raises(ValueError):
        replace(CFG, **kwargs)


def test_admission(monkeypatch):
    monkeypatch.setattr(sol2.sys, "platform", "linux")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (12, 1))
    with pytest.raises(sparse.KernelUnavailable, match="SM120a"):
        sol2.Full4(0, 1.35)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (12, 0))
    monkeypatch.setattr(sol2, "find_nvcc", lambda: None)
    with pytest.raises(sparse.KernelUnavailable, match="nvcc"):
        sol2.Full4(0, 1.35)


def test_alignment():
    x = torch.empty(129, dtype=torch.bfloat16)[1:]
    y = sol2.packed_input(x)
    assert y.data_ptr() % 16 == 0 and sol2.packed_input(y) is y


def test_bridge(monkeypatch):
    torch.manual_seed(431)
    calls = []

    corrupt = False

    class Stub:
        contract = SOL2_CONTRACT

        def __init__(self, device, beta, min_density_pct):
            assert min_density_pct == 20
            assert beta == CFG.beta

        def prepare_kv(self, k, v):
            return {}

        def __call__(self, q, k, v, **kw):
            assert all(x.is_contiguous() for x in (q, k, v))
            calls.append(kw)
            if kw["sink_tokens"] == k.size(1):
                return F.scaled_dot_product_attention(
                    *(x.transpose(1, 2) for x in (q, k, v))).transpose(1, 2)
            if corrupt:
                return torch.full_like(q, 9)
            factor = 0.95 if kw.get("route_beta", 0) <= CFG.beta / 2 else 0.80
            return F.scaled_dot_product_attention(
                *(x.transpose(1, 2) for x in (q, k, v))).transpose(1, 2) * factor

    monkeypatch.setattr(sol2, "Full4", Stub)
    state = Request(CFG)
    q, k, v = (torch.randn(1, 2, n, 128, dtype=torch.bfloat16) for n in (131, 259, 259))
    mapped = torch.tensor([[2, 4], [3, 5], [1, 3]], dtype=torch.int32)
    sparse.attention(q, k, v, 3, CFG, state, mapped_neighbor_intervals=mapped, recompute_prefix_queries=False)
    assert calls[-1]["mapped_neighbor_intervals"] is mapped
    assert [kw.get("query_start") for kw in calls[1:-1]] == [0, 128] * 3
    assert calls[2]["mapped_neighbor_intervals"].shape == (1, 2)
    assert all(kw["prepared_kv"] is calls[0]["prepared_kv"] for kw in calls)
    mapped_calls = len(calls)
    stream = QueryStream(131, k, v)
    for start in (0, 128):
        stream.query_start = start
        out = sparse.attention(q[:, :, start:start+128], k, v, 3, CFG, state,
                               query_start=start, kv_workspace=stream)
        ref = F.scaled_dot_product_attention(q[:, :, start:start+128], k, v).transpose(1, 2).contiguous()
        ref *= 0.95
        if not start:
            # Backfill uses a separate three-row SDPA dispatch. Other query
            # lengths can have different rounding at BF16 boundaries.
            ref[:, :3] = sparse._dense_reference(q[:, :, :3], k, v, None)
        assert torch.equal(out, ref.flatten(2))
    assert calls[-1]["query_start"] == 128
    assert all(c["prepared_kv"] is stream.prepared_kv for c in calls[mapped_calls:])
    assert calls[0]["prepared_kv"] is not stream.prepared_kv
    assert state.sol2_calls == 3 and len(state.gates) == 3
    assert state.gates[0]["route_beta"] == CFG.beta / 2
    assert len(state.sol2_betas) == 1
    assert state.kernel is None
    assert [r["sample_rows"] for r in state.gates] == [131, 125, 3]
    assert all(r["sample_all_selected"]["rel_l2"] == 0 for r in state.gates)
    assert all(abs(r["sample_sparse"]["rel_l2"] - 0.05) < 0.01 for r in state.gates)
    # No BF16 oracle, second kernel launch or host read on a warm local call.
    with monkeypatch.context() as m:
        def forbidden(*args, **kwargs):
            pytest.fail("warm mapped attention must stay on the GPU")
        m.setattr(sparse, "_dense_reference", forbidden)
        m.setattr(torch.Tensor, "tolist", forbidden)
        m.setattr(torch.Tensor, "item", forbidden)
        n = len(calls)
        sparse.attention(q, k, v, 3, CFG, state, mapped_neighbor_intervals=mapped, recompute_prefix_queries=False)
        assert len(calls) == n + 1
        assert calls[-1]["route_beta"] == CFG.beta / 2
    corrupt = True
    failed = Request(CFG)
    monkeypatch.setattr(sparse, "GATE_QUERY_CHUNK_SIZE", 128)
    expanded = q.repeat(1, 1, 4, 1)
    with pytest.raises(RuntimeError, match="sparse output check failed"):
        sparse.attention(expanded, k, v, 3, CFG, failed, recompute_prefix_queries=False)
    assert not failed.gates and not failed.sparse_verified

    def original(q, k, v, **kw):
        assert kw["key_bias"] is not None
        return torch.zeros_like(q)

    monkeypatch.setattr(sparse, "load_kernel", lambda _: original)
    sparse.attention(q, k, torch.zeros_like(v), 0, CFG, state, key_bias=torch.zeros(259),
                     exact_k_blocks=(0, 1), calibration_identity="measure")
    assert state.kernel is original and state.sol2_calls == 4 and state.sparse_calls == 5


def test_prepare_abi_and_reuse(monkeypatch):
    from sol_h3._vendor.sol_attn2.sm120 import api
    calls = []

    def prepare(*args):
        calls.append(args)
        return 0

    monkeypatch.setattr(api, "library", lambda _: SimpleNamespace(prepare=prepare))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: SimpleNamespace(cuda_stream=7))
    q = torch.zeros(1, 128, 1, 128, dtype=torch.bfloat16)
    cache = {}
    a, b = [api._prepare(q, q, q, shape=(128, 128, 1), cache=cache) for _ in range(2)]
    assert a.k is b.k and a.v is b.v and a.q is not b.q
    assert calls[0][1:3] == (q.data_ptr(), q.data_ptr())
    assert calls[1][1:3] == (None, None) and calls[1][10:12] == (None, None)
    assert calls[1][-4:] == (128, 128, 1, 7)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
                    reason="SM120 required")
@torch.no_grad()
def test_sm120_mapped_tail_and_stream_origin():
    from sol_h3._vendor.sol_attn2.sm120 import api, fixed
    torch.manual_seed(7)
    kernel = sol2.Full4(torch.device("cuda"), CFG.beta)
    q, k, v = [(torch.randn(1, n, 2, 128, device="cuda") * 0.15).bfloat16()
               for n in (259, 1153, 1153)]
    p = api.prepare(q, k, v)
    state = api._state(p)
    mapped = torch.tensor([[8, 10], [11, 12], [12, 13], [14, 16], [17, 19]],
                          device="cuda", dtype=torch.int32)
    out = api._launch(p, 1e6, 1, api._output(p), state, neighbors=mapped)
    mask = fixed.unpack(state.words, 19)
    assert torch.isfinite(out).all() and mask[..., 0].all()
    assert mask[:, 0, [8, 9, 11]].all() and mask[:, 2, 17:19].all()
    cache = {}

    def run(x, start):
        return kernel(x, k, v, tau=1., thresh_type="diag", kv_splits=1, sink_start=0, sink_tokens=1,
                      key_bias=None, mapped_neighbor_intervals=None, prepared_kv=cache, query_start=start)

    whole = run(q, 0)
    cache.clear()
    streamed = torch.cat([run(q[:, i:i+128], i) for i in range(0, 259, 128)], 1)
    assert torch.equal(whole, streamed)


def test_gate_rejects_nonfinite_and_zero_output():
    ref = torch.ones(8)
    assert sol2.gate_passes(sparse.error_metrics(ref, ref))
    for value in (float("nan"), float("inf"), 0.0, -1.0):
        assert not sol2.gate_passes(sparse.error_metrics(torch.full_like(ref, value), ref))


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
                    reason="SM120 required")
@torch.no_grad()
def test_sm120_structured_dense_parity():
    # NVlabs structured DiT input distribution and dense FP4 acceptance limits.
    torch.manual_seed(7)

    def sample(base, noise):
        center = torch.randn(1, 32, 1, 4, 128, device="cuda") * base
        return (center + noise * torch.randn(1, 32, 64, 4, 128, device="cuda")).flatten(1, 2).bfloat16()

    q, k, v = sample(.16, .12), sample(.16, .12), sample(.25, .15)
    kernel = sol2.Full4(q.device, CFG.beta)
    got = kernel(q, k, v, tau=1., thresh_type="diag", kv_splits=1, sink_start=0, sink_tokens=k.size(1),
                 key_bias=None, mapped_neighbor_intervals=None, prepared_kv={})
    ref = F.scaled_dot_product_attention(*(x.transpose(1, 2) for x in (q, k, v))).transpose(1, 2)
    assert sparse.error_metrics(got, ref)["rel_l2"] < 0.12
    assert F.cosine_similarity(got.float().flatten(), ref.float().flatten(), dim=0) > .99


def test_toolkit_discovery_and_policy(monkeypatch, tmp_path, caplog):
    from sol_h3 import cuda_toolkit, runtime
    monkeypatch.setenv("PATH", "")
    monkeypatch.setenv("CUDA_HOME", str(tmp_path))
    compiler = tmp_path / "bin" / "nvcc"
    compiler.parent.mkdir()
    compiler.touch(mode=0o755)
    assert cuda_toolkit.find_nvcc() == str(compiler)
    assert runtime._resolve_compiler(CFG) is CFG
    monkeypatch.setattr(cuda_toolkit, "_roots", lambda: ())
    effective = runtime._resolve_compiler(replace(CFG, beta=2.0, tau=0.7))
    assert effective == Config(backend="sol", tau=0.7)
    assert effective.metadata() == Config(backend="sol", tau=0.7).metadata()
    assert "Using original SOL" in caplog.text
    monkeypatch.setenv("PATH", str(compiler.parent))
    assert runtime._resolve_compiler(CFG) is CFG


def test_density_launch_abi(monkeypatch):
    from sol_h3._vendor.sol_attn2.sm120 import api
    calls = []

    def launch(*args):
        calls.append(args)
        return 0

    monkeypatch.setattr(api, "_configure", lambda _: SimpleNamespace(run_core=launch))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: SimpleNamespace(cuda_stream=99))
    x = torch.empty(1)
    p = api.Packed(*([x] * 7), 129, 333, 3)
    api._launch(p, 1.35, 7, x, origin=4, neighbors=x, min_density_pct=27)
    assert len(calls[0]) == 20
    assert calls[0][11:] == (129, 333, 3, 7, 1.35, 4, 27, x.data_ptr(), 99)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
                    reason="SM120 required")
@torch.inference_mode()
def test_sm120_floor_keeps_mapped_hits_and_excludes_prefix():
    from sol_h3._vendor.sol_attn2.sm120 import api, fixed
    torch.manual_seed(709)
    q, k, v = [(torch.randn(1, n, 2, 128, device="cuda") * 0.15).bfloat16()
               for n in (257, 150 * 64 - 17, 150 * 64 - 17)]
    p = api.prepare(q, k, v)
    mapped = torch.tensor([[41, 43], [89, 92], [57, 59], [90, 92], [141, 143]],
                          device="cuda", dtype=torch.int32)

    def mask(pct):
        state = api._state(p)
        out = api._launch(p, 1.35, 13 * 64 - 1, api._output(p), state,
                          neighbors=mapped, min_density_pct=pct)
        assert out.isfinite().all()
        return fixed.unpack(state.words, 150)

    baseline, guarded = mask(0), mask(20)
    assert (guarded | ~baseline).all()
    assert guarded[:, :, :13].all() and guarded[:, 0, [41, 42, 89, 90, 91]].all()
    for lo, hi, quota in [(13, 128, 23), (128, 150, 5)]:
        assert torch.equal(guarded[..., lo:hi].sum(-1), baseline[..., lo:hi].sum(-1).clamp_min(quota))


def test_beta_selection_uses_measured_error_and_stops_early():
    def measure(beta):
        return dict(finite=True, max_abs=1., catastrophic_max_abs_limit=10.,
                    rel_l2={1.: .17, .5: .092, 0.: .075}[beta])

    beta, trials = sol2.choose_beta(1., {"rel_l2": .075}, measure)
    assert beta == .5 and len(trials) == 2
    beta, trials = sol2.choose_beta(1., {"rel_l2": .13}, measure)
    assert beta == 1. and len(trials) == 1
    assert CFG.metadata()["fingerprint"] != replace(CFG, calibrate_vdn=False).metadata()["fingerprint"]
    with pytest.raises(RuntimeError, match="mapped calibration failed"):
        sol2.choose_beta(1., {"rel_l2": .1}, lambda _: {"finite": False})


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
                    reason="SM120 required")
@torch.inference_mode()
def test_sm120_mapped_calibration_matches_production_tiles():
    torch.manual_seed(47)
    q, k, v = [(torch.randn(1, n, 2, 128, device="cuda") * .15).bfloat16().transpose(1, 2)
               for n in (513, 2193, 2193)]
    mapping = torch.tensor([[i + 5, i + 8] for i in range(9)], dtype=torch.int32, device="cuda")
    state = Request(CFG)
    kw = dict(mapped_neighbor_intervals=mapping, recompute_prefix_queries=False)
    first = sparse.attention(q, k, v, 17, CFG, state, **kw)
    second = sparse.attention(q, k, v, 17, CFG, state, **kw)
    assert torch.equal(first, second)
    assert len(state.gates) == 1
    gate = state.gates[0]
    trial = next(t for t in gate["beta_trials"] if t["beta"] == gate["route_beta"])
    assert trial["rel_l2"] == pytest.approx(gate["sample_sparse"]["rel_l2"], abs=1.e-5)
