"""Current Comfy ModelPatcher/wrap_attn, with small CPU native H3 modules."""
import ast
import logging
import os
from pathlib import Path
import sys
from types import ModuleType

import pytest
import torch

comfy_path = os.environ.get("COMFYUI_PATH")
pytestmark = pytest.mark.skipif(not comfy_path, reason="set COMFYUI_PATH for real Comfy integration")


@pytest.fixture
def native():
    sys.path.insert(0, comfy_path)
    import comfy.cli_args
    comfy.cli_args.args.cpu = True
    from comfy.ldm.minimax.model import MiniMaxH3Model
    from comfy.model_patcher import ModelPatcher
    from comfy.patcher_extension import WrapperExecutor, WrappersMP
    inner = MiniMaxH3Model(hidden_size=8, num_layers=3, token_refiner_num_layers=0,
                          num_attention_heads=1, attention_head_dim=8, ffn_hidden_size=16,
                          text_dim=8, time_embed_hidden_size=8, time_embed_dim=4,
                          timestep_input_dim=8, dtype=torch.float32, device="cpu", operations=torch.nn)
    outer = torch.nn.Module()
    outer.diffusion_model = inner
    return ModelPatcher(outer, torch.device("cpu"), torch.device("cpu")), WrapperExecutor, WrappersMP


def test_real_modelpatcher_duplicate_owner_and_wrappers(native):
    from sol_h3.contracts import Config, KEY
    from sol_h3.runtime import install, _REQUEST
    patcher, Executor, Kinds = native
    a = install(patcher, Config(backend="sol", exact=False))
    b = install(a, Config())
    assert len(b.get_wrappers(Kinds.OUTER_SAMPLE, KEY)) == 1
    assert len(b.get_wrappers(Kinds.DIFFUSION_MODEL, KEY)) == 1
    assert a.model_options["transformer_options"][KEY]["exact"] is False
    def run():
        assert _REQUEST.get().config.exact
        return 7
    assert Executor.new_executor(run, b.get_all_wrappers(Kinds.OUTER_SAMPLE)).execute() == 7
    assert _REQUEST.get() is None


def test_real_native_projection_streaming_keeps_dense_provider_ownership(native, monkeypatch):
    """CPU integration/ordering only; the native CUDA arithmetic gate is separate."""
    from types import SimpleNamespace
    from comfy.ldm.minimax.model import Attention, rope_rotation_table
    from sol_h3 import runtime, streamed
    from sol_h3.contracts import Config
    from sol_h3.runtime import BlockPatch, Request, _FORWARD
    from sol_h3.native_contract import function_digest
    assert function_digest(Attention.forward) in streamed.NATIVE_ATTENTION_DIGESTS
    torch.manual_seed(719)
    attn = Attention(128, 2, 128, 1e-5, dtype=torch.bfloat16, device="cpu", operations=torch.nn).eval()
    attn.requires_grad_(False)
    x = torch.randn(257, 128, dtype=torch.bfloat16)
    angles = torch.randn(257, 48).repeat(1, 2)
    rope = rope_rotation_table(angles, x.dtype)
    calls = []

    def inherited(original, q, k, v, heads, mask=None, **kwargs):
        calls.append((q.shape[2], k.shape[2]))
        output = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        return output if kwargs.get("skip_output_reshape") else output.transpose(1, 2).flatten(2)

    config = Config(exact=False, backend="sol", qkv_chunk_size=64)
    state = Request(config)
    model = SimpleNamespace(blocks=[SimpleNamespace(attn=attn)])
    token = _FORWARD.set((model, state, 0, set(), []))
    # Execute the actual Core projection/RoPE/dispatch on CPU. Only admission
    # is bypassed; this does not qualify the CUDA path numerically.
    monkeypatch.setattr(streamed, "ineligible_reason", lambda *args, **kwargs: None)
    monkeypatch.setattr(runtime, "_shape_reason", lambda *args, **kwargs: None)
    layout = SimpleNamespace(seq_len=257, segments=[(0, 65, "text"), (65, 257, "video")])
    options = {"optimized_attention_override": inherited, "minimax_h3_layout": layout}

    def block(args):
        return {"img": args["attention"](args["img"], rope_freqs=args["rope_freqs"],
                                          transformer_options=args["transformer_options"])}

    try:
        with torch.inference_mode():
            expected = attn(x, rope_freqs=rope, transformer_options=options)
            calls.clear()
            actual = BlockPatch(0, config)({"img": x, "rope_freqs": rope, "layout": layout,
                                            "transformer_options": options}, {"original_block": block})["img"]
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        assert calls == [(64, 257)] * 4 + [(1, 257)]
        assert state.streamed_blocks == 1 and state.streamed_q_rows == 257
        assert state.dense_calls == 5
        assert state.last_routes is None
        assert options["optimized_attention_override"] is inherited
    finally:
        _FORWARD.reset(token)


def test_benchmark_constructs_native_int8_convrot_projection(native):
    from tools.streamed_attention_benchmark import make_attention
    with torch.inference_mode():
        attn = make_attention(256, 2, "int8-convrot", device="cpu")
        assert attn.qkv_proj.weight._params.convrot
        assert attn.qkv_proj.weight._params.scale.numel() == 768
        x = torch.randn(65, 256, dtype=torch.bfloat16)
        full = attn.qkv_proj(x)
        chunked = torch.cat([attn.qkv_proj(x[start:start + 64]) for start in range(0, 65, 64)])
        torch.testing.assert_close(chunked, full, atol=0, rtol=0)


@pytest.mark.parametrize("mode", ["auto", "sageattn3"])
def test_actual_kj_sage_wrapper_and_comfy_recursion(native, monkeypatch, mode):
    kj = os.environ.get("KJNODES_PATH")
    if not kj:
        pytest.skip("set KJNODES_PATH for audited KJ Sage wrapper")
    from comfy.ldm.modules.attention import wrap_attn, attention_pytorch
    from sol_h3.contracts import Config
    from sol_h3.runtime import BlockPatch, Request, _FORWARD
    from sol_h3 import runtime, sparse
    source = Path(kj, "nodes/model_optimization_nodes.py").read_text()
    function = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == "get_sage_func")
    ns = dict(torch=torch, logging=logging, wrap_attn=wrap_attn, attention_pytorch=attention_pytorch)
    exec(compile(ast.Module(body=[function], type_ignores=[]), "kj-get-sage", "exec"), ns)
    def sage(q, k, v, **kw):
        if kw.get("tensor_layout", "HND") == "NHD":
            return torch.nn.functional.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2)
        return torch.nn.functional.scaled_dot_product_attention(q, k, v)
    module = ModuleType("sageattention" if mode == "auto" else "sageattn3")
    setattr(module, "sageattn" if mode == "auto" else "sageattn3_blackwell", sage)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    sage_func = ns["get_sage_func"](mode, allow_compile=True)
    def previous(original, *args, **kwargs):
        return sage_func.__wrapped__(*args, **kwargs)
    cfg = Config(exact=False, backend="sol", dense_evaluations=0, dense_layers=0)
    state = Request(cfg)
    model = native[0].model.diffusion_model
    token = _FORWARD.set((model, state, 0, set(), []))
    monkeypatch.setattr(runtime, "_shape_reason", lambda *a, **kw: None)
    def kernel(q, k, v, **kw):
        return sage(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2)
    monkeypatch.setattr(sparse, "load_kernel", lambda device: kernel)
    q = torch.randn(1, 1, 7, 128, dtype=torch.bfloat16)
    from types import SimpleNamespace
    layout = SimpleNamespace(seq_len=7, segments=[(0, 3, "text"), (3, 7, "video")])
    def block(args):
        got = attention_pytorch(q, q, q, 1, skip_reshape=True, transformer_options=args["transformer_options"])
        assert got.shape == (1, 7, 128)
        return {"img": args["img"]}
    try:
        with torch.no_grad():
            BlockPatch(0, cfg)({"img": torch.zeros(7, 128), "layout": layout,
                "transformer_options": {"optimized_attention_override": previous}}, {"original_block": block})
    finally:
        _FORWARD.reset(token)
    assert state.sparse_calls == 1


def test_real_modelpatcher_vdn_v4_object_patch_reaches_sol(monkeypatch):
    vdn_path = os.environ.get("VDN_PATH")
    if not vdn_path:
        pytest.skip("set VDN_PATH for real VDN ModelPatcher integration")
    sys.path.insert(0, comfy_path)
    sys.path.insert(0, vdn_path)
    import comfy.cli_args
    comfy.cli_args.args.cpu = True
    from types import SimpleNamespace
    from comfy.ldm.minimax.model import MiniMaxH3Model, PackedLayout
    from comfy.model_patcher import ModelPatcher
    from comfy.patcher_extension import WrapperExecutor, WrappersMP
    from vdn_h3.hybrid import VDNState, apply_vdn
    from vdn_h3.apply import _PostForwardLoRA
    from vdn_h3.softmax_provider import PROVIDER_API_VERSION
    from sol_h3 import runtime, sparse, streamed
    from sol_h3.contracts import Config
    from sol_h3.runtime import install, _REQUEST

    assert PROVIDER_API_VERSION == 4
    torch.manual_seed(41)
    inner = MiniMaxH3Model(
        hidden_size=128, num_layers=3, token_refiner_num_layers=0,
        num_attention_heads=1, attention_head_dim=128, ffn_hidden_size=256,
        latents_dim=2, audio_latents_dim=2, text_dim=128,
        timestep_input_dim=4, time_embed_hidden_size=8, time_embed_dim=4,
        rope_inv_freq_len=1, dtype=torch.bfloat16, device=torch.device("cpu"),
        operations=torch.nn).eval().requires_grad_(False)
    inner.rope.inv_freq.fill_(1.)
    outer = torch.nn.Module()
    outer.diffusion_model = inner
    patcher = ModelPatcher(outer, torch.device("cpu"), torch.device("cpu"))

    vdn_cfg = {"radius": 0, "chunk": 1, "anchor_frames": "both",
               "enable_softmax_gate": True, "linear_enabled": False}
    branches = [SimpleNamespace(w={}, enable_text_state=False) for _ in inner.blocks]
    vdn_state = VDNState("object-patch-test", vdn_cfg, branches, 1, 128)
    vdn_state.softmax_backend = "grouped"
    gate_weight = torch.randn(1, 128, dtype=torch.bfloat16) * .01
    gate_bias = torch.zeros(1, dtype=torch.bfloat16)
    monkeypatch.setattr(vdn_state, "weights_on", lambda *a: {
        "softmax_gate.up.weight": gate_weight,
        "softmax_gate.up.bias": gate_bias,
    })
    apply_vdn(patcher, vdn_state)
    expect_bounded = os.environ.get("VDN_EXPECT_BOUNDED") == "1"
    adapter_handles = []
    if expect_bounded:
        # Production VDN lora_mode=bypass registers exactly this hook on QKV.
        # Exercise its row-local residual inside both full and bounded paths.
        down = torch.randn(4, 128, dtype=torch.bfloat16) * 0.015625
        up = torch.randn(384, 4, dtype=torch.bfloat16) * 0.015625
        for block in inner.blocks:
            adapter_handles.append(block.attn.qkv_proj.register_forward_hook(
                _PostForwardLoRA([(down, up, 0.5)])
            ))
        assert all(
            getattr(patcher.object_patches[f"diffusion_model.blocks.{i}.attn.forward"],
                    "_vdn_bounded_projection_api", None) == 1
            for i in range(3)
        )
    else:
        assert all(
            getattr(patcher.object_patches[f"diffusion_model.blocks.{i}.attn.forward"],
                    "_vdn_forward", False)
            for i in range(3)
        )

    preprocess_calls = []
    def transform(q, k, v, heads, **kw):
        preprocess_calls.append((q.shape[2], heads))
        return q, k, v
    def inherited(original, *args, **kwargs):
        return original(*args, **kwargs)
    inherited.attention_preprocess_v1 = (transform, None)
    patcher.model_options["transformer_options"]["optimized_attention_override"] = inherited

    from sol_h3 import grouped_kv
    group_calls = []
    grouped_execute = grouped_kv.execute
    def record_group(*args, **kwargs):
        group_calls.append((args[2].shape[0], args[5]))
        return grouped_execute(*args, **kwargs)
    monkeypatch.setattr(grouped_kv, "execute", record_group)
    expect_grouped = os.environ.get("VDN_EXPECT_GROUPED") == "1"

    cfg = Config(exact=False, backend="sol", dense_evaluations=0, dense_layers=0, qkv_chunk_size=64)
    sol = install(patcher, cfg)
    monkeypatch.setattr(runtime, "_shape_reason", lambda *a, **kw: None)
    def oracle(q, k, v, **kw):
        return torch.nn.functional.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2)
    monkeypatch.setattr(sparse, "load_kernel", lambda device: oracle)

    video = torch.randn(1, 2, 4, 4, 4, dtype=torch.bfloat16)
    audio = torch.randn(1, 2, 2, 3, dtype=torch.bfloat16)
    context = torch.randn(1, 2, 128, dtype=torch.bfloat16)
    packed = PackedLayout(2, 4, 4, 4, 3)
    patched_outer = sol.patch_model(load_weights=False)
    patched = patched_outer.diffusion_model
    try:
        assert getattr(patched.blocks[0].attn.forward, "_vdn_forward", False)
        if expect_bounded:
            class CudaFacade(torch.Tensor):
                @property
                def device(self):
                    return torch.device("cuda:0")

            fake = torch.empty(513, 128, dtype=torch.bfloat16).as_subclass(CudaFacade)
            from sol_h3.runtime import Request
            with monkeypatch.context() as m, torch.inference_mode():
                m.setattr(torch.cuda, "get_device_capability", lambda _: (12, 0))
                m.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
                admitted = streamed.ineligible_reason(
                    patched.blocks[0],
                    {"img": fake, "rope_freqs": object(), "transformer_options": {}},
                    Request(Config(exact=False, backend="sol", qkv_chunk_size=64)),
                    None, vdn=True,
                )
                assert admitted is None, admitted
                # Unknown observers can be stateful or sequence-dependent.
                bad_hook = patched.blocks[0].attn.qkv_proj.register_forward_hook(
                    lambda *_args: None
                )
                try:
                    assert streamed.ineligible_reason(
                        patched.blocks[0],
                        {"img": fake, "rope_freqs": object(), "transformer_options": {}},
                        Request(Config(exact=False, backend="sol", qkv_chunk_size=64)),
                        None, vdn=True,
                    ) == "module_hooks_or_compile"
                finally:
                    bad_hook.remove()
        to = dict(sol.model_options["transformer_options"])
        to.update({"cond_or_uncond": [0], "uuids": ["positive"]})

        def actual(*, expect_bounded):
            executor = WrapperExecutor.new_class_executor(
                patched._forward, patched,
                sol.get_all_wrappers(WrappersMP.DIFFUSION_MODEL))
            out = executor.execute(
                [video, audio], torch.ones(1), context, to,
                minimax_payload={"layout": packed, "seed": 41})
            assert all(torch.isfinite(part).all() for part in out)
            state = _REQUEST.get()
            assert state.sparse_calls > 0
            assert state.vdn_local_sol_calls > 0
            if expect_grouped:
                assert len(group_calls) >= state.vdn_local_sol_calls
            else:
                assert not group_calls
            assert state.vdn_rectangular_sol_calls > 0
            assert state.vdn_square_expanded_calls == 0
            assert state.vdn_kernel_q_rows == state.vdn_requested_q_rows > 0
            assert state.fallbacks["vdn_global_native"] > 0
            assert state.fallbacks["vdn_provider_contract_missing"] == 0
            if expect_bounded:
                assert state.streamed_vdn_projection_calls == len(patched.blocks)
                assert state.streamed_vdn_projection_rows > 0
            else:
                assert state.streamed_vdn_projection_calls == 0
            return out

        def run(expect_bounded):
            group_calls.clear()
            with torch.no_grad():
                return WrapperExecutor.new_executor(
                    lambda: actual(expect_bounded=expect_bounded),
                    sol.get_all_wrappers(WrappersMP.OUTER_SAMPLE)).execute()

        baseline = run(False)
        # Only force CPU admission. A real CUDA request must still satisfy all
        # device, source, hook, duration and physical-domain guards.
        if expect_bounded:
            monkeypatch.setattr(
                streamed, "ineligible_reason",
                lambda _block, _args, _state, _previous, *, vdn=False:
                    None if vdn else "short_sequence",
            )
            bounded = run(True)
            for produced, expected in zip(bounded, baseline, strict=True):
                # BF16 GEMM can select different block shapes for full versus
                # bounded input rows; require close output, not identical bits.
                torch.testing.assert_close(produced, expected, atol=2e-2, rtol=2e-2)
        assert preprocess_calls
    finally:
        sol.unpatch_model(unpatch_weights=False)
        for handle in reversed(adapter_handles):
            handle.remove()


def test_vdn_bounded_core_bypass_chain(monkeypatch):
    monkeypatch.syspath_prepend(comfy_path)
    import comfy.cli_args
    comfy.cli_args.args.cpu = True
    from comfy.weight_adapter import BypassForwardHook, LoRAAdapter
    from sol_h3 import streamed

    torch.manual_seed(47)
    layer = torch.nn.Linear(32, 384, bias=False, dtype=torch.bfloat16)
    x = torch.randn(259, 32, dtype=torch.bfloat16)
    chain = []
    with torch.inference_mode():
        baseline = layer(x)
        for scale in (.3, -.75):
            adapter = LoRAAdapter(set(), (torch.randn(384, 4), torch.randn(4, 32), 2., None, None, None))
            hook = BypassForwardHook(layer, adapter, scale)
            hook.inject()
            chain.append(hook)
        assert streamed._vdn_linear_lora_chain(layer)
        report = streamed.projection_owner_types(layer)
        assert report["adapter"].endswith(".LoRAAdapter")
        assert report["owner"].endswith(".BypassForwardHook")
        assert all(isinstance(value, str) for value in report.values())
        vdn_hook = None
        if os.environ.get("VDN_EXPECT_BOUNDED") == "1":
            monkeypatch.syspath_prepend(os.environ["VDN_PATH"])
            from vdn_h3.apply import _PostForwardLoRA
            vdn_hook = layer.register_forward_hook(_PostForwardLoRA([
                (torch.randn(4, 32), torch.randn(384, 4), 0.125)]))
            assert streamed._vdn_rowwise_post_hooks_supported(layer)
        expected = layer(x)
        assert not torch.equal(expected, baseline)
        carriers = streamed.vdn_project_qkv(layer, x, 1, 128, 128)
        assert torch.equal(torch.cat(carriers, dim=-1).flatten(1), expected)
        assert layer.forward.__self__ is chain[-1]
        with monkeypatch.context() as m:
            m.setattr(chain[0], "original_forward", layer.forward)
            assert not streamed._vdn_linear_lora_chain(layer)
        with monkeypatch.context() as m:
            m.setattr(chain[0].adapter, "h", lambda x, y: y.mean(0))
            assert not streamed._vdn_linear_lora_chain(layer)
        if vdn_hook is not None:
            vdn_hook.remove()
        for hook in reversed(chain):
            hook.eject()
        assert torch.equal(layer(x), baseline)


@pytest.mark.parametrize("factorized", [False, True])
def test_bounded_lokr_with_core_lora(monkeypatch, factorized):
    monkeypatch.syspath_prepend(comfy_path)
    import comfy.cli_args
    comfy.cli_args.args.cpu = True
    from comfy.weight_adapter import BypassForwardHook, LoRAAdapter, LoKrAdapter
    from sol_h3 import streamed

    torch.manual_seed(55)
    layer = torch.nn.Linear(32, 384, bias=False, dtype=torch.bfloat16)
    x = torch.randn(259, 32, dtype=torch.bfloat16)
    w2 = (None, torch.randn(48, 4), torch.randn(4, 8)) if factorized else (torch.randn(48, 8), None, None)
    weights = (torch.randn(8, 4), w2[0], 4., None, None, *w2[1:], None, None)
    adapter = LoKrAdapter(set(), weights)
    lora = LoRAAdapter(set(), (torch.randn(384, 4), torch.randn(4, 32), 2., None, None, None))
    hooks = [BypassForwardHook(layer, a, .5) for a in (adapter, lora)]
    with torch.inference_mode():
        for hook in hooks:
            hook.inject()
        try:
            assert streamed._vdn_linear_lora_chain(layer)
            expected = layer(x)
            actual = torch.cat(streamed.vdn_project_qkv(layer, x, 1, 128, 128), -1).flatten(1)
            assert torch.equal(actual, expected)
            for index in (7, 8):
                bad = list(adapter.weights)
                bad[index] = torch.ones(1)
                with monkeypatch.context() as m:
                    m.setattr(adapter, "weights", tuple(bad))
                    assert not streamed._vdn_linear_lora_chain(layer)
        finally:
            for hook in reversed(hooks):
                hook.eject()


def test_flow_observer_preserves_mixed_precision_projection(monkeypatch):
    import functools
    monkeypatch.syspath_prepend(comfy_path)
    import comfy.cli_args
    comfy.cli_args.args.cpu = True
    import comfy.ops
    from comfy.weight_adapter import BypassForwardHook, LoRAAdapter
    from sol_h3 import streamed

    # Reproduce Flow's class-level operation counter and update_wrapper.
    module = ModuleType("test.h3_flow_regenerate.lifecycle_trace")
    exec("""
def _adapter_calls(label):
    def factory(original):
        def wrapped(*args, **kwargs):
            return original(*args, **kwargs)
        return wrapped
    return factory
""", vars(module))
    layer = comfy.ops.mixed_precision_ops().Linear(32, 384, bias=False)
    layer.weight = torch.nn.Parameter(torch.randn(384, 32, dtype=torch.bfloat16))
    adapter = LoRAAdapter(set(), (torch.randn(384, 4), torch.randn(4, 32), 2., None, None, None))
    hook = BypassForwardHook(layer, adapter, .5)
    wrapped = functools.update_wrapper(module._adapter_calls("lora")(LoRAAdapter.h), LoRAAdapter.h)
    monkeypatch.setattr(LoRAAdapter, "h", wrapped)
    with torch.inference_mode():
        hook.inject()
        try:
            assert not streamed._vdn_linear_lora_chain(layer)
            wrapped.__h3_lifecycle_wrapped__ = True
            assert streamed._vdn_linear_lora_chain(layer)
            x = torch.randn(259, 32, dtype=torch.bfloat16)
            expected = layer(x)
            actual = torch.cat(streamed.vdn_project_qkv(layer, x, 1, 128, 128), -1).flatten(1)
            assert torch.equal(actual, expected)
            wrapped.__wrapped__ = lambda *a: None
            assert not streamed._vdn_linear_lora_chain(layer)
        finally:
            hook.eject()
