"""Bounded native H3 projection with full-precision BF16 K/V retrieval.

One invocation owns its K/V and preprocessing. No activation is cached on a
model or Request. Q is recomputed with the original projection module after all
K/V rows are available; there is never a full-sequence Q allocation.
"""
from contextvars import ContextVar
from dataclasses import dataclass
import sys

import torch

from .contracts import prefix_length
from .native_contract import function_digest

CONTRACT = "bf16-kv-two-pass-q-v1"
_STREAM = ContextVar("sol_h3_qkv_stream", default=None)
# Audited native Attention.forward: ComfyUI 8406da9 and ba99487 respectively.
NATIVE_ATTENTION_DIGESTS = frozenset({
    "6391487f468657c0c4f6ac908957b27774d71caa4c440ae884b3d196ab3a4f1e",
    "6abffeca6fc6bf4941b59c7523916d1c8f9323dd1df6c5f5e3b6a83964e8033b",
})


@dataclass
class QueryStream:
    rows: int
    k: torch.Tensor
    v: torch.Tensor
    query_start: int = 0
    prepared_kv: object = None

    def check(self, q, k, v):
        if (k.data_ptr() != self.k.data_ptr() or v.data_ptr() != self.v.data_ptr()
                or k.shape != self.k.shape or v.shape != self.v.shape
                or k.stride() != self.k.stride() or v.stride() != self.v.stride()
                or self.query_start + q.shape[2] > self.rows):
            raise RuntimeError("Streamed H3 attention lost its invocation-owned K/V geometry")


def _vdn_rowwise_post_hooks_supported(projection):
    """Only the known VDN additive row-local LoRA hook may be chunked.

    Chunked projection changes each call's input shape. VDN's owned LoRA
    callback is row-wise F.linear(F.linear(x, down), up) plus an optional
    constant bias; arbitrary pre/post hooks can have cross-row or call-count
    semantics and must continue using the full native projection.
    """
    if not projection._forward_hooks:
        return True
    if projection._forward_hooks_with_kwargs or projection._forward_hooks_always_called:
        return False
    try:
        from vdn_h3.apply import _PostForwardLoRA
    except ImportError:
        return False
    return all(type(hook) is _PostForwardLoRA for hook in projection._forward_hooks.values())


def projection_owner_types(projection):
    """Report only type names. Never retain modules or evaluate adapter properties."""
    def name(obj):
        cls = type(obj)
        return f"{cls.__module__}.{cls.__qualname__}"

    forward = projection.forward
    owner = getattr(forward, "__self__", None)
    adapter = getattr(owner, "__dict__", {}).get("adapter")
    return {"projection": name(projection), "owner": name(owner), "adapter": name(adapter),
            "forward": getattr(forward, "__qualname__", name(forward))}


def _core_adapter_h(adapter, owner):
    """Allow Flow's operation counter without accepting arbitrary decorators."""
    method = getattr(adapter.h, "__func__", None)
    if method is None:
        return False
    if method.__globals__ is vars(owner):
        return True
    # update_wrapper changes __module__ and __qualname__, but the executing
    # code and closure still belong to the lifecycle observer.
    if (getattr(method, "__h3_lifecycle_wrapped__", False) is not True
            or getattr(getattr(method, "__code__", None), "co_qualname", None) != "_adapter_calls.<locals>.factory.<locals>.wrapped"
            or not method.__globals__.get("__name__", "").endswith("h3_flow_regenerate.lifecycle_trace")):
        return False
    original = getattr(method, "__wrapped__", None)
    cells = dict(zip(method.__code__.co_freevars, method.__closure__ or ()))
    return (getattr(original, "__globals__", None) is vars(owner)
            and getattr(original, "__qualname__", "") == type(adapter).__qualname__ + ".h"
            and "original" in cells and cells["original"].cell_contents is original)


def _vdn_linear_lora_chain(projection):
    """Recognize Core's plain row-local linear adapters without detaching them."""
    try:
        from comfy.weight_adapter import base, bypass, lora, lokr
    except ImportError:
        return False

    forward = projection.forward
    seen = set()
    while getattr(forward, "__self__", None) is not projection:
        hook = getattr(forward, "__self__", None)
        if (type(hook) is not bypass.BypassForwardHook or id(hook) in seen
                or hook.module is not projection
                or getattr(forward, "__func__", None) is not bypass.BypassForwardHook._bypass_forward
                or getattr(forward, "__globals__", None) is not vars(bypass)
                or "low_rank" in vars(hook)):
            return False
        seen.add(id(hook))
        adapter = hook.adapter
        owner = {lora.LoRAAdapter: lora, lokr.LoKrAdapter: lokr}.get(type(adapter))
        if (owner is None or adapter.is_conv
                or {"h", "g", "bypass_forward", "supports_bypass"} & vars(adapter).keys()
                or not _core_adapter_h(adapter, owner)
                or getattr(adapter.g, "__globals__", None) is not vars(base)
                or not any(getattr(adapter.bypass_forward, "__globals__", None) is vars(mod)
                           for mod in (base, owner))
                or type(adapter.multiplier) not in (float, int)
                or not isinstance(adapter.weights, (list, tuple))):
            return False
        weights = adapter.weights
        if owner is lora:
            if len(weights) != 6 or any(w is not None for w in weights[3:]):
                return False
            matrices = weights[:2]
        else:
            # Plain Core LoKr applies linear factors on the last dimension.
            # Accept direct and decomposed factors, never Tucker or DoRA.
            if len(weights) != 9 or any(w is not None for w in weights[7:]):
                return False
            matrices = []
            for whole, pair in ((weights[0], weights[3:5]), (weights[1], weights[5:7])):
                if whole is not None and any(w is not None for w in pair):
                    return False
                matrices.extend(pair if whole is None else (whole,))
        alpha = weights[2]
        if (any(type(w) is not torch.Tensor or w.ndim != 2 for w in matrices)
                or (alpha is not None and type(alpha) not in (int, float)
                    and not (type(alpha) is torch.Tensor and alpha.ndim == 0))):
            return False
        forward = hook.original_forward

    producer = getattr(forward, "__func__", None)
    return bool(seen and producer is type(projection).forward
                and getattr(producer, "__module__", None) in ("comfy.ops", "torch.nn.modules.linear"))


def ineligible_reason(block, args, state, previous, *, vdn=False):
    if not state.config.qkv_chunk_size:
        return "disabled"
    x = args.get("img")
    # Leave room for the packed chunk, gate outputs and dense prefix output,
    # and amortize the extra projection pass on sufficiently long sequences.
    if not torch.is_tensor(x) or x.ndim != 2 or x.shape[0] <= 8 * state.config.qkv_chunk_size:
        return "short_sequence"
    if sys.platform == "win32":
        return "native_windows"
    if (x.device.type != "cuda" or x.dtype != torch.bfloat16
            or torch.cuda.get_device_capability(x.device) not in ((12, 0), (12, 1))):
        return "activation_dtype_device"
    if torch.is_grad_enabled() or torch.compiler.is_compiling() or torch.cuda.is_current_stream_capturing():
        return "autograd_or_graph_capture"
    if args.get("attention") is not None:
        return "inherited_attention"
    options = args["transformer_options"]
    # These integrations own raw Q/K/V, transforms, physical key measures, or
    # query domains. Keep their established producer and provider contracts.
    if vdn:
        # All VDN attention/linear/physical domain operations remain VDN-owned.
        # The Flow wrapper advertises API 2 only if it can also consume the
        # checked independent-carrier producer on its partitioned path.
        partitioned = options.get("h3_flow_partitioned_stage_v1") is not None
        producer_api = getattr(getattr(getattr(block, "attn", None), "forward", None),
                               "_vdn_bounded_projection_api", None)
        if partitioned and producer_api != 2:
            return "vdn_partitioned_owner"
    else:
        if any(options.get(key) is not None for key in (
            "vdn_h3_external_sequence_v1", "h3_flow_mixed_grid_attention_measure_v1", "attention_measure_v1",
        )) or options.get("minimax_h3_untwist_rope", {}).get("enabled"):
            return "external_sequence_or_transform"
        if hasattr(previous, "attention_preprocess_v1"):
            return "inherited_preprocess"
        try:
            prefix_length(options.get("minimax_h3_layout", args.get("layout")), x.shape[0])
        except RuntimeError:
            return "packed_layout"
    from comfy.ldm.minimax.model import Attention, DiTBlock
    from torch.nn.modules import module as hooks
    attn = getattr(block, "attn", None)
    if type(block) is not DiTBlock or getattr(block.forward, "__func__", None) is not DiTBlock.forward or type(attn) is not Attention:
        return "block_or_attention_owner"
    if vdn:
        # Require the matching VDN consumer to advertise this ownership ABI.
        # Previous VDN versions intentionally fall back to full native QKV.
        if getattr(attn.forward, "_vdn_bounded_projection_api", None) not in (1, 2):
            return "vdn_producer_api"
    elif getattr(attn.forward, "__func__", None) is not Attention.forward:
        return "block_or_attention_owner"
    if attn.head_dim != 128 or args.get("rope_freqs") is None:
        return "head_or_rope_geometry"
    # Block/attention hooks are not known row-local. The VDN bypass adapter
    # uses additive *projection* post-hooks; accept only that exact hook class
    # on a cooperating VDN forward. Native two-pass and all other hooks keep
    # the existing fail-closed contract.
    for module in (block, attn):
        if (module._forward_hooks or module._forward_pre_hooks
                or getattr(module, "_compiled_call_impl", None) is not None):
            return "module_hooks_or_compile"
    projection = attn.qkv_proj
    if (projection._forward_pre_hooks
            or getattr(projection, "_compiled_call_impl", None) is not None
            or (projection._forward_hooks and
                (not vdn or not _vdn_rowwise_post_hooks_supported(projection)))):
        return "module_hooks_or_compile"
    if hooks._global_forward_hooks or hooks._global_forward_pre_hooks:
        return "global_hooks"
    if getattr(attn.qkv_proj, "quant_format", None) not in (None, "int8_tensorwise"):
        return "projection_quantization"
    if getattr(attn.qkv_proj, "_full_precision_mm", False) or getattr(attn.qkv_proj, "comfy_force_cast_weights", False):
        return "projection_compute_override"
    if any(getattr(attn.qkv_proj, name, None) for name in (
        "weight_function", "bias_function", "weight_lowvram_function", "bias_lowvram_function",
    )):
        # A runtime adapter can recast/dequantize and rebuild the entire weight
        # on each module call. Repeating that per chunk is an unbounded latency
        # regression, and a stateful hook need not produce the same Q/K/V twice.
        return "runtime_projection_patches"
    # Reject monkey-patched/class-replaced producers before any projection.
    producer = getattr(attn.qkv_proj.forward, "__func__", None)
    if producer is None or producer.__module__ not in ("comfy.ops", "torch.nn.modules.linear"):
        # Only VDN's single projection pass can slice an audited bypass chain.
        # Invoke the installed module, keeping every Core and VDN adapter active.
        if not (vdn and state.config.sol_version == "sol_attn2" and _vdn_linear_lora_chain(projection)):
            return "projection_owner"
    if vdn:
        return None
    checked = state.streamed_native_verified
    if Attention.forward not in checked:
        try:
            checked[Attention.forward] = function_digest(Attention.forward) in NATIVE_ATTENTION_DIGESTS
        except (OSError, TypeError):
            checked[Attention.forward] = False
    if not checked[Attention.forward]:
        return "native_attention_source"
    return None


def project_chunk(attn, x, rope_freqs, start, stop):
    """Use the native projection/cast/adapter owner and native in-place norm/RoPE."""
    import comfy.model_management
    import comfy.quant_ops

    rows, heads, dim = stop - start, attn.heads, attn.head_dim
    q, k, v = attn.qkv_proj(x[start:stop]).split(heads * dim, dim=-1)
    q, k, v = (part.view(1, rows, heads, dim) for part in (q, k, v))
    qw = comfy.model_management.cast_to(attn.q_norm.weight, device=x.device)
    kw = comfy.model_management.cast_to(attn.k_norm.weight, device=x.device)
    comfy.quant_ops.ck.rms_rope_split_half_(
        q, k, rope_freqs[:, start:stop], qw, kw,
        epsilon=attn.q_norm.eps, rot_dim=rope_freqs.shape[-3] * 2,
    )
    return q, k, v


def attention(attn, x, rope_freqs, transformer_options, chunk_size, *, project=project_chunk, attend=None):
    """Two projection passes; only the current packed projection chunk survives.

    ``project``/``attend`` are injectable for deterministic CPU lifetime tests.
    Production always uses the native module, norm/RoPE and attention dispatch.
    """
    if type(chunk_size) is not int or chunk_size <= 0 or chunk_size % 64:
        raise ValueError("Streamed H3 chunk size must be a positive multiple of 64")
    rows, heads, dim = x.shape[0], attn.heads, attn.head_dim
    from .memory_profile import mark
    k = v = output = stream = token = None
    q = qc = kc = vc = result = None
    complete = False
    try:
        k = x.new_empty((1, rows, heads, dim))
        v = torch.empty_like(k)
        mark("streamed_kv_allocated", rows=rows, chunk_size=chunk_size)
        for start in range(0, rows, chunk_size):
            stop = min(start + chunk_size, rows)
            qc, kc, vc = project(attn, x, rope_freqs, start, stop)
            mark("streamed_kv_projection", start=start, stop=stop)
            k[:, start:stop].copy_(kc)
            v[:, start:stop].copy_(vc)
            # Drop every view before the next projection, including unused Q.
            qc = kc = vc = None
        k, v = k.transpose(1, 2), v.transpose(1, 2)
        output = x.new_empty((rows, heads * dim))
        mark("streamed_output_allocated", rows=rows)
        stream = QueryStream(rows, k, v)
        token = _STREAM.set(stream)
        for start in range(0, rows, chunk_size):
            stop = min(start + chunk_size, rows)
            q, kc, vc = project(attn, x, rope_freqs, start, stop)
            mark("streamed_q_projection", start=start, stop=stop)
            kc = vc = None
            stream.query_start = start
            if attend is None:
                from comfy.ldm.minimax.model import optimized_attention
                result = optimized_attention(
                    q.transpose(1, 2), k, v, heads, mask=None, skip_reshape=True,
                    transformer_options=transformer_options,
                )
            else:
                result = attend(q.transpose(1, 2), k, v, heads, transformer_options)
            output[start:stop].copy_(result.reshape(stop - start, heads * dim))
            mark("streamed_attention_done", start=start, stop=stop)
            q = result = None
        complete = True
    finally:
        if token is not None:
            _STREAM.reset(token)
        # Cover allocation, the initial KV pass and query execution as well.
        # A retained exception traceback must not keep our workspace alive.
        if stream is not None:
            stream.prepared_kv = None
            stream.k = stream.v = None
        del q, qc, kc, vc, result, k, v, stream
        if not complete:
            output = None
    mark("streamed_kv_released", rows=rows)
    result = attn.out_proj(output)
    mark("streamed_out_projection", rows=rows)
    return result


def vdn_project_qkv(projection, x, heads, dim, chunk_size):
    """Project VDN's *raw* QKV in bounded rows into disjoint BF16 carriers.

    VDN performs its learned linear readout from these raw carriers before
    applying QK norm/RoPE, then runs its original grouped/dense softmax.
    The independent V carrier eliminates VDN's packed-QKV preservation clone.
    """
    if type(chunk_size) is not int or chunk_size <= 0 or chunk_size % 64:
        raise ValueError("VDN QKV chunk size must be a positive multiple of 64")
    if x.ndim != 2 or heads * dim * 3 <= 0:
        raise ValueError("VDN bounded projection received invalid geometry")
    rows = x.shape[0]
    q, k, v = (x.new_empty((rows, heads, dim)) for _ in range(3))
    pieces = packed = None
    try:
        for start in range(0, rows, chunk_size):
            stop = min(rows, start + chunk_size)
            packed = projection(x[start:stop])
            if packed.shape != (stop - start, heads * dim * 3):
                raise RuntimeError("VDN bounded projection produced unexpected QKV geometry")
            pieces = packed.split(heads * dim, dim=-1)
            for carrier, piece in zip((q, k, v), pieces):
                carrier[start:stop].copy_(piece.view(stop - start, heads, dim))
            pieces = packed = None
    finally:
        pieces = packed = None
    return q, k, v
