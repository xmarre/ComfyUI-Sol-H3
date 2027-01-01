from collections import Counter, OrderedDict
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
import json
import logging
from threading import Lock

from .contracts import KEY, Config, adaln_status, prefix_length
from .streamed import vdn_project_qkv
from .mixed_measure import FLOW_MIXED_MEASURE_KEY, reduce_kv, validate_measure_contract
from . import weighted_measure
from .interop import (
    HISTORY_KEY,
    VDN_KEY,
    VDN_KEY_V2,
    VDN_KEY_V3,
    VDN_KEY_V4,
    VDN_PREPROCESS_KEY,
    HistoryPolicy,
    dense_evaluation_warmup,
    provider_name,
    receipt,
)

log = logging.getLogger("comfy.sol_h3")
_REQUEST = ContextVar("sol_h3_request", default=None)
_FORWARD = ContextVar("sol_h3_forward", default=None)


@dataclass
class Request:
    config: Config
    evaluations: int = 0
    eligible_calls: int = 0
    sparse_calls: int = 0
    dense_calls: int = 0
    external_mixed_sol_calls: int = 0
    external_mixed_q_rows: int = 0
    external_mixed_kernel_q_rows: int = 0
    external_mixed_measure_calls: int = 0
    external_mixed_measure_q_rows: int = 0
    external_mixed_measure_kv_rows_before: int = 0
    external_mixed_measure_kv_rows_after: int = 0
    external_mixed_measure_removed_rows: int = 0
    external_mixed_weighted_measure_calls: int = 0
    external_mixed_weighted_measure_q_rows: int = 0
    external_mixed_weighted_measure_kv_rows: int = 0
    measure_plans: dict = field(default_factory=dict)
    measure_biases: dict = field(default_factory=dict)
    mapped_descriptor_cache: OrderedDict = field(default_factory=OrderedDict)
    mapped_descriptor_bytes: int = 0
    vdn_local_sol_calls: int = 0
    vdn_mapped_sol_calls: int = 0
    vdn_rectangular_sol_calls: int = 0
    vdn_requested_q_rows: int = 0
    vdn_kernel_q_rows: int = 0
    vdn_square_expanded_calls: int = 0
    vdn_square_requested_rows: int = 0
    vdn_square_kernel_rows: int = 0
    exact_blocks: int = 0
    fallbacks: Counter = field(default_factory=Counter)
    dense_provider_failures: Counter = field(default_factory=Counter)
    disabled_dense_providers: set = field(default_factory=set)
    exact_verified: set = field(default_factory=set)
    sparse_verified: set = field(default_factory=set)
    streamed_native_verified: dict = field(default_factory=dict)
    streamed_blocks: int = 0
    streamed_q_rows: int = 0
    streamed_vdn_projection_calls: int = 0
    streamed_vdn_projection_rows: int = 0
    grouped_kv_fused_calls: int = 0
    grouped_kv_fused_rows: int = 0
    rejected_projection: dict = field(default_factory=dict)
    streamed_skips: Counter = field(default_factory=Counter)
    dense_attention_backends: set = field(default_factory=set)
    gates: list = field(default_factory=list)
    kernel: object = None
    sol2_kernel: object = None
    sol2_calls: int = 0
    sol2_checked_heads: int = 0
    sol2_repaired_heads: int = 0
    kernel_device: object = None
    partitioned_kernel_compile_calls: int = 0
    partitioned_kernel_compile_cache_hits: int = 0
    partitioned_kernel_compile_wall_s: float = 0.0
    partitioned_source_verification_calls: int = 0
    partitioned_source_verification_wall_s: float = 0.0
    _partitioned_source_identity: tuple | None = field(default=None, repr=False, compare=False)
    _partitioned_source_verification_lock: object = field(default_factory=Lock, repr=False, compare=False)
    native_verified: bool = False
    native_reason: str | None = None
    last_routes: tuple | None = None
    backend_transitions: int = 0


@dataclass(frozen=True)
class SamplingWrapper:
    config: Config

    def __call__(self, executor, *args, **kwargs):
        from .memory_profile import sampling
        with sampling(self.config):
            return self._sample(executor, *args, **kwargs)

    def _sample(self, executor, *args, **kwargs):
        state = Request(self.config)
        token = _REQUEST.set(state)
        success = False
        try:
            result = executor(*args, **kwargs)
            success = True
            return result
        finally:
            _REQUEST.reset(token)
            log.info(
                "Sol-H3 %s",
                json.dumps(
                    {
                        "success": success,
                        **self.config.metadata(),
                        "actual_evaluations": state.evaluations,
                        "sol_eligible_calls": state.eligible_calls,
                        "sol_backend": getattr(state.sol2_kernel or state.kernel, "backend_name", None),
                        "sol_attn2_calls": state.sol2_calls,
                        "sol_attn2_checked_heads": state.sol2_checked_heads,
                        "sol_attn2_repaired_heads": state.sol2_repaired_heads,
                        "sol_attn2_source_verified": state.sol2_kernel is not None,
                        "sol_original_backend": getattr(state.kernel, "backend_name", None),
                        "sol_source_tree_verified": getattr(state.sol2_kernel or state.kernel, "source_tree_verified", False),
                        "sparse_calls": state.sparse_calls,
                        "streamed_blocks": state.streamed_blocks,
                        "streamed_q_rows": state.streamed_q_rows,
                        "streamed_vdn_projection_calls": state.streamed_vdn_projection_calls,
                        "streamed_vdn_projection_rows": state.streamed_vdn_projection_rows,
                        "grouped_kv_fused_calls": state.grouped_kv_fused_calls,
                        "grouped_kv_fused_rows": state.grouped_kv_fused_rows,
                        "streamed_skips": dict(state.streamed_skips),
                        "rejected_projection": state.rejected_projection,
                        "dense_warmup": state.dense_calls,
                        "external_mixed_sol_calls": state.external_mixed_sol_calls,
                        "external_mixed_q_rows": state.external_mixed_q_rows,
                        "external_mixed_kernel_q_rows": state.external_mixed_kernel_q_rows,
                        "external_mixed_measure_calls": state.external_mixed_measure_calls,
                        "external_mixed_measure_q_rows": state.external_mixed_measure_q_rows,
                        "external_mixed_measure_kv_rows_before": state.external_mixed_measure_kv_rows_before,
                        "external_mixed_measure_kv_rows_after": state.external_mixed_measure_kv_rows_after,
                        "external_mixed_measure_removed_rows": state.external_mixed_measure_removed_rows,
                        "external_mixed_weighted_measure_calls": state.external_mixed_weighted_measure_calls,
                        "external_mixed_weighted_measure_q_rows": state.external_mixed_weighted_measure_q_rows,
                        "external_mixed_weighted_measure_kv_rows": state.external_mixed_weighted_measure_kv_rows,
                        "partitioned_unit_measure_calls": getattr(state, "partitioned_unit_measure_calls", 0),
                        "partitioned_core_dense_calls": getattr(state, "partitioned_core_dense_calls", 0),
                        "partitioned_torch_dense_calls": getattr(state, "partitioned_torch_dense_calls", 0),
                        "partitioned_weighted_dense_calls": getattr(state, "partitioned_weighted_dense_calls", 0),
                        "partitioned_weighted_dense_q_rows": getattr(state, "partitioned_weighted_dense_q_rows", 0),
                        "partitioned_weighted_dense_gate_entries": len(
                            getattr(state, "partitioned_weighted_dense_verified", {})
                        ),
                        "partitioned_source_tree_verified": state._partitioned_source_identity is not None,
                        "partitioned_source_verification_calls": state.partitioned_source_verification_calls,
                        "partitioned_source_verification_wall_s": state.partitioned_source_verification_wall_s,
                        "partitioned_kernel_compile_calls": state.partitioned_kernel_compile_calls,
                        "partitioned_kernel_compile_cache_hits": state.partitioned_kernel_compile_cache_hits,
                        "partitioned_kernel_compile_wall_s": state.partitioned_kernel_compile_wall_s,
                        "native_core_reference_calls": getattr(state, "native_core_reference_calls", 0),
                        "native_torch_reference_calls": getattr(state, "native_torch_reference_calls", 0),
                        "arithmetic_gate_wall_s": sum(gate.get("gate_wall_s", 0.0) for gate in state.gates),
                        "compatibility_fallbacks": dict(state.fallbacks),
                        "dense_provider_failures": dict(state.dense_provider_failures),
                        "vdn_local_sol_calls": state.vdn_local_sol_calls,
                        "vdn_mapped_sol_calls": state.vdn_mapped_sol_calls,
                        "vdn_rectangular_sol_calls": state.vdn_rectangular_sol_calls,
                        "vdn_requested_q_rows": state.vdn_requested_q_rows,
                        "vdn_kernel_q_rows": state.vdn_kernel_q_rows,
                        "mapped_descriptor_cache_entries": len(state.mapped_descriptor_cache),
                        "mapped_descriptor_cache_bytes": state.mapped_descriptor_bytes,
                        "vdn_square_expanded_calls": state.vdn_square_expanded_calls,
                        "vdn_square_requested_rows": state.vdn_square_requested_rows,
                        "vdn_square_kernel_rows": state.vdn_square_kernel_rows,
                        "numerical_backend_transitions": state.backend_transitions,
                        "exact_blocks": state.exact_blocks,
                        "inherited_dense_backends": sorted(state.dense_attention_backends),
                        "arithmetic_gates": state.gates,
                    }
                ),
            )


@dataclass(frozen=True)
class DiffusionWrapper:
    config: Config

    def __call__(self, executor, x, timestep, context, transformer_options=None, **kwargs):
        options = dict(transformer_options or {})
        if options.get(KEY) != self.config.metadata():
            raise RuntimeError("Sol-H3 runtime metadata changed after installation")
        state = _REQUEST.get()
        if state is None or state.config != self.config:
            raise RuntimeError("Sol-H3 must execute inside its native OUTER_SAMPLE lifecycle")
        model = executor.class_obj
        seen = set()
        routes = []
        token = _FORWARD.set((model, state, state.evaluations, seen, routes))
        from .memory_profile import mark
        mark("evaluation_enter", evaluation=state.evaluations)
        try:
            result = executor(x, timestep, context, options, **kwargs)
            if seen:
                identity = tuple(routes)
                if state.last_routes is not None and identity != state.last_routes:
                    state.backend_transitions += 1
                state.last_routes = identity
            return result
        finally:
            mark("evaluation_exit", evaluation=state.evaluations)
            _FORWARD.reset(token)


def _shape_reason(q, k, v, heads, mask, kw, *, rectangular=False):
    import torch

    if mask is not None:
        return "attention_mask"
    if not kw.get("skip_reshape") or kw.get("skip_output_reshape"):
        return "attention_layout_flags"
    allowed = {"skip_reshape", "skip_output_reshape", "transformer_options", "_inside_attn_wrapper", "attn_precision"}
    if set(kw) - allowed or kw.get("attn_precision") is not None:
        return "attention_arguments"
    if (
        any(t.ndim != 4 for t in (q, k, v))
        or k.shape != v.shape
        or q.shape[:2] != k.shape[:2]
        or q.shape[-1] != k.shape[-1]
        or q.shape[0] != 1
        or min(q.shape[2], k.shape[2]) == 0
    ):
        return "qkv_geometry"
    if not rectangular and q.shape != k.shape:
        return "non_square_qkv"
    if q.shape[1] != heads or q.shape[-1] != 128:
        return "head_geometry"
    if any(t.dtype != torch.bfloat16 or t.device != q.device for t in (q, k, v)):
        return "qkv_dtype_device"
    if q.device.type != "cuda" or torch.cuda.get_device_capability(q.device) not in ((12, 0), (12, 1)):
        return "device_not_sm120"
    if torch.is_grad_enabled() or torch.compiler.is_compiling() or torch.cuda.is_current_stream_capturing():
        return "autograd_or_graph_capture"
    return None


def _preprocess_chain(provider, q, k, v, heads, kw):
    seen = set()
    while hasattr(provider, "attention_preprocess_v1"):
        if id(provider) in seen:
            raise RuntimeError("Cyclic attention preprocessing contract")
        seen.add(id(provider))
        transform, provider = provider.attention_preprocess_v1
        shapes = (q.shape, k.shape, v.shape)
        dtypes = (q.dtype, k.dtype, v.dtype)
        devices = (q.device, k.device, v.device)
        q, k, v = transform(q, k, v, heads, **kw)
        if (q.shape, k.shape, v.shape) != shapes:
            raise RuntimeError("Attention preprocessing changed its promised QKV topology")
        if (q.dtype, k.dtype, v.dtype) != dtypes or (q.device, k.device, v.device) != devices:
            raise RuntimeError("Attention preprocessing changed its promised QKV dtype/device")
    return q, k, v, provider


def _provider_leaf(provider):
    seen = set()
    while hasattr(provider, "attention_preprocess_v1"):
        if id(provider) in seen:
            raise RuntimeError("Cyclic attention preprocessing contract")
        seen.add(id(provider))
        _, provider = provider.attention_preprocess_v1
    return provider


def _provider_unavailable_reason(exc):
    if not isinstance(exc, (ImportError, OSError)):
        return None
    message = str(exc)
    if "GLIBCXX_" in message:
        return "binary_abi"
    if "undefined symbol" in message:
        return "binary_symbol"
    if "cannot open shared object file" in message or "No such file or directory" in message:
        return "binary_dependency"
    return "import_error" if isinstance(exc, ImportError) else "loader_error"


def _external_sequence_prefix(contract, layout, rows):
    if not isinstance(contract, dict) or contract.get("api") != 2:
        return None, "external_sequence_native"
    if contract.get("mode") != "dense_gate_no_linear" or contract.get("topology") != "mixed_grid_low_suffix":
        return None, "external_sequence_native"
    names = (
        "native_sequence_rows", "sequence_rows", "video_start", "temporal", "prefix_t",
        "source_rows_per_frame", "prefix_rows_per_frame",
    )
    if any(type(contract.get(name)) is not int for name in names):
        return None, "external_sequence_contract"
    native, actual, start, temporal, prefix_t, source_rows, prefix_rows = (contract[name] for name in names)
    if (
        actual != rows or not 0 < start < actual or not 0 < prefix_t < temporal
        or not 0 < source_rows < prefix_rows
        or native != start + temporal * source_rows
        or actual != start + prefix_t * prefix_rows + (temporal - prefix_t) * source_rows
    ):
        return None, "external_sequence_contract"
    layout_rows = getattr(layout, "seq_len", None)
    if layout_rows not in {native, actual}:
        return None, "external_sequence_layout"
    try:
        current_prefix = prefix_length(layout, layout_rows)
    except RuntimeError:
        return None, "external_sequence_layout"
    if current_prefix != start:
        return None, "external_sequence_layout"
    return start, None


def _vdn_provider_api():
    try:
        from vdn_h3.softmax_provider import PROVIDER_API_VERSION
    except (ImportError, AttributeError):
        return None
    try:
        return int(PROVIDER_API_VERSION)
    except (TypeError, ValueError):
        return None


@dataclass(frozen=True)
class BlockPatch:
    index: int
    config: Config
    previous: object = None

    def __call__(self, args, extra):
        options = dict(args["transformer_options"])
        provider_keys = ("optimized_attention_override", VDN_KEY, VDN_KEY_V2, VDN_KEY_V3, VDN_KEY_V4, VDN_PREPROCESS_KEY,
                         "sol_h3_vdn_qkv_projection_v1")
        inherited_providers = {key: options[key] for key in provider_keys if key in options}
        try:
            return self._call({**args, "transformer_options": options}, extra)
        finally:
            if self.config.backend == "sol":
                # Temporary callbacks close over options and block arguments.
                # Break that cycle at block exit, including exception paths,
                # so hidden/RoPE storage does not wait for cyclic GC.
                for key in provider_keys:
                    options.pop(key, None)
                options.update(inherited_providers)

    def _call(self, args, extra):
        active = _FORWARD.get()
        if active is None:
            raise RuntimeError("Sol-H3 block called outside its diffusion scope")
        model, state, evaluation, seen, routes = active
        config = state.config
        if not seen:
            state.evaluations += 1
        seen.add(self.index)
        options = args["transformer_options"]
        forwarded = {**args, "transformer_options": options}
        route_start = len(routes)

        def record(route, fallback=False, measure_plan=None, fields=None):
            from .streamed import _STREAM
            if route in {"sol", "dense_warmup"} and _STREAM.get() is not None:
                route += "_streamed"
            routes.append((self.index, route))
            receipt(
                options, self.index, route,
                measure_plan=measure_plan, call_token=evaluation, fields=fields,
            )
            if fallback:
                state.fallbacks[route] += 1

        if config.backend == "sol":
            previous = options.get("optimized_attention_override")
            warmup = dense_evaluation_warmup(config, evaluation, options) or self.index < config.dense_layers

            def override(original, q, k, v, heads, mask=None, **kw):
                dense_provider = previous

                def dense(qd=q, kd=k, vd=v, *, output_heads=None):
                    dense_kw = {**kw, "_inside_attn_wrapper": True}
                    if output_heads is not None:
                        dense_kw["skip_reshape"] = True
                        dense_kw["skip_output_reshape"] = output_heads

                    provider = dense_provider
                    q_call, k_call, v_call = qd, kd, vd
                    leaf = _provider_leaf(provider) if provider is not None else None
                    if provider is not None and hasattr(provider, "attention_preprocess_v1"):
                        q_call, k_call, v_call, leaf = _preprocess_chain(
                            provider, q_call, k_call, v_call, heads, dense_kw
                        )
                        provider = leaf
                    if leaf is not None and id(leaf) in state.disabled_dense_providers:
                        provider = None

                    if provider is not None:
                        try:
                            out = provider(original, q_call, k_call, v_call, heads, mask=mask, **dense_kw)
                        except (ImportError, OSError) as exc:
                            reason = _provider_unavailable_reason(exc)
                            if reason is None:
                                raise
                            name = provider_name(leaf)
                            first_failure = id(leaf) not in state.disabled_dense_providers
                            state.disabled_dense_providers.add(id(leaf))
                            state.dense_provider_failures[f"{name}:{reason}"] += 1
                            state.fallbacks[f"dense_provider_unavailable:{reason}"] += 1
                            if first_failure:
                                state.backend_transitions += 1
                                log.warning(
                                    "Sol-H3 inherited dense provider %s unavailable (%s); "
                                    "demoting it to the original Comfy attention for this request: %s",
                                    name, reason, exc,
                                )
                        else:
                            state.dense_attention_backends.add(provider_name(leaf))
                            return out

                    if original is None:
                        raise RuntimeError(
                            "Inherited dense provider is unavailable and no original attention fallback was supplied"
                        )
                    out = original(q_call, k_call, v_call, heads, mask=mask, **dense_kw)
                    state.dense_attention_backends.add(provider_name(original))
                    return out

                current_options = kw.get("transformer_options") or options
                from .streamed import _STREAM
                stream = _STREAM.get()
                if stream is not None:
                    stream.check(q, k, v)
                reason = _shape_reason(q, k, v, heads, mask, kw, rectangular=stream is not None)
                from .memory_profile import enabled, mark, storage_bytes
                if reason is None and enabled():
                    mark("attention_provider_enter", block=self.index, rows=q.shape[2], kv_rows=k.shape[2],
                         qkv_storage_bytes=storage_bytes(q, k, v))
                if current_options.get("minimax_h3_untwist_rope", {}).get("enabled") and not hasattr(
                    previous, "attention_preprocess_v1"
                ):
                    reason = "inherited_key_transform"
                consumer = current_options.get("spectrum_h3_runtime")
                if consumer is not None and not callable(getattr(consumer, "prepare_backend_history", None)):
                    reason = "forecast_consumer_no_history_contract"
                layout = current_options.get("minimax_h3_layout", args.get("layout"))
                external_contract = current_options.get("vdn_h3_external_sequence_v1")
                legacy_measure_contract = current_options.get(FLOW_MIXED_MEASURE_KEY)
                generic_measure_contract = current_options.get(weighted_measure.ATTENTION_MEASURE_KEY)
                if legacy_measure_contract is not None and generic_measure_contract is not None:
                    raise RuntimeError("legacy and generic Mixed-Grid attention-measure contracts cannot coexist")
                external_mixed = False
                prefix = 0
                if reason is None and external_contract is not None:
                    prefix, reason = _external_sequence_prefix(external_contract, layout, q.shape[2])
                    external_mixed = reason is None
                elif reason is None:
                    try:
                        prefix = prefix_length(layout, q.shape[2] if stream is None else stream.rows)
                    except RuntimeError:
                        reason = "packed_layout_not_representable"

                if legacy_measure_contract is not None and (reason is not None or not external_mixed):
                    raise RuntimeError(
                        "Legacy Flow mixed-grid attention-measure contract requires a valid external mixed sequence"
                    )
                if generic_measure_contract is not None and reason is not None:
                    raise RuntimeError(
                        "Generic mixed-grid attention measure requires the actual representable H3 mixed layout"
                    )
                if reason is not None:
                    record(reason, True)
                    return dense()

                if generic_measure_contract is not None:
                    state.eligible_calls += 1
                    preprocess_identity = weighted_measure.preprocess_digest(dense_provider)
                    existing_sink = (0, (int(prefix) + 63) // 64)
                    bind_kwargs = {
                        "block_index": self.index,
                        "layout": layout,
                        "q_rows": int(q.shape[2]),
                        "kv_rows": int(k.shape[2]),
                        "dtype": q.dtype,
                        "device": q.device,
                        "head_dim": int(q.shape[-1]),
                        "existing_sink": existing_sink,
                        "external_sequence": external_contract,
                        "preprocess_identity": preprocess_identity,
                    }
                    if warmup:
                        measure_plan = weighted_measure.prepare(
                            state, current_options, generic_measure_contract, **bind_kwargs,
                            implementation_profile=weighted_measure.DENSE_IMPLEMENTATION_PROFILE,
                            numerical_route=weighted_measure.DENSE_NUMERICAL_ROUTE,
                        )
                    else:
                        measure_plan = weighted_measure.prepare(
                            state, current_options, generic_measure_contract, **bind_kwargs,
                            implementation_profile=weighted_measure.SPARSE_IMPLEMENTATION_PROFILE,
                            numerical_route=weighted_measure.SPARSE_NUMERICAL_ROUTE,
                        )
                    q, k, v, dense_provider = _preprocess_chain(dense_provider, q, k, v, heads, kw)

                    def weighted_dense_result(plan, *, output_heads=False, qd=q, kd=k, vd=v):
                        return weighted_measure.dense(
                            qd, kd, vd, heads, plan, scale=kw.get("scale"), output_heads=output_heads,
                        )

                    if warmup:
                        result = weighted_dense_result(measure_plan)
                        state.dense_calls += 1
                        state.external_mixed_weighted_measure_calls += 1
                        state.external_mixed_weighted_measure_q_rows += q.shape[2]
                        state.external_mixed_weighted_measure_kv_rows += k.shape[2]
                        record("dense_warmup", measure_plan=measure_plan)
                        return result

                    def weighted_prefix_dense(qd, kd, vd):
                        out = weighted_dense_result(measure_plan, output_heads=True, qd=qd, kd=kd, vd=vd)
                        if out.shape != qd.shape:
                            raise RuntimeError("weighted dense prefix returned an invalid output shape")
                        return out.transpose(1, 2)

                    from .sparse import attention, KernelUnavailable
                    try:
                        result = attention(
                            q, k, v, prefix, config, state,
                            dense_attention=weighted_prefix_dense,
                            key_bias=measure_plan.key_log_measure,
                            exact_k_blocks=measure_plan.exact_k_block_range,
                            calibration_identity=measure_plan.semantic_digest,
                        )
                    except KernelUnavailable as exc:
                        dense_plan = weighted_measure.prepare(
                            state, current_options, generic_measure_contract, **bind_kwargs,
                            implementation_profile=weighted_measure.DENSE_IMPLEMENTATION_PROFILE,
                            numerical_route=weighted_measure.DENSE_NUMERICAL_ROUTE,
                        )
                        result = weighted_dense_result(dense_plan)
                        state.external_mixed_weighted_measure_calls += 1
                        state.external_mixed_weighted_measure_q_rows += q.shape[2]
                        state.external_mixed_weighted_measure_kv_rows += k.shape[2]
                        record("kernel_unavailable:" + str(exc), True, measure_plan=dense_plan)
                        return result
                    state.external_mixed_sol_calls += 1
                    state.external_mixed_q_rows += q.shape[2]
                    state.external_mixed_kernel_q_rows += q.shape[2]
                    state.external_mixed_weighted_measure_calls += 1
                    state.external_mixed_weighted_measure_q_rows += q.shape[2]
                    state.external_mixed_weighted_measure_kv_rows += k.shape[2]
                    record("sol_external_mixed_weighted_measure", measure_plan=measure_plan)
                    return result

                measure_validated = None
                measure_stats = None
                if legacy_measure_contract is not None:
                    measure_validated = validate_measure_contract(
                        legacy_measure_contract, external_contract,
                        q_rows=int(q.shape[2]), kv_rows=int(k.shape[2]),
                    )

                state.eligible_calls += 1
                if measure_validated is not None:
                    q, k, v, dense_provider = _preprocess_chain(dense_provider, q, k, v, heads, kw)
                    k, v, measure_stats = reduce_kv(k, v, measure_validated)
                    if warmup:
                        state.dense_calls += 1
                        record("dense_warmup")
                        return dense(q, k, v)
                else:
                    if warmup:
                        state.dense_calls += 1
                        record("dense_warmup")
                        return dense()
                    q, k, v, dense_provider = _preprocess_chain(dense_provider, q, k, v, heads, kw)

                def dense_attention(qd, kd, vd):
                    out = dense(qd, kd, vd, output_heads=True)
                    if out.shape != qd.shape:
                        raise RuntimeError("Inherited attention returned an invalid prefix output shape")
                    return out.transpose(1, 2)

                from .sparse import attention, KernelUnavailable
                try:
                    if stream is None:
                        result = attention(q, k, v, prefix, config, state, dense_attention=dense_attention)
                    else:
                        result = attention(
                            q, k, v, prefix, config, state, dense_attention=dense_attention,
                            query_start=stream.query_start, kv_workspace=stream,
                        )
                except KernelUnavailable as exc:
                    record("kernel_unavailable:" + str(exc), True)
                    dense_provider = previous
                    return dense()
                if external_mixed:
                    state.external_mixed_sol_calls += 1
                    state.external_mixed_q_rows += q.shape[2]
                    state.external_mixed_kernel_q_rows += q.shape[2]
                    if measure_validated is not None:
                        if measure_stats is None:
                            raise RuntimeError("Flow mixed-grid attention-measure telemetry was not produced")
                        state.external_mixed_measure_calls += 1
                        state.external_mixed_measure_q_rows += q.shape[2]
                        state.external_mixed_measure_kv_rows_before += measure_stats["kv_rows_before"]
                        state.external_mixed_measure_kv_rows_after += measure_stats["kv_rows_after"]
                        state.external_mixed_measure_removed_rows += measure_stats["kv_rows_removed"]
                        record("sol_external_mixed_measure")
                    else:
                        record("sol_external_mixed")
                else:
                    record("sol")
                return result

            def _vdn_legacy_local(native, q, k, v, *, kind, scale, square_aligned, sink_rows):
                # New Sol-H3 never interprets non-aligned v1/v2/v3 locals as physical
                # query positions. Old providers remain callable for square/aligned
                # consumers; v4 is the only rectangular mapped-neighbor contract.
                if kind != "local":
                    record("vdn_" + kind + "_native", True)
                    return native()
                if not square_aligned or q.shape != k.shape or q.shape != v.shape:
                    record("vdn_local_native", True)
                    return native()
                if any(t.ndim != 3 for t in (q, k, v)) or k.shape != v.shape or q.shape[1:] != k.shape[1:]:
                    record("vdn_local_domain", True)
                    return native()
                qc, kc, vc = (t.transpose(0, 1).unsqueeze(0) for t in (q, k, v))
                reason = _shape_reason(qc, kc, vc, q.shape[1], None, {"skip_reshape": True}, rectangular=True)
                if scale != q.shape[-1] ** -0.5:
                    reason = "vdn_scale"
                if type(sink_rows) is not int or not 0 <= sink_rows <= k.shape[0]:
                    reason = "vdn_sink_rows"
                if reason:
                    record(reason, True)
                    return native()
                state.eligible_calls += 1
                if warmup:
                    state.dense_calls += 1
                    record("vdn_dense_warmup")
                    return native()
                from .sparse import attention, KernelUnavailable
                try:
                    result = attention(qc, kc, vc, sink_rows, config, state, recompute_prefix_queries=False)
                except KernelUnavailable as exc:
                    record("kernel_unavailable:" + str(exc), True)
                    return native()
                result = result.reshape(q.shape[0], q.shape[1], q.shape[2])
                state.vdn_requested_q_rows += q.shape[0]
                state.vdn_kernel_q_rows += qc.shape[2]
                state.vdn_local_sol_calls += 1
                record("vdn_local_sol")
                return result

            def vdn_provider_v1(native, q, k, v, *, kind, scale, square_aligned=False):
                return _vdn_legacy_local(
                    native, q, k, v, kind=kind, scale=scale,
                    square_aligned=square_aligned, sink_rows=0,
                )

            def vdn_provider_v2(
                native, q, k, v, *, kind, scale, square_aligned=False,
                square_q=None, query_positions=None, sink_rows=0,
            ):
                return _vdn_legacy_local(
                    native, q, k, v, kind=kind, scale=scale,
                    square_aligned=square_aligned, sink_rows=sink_rows,
                )

            def vdn_provider_v3(native, q, k, v, *, kind, scale, square_aligned=False, sink_rows=0):
                return _vdn_legacy_local(
                    native, q, k, v, kind=kind, scale=scale,
                    square_aligned=square_aligned, sink_rows=sink_rows,
                )

            def vdn_provider_v4(
                native, q, k, v, *, kind, scale, square_aligned=False,
                sink_rows=0, query_position_map=None,
            ):
                if kind != "local":
                    record("vdn_" + kind + "_native", True)
                    return native()
                if any(t.ndim != 3 for t in (q, k, v)) or k.shape != v.shape or q.shape[1:] != k.shape[1:]:
                    record("vdn_local_native_mapping:domain", True)
                    return native()
                qc, kc, vc = (t.transpose(0, 1).unsqueeze(0) for t in (q, k, v))
                reason = _shape_reason(qc, kc, vc, q.shape[1], None, {"skip_reshape": True}, rectangular=True)
                if scale != q.shape[-1] ** -0.5:
                    reason = "vdn_scale"
                if type(sink_rows) is not int or not 0 <= sink_rows <= k.shape[0]:
                    reason = "vdn_sink_rows"
                if reason:
                    record(reason, True)
                    return native()
                # Weighted/external routes retain their established owners. The v4
                # mapped policy is only for VDN's native grouped restricted domain.
                if (
                    options.get(weighted_measure.ATTENTION_MEASURE_KEY) is not None
                    or options.get(FLOW_MIXED_MEASURE_KEY) is not None
                    or options.get("vdn_h3_external_sequence_v1") is not None
                ):
                    record("vdn_local_native_mapping:backend", True)
                    return native()

                from .mapped_neighbors import (
                    MappingUnavailable,
                    compile_descriptor,
                    device_descriptor,
                    receipt_fields as mapped_receipt_fields,
                    validate_preflight_summary,
                    validate_wire_map,
                )
                try:
                    validated = validate_wire_map(
                        query_position_map,
                        q_rows=int(q.shape[0]),
                        kv_rows=int(k.shape[0]),
                        sink_rows=sink_rows,
                    )
                    descriptor = compile_descriptor(validated)
                except MappingUnavailable as exc:
                    record("vdn_local_native_mapping:" + exc.reason, True)
                    return native()

                # Identity-aligned square calls intentionally remain on the old
                # selector path; v4 must not perturb ordinary square consumers.
                if descriptor is None:
                    return _vdn_legacy_local(
                        native, q, k, v, kind=kind, scale=scale,
                        square_aligned=square_aligned, sink_rows=sink_rows,
                    )

                current_forward = getattr(getattr(model.blocks[self.index], "attn", None), "forward", None)
                describe = getattr(current_forward, "vdn_query_position_plan_v1", None)
                layout = options.get("minimax_h3_layout", args.get("layout"))
                if not callable(describe):
                    record("vdn_local_native_mapping:owner", True)
                    return native()
                summary = describe(options, layout)
                if not validate_preflight_summary(summary, query_position_map, descriptor):
                    record("vdn_local_native_mapping:owner", True)
                    return native()

                state.eligible_calls += 1
                if warmup:
                    state.dense_calls += 1
                    record("vdn_dense_warmup")
                    return native()
                try:
                    mapped_tensor = device_descriptor(state, descriptor, qc.device)
                except MappingUnavailable as exc:
                    record("vdn_local_native_mapping:" + exc.reason, True)
                    return native()

                from .sparse import attention, KernelUnavailable
                try:
                    result = attention(
                        qc, kc, vc, sink_rows, config, state,
                        recompute_prefix_queries=False,
                        mapped_neighbor_intervals=mapped_tensor,
                        mapped_calibration_identity=descriptor.descriptor_digest,
                    )
                except KernelUnavailable as exc:
                    record("kernel_unavailable:" + str(exc), True)
                    return native()
                result = result.reshape(q.shape[0], q.shape[1], q.shape[2])
                state.vdn_requested_q_rows += q.shape[0]
                state.vdn_kernel_q_rows += qc.shape[2]
                if q.shape[0] != k.shape[0]:
                    state.vdn_rectangular_sol_calls += 1
                state.vdn_local_sol_calls += 1
                state.vdn_mapped_sol_calls += 1
                from .provenance import CONTRACT, SOL2_CONTRACT
                record(
                    "vdn_local_sol_mapped_v1",
                    fields=mapped_receipt_fields(descriptor, kernel_contract=(
                        SOL2_CONTRACT if config.sol_version == "sol_attn2" else CONTRACT)),
                )
                return result

            def vdn_preprocess(q, k, v, heads, mask=None, **kw):
                dense_kw = {**kw, "_inside_attn_wrapper": True}
                if previous is None or not hasattr(previous, "attention_preprocess_v1"):
                    return q, k, v
                q, k, v, _ = _preprocess_chain(previous, q, k, v, heads, dense_kw)
                return q, k, v

            options["optimized_attention_override"] = override
            options[VDN_KEY] = vdn_provider_v1
            options[VDN_KEY_V2] = vdn_provider_v2
            options[VDN_KEY_V3] = vdn_provider_v3
            # VDN may give the official Sol v4 provider a contiguous Q view
            # instead of a copied indexed gather. This callback reads Q but
            # never mutates it, including native-fallback branches. Unknown
            # third-party providers receive the old isolated gather.
            from .grouped_kv import execute as grouped_kv_execute
            if not warmup and config.sol_version == "sol":
                vdn_provider_v4.grouped_kv_v1 = grouped_kv_execute
            vdn_provider_v4._vdn_readonly_query_contract_v1 = True
            vdn_provider_v4._vdn_readonly_strided_value_v1 = True
            options[VDN_KEY_V4] = vdn_provider_v4
            if hasattr(previous, "attention_preprocess_v1"):
                options[VDN_PREPROCESS_KEY] = vdn_preprocess

        def original_block(call_args):
            block = model.blocks[self.index]
            if config.backend == "sol":
                from .streamed import attention as streamed_attention, ineligible_reason as stream_reason
                attn_forward = getattr(getattr(block, "attn", None), "forward", None)
                is_vdn = bool(getattr(attn_forward, "_vdn_forward", False))
                reason = (
                    stream_reason(block, call_args, state, previous, vdn=True)
                    if is_vdn else stream_reason(block, call_args, state, previous)
                )
                if reason is None and is_vdn:
                    projection_owner = block.attn.qkv_proj

                    def vdn_project(projection, h, heads, dim):
                        if projection is not projection_owner:
                            raise RuntimeError("VDN projection owner changed during Sol block execution")
                        result = vdn_project_qkv(projection, h, heads, dim, config.qkv_chunk_size)
                        state.streamed_vdn_projection_calls += 1
                        state.streamed_vdn_projection_rows += h.shape[0]
                        return result

                    options["sol_h3_vdn_qkv_projection_v1"] = vdn_project
                elif reason is None:
                    def streamed(h, rope_freqs=None, transformer_options=None):
                        result = streamed_attention(
                            block.attn, h, rope_freqs, transformer_options, config.qkv_chunk_size,
                        )
                        state.streamed_blocks += 1
                        state.streamed_q_rows += h.shape[0]
                        return result
                    call_args = {**call_args, "attention": streamed}
                else:
                    state.streamed_skips[reason] += 1
                    if reason == "projection_owner" and not state.rejected_projection:
                        from .streamed import projection_owner_types
                        state.rejected_projection = projection_owner_types(block.attn.qkv_proj)
            if config.exact:
                from .exact import execute_block, ineligible_reason
                reason = ineligible_reason(block, call_args)
                if reason is None and not state.native_verified and state.native_reason is None:
                    from .native_contract import verify_native
                    try:
                        verify_native()
                        state.native_verified = True
                    except RuntimeError as exc:
                        state.native_reason = str(exc)
                reason = reason or state.native_reason
                if reason is None:
                    result = execute_block(block, call_args, state.exact_verified)
                    state.exact_blocks += 1
                    return result
                state.fallbacks["exact:" + reason] += 1
            return extra["original_block"](call_args)

        result = (
            original_block(forwarded)
            if self.previous is None
            else self.previous(forwarded, {**extra, "original_block": original_block})
        )
        if config.backend == "sol" and len(routes) == route_start:
            attn_forward = getattr(getattr(model.blocks[self.index], "attn", None), "forward", None)
            if getattr(attn_forward, "_vdn_forward", False):
                api = _vdn_provider_api()
                if api is None:
                    record("vdn_provider_contract_missing", True)
                elif api < 2:
                    record("vdn_provider_v1_not_consumed", True)
                else:
                    record("vdn_provider_not_consumed", True)
            else:
                record("inherited_block_or_attention_owner", True)
        return result


def merge_config(old, new):
    if old.backend == new.backend == "sol":
        if replace(old, exact=new.exact) != new:
            raise ValueError("Conflicting SOL policies on one MODEL; branch before SOL to use different policies")
    policy = old if old.backend == "sol" else new
    return replace(policy, exact=old.exact or new.exact)


def _resolve_compiler(config):
    # Resolve before installing any wrappers. The selected kernel, grouped
    # producer and Spectrum history must all describe the same effective policy.
    if config.sol_version == "sol_attn2":
        from .cuda_toolkit import find_nvcc
        compiler = find_nvcc()
        if compiler is None:
            log.warning("Sol-H3: Sol-Attn2 requested but nvcc was not found. Using original SOL "
                        "with tau=%s. Set CUDA_HOME to the CUDA toolkit root and restart ComfyUI.", config.tau)
            return replace(config, sol_version="sol", beta=1.35)
        log.info("Sol-H3 Sol-Attn2 compiler=%s", compiler)
    return config


def install(model, config):
    from comfy.ldm.minimax.model import MiniMaxH3Model
    from comfy.patcher_extension import WrappersMP

    config = _resolve_compiler(config)
    inner = model.get_model_object("diffusion_model")
    if not isinstance(inner, MiniMaxH3Model) or not len(inner.blocks):
        raise RuntimeError("Sol-H3 requires a native ComfyUI MiniMaxH3 MODEL")
    options = model.model_options.get("transformer_options", {})
    reapplied = KEY in options
    if reapplied:
        saved = options[KEY]
        legacy = "sol_version" not in saved and "beta" not in saved
        old = Config(**{name: saved[name] for name in Config.__dataclass_fields__
                        if not legacy or name not in ("sol_version", "beta")})
        config = merge_config(old, config)
    cloned = model.clone()
    to = cloned.model_options["transformer_options"]
    to[KEY] = config.metadata()
    if config.backend == "sol":
        to[HISTORY_KEY] = {**to.get(HISTORY_KEY, {}), "sol_h3": HistoryPolicy(config)}
        weighted_measure.register(to, refresh_owned=True)
    for kind, wrapper in (
        (WrappersMP.OUTER_SAMPLE, SamplingWrapper(config)),
        (WrappersMP.DIFFUSION_MODEL, DiffusionWrapper(config)),
    ):
        if reapplied:
            cloned.remove_wrappers_with_key(kind, KEY)
        cloned.add_wrapper_with_key(kind, KEY, wrapper)
    if not reapplied:
        replacements = options.get("patches_replace", {}).get("dit", {})
        for i in range(len(inner.blocks)):
            previous = replacements.get(("double_block", i))
            cloned.set_model_patch_replace(BlockPatch(i, config, previous), "dit", "double_block", i)
    if config.backend == "sol":
        vdn_patches = sum(
            bool(getattr(cloned.object_patches.get(f"diffusion_model.blocks.{i}.attn.forward"), "_vdn_forward", False))
            for i in range(len(inner.blocks))
        )
        if vdn_patches:
            api = _vdn_provider_api()
            log.info(
                "Sol-H3 detected VDN object patches=%d; softmax-provider module API=%s",
                vdn_patches, api if api is not None else "missing",
            )
    log.info("Sol-H3 active: %s; AdaLN precompute=%s", config.metadata(), adaln_status(inner))
    return cloned
