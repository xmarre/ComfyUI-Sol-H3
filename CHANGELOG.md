# Changelog

## v0.1.13

- Calibrate mapped VDN thresholds against existing reference rows at first use. Keep bounded projections active with Flow lifecycle adapter counters.

- Enforce a configurable minimum non-prefix block density inside the SM120a FP4 kernel. Support read-only packed V and bounded Core LoKr projections in grouped VDN.

- Compare sampled sparse and all-selected FP4 outputs against the same dense rows. Report the first unsupported QKV projection owner.

- Support bounded VDN QKV projection under plain Core linear LoRA bypass chains on the Sol-Attn2 path.

- Add opt-in SM120a Sol-Attn2 for BF16 MiniMax-H3 with beta thresholding, streamed packed K/V reuse, grouped VDN neighbor routing and separate backend telemetry. Weighted and partitioned calls retain their existing implementations.

## v0.1.12 — 2026-11-12

- PR #44: add an opt-in experimental native Krea 2 Sol-Attn MODEL patch. FP16 routes through ComfyUI Kitchen without BF16 conversion; BF16 retains Sana CuTe. Preserve text-prefix protection, inherited dense owner, reference-image fallback and backend-scoped safety gates.
- Add FP16 token routing (default 256), a bounded all-selected numerical pilot, per-run receipts and compatible saved-widget migration. Document optional aligned Spectrum startup without changing conservative defaults.
- Hosted CPU contracts, Windows provenance and real ComfyUI CPU interop passed. Owner-reported Blackwell FP16 runtime evidence confirms 416 actual sparse attention calls in a two-stage run; matched-seed image quality, isolated speedup, BF16 quality and peak-VRAM gains are not established. The Krea 2 path is experimental, not a performance guarantee.

## v0.1.11 — 2026-10-17

- Sol #41: fuse grouped VDN K/V summary preparation, preserve full learned-linear VDN work and bound attention activation lifetimes. Maintain support for Flow's selected-provider forwarding contract from Flow #107.
- Document SM120 6/6 grouped-producer component parity and approximately 24% isolated producer acceleration; full sampling comparison remains non-equivalent against Core MSA/BSA readout suppression.
- Release Comfy Registry publication only after a validated GitHub release, rather than immediately on the version-bump push. Keyless is excluded.


## v0.1.10 — 2026-10-08

- Spectrum backend history recognizes Flow's domain-uniform target-band block
  replacement (two uniform-grid hidden streams per block) and advertises
  `PARTITIONED_DOMAIN_STREAM_API = 1`. Inconsistent stream metadata leaves the
  replacement opaque.
- Dense partitioned requests may weight the packed non-video sink with a
  key-measure range starting at row 0 (`PARTITIONED_SINK_MEASURE_API = 1`).
  Partial sink overlap and sink-covering sparse requests remain rejected.

## v0.1.9 — 2026-10-06

- Partitioned Spectrum history recognizes Flow replacement closures whose native
  (pre-partition) sequence is the uniform target grid, declared by
  `native_carrier_grid="target"` and matching `native_carrier_rows_per_frame` in
  the Flow contract. The partition itself remains `[target-grid head |
  source-grid tail]`. Without this, the history policy stays opaque and Spectrum
  executes every such step as an actual call. Contracts without the field keep
  the reduced-grid carrier checks, and inconsistent declarations fail closed.
  `sol_h3.partitioned_history.PARTITIONED_NATIVE_CARRIER_GRIDS` lists the
  recognized carriers.

## v0.1.8 — 2026-10-05

- Preserves source-validation ownership when composed with an earlier runtime-diagnostic PR overlay. CI checks both sequential merge preflight and declared-base delta application, then exercises the composed runtime.
- Shares packaged-source verification within each partitioned sampling request instead of scanning the source tree on every attention invocation. New requests and changed source identities require a fresh successful check; standalone checks remain uncached.
- Reports partitioned source-verification calls, wall time and verified status separately from kernel arithmetic gates. Kernel arithmetic, bias, dispatch, completion and forecasting identities remain unchanged.
- Recognizes Flow's canonical equal-grid exact-prefix control in Spectrum backend history, with geometry, zero-measure, semantic-digest and inherited-owner validation.
- Keeps stale or malformed contracts opaque and preserves request-owned attention completion receipts, dense warmup and numerical-backend transitions.
- Restores compatible forecast eligibility; the coordinated target-grid profile has reported audiovisual acceptance. No general speedup is claimed.
- Omits the attention-mask allocation for validated unit prefix measure while retaining prefix and completion metadata. Dense partitioned attention can then use PyTorch's unmasked CUDA kernels; nonzero measures retain their additive bias.
- Reports validated `partitioned_unit_measure_calls` in sampling receipts. CPU dense-oracle equivalence does not establish identical GPU rounding, speed or generated output.

## v0.1.7 — 2026-10-03

- Adds Linux/WSL2 SM121 / GB10 support through the existing packaged `cute_sm120` CuTe backend.
- Maps compute capability `(12, 1)` to `cute_sm120` without spoofing `torch.cuda.get_device_capability()`.
- Opens the SOL loader, runtime and partitioned capability gates for SM121 and uses rectangular K/V sizing on both SM120 and SM121.
- Preserves the pinned Sana vendoring and fail-closed source-provenance contract by packaging the SM121 mapping as a reviewed patch and updating the manifest identities.
- Includes real-GB10 execution evidence from PR #38 plus green hosted dispatch/provenance/interoperability CI.
- Does not include the still-open #35 diagnostic or #37 continuation-performance overlay; those remain separate maintainer overlays.

## v0.1.6 — 2026-09-22

- Completes the production Sol-H3 side of the heterogeneous exact-prefix progressive stack.
- Preserves provider-v4 mapped physical query positions and VDN restricted-domain ownership through the real SM120 CuTe path.
- Keeps VDN's learned gate/projection/complement and restricted K/V domain unchanged; no square-Q expansion or full-K/V reconstruction is introduced.
- Preserves fail-closed backend-history semantics for Spectrum and does not add an H3 transformer NFE.
- Coordinates the release with VDN-H3-Plus v1.5.6, Flow v0.3.6 and H3 Continuum v3.4.4.
- Excludes Keyless and historical diagnostic/A-B PR families from the production merge.

## v0.1.4 — 2026-09-09

Coordinated companion release for Flow v0.3.3's Mixed-Grid Continuum framing-seam fix.

### Added

- Adds Flow's independent `h3_flow_mixed_grid_attention_measure_v1` consumer for validated API-2 Mixed-Grid sequences.
- Preserves every Q row, all non-video K/V and every generated source-grid suffix K/V row while stratifying only the denser protected-prefix K/V to the source-grid spatial measure.
- Uses native MiniMax-H3 area-normalized `_frame_grid` coordinates for the deterministic protected-prefix representative map.
- Adds production telemetry for measure calls and K/V row accounting.
- Adds regression coverage for native-coordinate mapping, malformed-contract fail-closed behavior, preprocessing order, full-Q preservation and exact suffix/non-video K/V preservation.

### Spectrum history

- Adds the audited `sol_external_mixed_measure` receipt route without broadening acceptance of unknown routes.
- Includes Flow's `attention_measure` boolean in the replacement/history identity so measure-on/off executions cannot silently share incompatible forecast history.
- Matched `00324` validation restored `18 logical / 13 actual / 5 forecast` while the real SM120 measure path remained active.

### Decoded-media result

- The previous whole-frame shrink/top-edge reveal at the Mixed-Grid exact-prefix join is absent in matched decoded-media validation.
- The same seam remains clean in the separate `dense_evaluations=1` quality follow-up.
- v0.1.4 does not change the v0.1.3 warmup policy: `dense_evaluations=1` remains the conservative default and `0` remains the explicit maximum-speed mode.

## v0.1.3 — 2026-09-09

Restores the conservative one-evaluation dense SOL warmup after a controlled same-seed video comparison exposed a startup trajectory discontinuity when SOL approximation was enabled from the first sigma-1.0 evaluation.

### Changed

- `Sol-H3 SOL Attention (Experimental)` defaults `dense_evaluations` back to `1`.
- Programmatic `Config(backend="sol")` uses the same `dense_evaluations=1` default.
- `dense_evaluations=0` remains supported as an explicit maximum-speed mode. With Spectrum it can avoid one actual transformer NFE by eliminating the initial `dense -> sol` history boundary.
- `dense_layers=2` remains unchanged.
- Existing saved workflows keep their serialized value; workflows created or saved under v0.1.2 can therefore remain at `0` until changed explicitly.

### Quality evidence

A subsequent controlled same-seed comparison established a concrete failure mode for the SOL-first policy. With `dense_evaluations=0`, the opening motion showed an abrupt pose/orientation change with heavy early smearing before settling into the opposite heading. With `dense_evaluations=1`, the corresponding opening motion remained a continuous turn.

This is evidence that SOL from the first denoiser evaluation **can** destabilize the initial trajectory. It does not establish the frequency of the artifact across seeds, prompts, references, resolutions or model variants. The default is restored to `1` on quality-risk grounds.

### Spectrum / performance boundary

The v0.1.2 scheduling analysis remains valid: `dense_evaluations=1` creates a real `dense -> sol` numerical-backend transition, and Spectrum correctly invalidates incompatible forecasting history across it. The first would-be forecast can therefore become an additional actual transformer NFE to establish a SOL-side anchor.

The previous controlled hot evidence remains the measured speed trade-off:

| Run | SOL | `dense_evaluations` | Logical | Actual | Forecast | H3 sampler | End-to-end |
|---|---|---:|---:|---:|---:|---:|---:|
| `metrics_00321` | on | 1 | 40 | 26 | 14 | 353.36 s | 400.94 s |
| `metrics_00322` | off | — | 40 | 25 | 15 | 374.84 s | 420.81 s |
| `metrics_00323` | on | **0** | **40** | **25** | **15** | **332.56 s** | **380.57 s** |

Do not weaken Spectrum's history/receipt invariant to recover that NFE while retaining a dense-to-SOL transition. The extra actual evaluation is the correct consequence of crossing numerical attention backends mid-trajectory.

See `docs/DENSE_EVALUATIONS.md` for the current default, migration behavior, speed/quality trade-off and telemetry guidance.

## v0.1.2 — 2026-09-09

Changes the default SOL trajectory policy from one full dense denoiser evaluation to SOL from the first real denoiser evaluation.

### Changed

- `Sol-H3 SOL Attention (Experimental)` now defaults `dense_evaluations` to `0` instead of `1`.
- Programmatic `Config(backend="sol")` uses the same `dense_evaluations=0` default.
- `dense_layers=2` is unchanged; the first two H3 blocks remain dense inside each otherwise-SOL denoiser evaluation.
- Existing saved workflows keep their serialized `dense_evaluations` value. Users can set `dense_evaluations=1` explicitly to retain the previous conservative trajectory warmup.
- Spectrum backend-history safety is unchanged. Real numerical-route changes still invalidate incompatible history; the new default simply avoids creating the initial `dense -> sol` transition.

### Controlled evidence

Same-seed, same-reference, same-resolution, same-prompt, same-sampler, same-workflow hot runs with VDN disabled:

| Run | SOL | `dense_evaluations` | Logical | Actual | Forecast | H3 sampler | End-to-end |
|---|---|---:|---:|---:|---:|---:|---:|
| `metrics_00321` | on | 1 | 40 | 26 | 14 | 353.36 s | 400.94 s |
| `metrics_00322` | off | — | 40 | 25 | 15 | 374.84 s | 420.81 s |
| `metrics_00323` | on | **0** | **40** | **25** | **15** | **332.56 s** | **380.57 s** |

`metrics_00323` restores exact 25A/15F topology parity with the no-SOL control and reports backend history in `phase=sol` from the first call with `numerical_backend_transitions=0`. In this controlled hot pair, SOL is 42.28 s (11.3%) faster in H3 sampler wall time and 40.24 s (9.6%) faster end-to-end. These are deployment-specific measurements, not universal SOL percentages.

The `dense_evaluations=0` output is visibly different from the `dense_evaluations=1` same-seed video, as expected for approximate attention affecting the trajectory from sigma 1.0, but manual inspection did not establish either as better or worse. This is not statistical perceptual-equivalence evidence.

See `docs/DENSE_EVALUATIONS.md` for the scheduling rationale, timing interpretation, migration behavior, and the distinction between `dense_evaluations` and `dense_layers`.

## v0.1.1 — 2026-09-09

Patch release correcting native-Windows installation/provenance behavior and defining the supported fallback boundary for custom kernels.

### Fixed

- Uses canonical POSIX manifest keys when verifying the vendored Sana source tree, fixing the Windows `Packaged Sana source file set mismatch` caused by `Path` backslash rendering.
- Pins vendored source files to LF checkout and accepts only Git-style CRLF-to-LF normalization in addition to exact packaged bytes; arbitrary tampering still fails closed.
- Adds Windows provenance CI for path semantics, CRLF normalization and tamper rejection.
- Scopes the CuTe/Triton runtime toolchain dependencies to Linux, matching the supported/validated custom-kernel platforms.
- Reports the Linux/WSL2 requirement explicitly when native Windows cannot provide the required `cute_sm120` backend.
- Fails Exact Runtime closed on native Windows before importing/executing the Triton affine kernel and delegates to the untouched native H3 block (`exact:native_windows_unvalidated`).
- Adds `docs/WINDOWS.md` with standalone native-Windows support, fallback and troubleshooting guidance.

### Platform boundary

The real SOL `cute_sm120` kernel requires Linux/WSL2 because NVIDIA's current CUTLASS CuTe DSL does not support native Windows. On native Windows, SOL delegates to inherited dense attention and Exact Runtime delegates to native H3, so no Sol-H3 custom kernel executes there.

The Linux/WSL SM120 production kernel contract and previously validated rectangular/VDN/Flow/Spectrum behavior are unchanged.

## v0.1.0 — 2026-09-09

Initial production-validated release of ComfyUI-Sol-H3.

### Highlights

- Packages Sana Sol-Attn from pinned `xmarre/Sana` revision `2936c47637380842aaa4a4488fac5006cc542b70` and executes the real CuTe `cute_sm120` backend on SM120.
- Adds rectangular attention support with independent Q and K/V lengths: `Q [B,Tq,H,128]`, `K/V [B,Tkv,H,128]`.
- Adds exact MiniMax-H3 affine/runtime optimization.
- Adds composable attention ownership/fallback semantics instead of blanket incompatibility gates.
- Integrates with VDN provider API v3, Spectrum numerical-backend history, Untwist preprocessing, Diff-Aid and Flow's explicit mixed-grid API-2 contract.
- Preserves VDN's restricted K/V domain, learned softmax gate, linear complement, output projection and global/anchor ownership.
- Adds real-SM120 arithmetic calibration and fail-closed routing/history behavior.
- Adds zero-copy BTHD input handling for suitable innermost-contiguous strided layouts.

### Production routing results

Final validated Spectrum schedule:

```text
sampler_logical_calls       18
transformer_actual_nfe      14
spectrum_forecast_calls      4

low:    8 actual / 2 forecast
high:   4 actual / 2 forecast
probe:  2 actual / 0 forecast
```

The SOL-bypassed control is `13 actual + 5 forecast`; the extra SOL actual is the intentional first low-stage `dense -> sol` backend transition.

Representative native VDN API-v3 stages:

| Stage | Rectangular SOL calls | Requested Q rows | Kernel Q rows | Square expansion |
|---|---:|---:|---:|---:|
| Native low | 1,584 | 3,744,000 | 3,744,000 | 0 |
| Native high | 1,056 | 4,972,800 | 4,972,800 | 0 |
| Later native high | 1,248 | 5,967,360 | 5,967,360 | 0 |

Representative Flow mixed-grid route:

```text
external_mixed_sol_calls           144
external_mixed_q_rows         6,270,480
external_mixed_kernel_q_rows  6,270,480
compatibility_fallbacks              {}
```

The historical VDN v2 square compatibility bridge expanded Q kernel work by roughly `4.4x–5.4x` in affected stages. API v3 removes that expansion.

### Zero-copy BTHD result

Exact mixed production layout:

```text
shape      [1, 43545, 56, 128]
Q/V stride [7168, 21504, 128, 1]
K stride   [7168,  7168, 128, 1]
```

Seven-run isolated real-SM120 medians:

| Path | CUDA median | Host-wall median |
|---|---:|---:|
| strided zero-copy | **46.768 ms** | **42.338 ms** |
| pre-contiguous kernel | 46.941 ms | 42.376 ms |
| old copy + kernel | 47.727 ms | 43.136 ms |

The strided kernel is effectively parity with pre-contiguous execution while removing the old materialization cost. The old bridge materialized `1,248,522,240` bytes per representative mixed call; across 144 calls the zero-copy path avoids about **167.44 GiB** of redundant Q/V materialization and approximately **0.11 s** of direct copy overhead.

This is intentionally a micro-optimization claim, not an end-to-end speedup claim.

### Timing evidence

Historical Exact-only matched A/B:

| Exact Runtime | Sampler | End-to-end | Peak VRAM |
|---|---:|---:|---:|
| off | 263.56 s | 312.57 s | 17.18 GB |
| on | **247.30 s** | **298.69 s** | 17.18 GB |

A same-process hot SOL run with the final 14/4 schedule measured `274.87 s` end-to-end / `229.13 s` sampler. The SOL-bypassed control measured `287.51 s` / `240.55 s` with a different 13/5 schedule. Because routing/content/cache state and NFE count are not a controlled A/B, v0.1.0 does **not** claim a large whole-workflow SOL percentage from those numbers.

### Validation

Validated on NVIDIA RTX PRO 6000 Blackwell Workstation Edition (SM120), PyTorch `2.10.0+cu130`, CUDA 13.0.

CPU/native CI covers package/source provenance, real Comfy ModelPatcher integration, KJ behavior, Spectrum history/receipts, VDN #8 -> #11 composition, provider API v3/lazy v2 fallback, Diff-Aid wrapper orders, Flow marked-layout and mixed-grid history, mixed -> native resumption, direct benchmark invocation and zero-copy layout contracts.

### Companion pins

```text
Spectrum #104  9c682c07f4c5ea9de601cda234755a1561b59f59
Untwist #9     cf428e204f42354ce9a9582dd956906f75a52974
VDN #8         b6f0755c4172ec5c17386c56998f454e78b2a2d4
VDN #11        5b63dc670229d419a6350b64f7ceda609dbc8194
Flow v0.3.2    fe0ef8752b92081b5a85bc9b39ad8e2a7037d591
Diff-Aid       ba9d9efbcf7e64c755e068cb76547d8cc85481eb
Sana           2936c47637380842aaa4a4488fac5006cc542b70
```

VDN #11 remains tied to the still-unreleased VDN #8 overlay and is therefore documented as a pinned companion rather than a mainline VDN release.

### Known boundaries

- Production GPU validation is Linux/WSL SM120. Native Windows kernel execution is not yet validated.
- Arbitrary mixed/external layouts are not inferred; only the explicit validated Flow API-2 contract can use the mixed SOL route.
- Unknown replacement/history topology fails closed to actual/inherited attention rather than being broadly allowlisted.
- Sparse routing success is not itself a decoded-media quality or end-to-end speed claim.
- Optional SageAttention remains an inherited dense provider and is not bundled by Sol-H3.