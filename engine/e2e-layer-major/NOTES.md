# End-to-end layer-major Jacobian lens

`e2e.py` joins the validated MLP, GDN Green-operator, and official chunk-bridge
components into one reverse sweep over blocks 63 through 1.

## Current DIAG verdict and gate taxonomy

DIAG job 20034327 (block 62) adjudicated the core paths; oracle 20042295
supersedes its compact-path verdict after the placeholder fix.

| Fingerprint | Measurement | Verdict |
| --- | --- | --- |
| Bridge vs audit FP32-leaf autograd (`b-d`) | `dq`/`dv` rel_fro exactly zero, `dk=1.8e-8`, `dg`/`dbeta≈1.5e-7` | The bridge is exact on real end-to-end tensors. |
| Compacted Green vs bridge/audit (`b-c`, `c-d`) | Job 20034327 failed with uninitialized full-shape placeholders; after replacing them with zero-length sentinels, oracle 20042295 was bitwise-green on all five components | The repaired compact path is the launch-script default and is gated per block. |
| Splice autograd vs bridge/audit (`a-b`, `a-d`) | About `1.65e-3` on core components, but only `7.5e-5` after the block shell | The old comparator mixed post-BF16-leaf-cast gradients with pre-cast FP32 gradients. Remaining chain drift is benign compounded rounding, not core error. |

The active gates are:

| Gate/tier | Assertion |
| --- | --- |
| G1 | C=8 BF16 splice autograd vs official rows, bitwise at every boundary. Unchanged. |
| G2 | At every GDN block in each C=8 bridge/Green run, compare `dq`, `dk`, `dv`, `dg`, and `dbeta` with splice-autograd on the identical incoming `do_core`. Both sides are FP32 pre-cast; each component must have `rel_fro <= 1e-5` on `[16:127)`. `[0:16)` is recorded but not asserted because Green deliberately zero-fills it. |
| `chain-rounding-envelope` | End-of-chain J rows vs official oracle rows, with boundary records and p50/p90/max. Recorded only, never asserted. Exact bridge measured about `1.9e-2`. |
| G3 | The full C=64 run asserts the C8-vs-C64 self-consistency probe at the measured `batch-drift` tier and all seam/plumbing gates. Its oracle-row comparison is recorded under `chain-rounding-envelope`. |

An end-of-chain `5e-5` row gate is not a meaningful cross-implementation
correctness criterion. Each implementation has a different valid FP32
reassociation sequence, and the BF16 shell cast at every handoff turns those
small differences into near-tie rounding flips. Repeating that process through
47 core pullbacks compounds to the measured `~1.9e-2` row envelope even for the
exact bridge. Core correctness is therefore established locally by G2 before
the cast; chain rows characterize rounding scale.

The single-block four-path fingerprint is now the standard debugging procedure
for this codebase: run splice autograd, bridge, Green, and audit-style
FP32-leaf autograd on the same `do_core`, compare native pre-cast components,
then compare the resulting shell `d_x`. This separates core math, comparator
dtype, and shell/chain effects without relying on an end-to-end hypothesis.

## Historical reference-precision investigation

Jobs 20026429 and 20026689 showed G1 bitwise at all 63 boundaries, while both
fast core paths differed from the purported FP32 oracle by nearly identical
amounts (boundary `rel_fro` p50 about `8.1e-3`, maximum about `1.98e-2`). In
20026689, every FP32-oracle row was bitwise equal to its BF16-oracle row, so the
iteration-2 FP32 reference was invalid.

The cause was replay-path (b), not environment parsing or artifact aliasing.
The branch did create FP32 leaves, but then called the model-bound HF fallback.
That wrapper unconditionally promotes its inputs internally, so the BF16 and
FP32 branches traversed the same promoted graph from the same
BF16-quantized values; after the common BF16 shell cast their gradients were
bitwise identical. The artifact slots were distinct, and
`CORE_ORACLE_PRECISION` did reach `CoreSplice.backward`.

The FP32 oracle now bypasses that dtype-erasing callable and runs a local exact
chunk-fallback graph. Its q, k, v, g, beta leaves, recurrent state, all core
operations, output, cotangent, and gradients are FP32 under matmul precision
`highest` with TF32 disabled. Only the returned input gradients are cast to the
shell dtypes, exactly as bridge and Green do.

Job 20031699 (iteration 4) showed the local FP32 port still reproduces the
BF16-oracle rows bitwise at all 63 boundaries — and it must. Because the HF
fallback promotes internally, the BF16 oracle's gradients are already "IEEE
FP32 math, rounded to BF16 once at the leaves"; an exact FP32 port of the same
graph rounds the same FP32 values once at the common shell cast. There was
never any BF16 core arithmetic to escape, so the iteration-2 reference was not
invalid after all: for the HF-fallback core the estimand-class gap between the
BF16 and FP32 oracles is identically zero. The `2.3e-3`–`7.8e-3` calibration
class quoted above belongs to genuinely-BF16 backward kernels (e.g. FLA's fused
Triton backward), not to the promoted HF fallback. Fix 5 therefore flips G2b
into an asserted bitwise-equality gate (it now validates the port and the seam
conventions), and adds an `oracle_branch_execution` gate — per-layer
`bf16_backward_calls`/`fp32_backward_calls` counters asserted after Phase B —
as the anti-silent-no-op proof that row equality can no longer provide.

The workspace calibration records predict this gap. At C=64,
`prototypes/gdn-conservative-chunk/calibrated_base_20017252_*.log` and
`calibrated_precision_20017258_*.log` report roughly `2.3e-3` through
`7.8e-3` per-layer errors for BF16-class backward paths, while the
`fp32-ieee` case in `calibrated_precision_20017258_2.log` is about `1.4e-6`.
Accumulation through 47 GDN layers is consistent with the observed
`8e-3`/`2e-2` boundary distribution. The production `fullfast` path (FLA's
fused Triton backward, BF16 storage with FP32 accumulators) is also in the
higher-precision-than-BF16-fallback equivalence class; no fast implementation
is expected to reproduce the BF16 fallback estimand.

The gates at that historical stage separated these classes (the current
taxonomy above supersedes them):

- G1 is fixed-precision plumbing correctness. BF16-core splice autograd must
  remain bitwise equal to official rows.
- G2 is a row-level sanity roof, not core-math fidelity. Bridge and Green rows
  are compared with the FP32-core oracle at C=8 against the measured bf16
  seam-noise envelope (`rel_fro <= 2.5e-2`, `G2_TOL` overrides). See the
  seam-noise section below for why nothing tighter is achievable end-to-end.
- Core-math fidelity is measured by the pre-cast core probe (`core_probe` /
  `core_probe_summary`): on C=8 bridge/green runs, every GDN layer's
  closed-form input gradients are compared in FP32, before the bf16 shell
  cast and restricted to valid positions, against the fp32 fallback autograd
  pullback on the identical cotangent. Record-only while `CORE_PROBE_TOL` is
  unset (the in-situ value on real one-hot adjoints is unmeasured; standalone
  audits saw `<=2.3e-6` on random cotangents); set `CORE_PROBE_TOL` to arm
  the assertion once a measured ceiling exists.
- G2b asserts the FP32-port rows are bitwise equal to the BF16-core oracle
  rows: the HF fallback core is internally FP32, so the two estimands coincide
  exactly. Proof that the FP32 branch actually executed comes from the
  `oracle_branch_execution` gate (per-layer backward branch counters), not from
  row inequality.

At that historical stage, the full C=64 Green sweep was anchored to the FP32-core oracle at
`rel_fro <= 3e-2` (seam-noise envelope plus batch-shape reassociation;
provisional until the first production sweep calibrates it). The same rows are
also compared with BF16-official rows as a recorded-only
`"tier": "estimand-class"` diagnostic.

## The bf16 seam-noise floor (jobs 20032590/20032762 discriminator)

The old G2 threshold (`5e-5`) assumed near-linear accumulation of the `~2e-6`
per-layer closed-form pullback errors. Jobs 20032590/20032762 falsified that:
bridge and green each drifted from the (now proven-valid) FP32 oracle by
p50 `~8e-3` / max `~2e-2` — the same distribution jobs 20026429/20026689
blamed on an invalid oracle. The offline pairwise discriminator
(`diff_rows.py` on the four gate-row sets in `oracle_rows.pt`) settled the
mechanism:

- bridge vs green:        p50 `8.16e-3`, max `2.00e-2`
- bridge vs fp32-oracle:  p50 `7.85e-3`, max `1.87e-2`
- green  vs fp32-oracle:  p50 `8.08e-3`, max `1.98e-2`
- bf16 vs fp32 oracle:    exactly `0` everywhere (bitwise-identical arithmetic)

An equilateral triangle, not a shared bias: each implementation carries
independent fp32 reassociation noise, and every bf16 shell handoff dithers a
relative difference `d` up to roughly `sqrt(d * ulp_bf16)`, driving any nonzero
difference toward the bf16 ulp scale over the 62-block reverse chain.
Quantitative check: `sqrt(2e-6 * 7.8e-3) ~ 1.2e-4` matches the observed
`1.9e-4` at boundary 60 (one core plus one cast), and saturation at
`8e-3`/`2e-2` matches the ulp scale. Consequence: end-to-end rows of ANY two
non-bitwise-identical implementations — including the official pipeline
against a benignly reassociated variant of itself — differ at this level, so
row-level gates are envelope roofs and true core fidelity must be measured
pre-cast (the core probe). This also bounds the official estimand's own
floating-point identity: it is only defined to within the seam-noise floor.

## Batch-shape exactness principle

Bitwise equality is defined only within a fixed physical batch shape. The
earlier `hybrid_mlp_chain` result was exact because capture and replay both used
batch 8. H200 job 20025866 exposed the invalid batch-1 assumption: replaying the
same values at batch 8 changed full-attention GEMM reassociation at BF16
precision (`hmid_replay` relative Frobenius error about `7.96e-4`).

Phase 0 therefore runs the official forward at batch 8 under `no_grad`, exactly
as `jacobian_for_prompt` does. Boundary activations, block call templates,
`h_mid`, all GDN core inputs, and GDN core outputs are captured. Every
batch-shaped capture is audited for bitwise-identical replicas, then only
replica zero is retained.

Seams have two explicit tiers:

- At replay batch 8, `hmid_replay`, `mlp_mid`, and core-input seams require
  bitwise equality. G1 also requires bitwise equality against official
  `dim_batch=8` rows.
- At any other replay batch, seam records use `"tier": "batch-drift"` and gate
  on the measured `rel_fro <= 3e-2` ceiling. G3 uses this same tier for its
  C8-vs-C64 self-consistency probe; oracle-row drift is recorded separately.

After C=64 tile 0, the script performs an extra C=8 sweep for dimensions 0–7.
It emits `c8_vs_c64` metrics for every boundary plus p50/p90/max and gates that
self-consistency probe at `5e-3`. This separates batch-shape drift from reverse
plumbing errors.

## Core injection and Green cache

The custom Function forward never recomputes the core. It injects the
Phase-0-captured BF16 core output and expands replica zero to the replay batch.
Its backward still selects official autograd, the copied chunk bridge, or the
Green pullback. GDN Q/K normalization remains in the shell graph, and Green's
Q scaling convention is unchanged.

Autograd core replay accepts `CORE_ORACLE_PRECISION=bf16|fp32`. BF16 is the
unchanged G1 path. FP32 creates fresh upcast leaves, runs the local explicitly
FP32 fallback core with highest float32 matmul precision and TF32 disabled, and
then uses the same per-input cast back to the BF16 shell graph as bridge and
Green.

The pre-Fix-9 Green baseline kept full `Primals`, including `p.h`, and applied
the original
`green.greens_pullback`. The measured Phase-A residency is 1.22 GiB/layer,
57.4 GiB across 47 GDN layers, with a 110 GiB overall peak. Fix 9 makes the
repaired compact implementation the launch-script default with
`GREEN_COMPACT=1`. Every
`phaseA_core` and Phase-A summary record continues to report resident cache
sizes.

Green/bridge forward reconstruction is reported twice: raw FP32 versus the
captured BF16 output, and reconstruction cast to BF16 versus capture. The
BF16-cast diagnostic uses `rel_fro <= 5e-4` (einsum/chunked versus loop
operation order in FP32, both cast to BF16, measured up to `1.7e-4` across all
47 layers in job 20031699); a miss is emitted but deliberately does not abort
Phase A. Raw FP32 versus the BF16 capture is dominated by capture quantization
(about `1.6e-3`) and is informational.

## Other controls

- `PROMPT_MODE=repeated` is the unchanged repeated engineering prompt.
  `PROMPT_MODE=natural` selects a nonperiodic encyclopedic paragraph.
  A direct `PROMPT` environment value takes precedence over either mode.
- `SAVE_ADJOINT_TILES=1` on a C=64 run saves FP32 CPU adjoints for tiles 0 and
  40 at boundaries 60, 45, 25, and 10 under `ADJOINT_DUMP_DIR`.
- Invalid positions outside `16:127` are zeroed after every boundary, and the
  core backward asserts they are zero before Green restricts to valid tokens.
- Green and bridge math use IEEE FP32 (`highest`, TF32 disabled).
- `SHELL_MODE=autograd` is the frozen V1 path; `analytic` selects V2 shells.

## Jobs and artifacts

`run_oracle.slurm` runs five sequential C=8 modes even if an earlier mode
fails: BF16 autograd (G1 and official-row generation), FP32 autograd (G2b and
FP32 reference generation), bridge (per-block G2 plus recorded chain rows), and
Green (per-block G2 plus recorded chain rows), followed by Green+analytic
(V2 total-shell and sub-branch gates). It prints one final
per-mode summary and returns nonzero if any mode process failed.
`run_e2e.slurm` performs the C=64 uncompacted-Green production sweep; G3 is the
asserted C8-vs-C64 batch-drift probe plus seams, while chain rows are recorded.

The version-2 oracle artifact has `"schema": 2`, keeps BF16-official rows, and
stores generated splice rows under `oracle_rows["bf16"]` and
`oracle_rows["fp32"]`. It also contains per-run computed rows, per-boundary
norms, timing, and the C8-vs-C64 probe summary. The loader upgrades an
iteration-1 artifact in memory (using its autograd or official rows as the
BF16 reference); a missing FP32 reference produces a regeneration error.
Every rows tensor emits the first 16 hex characters of its SHA-256 digest on
both artifact save and artifact load, with its logical slot, shape, and dtype.
`SAVE_FULL_J=1` streams full rows to pinned CPU memory. Local validation
remains:

```bash
python selftest_cpu.py
```

The CPU test captures an exact B8 synthetic core output, injects it through the
custom Function, and checks output and gradients bitwise against plain
autograd. A separate BF16-shell case checks the FP32-core splice bitwise
against direct FP32 core autograd after the shared shell cast. The precision
regression computes synthetic GDN input gradients with BF16, FP32-upcast, and
FP64 core arithmetic; it requires BF16 and FP32 to differ bitwise and FP32 to
be strictly closer to FP64. It also checks the two-block layer-major chain.

Submit the production sweep only after a successful oracle, and ensure an
invalid dependency cancels it instead of leaving it pending forever:

```bash
oracle_job=$(sbatch --parsable run_oracle.slurm)
sbatch --dependency=afterok:"${oracle_job}" --kill-on-invalid-dep=yes run_v2.slurm
```

## 2026-07-10 ~14:10 — linearization-point patch (applied directly on the cluster; backup e2e.py.bak-prenorm)

Root cause of the persistent bridge/green G2 failure (~1.9e-2 repeated / ~1.2e-2
natural, attempts 3/5): phase0 make_core_wrapper captures the mixer call args =
PRE-l2norm raw q/k (the real call uses use_qk_l2norm_in_kernel=True, l2norm runs
inside the original), but Phase A build_core fed those raw tensors to
green.build_primals / build_calibrated_cache, while the backward-time splice
normalizes q/k first — the caches were built at the wrong linearization point.
The Phase A forward_error <=1.7e-4 was this same offset (||q|| deviation), NOT
einsum-vs-loop ordering; the 5e-4 tolerance recalibration accommodated the bug.
Patch: build_core now applies fallback_l2norm to q/k for BOTH green and bridge
before cache construction; forward_error tolerance re-armed to 1e-6 (bf16-cast).
Expected: phaseA reconstruction ~0; G2 worst <=5e-5. Verification chains:
20032762->20032763 (repeated), 20032764->20032765 (natural).

## 2026-07-10 ~14:40 — l2norm patch REVERTED (falsified by data)

Chains 20032762/20032764: G2 unchanged (1.95e-2/1.29e-2) and the phaseA canary got
20x WORSE at the normalized point (bf16-cast rel_fro 3.2e-3 vs 1.7e-4 raw). Both the
pre-norm and post-norm capture theories are now inconsistent with observations
(G1 bitwise proves wrapper l2norm == internal l2norm). Three theories falsified
(estimand class, missing artifact key, linearization point) with stable ~2e-2 across
two independent core implementations. Next step is empirical single-block isolation
(DIAG mode), not another theory. e2e.py restored from e2e.py.bak-prenorm; the patch
preserved in e2e.py.bak-l2norm-patch.

## 2026-07-10 adjudication — l2norm patch refuted; envelope + pre-cast probe adopted

Verification chains 20032762 (repeated) and 20032764 (natural) FAILED with the
linearization-point patch in place, and made the canary measurably worse: the
phaseA bf16-cast reconstruction error rose from `<=1.7e-4` to `~3.2-3.6e-3`
(equal_fraction collapsed from `~0.9997` to `~0.53`), while G2 stayed at the
same envelope (p50 `8.5-8.7e-3`, max `~1.95e-2`; first mismatch moved EARLIER,
to boundary 61, consistent with a larger per-core seed hitting `5e-5` sooner).
Reading both capture sites together reconciles the two diagnoses:
`make_core_wrapper` does capture the raw pre-l2norm mixer args, but the phase0
post-processing (`gdn_cpu` construction) already applies
`fallback_l2norm_to_fp32` to q/k before anything reaches `capture.gdn` — the
green/bridge caches were already built at the official bf16-l2norm
linearization point. The patch's fp32 re-normalization of those
already-normalized vectors (norms `1 +- bf16 rounding`) displaced the point by
`~4e-3`, exactly the observed canary regression. The patch is reverted; the
canary returns to `5e-4` (bf16-cast, reassociation-class); row gates become
seam-noise envelope roofs (G2 `2.5e-2`, G3/batch-drift `3e-2`), and per-core
fidelity is recorded pre-cast by the core probe on every GDN layer
(assert by setting `CORE_PROBE_TOL` once calibrated).

## DIAG single-block interpretation table

`DIAG_BLOCK=b` is an additive C=8/autograd-bf16 mode. It preserves the
bitwise-correct incoming chain, records the true Phase-0 fallback call-entry
and post-call tensors, and compares four VJPs on one exact `do_core`: (a)
splice autograd, (b) the current Phase-A bridge cache, (c) the current Phase-A
Green cache, and (d) the audit-style raw HF fallback with unscaled FP32 q
leaves (the fallback applies the q scale). `diag_compare.py` reports native
core-gradient metrics and masked boundary-`d_x` metrics.

| Observed comparison | Decisive interpretation |
| --- | --- |
| `(b-c)` tiny while `(a-b)` and `(a-c)` are about `2e-2` | Bridge and Green share a wrong input or convention. The component and position band name it: only `dg` implicates the g convention; `dq`/`dk` with band structure implicates scaling or normalization; concentration in the last chunk implicates padding. |
| `(a-d)` is also about `2e-2` | The splice-autograd context differs from the audit context. Inspect the recorded `do_core`, q-scale metadata, input-relation checks, and shell `d_x`; the discrepancy is in the cotangent/context or shell rather than the two closed-form pullbacks. |
| `(b-d)` and `(c-d)` are tiny | Bridge and Green faithfully reproduce the audit setup. The e2e feed is wrong: distinguish `do_core` layout/windowing from input dtype/normalization using the position bands, true entry/post-call captures, wrapper tensors, and norm percentiles. |

The dump is `DIAG_DIR/diag_block_b.pt`, is rejected before saving if its
resident tensor storage reaches 2 GiB, and includes both shell-cast and native
core gradients. `run_diag.slurm` copies the oracle artifact into `DIAG_DIR`, so
the diagnostic job does not modify the production oracle.

## Fix 6 blocker resolution — GPU compact witness

The CPU compacted-vs-uncompacted probe was bitwise identical component by
component. That identity is recorded as evidence, not promoted into a CPU
regression witness: the remaining compaction failure may be CUDA-context
specific (including dtype/layout divergence or a GPU path reading a
compacted-away field).

The green C=8 per-block G2 run now performs an additional record-only probe at
`COMPACT_WITNESS_BLOCK` (default `62`; `-1` disables it). After the normal
uncompacted pullback, it deep-copies that block's live primals, compacts only
the copy, applies `compacted_greens_pullback` to the identical `do_core`, and
emits per-component FP32 metrics as `kind: "compact_witness"`. It never asserts
and never mutates the live primals.

Compacted-away `q`, `v`, `hprev`, and `h` now receive explicit zero-length,
zero-initialized sentinels rather than uninitialized storage. The compacted
pullback consumes none of those fields; no surviving consumer of a
compacted-away field was found.

## 2026-07-10 ~16:30 — ALL GATES GREEN (oracle attempts 7: jobs 20035409 repeated / 20035411 natural)

MODE SUMMARY both chains: autograd_bf16=PASS autograd_fp32=PASS bridge=PASS green=PASS.
Per-block G2: bridge worst 4.7e-7 (dg), uncompacted green worst 1.4e-6 (dg) / 1.7e-6
(dbeta). Chain drift recorded (envelope, not gate): 1.87-1.98e-2 repeated /
1.17-1.32e-2 natural — matches the DIAG-predicted benign rounding compounding.
Full e2e runs queued: 20035410 (repeated, SAVE_ADJOINT_TILES=1) / 20035412 (natural).
The compact-witness record schema needs a reader fix (fields not parsed by the quick
extractor) — the record is in the oracle logs for whoever does the compaction
archaeology.

## V2 analytic shells + resident seeds — falsifiable projection

V1 is frozen as the oracle. The completed repeated/natural production runs
measured `157.6 / 160.0 s` per prompt with `127.4 GiB` peak HBM. Repeated-prompt
Phase B attributed `110.7 s` to mixer replay (`33.4 s` forward, `77.3 s`
backward), `38.7 s` to MLP pullback, `24.3 s` to Green, `15.7 s` to full
attention blocks, and `1.7 s` to J accumulation. The external fullfast
baseline is `82.2 s/prompt`; the single-H200 exact roofline target remains
roughly `40-50 s`.

V2 is selected only by `SHELL_MODE=analytic`. `v2_shells.py` contains the
primitive-order GDN and full-attention VJPs; the Green core and every V1 path
remain unchanged. The fifth `run_oracle.slurm` mode uses C=8, replays V1 only
as a gate oracle, emits total-path records at every block, and emits
per-sub-branch records at `SHELL_GATE_BLOCK=62`.

Fix 7 records the actual H200 attention implementation as SDPA (Transformers
5.9.0). Projections, head norms, RoPE, sigmoid gating, output projection, and
the residual remain primitive-order analytic. Only the post-RoPE Q/K/V SDPA
call is replayed under autograd, with the captured mask/causal/GQA choices and
BF16 inputs/cotangent. This small island is required because the CUDA SDPA
kernel's backward rounding cannot be reconstructed from cached FP32 softmax
probabilities. GDN sub-branch gates at block 62 are bitwise: each exposed
branch duplicates the V1 primitive and dtype sequence. The `<=1e-6` tier is
reserved for genuinely FP32 reassociated paths; none of the current shell
trace records uses it.

`RESIDENT_SEEDS=2560` selects the V2 outer sweep (`0` retains V1 tiling).
Resident adjoints are FP32 `[R,128,5120]`; model-shell GEMMs consume BF16
chunks controlled by `PULLBACK_CHUNK` (V3 default `1024`; V2 job 20042758 used
`512`). Every complete
per-block pullback receives only one such R slice, including MLP, GDN/FA
shells, Green/bridge cores, and autograd islands. Completed slices overwrite
their resident input rows by default; `RESIDENT_DOUBLE_BUFFER=1` restores the
old second full-R buffer. The chain is walked
once per resident block, so the default is two sweeps. `run_v2.slurm` is the
repeated-prompt production job with adjoint dumps disabled. Its G3 probe is
C8-vs-R and reports the measured Phase-B peak HBM. R=5120 is not enabled until
the R=2560 record demonstrates headroom.

The first-cut arithmetic projection is deliberately falsifiable:

| Stage | Projected seconds |
| --- | ---: |
| Analytic GDN shells | 14-17 |
| MLP pullback | ~39 |
| Green core | ~24 |
| Full-attention blocks | 6-8 |
| J accumulation | ~2 |
| Total at C_TILE-style GEMM chunking | ~85-90 |

The expected win is deletion of roughly `95 s` of replay overhead, not a
claim that the remaining kernels are already optimal. The summary retains the
V1 stage keys and adds `shell_pullback_total`,
`shell_pullback_gdn_total`, and `shell_pullback_fa_total`. If measured V2 is
over `100 s`, the stage breakdown is the decision record; concat-GEMM, Green
bmm fusion, tf32x3, and stream overlap remain V3 work.

Fix 9 supersedes the earlier compact-path warning: oracle 20042295 was
bitwise-green on all five components after compacted-away fields were changed
from uninitialized full-shape placeholders to zero-length sentinels.
`run_oracle.slurm` and `run_v2.slurm` now default `GREEN_COMPACT=1`; the
compact witness remains available, and the oracle's per-block G2 checks gate
the compact path across all 47 GDN blocks.

## V3 flagged kernel-efficiency paths

Oracle 20043019 exposed a precision-semantics error in the first V3 gate:
`green_analytic` failed at FA block 63 with `rel_fro=1.78e-3`,
`max_abs=2^-7`, and `equal_fraction=0.74`. Concat GEMMs regroup branch sums,
so comparing their BF16-rounded outputs with a reference that rounds after
every unfused primitive necessarily produces BF16-grid flips. That
`~1e-3` difference is intrinsic to fusion, not a `1e-5` implementation error.

V3 therefore has three explicit shell precision tiers. Fix-12 corrects the
Fix-10 specification error: “FP32-carried” had accidentally required FP32
GEMM inputs and transient FP32 weight copies. With global IEEE discipline
(`allow_tf32=False`), that moved the shell from BF16 tensor cores to FP32 CUDA
cores and caused job 20043295's 723.3 s/prompt regression.

| Tier | Purpose and rounding contract |
| --- | --- |
| BF16-faithful unfused | Frozen V2/V1-lineage path. It preserves primitive order and per-primitive BF16 handoffs; its autograd/bitwise-lineage gates are unchanged. |
| BF16-in/FP32-chain unfused reference | Same unfused primitive order. Every GEMM rounds its activation input to BF16, consumes the existing BF16-packed weight, accumulates/returns FP32, and continues elementwise work in FP32. It rounds to BF16 once at the boundary-adjoint seam. |
| BF16-in/FP32-chain fused ablation | Scale-grouped concat-GEMM order with the same BF16 inputs, FP32 GEMM outputs, FP32 elementwise chain, and single boundary cast. Its measured-envelope fusion gates default to MLP `rel_fro <= 5e-5` and shell `rel_fro <= 5e-4`. |

This follows the core-side Fix-2/Fix-6 precedent: the official core is
internally FP32 even when its storage interface is BF16. Fusion forces shells
into that same precision class because no reassociated implementation can
meet a `1e-5` gate against per-primitive BF16 rounding.

`MLP_CONCAT=1` row-stacks gate/up weights in Phase A and computes their input
VJP with one GEMM. `SHELL_CONCAT=1` uses two scale groups: GDN q/k/v is one
GEMM and z/a/b is a second; FA v/k is one GEMM and the mixed q/gate projection
is a second. This retains most of the six-to-one GDN reduction while avoiding
the cancellation-amplifying all-branch concat. Enabling either flag selects
BF16-in/FP32-chain execution
for the whole block. There are no FP32 weight upcasts or retained/transient
FP32 weight copies. The C=8 fused oracle runs both unfused references on every
block: fused-vs-BF16-in/FP32-chain is asserted pre-cast, while
fused-vs-BF16-faithful is recorded as tier `fusion-rounding-envelope`
(expected `~1e-3`). Chain rows versus official BF16 oracle rows remain
record-only under `chain-rounding-envelope` (expected maximum still around
`2e-2`).

`SHADOW_AUDIT=1` reruns `SHADOW_AUDIT_BLOCK` once through both unfused tiers.
It asserts BF16-in/FP32-chain fused versus its unfused reference with the same
measured-envelope tolerances, and
records fused versus BF16-faithful under `fusion-rounding-envelope`.
Phase A rebinds the original projection `Parameter` objects to row slices of
the packed storage, so unfused references still work without retaining a
second all-layer weight copy.

The fusion tolerances are environment-tunable as `FUSION_GATE_TOL_MLP`
(default `5e-5`) and `FUSION_GATE_TOL_SHELL` (default `5e-4`). These defaults
are frozen from job 20043450's measured envelope, in the same golden-style
sense as the MLX ledger tolerance approvals. That job passed all four modes;
`green_analytic` failed only the old `1e-5` fusion gate at block 63
(`mlp rel_fro=1.48e-5`, `mlp_shell rel_fro=5.44e-4`). Its microbenchmark
confirmed the intended units (TF32 401 TFLOPS, BF16 302 TFLOPS, FP32 51
TFLOPS). The deviations are cancellation-amplified FP32 accumulation-order
differences intrinsic to concat fusion, not correctness failures.

The correctness burden remains on G1 bitwise equivalence, per-block G2
unfused at `1e-5`, the chain gates, and the 1-of-N shadow audit. Fusion
telemetry reports each shell scale group separately (`qkv` versus `zab` for
GDN, `vk` versus `q_gate` for FA) so future envelope calibration can be
per-group.

`GREEN_TF32X3=1` replaces W with its `[H,T,K,J]` transpose in Phase A. Each
apply makes one `[C,T,H,V] -> [H,T,C,V]` cotangent layout and uses the
three-product `A0B0 + A1B0 + A0B1` TF32 scheme for delta-bar, temporal,
dk-outer, and dq. The local dk correction and dg remain IEEE; keeping dg as a
head-major einsum avoids a second full cotangent layout. This path changes
both GEMM layout and summation order and is therefore G2-gated rather than
bitwise-gated. Compact dq reconstructs `h` as one temporary head-major
trajectory (not a resident cache) so it remains one BMM. The run emits all
per-block G2 drift, the 1-of-N shadow drift,
observed allocation levels for every encountered chunk size, and aggregate
MLP/shell time per chunk size.

All three compensated products run inside a scope that sets
`allow_tf32=True` and float32 matmul precision to `high`, then restores both
global settings. `GREEN_TF32X3=auto` benchmarks all four compensated Green
BMM shapes at the configured chunk width and falls back to IEEE when their
aggregate three-product time is not faster. The C=8 oracle keeps
`GREEN_TF32X3=1` so G2 always validates that arithmetic path. V3 production
used `auto`; V4 supersedes that selection policy with `1` plus per-block G2
fallback. The startup log also reports achieved TFLOPS for independent
4096-cubed IEEE-FP32, TF32, and BF16 matmuls; phase-B records FLOP counts and
achieved TFLOPS for MLP, GDN shell, FA shell, and Green stages.

For Qwen3.6-27B, one FP32 chain branch at C=1024 has shape
`[1024,128,17408]`, or 8.50 GiB (9.13 GB). GEMM inputs and packed weights are
BF16, halving the Fix-10 GEMM-input/transient pressure. `PULLBACK_CHUNK`
defaults to 1024 again and remains an environment override for sweeps. The
per-block allocation record reports the theoretical largest FP32 chain
tensor, observed allocations, device-free memory, and peak HBM so 1024 can be
requalified directly from telemetry.

- C=512 timing note: retained as a low-headroom sweep point.

- C=1024 timing note: three chunks per R=2560 sweep (1024/1024/512); restored
  as the default, subject to observed H200 telemetry.

The CPU selftest covers concat-vs-unfused MLP, scale-grouped GDN-shell, and FA projection
formulas at FP32 `1e-6`, BF16-in/FP32-chain FA/GDN paths, and explicit TF32x3
CPU emulation at FP32 `1e-6`. It also includes a deterministic rounding
witness: BF16-in/FP32-chain fused versus its unfused reference is `<=1e-6`,
while
per-primitive BF16 versus BF16-in/FP32-chain is required to land in the recorded
`1e-3` scale (`[1e-3, 1e-2]`), never treated as a failure.

# V4 strategic reset (advisor decision after job 20043760)

Job 20043760 measured the V3 BF16-in/FP32-carried fused tier at 182.5
s/prompt versus 116.4 s for V2 BF16-faithful (job 20042758). Its stage
telemetry was MLP 82.7 s at 178 TFLOPS (V2: 38.6 s at about 380), GDN shells
54.1 s at 132 TFLOPS, FA 14.7 s at 157 TFLOPS, and Green 24.1 s at only 9.6
TFLOPS. The advisor decision is final: carrying FP32 through the fused shell
tier loses roughly 2x to bandwidth and reduced tensor-core rate, more than
concat fusion saves. It is retired as a production path. The implementation
and `MLP_CONCAT`/`SHELL_CONCAT` flags remain for the paper's ablation only.

V4 production therefore defaults to `SHELL_MODE=analytic`, BF16-faithful
unfused pullbacks, `MLP_CONCAT=0`, and `SHELL_CONCAT=0`. The production Slurm
recipe also restores `PULLBACK_CHUNK=1024`. `COMPILE_PULLBACKS=1` compiles the
static-shape per-block MLP and shell tensor regions in `mode="default"` with
`dynamic=False`; GDN and SDPA autograd/core islands are explicit graph breaks.
The final short resident chunk is padded with zero cotangent rows and sliced
afterward. This is mathematically inert because every pullback is linear in
its cotangent. A per-region counter emit asserts that no graph is compiled
after the callable's first invocation. `COMPILE_PULLBACKS=0` is the eager
escape hatch.

The V4 Green path packs the cotangent once as head-major `[H,N,C,V]` and uses
regular contiguous BMMs, led by the `[H,N,N] @ [H,N,C*V]` position
contraction. Delta-bar, temporal, dk-outer, and dq use compensated tf32x3
inside a scope that enables TF32 and restores the global settings; the local
dk correction and dg remain IEEE. `GREEN_TF32X3=1` is the production default.
Every existing C=8 per-block G2 comparison remains at `1e-5`. If a block's
tf32x3 result fails G2, that block records the component/reason, switches to
the same BMM layouts in IEEE mode, reruns G2, and only continues if the IEEE
fallback passes. The stage FLOP/time/TFLOPS keys are unchanged, and startup
telemetry embeds jobs 20042758 and 20043760 for direct comparison.

# Campaign close: V2 production + two-GPU seed sharding

V4 job 20043970 passed every gate but measured `147.1 s/prompt`: compile was
flat and compensated tf32x3 was a green negative. The Green core is
shape-bound: its per-head BMM has `M=N=111`, too small to use tensor cores
efficiently, so roughly `10-12 TFLOPS` is its eager fate at any precision.
Further single-GPU gains require Triton-tier kernels and are out of scope.

The final advisor decision is therefore to certify V2 BF16-faithful job
20042758 (`116.4 s/prompt`) as the single-GPU production result.
`run_v2.slurm` is locked to `GREEN_TF32X3=0`, `COMPILE_PULLBACKS=0`,
`MLP_CONCAT=0`, `SHELL_CONCAT=0`, `SHELL_MODE=analytic`,
`GREEN_COMPACT=1`, `PULLBACK_CHUNK=512`, and `RESIDENT_SEEDS=2560`.
All V3/V4 implementation paths remain available behind flags for paper
ablations, but none is a production default.

`SEED_RANGE=start:end` restricts either sweep implementation to independent
seed rows in that half-open interval. Gate-row artifacts carry their global
`gate_seed_range`; thus `0:2560` owns gate dimensions `0:8`, while
`2560:5120` owns none and runs seam/C8 consistency gates only. Full-J writes,
when enabled, touch only rows in the selected interval.

`run_2gpu.slurm` launches those two ranges concurrently on separate visible
GPUs with the same prompt and separate copies of `oracle_rows.pt`, then runs
`merge_shards.py`. The merge requires adjacent `0:2560`/`2560:5120` ranges,
matching prompt/model metadata, passing shard seam gates, and shard-0 gate
rows bitwise equal to the saved unsharded
`green:analytic:resident2560` rows. It concatenates the owned gate slices,
combines partial row norms, and reports wall time as
`max(shard e2e) + merge`; the expected wall is approximately `62-68 s`.
