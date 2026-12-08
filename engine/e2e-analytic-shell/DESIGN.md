# A2 single-sweep analytic shell

## Scope and invariant

The target estimator is the same as v1: 5120 output-coordinate seeds are
present at each of the 111 valid positions (16 through 126), and the reverse
stack covers blocks 63 through 1. Phase 0 runs once at the official batch
shape of eight, audits identical replicas, and retains replica zero. Every
later primal cache is built from that capture. No v1 module is imported at
runtime; the capture, artifact, emit, and comparison helpers in `sweep.py`
are copied with provenance comments.

The central invariant is one resident fp32 adjoint slab. A reverse block reads
a bounded seed work tile, writes its pullback, and overwrites that same region
of the slab. Analytic blocks never retain an autograd graph. The GDN shell is
analytic by default in A2b; its retained autograd bridge is selected only by
`GDN_SHELL_MODE=bridge` for A/B checks and first-slab component probes.

## Component inventory and evidence

| Component | A2 source and status | Validation evidence |
| --- | --- | --- |
| MLP residual branch, including post-attention RMSNorm and SwiGLU | Analytic. Adapted from `prototypes/seed-major-mlp/benchmark.py` (`MLPPrimals`, SiLU VJP, projection VJPs, RMSNorm VJP). | `full_small_20017161.log` reports the float64 CPU oracle at max abs `2.84e-14`, rel Fro `1.12e-16`. On the real 27B BF16 path, `bench_20017063.log` reports rel Fro `1.228e-3` for C=8; this is the expected cache/batch reassociation class, not a formula error. The architecture-realistic full-D run measured about 555–568 TFLOPS and 33.7–34.5 s projected over 63 MLPs. |
| Full-attention mixer shell: output projection, sigmoid gate, explicit softmax attention VJP, RoPE inverse, Q/K head norms, input projections, input RMSNorm, residual | Analytic. Adapted from `prototypes/fa-seed-major/benchmark.py`; A2 adds the block input RMSNorm and residual VJP. | `bench_20017198.log` C=8 compares the explicit path with the identical explicit-math autograd graph: core is bitwise, gate rel Fro `1.08e-5`, Q `2.04e-5`, K `2.80e-3`, V `2.97e-3`. Against official SDPA, the largest listed component is Q at `5.97e-3`. C=8 per-seed versus real-batch math references is bitwise for all five reported components. |
| GDN core recurrence | Analytic Green operator. `sweep.py` loads `prototypes/gdn-greens-function/benchmark.py::{build_primals,build_greens,greens_pullback}` directly. | `all47_20017300.log` summary covers all 47 real 27B GDN layers. At C=64 IEEE, Q is bitwise and maxima are K `4.58e-7`, V `4.56e-7`, beta `3.79e-7`, G `2.09e-6`. The same log measures all-47 Green operator caches at `26.612 GiB`. `gdn-explicit-pullback/RESULTS.md` independently reports cosine approximately one and real-GPU errors around `2.9e-4` Q, `1.7e-4` K, and `1e-7`–`4e-7` V/G/beta for the direct reverse recurrence. |
| GDN shell around the core: input projection, short causal convolution, Q/K normalization, decay/beta parameterization, gated norm, output projection, input block RMSNorm, residual | **Analytic.** `gdn_shell.py` caches literal forward primals and applies position-local VJPs. The causal-conv transpose uses target-position tiles whose reads include the kernel-width source halo at every tile seam. `sweep.py` splices the existing Green pullback at the same q/k/v/g/beta seam. | `selftest_cpu.py` compares every shell sub-piece and the complete fp32 shell with autograd. Linear projection, grouped transpose-conv, softplus, and sigmoid cases are bitwise; explicit norm/recurrent formulas are gated at rel Fro `1e-6`. The conv-transpose chain is also compared with an untiled whole-position reference at position tiles 16, 37, 56, and 111. The complete shell is `1.10e-7`, and the three-block analytic chain is `6.76e-7` on the local CPU run. First-slab real-data probes compare every GDN block input with the bridge under the identical pre-cast cotangent. |
| Per-block input/post-attention norms | Analytic RMSNorm VJP, included in the corresponding FA/MLP/GDN branches. | `selftest_cpu.py` gates the closed-form VJP at rel Fro `1e-6`; equivalent reductions may reassociate, so bitwise equality is not required. |
| Final pre-unembed norm | Analytic RMSNorm VJP exists and has its own CPU test. It is not traversed by the current estimator because, like v1, the target is the final residual block activation rather than logits. | `selftest_cpu.py` gates `final_norm` at rel Fro `1e-6`. |
| Initial embedding / block 0 | Not traversed. The requested source boundaries are outputs 0 through 62, so reverse propagation stops after block 1. | This matches v1's block-63-through-1 sweep and artifact boundary keys. |

The CPU test is intentionally stricter than the real BF16/H200 gates:
operation-identical cases are bitwise; analytic formulas that change reduction
grouping must have rel Fro at most `1e-6`.

## Dataflow

1. Load `Qwen/Qwen3.6-27B` exactly as v1: BF16, local files only, CUDA, then
   `jlens.from_hf(..., compile=False)`.
2. Run one no-grad B8 forward. Capture all residual boundaries, each block's
   call template, each post-mixer residual, FA projection/norm/RoPE inputs,
   and every GDN core input/output. Audit that all eight captured replicas are
   bitwise identical before retaining replica zero.
3. Build all block caches once: MLP primals, FA cache, GDN Green primals and
   operator cache, and cached GDN shell primals. The shell retains the
   input/gated norms, pre-l2 q/k, pre-SiLU convolution, gate inputs, and seam
   dtypes; it retains no graph.
4. Allocate `[S,111,5120]` fp32 for one coordinate-seed slab. Initialize each
   row as the v1 one-hot cotangent repeated over valid positions.
5. For each block 63 down to 1, apply the MLP VJP and then mixer VJP in bounded
   `WORK_SEED_TILE` chunks (default 256), overwriting each completed slice of
   the resident adjoint. MLP, FA, GDN core, and the default GDN shell run
   under `no_grad`. Autograd is enabled only for first-slab probe references,
   or for the hot path when `GDN_SHELL_MODE=bridge` is explicitly set.
6. At each boundary, average over the 111 valid positions for rows 0 through
   `GATE_ROWS-1`. Reuse the caches for the next seed slab.

With `SEED_SLAB=512`, there are ten reverse sweeps and no repeated model
forward or cache build. `SEED_SLAB=5120` is the one-sweep target. Seed work
tiling only bounds local scratch; it does not add a block-stack sweep.

## Memory plan

The exact fp32 adjoint size is

```text
5120 seeds × 111 positions × 5120 features × 4 bytes
  = 11.639 GB
  = 10.839 GiB
```

The continuation brief's “about 11.6 GiB” is the decimal-GB value; all budget
totals below use binary GiB. The default 512-seed slab is `1.084 GiB`.

Known resident terms on one H200 are:

| Item | GiB | Basis |
| --- | ---: | --- |
| 27B BF16 weights | 50.13 | `seed-major-mlp` real-model logs |
| All 47 Green operator caches | 26.612 | `gdn-greens-function/all47_20017300.log` |
| Full fp32 adjoint | 10.839 | exact shape calculation above |
| Activations plus MLP/FA/shell metadata allowance | 2.0 | conservative planning allowance; measured at A2b |
| Bounded current-block working set | 8.0 | conservative roof with 64-seed work tiles |
| **Operator-cache budget peak** | **97.58** | leaves about 42.2 GiB on the measured 139.81-GiB device |

The Green `26.612 GiB` figure is only W/Z/U operator storage. The latest v1
safe path reports `57.4 GiB` for full Green-plus-Primals residency after the
compacted representation failed on slow-decay heads
(`e2e-layer-major/NOTES.md`, DIAG job 20034327). Budgeting that safer number
instead gives about `128.37 GiB` at full D, leaving about `11.44 GiB`. It
still fits the measured H200 capacity, but A2b must measure actual A2 cache
residency and peak before selecting `SEED_SLAB=5120`.

The bounded work tile is important. Relevant measured per-block peaks are:

- FA C=64: `1.844 GiB` delta in `fa-seed-major/bench_20017198.log`.
- Green C=64: `3.55 GiB` total prototype peak in
  `gdn-greens-function/precision_20017276_0.log`.
- MLP architecture-realistic runs use position tiling; their full-D C-tile
  logs show the model plus resident BF16 adjoint and scratch, so A2b must
  isolate the fp32-slab delta. The 8-GiB roof above is deliberately larger
  than the measured local deltas.

If measured full-D peak does not fit, choose the largest slab that satisfies

```text
S <= floor((HBM - weights - safe caches - current-block work - safety)
           / (111 × 5120 × 4 bytes))
```

round `S` down to a multiple of 512, and run `ceil(5120/S)` stack sweeps.
The checked-in conservative default is S=512, ten sweeps. S=1024 gives five;
S=2560 gives two. Slabbing does not replay capture or cache construction, but
it rereads every block's weights/caches and pays block launch overhead once per
slab. The A2b analytic shell removes the per-work-tile forward replay and
autograd graph construction that previously multiplied this cost.

## V2 precision and gates

G1 bitwise equality is not a valid criterion for analytic shells. Their
matmul/reduction order differs from autograd even when the derivative is
mathematically identical, and each BF16 handoff amplifies benign FP32
reassociation into the established seam-noise distribution.

The v2 stack is:

1. **Per-component pre-cast probes.** On the first seed work tile only, each
   block takes the input-cotangent slab directly from the configured production
   tile, with all position tiles and convolution halos already assembled, and
   compares that one `[C_probe,P,d]` object once with an autograd-shell replay
   over all positions. The production result is never recomputed at the smaller
   probe seed count. Events use `gate=component_probe`; summaries report the
   worst rel Fro and block for MLP, FA, and GDN-shell-plus-Green, plus the
   per-block rel Fro list for every GDN block. Provisional evidence-backed roofs are
   MLP `2e-3`, FA `1e-2`, and GDN-shell-plus-Green `1e-3`; environment
   variables expose them for A2b calibration.
2. **End-to-end row envelope.** `GATE_ROWS=8` rows at every boundary are
   compared with `require_oracle_rows(artifact, "fp32")` from the v1
   `ARTIFACT_PATH`. `A2_v2_rows` asserts rel Fro at most `3e-2`.
3. **Estimand-class diagnostic.** The same rows are compared with v1's
   BF16-official rows under `tier="estimand-class"`. This is recorded, not
   asserted, because it diagnoses precision class rather than derivative
   correctness.

The envelope comes directly from v1 jobs 20032590/20032762: seam-noise rel Fro
has p50 about `8e-3`, maximum about `2e-2`; the operational roof is `3e-2`.
`e2e-layer-major/NOTES.md` records bridge-vs-fp32 p50 `7.85e-3`, max
`1.87e-2`, and Green-vs-fp32 p50 `8.08e-3`, max `1.98e-2`. Local pre-cast
probes remain the fidelity gate; row comparison catches chain wiring,
boundary, masking, and gross precision-class failures.

## A2b GPU follow-up

1. Run a one-slab smoke (`MAX_SLABS=1`) on H200 and repair any HF 5.9
   signature/layout drift in capture and replay.
2. Calibrate every component-probe roof on all real blocks and pin the final
   thresholds from measured maxima.
3. Measure actual cache residency and per-component peak; test S=512, 1024,
   2560, and 5120, selecting the largest safe slab.
4. **Completed locally:** implement and CPU-test the graph-free analytic GDN
   shell VJP, including the short causal-conv transpose. The analytic hot path
   emits no `fallback_component`; bridge-mode A/B runs retain that event.
5. Re-run row-envelope and estimand diagnostics against both repeated and
   natural v1 artifacts.
6. Profile and fuse the dominant FA/MLP/Green work-tile kernels, then report
   end-to-end seconds per prompt against the 40–60 s target.

## A2b shell cost model

For Qwen3.6-27B, the dominant shell work is the projection GEMMs. Per
seed-position and GDN layer, the backward widths are 4096 for `out_proj` and
8192 + 4096 + 32 + 32 for the four input projections. Across a 512-seed,
111-position slab and 47 traversed GDN blocks, this is about 450 TFLOP:

```text
2 × 512 × 111 × 5120 × (4096 + 8192 + 4096 + 32 + 32) × 47
  ≈ 4.50e14 FLOP
```

At the measured roughly 500-TFLOP/s GEMM rate this is about 0.9 s; the
depthwise width-4 transpose-conv and elementwise VJPs add little. The expected
shell-only slab cost is therefore about 1 s, with the measured Green core
adding about 2.5 s. The remaining experiment is the `WORK_SEED_TILE` sweep:
larger tiles improve GEMM width and launch amortization but raise the bounded
scratch peak, so 64, 128, 256, and 512 should be measured against HBM and the
first-slab component gates.
