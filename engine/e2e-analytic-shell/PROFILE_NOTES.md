# A2c profiling notes

## FLOP-count convention and 27B dimensions

The counter models the phase-B tensor program in `sweep.py`, not a replayed
forward/backward model. A scalar multiply, add, divide, reduction add, or
transcendental counts as one FLOP. GEMMs and the grouped transpose convolution
count two FLOPs per multiply-accumulate. Reshapes, views, concatenation,
slicing, zero fill, assignment, and dtype conversion count as zero. A dot
product of reduction width `r` therefore costs exactly `2r - 1` FLOPs.

The 27B defaults are `T=128`, `P=111`, `d=5120`, `d_ff=17408`, 63 traversed
MLPs, 16 full-attention blocks, and 47 GDN blocks. Full attention has 24 query
heads, 4 KV heads, head width 256, and rotary width 64. GDN has 16 key heads,
48 value heads, head width 128, and convolution width 4. `C_slab=512`,
`WORK_SEED_TILE=256`, and `POSITION_TILE=56` are the measured defaults; they
give two fixed-shape seed-tile calls per block per slab (plus the final
position tail) and ten slabs for all 5120 coordinate seeds.

The exact formulas live beside `analytic_flop_counts()` in `sweep.py`. The
dominant closed forms are:

- MLP: `n_mlp*C*P*(6*d*d_ff + 10*d + 11*d_ff + 3)`.
- GDN shell projections: `n_gdn*2*C*P*d*((2*K+V)+2*V+2*Hv)`, with the literal
  gated norm, folded 16-head Q/K L2 VJPs, convolution transpose, gates, and
  input RMS VJP added separately.
- Green core: the exact `2r-1` cost of its six einsum contractions plus the
  scale, `db`, `dk`, and exponential elementwise operations.
- FA: exact projection GEMMs, four attention contractions, softmax VJP, GQA
  reductions, inverse RoPE, Q/K head RMS VJPs, gate algebra, and input RMS VJP.
- Accumulation: `n_boundaries*gate_rows*d*P`; only eight oracle rows are
  accumulated, once across the complete sweep.

## Full-prompt prediction at the checked-in defaults

The measured column is the certified cc-v2 anatomy supplied for job 20039647.
Accumulation was not included in that four-stage anatomy; the `~0.36 s` entry
is the ten-slab extrapolation of the checked-in one-slab record (`0.0365 s`)
and is explicitly provisional until the new profile runs.

| Stage | Full-prompt FLOPs (PF) | Floor at 556 TFLOP/s (s) | Current measured (s) | Current achieved (TFLOP/s) |
| --- | ---: | ---: | ---: | ---: |
| GDN shell (core excluded) | 6.200096 | 11.151 | 45.0 | 137.8 |
| GDN Green core | 0.229778 | 0.413 | 16.0 | 14.4 |
| Full attention | 1.965163 | 3.534 | 10.5 | 187.2 |
| MLP | 19.155815 | 34.453 | 38.7 | 495.0 |
| J accumulation | 0.000000286 | 0.000000515 | ~0.36 provisional | ~0.0008 |
| **cc-v2 phase-B arithmetic total** | **27.550852** | **49.552** | **110.6 staged / 117.0 wall** | **249.2 vs staged time** |

This is cc-v2's own arithmetic floor: **27.55 PFLOP**, about 12% below the
31.3-PFLOP tuned-replay model. The 49.55-second arithmetic floor leaves only
about 5.45 seconds of headroom to the 55-second target, so the profile must
distinguish fusion/launch and memory costs from irreducible MLP GEMMs.

## One-slab profile payload

`run_profile.slurm` sets `MAX_SLABS=1`. Its modeled payload is:

| Stage | One-slab FLOPs (PF) | Floor at 556 TFLOP/s (s) |
| --- | ---: | ---: |
| GDN shell | 0.620010 | 1.115 |
| GDN Green core | 0.022978 | 0.041 |
| Full attention | 0.196516 | 0.353 |
| MLP | 1.915581 | 3.445 |
| J accumulation | 0.000000286 | 0.000000515 |
| **Total** | **2.755085** | **4.955** |

The profile script sets `TORCH_PROFILE=1`, profiles slab 0's full block loop,
prints the top 60 shape-grouped operators by self CUDA time, and writes the
gzipped Chrome trace `torch_trace_$SLURM_JOB_ID.json.gz`. Set
`TORCH_PROFILE_CHAIN` to a timer name such as `gdn_shell/qk_l2norm_vjp` to
collect only calls in that named scope. CUDA-event sub-stage timing remains
enabled alongside the operator profile.

## Reading the CUDA-event sub-stage measurements

Set `SUBSTAGE_TIMERS=1` (the profile script does this by default) to emit one
`substage_timing` JSON record whose `seconds` map is accumulated across every
measured block and slab. The intervals use CUDA events, so they remain useful
when `nsys` is unavailable. Component probes are deliberately excluded.

| Sub-stage | Expected limiting character |
| --- | --- |
| `gdn_shell/out_proj_vjp`, `gdn_shell/in_proj_vjp` | Large GEMMs; compute-bound when cuBLAS shapes are efficient. |
| `gdn_shell/gated_norm_vjp`, `gdn_shell/gate_algebra`, `gdn_shell/qk_l2norm_vjp` | Elementwise/reduction kernels; predominantly bandwidth- and launch-bound. |
| `gdn_shell/conv_transpose` | Short grouped/depthwise convolution; low arithmetic intensity, usually bandwidth/launch-bound. |
| `green/delta_bar`, `green/dk_terms`, `green/dq_reconstruction`, `green/dg` | Einsum contractions. Large reductions can be GEMM-like, but irregular dimensions and repeated cached-operator reads can make them bandwidth-bound. |
| `green/dv_db` | Scale plus reduction; bandwidth-bound. |
| `fa/value_output_gemms`, `fa/logits_softmax_vjp`, `fa/qkv_input_gemms` | Contraction/GEMM groups. Projection GEMMs should be compute-bound; attention-logit contractions may be launch- or bandwidth-limited. Softmax itself is bandwidth/reduction-bound. |
| `fa/gate_norm_rope` | Elementwise transforms and head reductions; bandwidth- and launch-bound. |

For selective compilation, `SWEEP_COMPILE=1 SWEEP_COMPILE_ONLY=gdn_shell`
keeps Green, FA, and MLP eager. Unset `SWEEP_COMPILE_ONLY` retains the prior
compile-all behavior. Both Slurm scripts point TorchInductor at the persistent
workspace cache; `compile_stats` labels first-invocation compile time as cold or
warm according to whether that cache was populated when the process started.

## A2c bandwidth-floor rewrite budget

The floor model below is for one `C_slab=512` slab across every block of the
named kind on 27B. It uses 4.8 TB/s of H200 HBM bandwidth and counts decimal
bytes. Seed-independent primals are charged once per block; slab cotangents and
outputs are charged at fp32 traffic. The Green row additionally charges the
materialized temporal-dot operand once for write and once for read. These are
HBM floors, not arithmetic predictions: cache misses, reductions, launches,
and imperfect fusion can only increase them.

| Rewritten sub-stage | Minimum traffic / slab | HBM floor (s) | Acceptance, 3× floor (s) | Expected after rewrite (s) |
| --- | ---: | ---: | ---: | ---: |
| `gdn_shell/qk_l2norm_vjp` | 268 GB | 0.056 | 0.168 | 0.11 |
| `gdn_shell/conv_transpose` | 274 GB | 0.057 | 0.171 | 0.12 |
| `gdn_shell/gated_norm_vjp` | 197 GB | 0.041 | 0.123 | 0.08 |
| `fa/gate_norm_rope` | 158 GB | 0.033 | 0.099 | 0.065 |
| `green/dk_terms` | 341 GB | 0.071 | 0.213 | 0.14 |

`SWEEP_BANDWIDTH_FLOOR=1` (the default) selects the rewrites; setting it to
zero retains the previous formulas for an A/B run. Q/K L2 caches now hold fp32
normalized primals and inverse norms, so each VJP is one dot projection. Gated
RMSNorm uses the same projected formula and cached normalized primal. The
depthwise causal-convolution VJP is a width-small shift-add over only the active
window, with no full zero-filled cotangent or `conv_transpose1d` workspace. FA
caches fp32 RoPE tables, gate sigmoid/derivative, and Q/K head-normalization
state, then composes inverse RoPE with the projected head-norm VJP. Green cache
construction repacks `W` contiguously as `[T,Hk,G,J,K]`; its BMMs contract the
repeated-head axis directly into 16-head `dk`, and `dq` does the same in its
einsum. Thus both L2 VJPs operate at key-head rather than value-head width.

`CHAIN_COMPILE=1` is the default. It applies `torch.compile(mode="default",
fullgraph=True)` only to the L2Norm, gated-norm, causal shift-add, and FA
gate/RoPE pointwise closures. Projection and Green GEMMs remain eager library
calls, and each closure independently falls back to eager on compilation or
execution failure.

The CPU rewrite cases compare each new chain with the prior fp32 operation
sequence at `1e-6`. The full component probes remain the pre-cast fp32 gates
and their existing tolerances are unchanged.

## A2c round-4 streamed Green apply

`GREEN_APPLY=legacy` is the default; `GREEN_APPLY=streamed` selects the
round-4 position-streamed apply for A/B. `GREEN_CHUNK=16` bounds every
non-output position-dependent temporary. Cache build changes `W`, `Z`, `U`,
`h`, and `hdecay` to position-major chunk views, folds `exp(g)` into `U`, and
retains the exact factorization of `W*delta`. It deliberately does not form
the dense Kronecker operator: at the production dimensions that expansion is
about 36 GiB per layer, or 1.66 TiB across 47 GDN layers.

The expected warm full-prompt attribution below is a launch target, not a GPU
measurement. It assumes one full 512-seed Green call per slab and H200-resident
operators.

| Streamed Green sub-stage | Expected seconds |
| --- | ---: |
| `green/rhs_pack` + `green/output_store` | 0.5 |
| `green/delta_bar_dv_db` | 0.8 |
| `green/dk_outer` | 1.2 |
| `green/dq_dk_local` | 0.9 |
| `green/dg` | 0.4 |
| **Green total** | **3.8** |

The resulting expected warm stage table is MLP 35.4 s, GDN shell 17.4 s,
Green 3.8 s, and FA 6.8 s (assuming `fa/gate_norm_rope` reaches 1.4 s), or
about 63.4 s staged and 68--69 s wall with the previously observed ~5 s of
other/launch overhead.

## GREEN TF32X3 diagnostic path

`python sweep.py --green-diag` attributes every equation in the legacy Green
apply. CUDA uses events and the full one-layer, 512-seed production shape;
the CPU-safe fallback executes one seed while retaining exact production
bytes, FLOPs, and floor calculations in the emitted records. The diagnosis
selects hypothesis A: the summed 4.8-TB/s traffic floor is about 1.25 s over
47 layers and 10 slabs, far below the observed 15.7 s at 14 TF/s.

`GREEN_APPLY=tf32x3` selects the compensated head-major apply. It explicitly
splits FP32 operands into TF32 high/residual components and evaluates the four
dominant contractions as `A0B0 + A1B0 + A0B1`; all three BMMs accumulate to
FP32. Local correction and `dg` remain IEEE FP32 with TF32 disabled. Each
block's first production tile is compared pre-cast against same-layout IEEE
FP32 at the recorded 1.4e-6 envelope times a fixed 1.5 margin. A failed block
falls back to IEEE. The CPU emulation is also asserted against legacy at
1e-6 in `selftest_cpu.py`.

The GDN input projection performs exactly
`47*2*5120*111*5120*(10240+6144+2*48) = 4.507626897408 PFLOP` per prompt.
At 9.8 s it sustains 459.96 TFLOP/s, 82.7% of the 556-TFLOP/s tuned effective
ceiling, so the conditional 75% packing trigger is not met and no extra pack
was added.

Persistent Green bytes are unchanged: chunk tensors are views of one packed
storage and build-scaled `U` replaces the old `U`. At C=512 the one-time RHS
pack is 1.301 GiB; the largest 16-position the cluster/dv chunk is 0.188 GiB and the
temporal chunk is 0.163 GiB. These replace larger full-position temporaries,
so the 135.6-GiB apply peak should not increase. Cache construction can
transiently overlap old and reordered `U` for one layer (~0.282 GiB), which is
the only new peak-memory risk.

The round-2 component-probe correction compares one whole
`[C_probe, P, d]` input-cotangent object per block. The actual object is sliced
from the configured production work-tile result after all position tiles have
been assembled; it is not recomputed at `C_probe`. The bridge reference replays
all positions in one object. GDN summaries include the rel Fro for every
visited GDN block. The CPU halo matrix covers `POSITION_TILE=16/37/56/111`
against one untiled `conv_transpose1d` reference and keeps the existing `1e-6`
gate.

The H200 smoke interpretation matrix is:

| `WORK_SEED_TILE` | `POSITION_TILE` | Expected GDN whole-slab probe |
| ---: | ---: | --- |
| 64 | 16 | green |
| 256 | 56 | green |

If the second row remains red, it is evidence of a production halo defect,
not a probe-fragment artifact; its scale should then be reconciled with the
approximately `4e-4` surgery-row drift rather than treated as a `0.2`-scale
surgery regression.

## CUDA graph and corpus scheduling controls

`SWEEP_CUDAGRAPH=1` warms the fixed-shape slab program on a side stream, then
captures the complete reverse block loop in one `torch.cuda.CUDAGraph`.
Cotangent identity slabs are copied into a static buffer before each replay.
Only the targeted pointwise chains are compiled in default/fullgraph mode;
the outer CUDA graph owns replay. Partial slabs/tiles, fallback
mixers, bridge-mode GDN, or a capture exception emit `cudagraph_fallback` and
run the original eager sweep. Component probes and the eight envelope rows run
through the unchanged eager gate path before capture.

`PROMPT_BATCH=N` defaults to one. For `N>1`, Phase 0 runs N independent
batch-8 captures and pins their collapsed primals on CPU. Phase B holds one
full 10.84-GiB coordinate adjoint per prompt and uses the order
`reverse_block, prompt, slab, seed_tile`; only N current-block caches reside on
GPU, while the next block is prefetched on a side stream. Prompt 1 receives the
full existing gate stack. Remaining prompts receive component probes and the
same asserted fp32-envelope gate, but not the informational estimand-class
comparison. CUDA graph replay currently falls back for this block-local-cache
schedule because cache addresses change at every block.

The admission model reserves weights plus 10.84 GiB of adjoint and 1.2 GiB of
GDN block cache per prompt. The 27B projections are 62.17 GiB for N=1,
74.21 GiB for N=2, and 98.29 GiB for N=4. A non-dry run is refused when this
projection exceeds 135 GiB. Summary timing reports both total wall time and
`total / PROMPT_BATCH` amortized time.
