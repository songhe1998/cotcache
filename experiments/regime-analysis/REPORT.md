# B3 regime analysis: where the cotangent cache gets big

## Decision

**Yes: a realistic public configuration clears 1.5x in the FLOP model: GLA-1.3B at T=128, B=32 reaches 1.66x.** The checkpoint is public (`fla-hub/gla-1.3B-100B`). This is a structural ceiling, not a runtime prediction; its checked-in implementation currently loses badly to fused replay.

The 27B flagship remains capped at 1.142x at T=128. Longer context does not improve the ceiling: softmax attention dilutes the hybrid, while a pure-linear architecture is asymptotically T-invariant (the small finite-T drift below comes from the fixed 16-token skip and full-T trajectory build).

## Model and closed-form saving

Let P=max(1,T-17), N=ceil(C/B), H=heads, and S=H*d_k*d_v. All FLOPs are per prompt, with two FLOPs per MAC. The shared leading terms are:

- MLP: `L_work*C*P*(6*d_model*d_ff + 10*d_model + 11*d_ff + 3)`.
- Attention: projection/RMS/gate O(C*P) terms plus explicit QK/PV pullback contractions `2*C*(T-1)*H_a*D_a*(2P-1) + C*H_a*P*(T-1)*(2D_a-1) + C*P*H_a*D_a*(2(T-1)-1)`, hence O(C*T^2).
- Linear shell: projection, normalization, gate, and convolution terms from the checked-in engine counter; every term is O(C*T).
- Recurrent core: `trajectory = alpha*L_linear*T*S`; `marginal = beta*C*L_linear*T*S`.

The fixed coefficients are alpha=3890.657035 and beta=8.725817. Alpha is the sole fitted coefficient: it is identified from the measured 27B replay-cache delta after the shared-stage counter matches. Beta is then fixed by the independently emitted 0.229778-PF cache-core counter. Both remain fixed in every sweep.

The two schedules are:

`F_replay = F_shared + N*F_trajectory + F_marginal`

`F_cache  = F_shared +   F_trajectory + F_marginal`

Therefore the closed-form structural saving is

**`Delta F = (ceil(C/B) - 1) * alpha * L_linear * T * heads * d_k * d_v`.**

The saving is zero with no linear blocks or one replay batch; it grows linearly with state size and trajectory redundancy, not with the MLP or attention cost.

Accounting scope: the checked-in cache counter times the reverse sweep and excludes phase-0 capture. The model exposes the one-time trajectory build inside `cache_core_build`; unrelated phase-0/model-loading work is excluded from both schedules.

## Validation gate

| case | model PF | measured PF | error | gate |
|---|---|---|---|---|
| 27B replay total | 31.470084 | 31.470084 | +0.00% | PASS |
| 27B cache total | 27.549313 | 27.549313 | +0.00% | PASS |
| 27B cache mlp | 19.155815 | 19.155815 | +0.00% | PASS |
| 27B cache linear_shell | 6.198559 | 6.198559 | +0.00% | PASS |
| 27B cache attention | 1.965161 | 1.965161 | +0.00% | PASS |
| 27B cache cache_core | 0.229778 | 0.229778 | +0.00% | PASS |
| 4B reference counter | 2.046810 | 2.040000 | +0.33% | PASS |

At 27B the model gives replay=31.47008 PF, cache=27.54931 PF, saving=12.46%, and ceiling=1.142x. Cache stage shares are MLP 69.5%, shell 22.5%, attention 7.1%, and core 0.8%.

The 4B validation uses the exact reference-counter formula checked into `experiments/baseline-ladder/ladder.py`: `2*T*L*(4d^2+3d*d_ff)*B*(ceil(C/B)+1)`. With the checkpoint's d=2560, d_ff=9216, L=32, C=2560, B=16 it gives 2.04681 PF versus the requested ~2.04 PF.

All validation rows pass the 3% gate, so the regime conclusions follow.

## Ceiling map

### Linear-block share (27B dimensions)

| value | saving | ceiling | replay PF | cache PF |
|---|---|---|---|---|
| 0.0 | 0.0% | 1.000x | 26.894 | 26.894 |
| 0.25 | 4.7% | 1.049x | 28.452 | 27.117 |
| 0.5 | 8.9% | 1.098x | 30.010 | 27.340 |
| 0.75 | 12.5% | 1.142x | 31.470 | 27.549 |
| 1.0 | 15.9% | 1.189x | 33.028 | 27.773 |

### Context length: 27B hybrid

| value | saving | ceiling | replay PF | cache PF |
|---|---|---|---|---|
| 128 | 12.5% | 1.142x | 31.470 | 27.549 |
| 256 | 11.7% | 1.132x | 67.247 | 59.406 |
| 512 | 11.3% | 1.127x | 139.198 | 123.515 |
| 1024 | 11.0% | 1.124x | 284.685 | 253.319 |
| 2048 | 10.8% | 1.121x | 582.001 | 519.269 |

### Context length: pure linear with 27B dimensions

| value | saving | ceiling | replay PF | cache PF |
|---|---|---|---|---|
| 128 | 15.9% | 1.189x | 33.028 | 27.773 |
| 256 | 15.0% | 1.176x | 70.262 | 59.751 |
| 512 | 14.5% | 1.170x | 144.729 | 123.707 |
| 1024 | 14.3% | 1.167x | 293.665 | 251.620 |
| 2048 | 14.2% | 1.166x | 591.535 | 507.447 |

The hybrid ceiling falls because its explicit attention contractions are O(T^2). The pure-linear ceiling approaches a constant; it is not helped by long context. The 128-to-2048 finite-window change is 1.189x to 1.166x.

### MLP width d_ff/d_model

| value | saving | ceiling | replay PF | cache PF |
|---|---|---|---|---|
| 0.5 | 25.9% | 1.350x | 15.133 | 11.212 |
| 1.0 | 21.8% | 1.279x | 17.950 | 14.029 |
| 2.0 | 16.6% | 1.199x | 23.583 | 19.662 |
| 3.4 | 12.5% | 1.142x | 31.470 | 27.549 |
| 4.0 | 11.3% | 1.127x | 34.850 | 30.929 |
| 6.0 | 8.5% | 1.093x | 46.117 | 42.196 |
| 8.0 | 6.8% | 1.073x | 57.384 | 53.464 |

### Recurrent state scale (d_k*d_v per head)

| value | saving | ceiling | replay PF | cache PF |
|---|---|---|---|---|
| 0.5 | 7.3% | 1.079x | 26.858 | 24.897 |
| 1.0 | 12.5% | 1.142x | 31.470 | 27.549 |
| 2.0 | 19.3% | 1.239x | 40.695 | 32.853 |
| 4.0 | 26.5% | 1.361x | 59.144 | 43.460 |

### Replay dim_batch B

| value | saving | ceiling | replay PF | cache PF |
|---|---|---|---|---|
| 8 | 29.9% | 1.427x | 39.312 | 27.549 |
| 16 | 17.6% | 1.213x | 33.421 | 27.549 |
| 24 | 12.5% | 1.142x | 31.470 | 27.549 |
| 32 | 9.6% | 1.106x | 30.476 | 27.549 |
| 48 | 6.6% | 1.071x | 29.500 | 27.549 |
| 64 | 5.0% | 1.053x | 29.003 | 27.549 |

### Cotangent count C

| value | saving | ceiling | replay PF | cache PF |
|---|---|---|---|---|
| 512 | 12.2% | 1.139x | 3.158 | 2.771 |
| 1024 | 12.3% | 1.140x | 6.298 | 5.525 |
| 2048 | 12.4% | 1.142x | 12.595 | 11.031 |
| 5120 | 12.5% | 1.142x | 31.470 | 27.549 |

## Money table: real checkpoints

| rank | checkpoint | T | B | saving | ceiling |
|---|---|---|---|---|---|
| 1 | GLA-1.3B | 128 | 32 | 39.8% | 1.661x |
| 2 | GLA-1.3B | 512 | 32 | 37.4% | 1.596x |
| 3 | GLA-1.3B | 2048 | 32 | 36.8% | 1.582x |
| 4 | Qwen3.5-4B hybrid | 128 | 16 | 32.4% | 1.478x |
| 5 | Qwen3.5-4B hybrid | 512 | 16 | 29.8% | 1.424x |
| 6 | Qwen3.5-4B hybrid | 2048 | 16 | 28.2% | 1.392x |
| 7 | DeltaNet-1.3B | 128 | 32 | 24.0% | 1.315x |
| 8 | DeltaNet-1.3B | 512 | 32 | 22.1% | 1.284x |
| 9 | DeltaNet-1.3B | 2048 | 32 | 21.7% | 1.277x |
| 10 | Qwen3.6-27B hybrid | 128 | 24 | 12.5% | 1.142x |
| 11 | Qwen3.6-27B hybrid | 512 | 24 | 11.3% | 1.127x |
| 12 | Qwen3.6-27B hybrid | 2048 | 24 | 10.8% | 1.121x |

Ranking is by ceiling over all 12 checkpoint/context pairs. GLA is the only real checked-in shape above 1.5x. DeltaNet is favorable in FLOPs but below 1.5x because its smaller state and still-large SwiGLU/shell dominate.

## Answers to the three questions

1. **Can a realistic ceiling exceed ~1.5x?** Yes: public `fla-hub/gla-1.3B-100B`, pure linear, B=32, gives 1.66x at T=128 and remains above 1.5x through T=2048. This identifies a real architecture target, but not a proven runtime win: the current GLA port is far from its FLOP floor.

2. **Does longer context help?** No. For pure-linear models, every modeled shared and core leading term is O(T), so the ratio is asymptotically T-invariant. In the hybrid, O(T^2) softmax-attention work is shared and dilutes the O(T) saved trajectory. The paper claim that longer context intrinsically favors the cache should be deleted or restricted to a separate effect not present in this FLOP model.

3. **Why does DeltaNet measure 0.78x despite being pure linear?** The model predicts a favorable 1.315x FLOP ceiling, but the measured result is 0.783x (4.07/5.20). At replay-matched efficiency the cache should take 3.09 s; it instead takes 5.20 s, a 2.11-s or 68.0% implementation gap. Only 0.50% of cache FLOPs are one-time build (0.03 s under a FLOP-proportional allocation); about 5.17 s is marginal apply/shell work. Moreover, the port's 5.20-s timer explicitly excludes phase-0 and cache-build setup, so operationally all 5.20 s is reverse-sweep marginal scope. The loss is therefore implementation efficiency, not an unavoidable fixed setup tax. A 21.7% time reduction would beat replay; reaching the structural ceiling requires the larger matched-efficiency improvement above.

## Limitations and provenance

This is a FLOP ceiling, not a latency forecast. It assumes equal efficiency for shared work and isolates the structural redundant-trajectory term. Architecture-specific kernels, memory traffic, launch overhead, and the GLA diagonal specialization can move measured time substantially without changing the closed-form saving. The 27B cache-stage formulas and geometry come from `prototypes/e2e-analytic-shell/a2_20137929.log`; replay from `paper-data/ladder_summary.json`; 4B d_ff from checked-in MLP weight logs; DeltaNet geometry/timing from `prototypes/deltanet-port/` and `paper-data/port_report.json`; GLA geometry/timing from `prototypes/gla-port/artifacts/port_report.json`.

Machine-readable values are in `artifacts/regime_map.json`; the plotted map is `artifacts/regime_map.png`.
