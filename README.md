# CotCache

Reference implementation and measurement harnesses for

> **Cotangent Caching: Fast and Certified Many-Cotangent Differentiation for
> Recurrent Language Models**
> Songhe Wang, David J. Miller (Pennsylvania State University)
> *AAAI-27*. Extended version with technical appendices: arXiv *(link to be added)*

Many model-analysis workloads apply thousands of vector–Jacobian products to a
single forward execution. Standard reverse-mode AD is built to consume a
backward graph once, so it rebuilds the same recurrent backward state for every
batch of cotangents. CotCache instead **materializes the fixed-primal pullback
of low-rank-update recurrent layers once and reuses it across VJPs**: each
recurrent core is compiled into a structured operator applied by batched GEMMs,
and a graph-free, layer-major sweep carries 512 cotangents at a time with only
one block boundary live.

On one H200 this completes a 5,120-cotangent extraction in **83.6 s/prompt**:
4.0× over the released reference implementation and 1.25× over the strongest
estimator-preserving replay.

This repository holds the **core** subset: the cached-pullback engine, the
baselines it is measured against, the cost model, and the summary artifacts
behind every number in the paper. Exploratory prototypes and dead-end branches
are omitted.

## Layout

```
engine/
  gdn-greens-function/   the structured cache itself: build of the W/Z/U
                         factors from a fixed primal trajectory, and the
                         batched-GEMM apply path (paper §4)
  e2e-analytic-shell/    analytic fixed-primal pullbacks for every non-
                         recurrent component (projections, causal conv,
                         norms, attention, SiLU-gated MLP), plus the sweep
                         driver and the CPU self-tests (§5, §6)
  e2e-layer-major/       the layer-major cc-v2 engine: resident 512-wide
                         cotangent slab propagated in reverse layer order,
                         one block boundary live (§5)

experiments/
  baseline-ladder/       component-isolated baseline ladder for both models;
                         defines the estimator-preserving class and locates
                         the memory wall (§2, §7)
  corpus-scale/          50-prompt corpus timing, cc-v2 vs. the preserving
                         replay, matched allocator configuration
  regime-analysis/       the closed-form cost model and its validation
                         against measured FLOP counters (§7)

data/                    the frozen 810-prompt corpus used for every
                         measurement, plus summary artifacts; every number in
                         the paper is extractable from these

third_party_modified/    the single third-party file carrying the
                         compensated-TF32 negative result (appendix)
```

`experiments/materialize_prompts.sh` is the preprocessing step: it freezes the
fitting corpus into `data/prompts_wikitext103_810.json` through the released
loader's own semantics, so compute jobs never depend on the dataset library.
All reported measurements read that frozen artifact, not a live loader.

## Entry points

| Paper claim | Script |
| --- | --- |
| 83.6 s single-prompt extraction | `engine/e2e-analytic-shell/sweep.py` |
| Cache build + apply, exactness probes | `engine/gdn-greens-function/all_layers_sweep.py` |
| Operator microbenchmark | `engine/gdn-greens-function/benchmark.py` |
| Baseline ladder | `experiments/baseline-ladder/ladder.py --model <id> --config <name>` |
| Corpus timing (79.3 vs 111.5 s) | `experiments/corpus-scale/corpus_timing.py` |
| Cost model and regime ceilings | `experiments/regime-analysis/regime.py` |
| Component self-tests (no GPU needed) | `engine/*/selftest_cpu.py` |

`data/ladder_summary.json` and `data/ladder_4b_summary.json` hold the 27B and
4B ladder medians; `data/readout_summary*.json` hold the per-boundary top-k
overlap and rank correlations behind the fidelity figure;
`data/spectra_verdict_*.json` and `data/campaign_analysis.json` hold the
deviation spectra behind the no-shortcut argument.

## Requirements

One 141-GiB-class GPU for the end-to-end measurements; the CPU self-tests run
anywhere. Environment used for all reported numbers: NGC PyTorch 25.03
container (PyTorch 2.7, CUDA 12.8), Transformers 5.9, `matmul_precision`
set to `highest` with TF32 disabled wherever fp32 semantics are asserted.
Precision flags are part of the estimator's identity here — see §6.

Two external dependencies are **not** redistributed:

- the released Jacobian-lens reference implementation, which the ladder's
  `official-*` configurations call directly;
- `flash-linear-attention`, which supplies the fused training-backward kernels
  used by the `fla-backward` and tuned-replay configurations.

Both are public. Only the one file modified for the compensated-TF32 negative
result is included, under `third_party_modified/`, together with its upstream
license. That experiment is not needed to reproduce any positive claim.

## Running on your own cluster

Paths, scheduler account, and partition appear as `/path/to/workspace`,
`ACCOUNT`, and `PARTITION`. Fill these in for your site. The `.slurm` files are
the job scripts as run, kept as a record of the measurement protocol — one
untimed warmup per configuration, per-prompt medians of three, CUDA-event
bracketed stage timing — rather than as portable launchers.

## Citation

```bibtex
@inproceedings{wang2027cotcache,
  title     = {Cotangent Caching: Fast and Certified Many-Cotangent
               Differentiation for Recurrent Language Models},
  author    = {Wang, Songhe and Miller, David J.},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence
               (AAAI-27)},
  year      = {2027}
}
```

## License

MIT — see [LICENSE](LICENSE). The vendored third-party file keeps its original
license.
