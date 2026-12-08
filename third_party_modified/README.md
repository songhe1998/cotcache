# Modified third-party file (negative result, App. D)

`chunk_fwd.py` is a modified copy of
`fla/ops/gated_delta_rule/chunk_fwd.py` from the public
`flash-linear-attention` library. It carries the compensated-TF32 ("tf32x3")
rewrite of the cache-apply GEMMs evaluated in App. D of the supplementary.

The rewrite is **certified but unprofitable** (8.3e-7 relative error against
the fp32 reference, 29.9 s against 15.7 s for the shipped path), and is
reported as a negative result. It is not required to reproduce any positive
claim in the paper.

The upstream library is not redistributed here; only this single modified
file is included, together with the upstream license (`UPSTREAM_LICENSE`).
