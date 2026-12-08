"""Offline discriminator for the G2 failure: pairwise per-boundary drift
between the four gate-row sets saved in oracle_rows.pt.

Shared-systematic hypothesis: bridge~green << bridge~fp32oracle.
Amplified-noise hypothesis:  bridge~green ~= bridge~fp32oracle ~= 8e-3.
"""
import sys

import torch

path = sys.argv[1] if len(sys.argv) > 1 else "oracle_rows.pt"
artifact = torch.load(path, map_location="cpu", weights_only=False)
runs = artifact["runs"]
rows = {name: run["gate_rows"] for name, run in runs.items()}
for name, value in rows.items():
    print(f"{name}: shape {tuple(value.shape)} dtype {value.dtype}")

pairs = [
    ("autograd:bf16", "autograd:fp32"),
    ("bridge", "green"),
    ("bridge", "autograd:fp32"),
    ("green", "autograd:fp32"),
]


def rel_fro(a: torch.Tensor, b: torch.Tensor) -> float:
    return (a - b).norm().item() / max(b.norm().item(), 1e-30)


for left, right in pairs:
    a, b = rows[left].float(), rows[right].float()
    per_boundary = torch.tensor(
        [rel_fro(a[i], b[i]) for i in range(a.shape[0])]
    )
    q = torch.quantile(per_boundary, torch.tensor([0.5, 0.9, 1.0]))
    print(
        f"{left} vs {right}: p50 {q[0]:.3e}  p90 {q[1]:.3e}  max {q[2]:.3e}  "
        f"b62 {per_boundary[62]:.3e}  b60 {per_boundary[60]:.3e}  "
        f"b45 {per_boundary[45]:.3e}  b30 {per_boundary[30]:.3e}  "
        f"b10 {per_boundary[10]:.3e}  b0 {per_boundary[0]:.3e}"
    )
