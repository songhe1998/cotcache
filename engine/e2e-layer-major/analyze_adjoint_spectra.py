"""Track H verdict: position-rank spectra of real adjoint tiles.

The position-profile compression lever pays off only if the adjoint tiles are
low-rank along the position axis: prior analysis says >=2.5x iff the median
effective rank is ~P/4 (~28 of 111). This measures exactly that on the
natural-prompt production dumps (adjoint_dumps_natural/adjoint_t{0,40}_b{60,
45,25,10}.pt, each [C=64 seeds, P=111 positions, D=5120]).

Per seed: singular values of the [P, D] matrix -> cumulative energy ->
effective ranks r90/r99/r999. Reported per (tile, boundary): median and p90
across seeds. Runs on CPU (login node).
"""
import glob
import json
import os
import sys

import torch

torch.set_num_threads(int(os.environ.get("SPECTRA_THREADS", "16")))
dump_dir = sys.argv[1] if len(sys.argv) > 1 else "adjoint_dumps_natural"
out_path = os.path.join(dump_dir, "spectra_verdict.json")
results = []
for path in sorted(glob.glob(os.path.join(dump_dir, "adjoint_*.pt"))):
    blob = torch.load(path, map_location="cpu", weights_only=False)
    tile = blob if torch.is_tensor(blob) else blob.get("adjoint", blob)
    if not torch.is_tensor(tile):
        # dict artifact: take the largest tensor value
        tensors = [v for v in blob.values() if torch.is_tensor(v)]
        tile = max(tensors, key=lambda t: t.numel())
    tile = tile.float()
    if tile.dim() != 3:
        raise SystemExit(f"{path}: unexpected shape {tuple(tile.shape)}")
    c, p, d = tile.shape
    svals = torch.linalg.svdvals(tile)  # [C, min(P, D)]
    energy = svals.square()
    cumulative = energy.cumsum(dim=1) / energy.sum(dim=1, keepdim=True)
    ranks = {}
    for label, threshold in (("r90", 0.90), ("r99", 0.99), ("r999", 0.999)):
        r = (cumulative < threshold).sum(dim=1) + 1  # [C]
        ranks[label] = {
            "median": int(r.median()),
            "p90": int(r.float().quantile(0.9)),
            "max": int(r.max()),
        }
    top1_share = float((energy[:, 0] / energy.sum(dim=1)).median())
    record = {
        "file": os.path.basename(path),
        "shape": [c, p, d],
        "ranks": ranks,
        "median_top1_energy_share": top1_share,
    }
    results.append(record)
    print(json.dumps(record, sort_keys=True), flush=True)

p_len = results[0]["shape"][1] if results else 0
median_r99 = sorted(r["ranks"]["r99"]["median"] for r in results)
verdict = {
    "kind": "verdict",
    "criterion": "payoff >=2.5x iff median r99 <= P/4",
    "p": p_len,
    "p_over_4": p_len / 4 if p_len else None,
    "median_r99_across_dumps": median_r99,
    "payoff": bool(median_r99 and median_r99[len(median_r99) // 2] <= p_len / 4),
}
print(json.dumps(verdict, sort_keys=True), flush=True)
with open(out_path, "w") as handle:
    json.dump({"results": results, "verdict": verdict}, handle, indent=1)
print(f"wrote {out_path}", flush=True)
