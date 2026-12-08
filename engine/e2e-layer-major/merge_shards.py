from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import torch

from v2_sweep import concat_sharded_rows


def emit(kind: str, **values: object) -> None:
    print(json.dumps({"kind": kind, **values}, sort_keys=True), flush=True)


def atomic_save(value: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    torch.save(value, temporary)
    os.replace(temporary, path)


def load_shard(path: Path) -> tuple[dict[str, Any], str, dict[str, Any]]:
    artifact = torch.load(path, map_location="cpu", weights_only=True)
    run_key = artifact.get("latest_run_key")
    run = artifact.get("runs", {}).get(run_key)
    if not isinstance(run_key, str) or not isinstance(run, dict):
        raise RuntimeError(f"{path}: missing latest sharded run")
    if run.get("timing", {}).get("gate") != "G3_seed_shard":
        raise RuntimeError(f"{path}: latest run did not execute G3_seed_shard")
    if run.get("timing", {}).get("gate_passed") is not True:
        raise RuntimeError(f"{path}: G3_seed_shard did not pass")
    return artifact, run_key, run


def check_oracle(path: Path) -> None:
    artifact = torch.load(path, map_location="cpu", weights_only=True)
    run_key = "green:analytic:resident2560"
    run = artifact.get("runs", {}).get(run_key)
    if not isinstance(run, dict) or not torch.is_tensor(
        run.get("gate_rows")
    ):
        raise RuntimeError(
            f"{path}: missing saved V2 single-GPU run {run_key!r}"
        )
    d_model = int(artifact["metadata"]["d_model"])
    if run.get("completed_rows") != d_model:
        raise RuntimeError(
            f"{path}: saved single-GPU run covers "
            f"{run.get('completed_rows')} of {d_model} seeds"
        )
    if tuple(run["gate_rows"].shape[1:]) != (
        int(artifact["metadata"]["gate_rows"]),
        d_model,
    ):
        raise RuntimeError(f"{path}: saved single-GPU gate-row shape is stale")
    expected = {
        "core_mode": "green",
        "shell_mode": "analytic",
        "resident_seeds": 2560,
        "pullback_chunk": 512,
        "mlp_concat": False,
        "shell_concat": False,
        "green_tf32x3": False,
        "compile_pullbacks": False,
    }
    mismatches = {
        name: (run.get(name), value)
        for name, value in expected.items()
        if name in run and run.get(name) != value
    }
    if mismatches:
        raise RuntimeError(
            f"{path}: saved single-GPU run is not V2-best: {mismatches}"
        )
    if artifact.get("metadata", {}).get("prompt_mode") not in (
        None,
        "repeated",
    ):
        raise RuntimeError(f"{path}: oracle prompt is not repeated mode")
    emit(
        "gate",
        gate="seed_shard_oracle_preflight",
        asserted=True,
        passed=True,
        path=str(path),
        run_key=run_key,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("shards", nargs="*", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check-oracle", type=Path)
    args = parser.parse_args()
    if args.check_oracle is not None:
        if args.shards or args.output is not None:
            parser.error("--check-oracle cannot be combined with shard merge")
        check_oracle(args.check_oracle)
        return
    if len(args.shards) != 2 or args.output is None:
        parser.error("merge requires two shard paths and --output")
    started = time.perf_counter()

    loaded = [load_shard(path) for path in args.shards]
    first_metadata = loaded[0][0]["metadata"]
    identity_keys = (
        "model",
        "d_model",
        "n_layers",
        "seq_len",
        "n_valid",
        "gate_rows",
        "prompt",
        "prompt_mode",
    )
    for artifact, _, _ in loaded[1:]:
        mismatches = {
            key: (first_metadata.get(key), artifact["metadata"].get(key))
            for key in identity_keys
            if first_metadata.get(key) != artifact["metadata"].get(key)
        }
        if mismatches:
            raise RuntimeError(f"shards used different inputs: {mismatches}")

    ordered = sorted(
        zip(args.shards, loaded),
        key=lambda item: item[1][2]["seed_range"][0],
    )
    seed_ranges = [tuple(item[1][2]["seed_range"]) for item in ordered]
    d_model = int(first_metadata["d_model"])
    if seed_ranges != [(0, 2560), (2560, d_model)]:
        raise RuntimeError(
            f"expected seed ranges 0:2560 and 2560:{d_model}, got "
            f"{seed_ranges}"
        )

    row_parts = []
    row_norm_squares = []
    shard_records = []
    for path, (artifact, run_key, run) in ordered:
        seed_start, seed_end = run["seed_range"]
        if run.get("completed_rows") != seed_end - seed_start:
            raise RuntimeError(
                f"{path}: completed_rows={run.get('completed_rows')} does "
                f"not cover {seed_start}:{seed_end}"
            )
        gate_start, gate_end = run["gate_seed_range"]
        expected_gate_range = (
            min(seed_start, int(first_metadata["gate_rows"])),
            min(seed_end, int(first_metadata["gate_rows"])),
        )
        if (gate_start, gate_end) != expected_gate_range:
            raise RuntimeError(
                f"{path}: gate range {gate_start}:{gate_end}, expected "
                f"{expected_gate_range[0]}:{expected_gate_range[1]}"
            )
        rows = run["gate_rows"]
        row_parts.append((gate_start, gate_end, rows))
        row_norm_squares.append(run["row_norms"].double().square())

        bitexact_passed = run["timing"].get("shard_bitexact_passed")
        if gate_end > gate_start:
            if bitexact_passed is not True:
                raise RuntimeError(
                    f"{path}: gate-owning shard lacks bit-exact pass"
                )
            base_key = run_key.split(":seeds", 1)[0]
            reference = artifact.get("runs", {}).get(base_key, {}).get(
                "gate_rows"
            )
            if not torch.is_tensor(reference) or not torch.equal(
                rows, reference[:, gate_start:gate_end]
            ):
                raise RuntimeError(
                    f"{path}: merged bit-exact oracle comparison failed"
                )
        shard_records.append(
            {
                "path": str(path),
                "run_key": run_key,
                "seed_range": list(run["seed_range"]),
                "gate_seed_range": list(run["gate_seed_range"]),
                "e2e_seconds_per_prompt": run["timing"][
                    "e2e_seconds_per_prompt"
                ],
                "gate": run["timing"]["gate"],
                "gate_passed": run["timing"]["gate_passed"],
                "shard_bitexact_passed": bitexact_passed,
            }
        )

    gate_start, gate_end, gate_rows = concat_sharded_rows(row_parts)
    expected_gate_end = int(first_metadata["gate_rows"])
    if (gate_start, gate_end) != (0, expected_gate_end):
        raise RuntimeError(
            f"merged gate range is {gate_start}:{gate_end}, expected "
            f"0:{expected_gate_end}"
        )
    row_norms = torch.stack(row_norm_squares).sum(dim=0).sqrt().float()
    parallel_seconds = max(
        float(record["e2e_seconds_per_prompt"])
        for record in shard_records
    )
    merge_seconds = time.perf_counter() - started
    timing = {
        "parallel_compute_seconds": parallel_seconds,
        "merge_seconds": merge_seconds,
        "wall_seconds": parallel_seconds + merge_seconds,
        "formula": "max(shard e2e_seconds_per_prompt) + merge_seconds",
    }
    combined = {
        "schema": 1,
        "kind": "seed_shard_merge",
        "metadata": first_metadata,
        "seed_range": [0, d_model],
        "completed_rows": d_model,
        "gate_seed_range": [gate_start, gate_end],
        "gate_rows": gate_rows,
        "row_norms": row_norms,
        "overlap_rows": 0,
        "overlap_asserted": True,
        "shards": shard_records,
        "timing": timing,
    }
    atomic_save(combined, args.output)
    emit(
        "gate",
        gate="seed_shard_merge",
        asserted=True,
        passed=True,
        seed_ranges=[list(value) for value in seed_ranges],
        gate_seed_range=[gate_start, gate_end],
        overlap_rows=0,
        shard0_oracle_bitexact=True,
    )
    emit(
        "timing",
        phase="seed_shard_summary",
        output=str(args.output),
        **timing,
    )


if __name__ == "__main__":
    main()
