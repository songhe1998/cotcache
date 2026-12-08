#!/usr/bin/env python3
"""Print a head-to-head comparison of two corpus timing JSONL files."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any


def read_timing(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    records = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    prompts = [
        record for record in records if record.get("kind") == "prompt_timing"
    ]
    summaries = [record for record in records if record.get("kind") == "summary"]
    if len(summaries) != 1:
        raise ValueError(f"{path}: expected exactly one summary line")
    summary = summaries[0]
    if len(prompts) != int(summary["n_prompts"]):
        raise ValueError(
            f"{path}: {len(prompts)} prompt lines but summary says "
            f"{summary['n_prompts']}"
        )
    return summary, prompts


def drift_check(prompts: list[dict[str, Any]]) -> tuple[float, float, bool]:
    values = [float(record["seconds"]) for record in prompts]
    steady = values[1:] if len(values) > 1 else values
    median = statistics.median(steady)
    drift_pct = 100.0 * (values[-1] / median - 1.0)
    return median, drift_pct, abs(drift_pct) <= 3.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    args = parser.parse_args()

    loaded = [read_timing(args.first), read_timing(args.second)]
    by_engine = {summary["engine"]: (summary, prompts) for summary, prompts in loaded}
    required = {"tuned-replay", "cc-v2"}
    if set(by_engine) != required:
        raise ValueError(
            f"expected engines {sorted(required)}, got {sorted(by_engine)}"
        )

    tuned, tuned_prompts = by_engine["tuned-replay"]
    cc, cc_prompts = by_engine["cc-v2"]
    tuned_indices = [record.get("corpus_index") for record in tuned_prompts]
    cc_indices = [record.get("corpus_index") for record in cc_prompts]
    tuned_prompts_used = [
        (record.get("corpus_index"), record.get("prompt_sha256"))
        for record in tuned_prompts
    ]
    cc_prompts_used = [
        (record.get("corpus_index"), record.get("prompt_sha256"))
        for record in cc_prompts
    ]
    if tuned_prompts_used != cc_prompts_used:
        raise ValueError(
            "inputs do not contain the same prompts: "
            f"tuned-replay={tuned_prompts_used}, cc-v2={cc_prompts_used}"
        )
    failed_gates = [
        record.get("corpus_index")
        for record in cc_prompts
        if record.get("gate_passed") is not True
    ]
    if failed_gates:
        raise ValueError(f"cc-v2 gate failures at corpus prompts {failed_gates}")

    print(
        f"prompts: {len(tuned_prompts)} "
        f"(corpus indices {tuned_indices[0]}..{tuned_indices[-1]})"
    )
    print(
        "median ratio (tuned-replay / cc-v2): "
        f"{float(tuned['per_prompt_median']) / float(cc['per_prompt_median']):.4f}x"
    )
    print(
        "total-wall ratio (tuned-replay / cc-v2): "
        f"{float(tuned['total_seconds']) / float(cc['total_seconds']):.4f}x"
    )
    for engine, prompts in (
        ("tuned-replay", tuned_prompts),
        ("cc-v2", cc_prompts),
    ):
        steady, drift_pct, passed = drift_check(prompts)
        print(
            f"drift {engine}: last vs steady-state median "
            f"({steady:.3f}s) = {drift_pct:+.2f}%; "
            f"within 3%: {'YES' if passed else 'NO'}"
        )


if __name__ == "__main__":
    main()
