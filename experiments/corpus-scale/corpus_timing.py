#!/usr/bin/env python3
"""Shared JSONL and frozen-corpus helpers for corpus timing jobs."""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path
from typing import Any, Iterable, TextIO


MAX_PROMPTS = 810


def validate_n_prompts(value: int) -> int:
    if not 1 <= value <= MAX_PROMPTS:
        raise ValueError(f"N_PROMPTS must be in [1, {MAX_PROMPTS}], got {value}")
    return value


def load_frozen_prompts(path: Path) -> tuple[list[str], dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        frozen = json.load(handle)
    if not isinstance(frozen, dict):
        raise ValueError(f"{path}: expected a JSON object")

    # The checked-in materializer writes `prompts`; accept `corpus` as a list
    # as well because newer frozen files use that name.  A string-valued
    # `corpus` is provenance, not the materialized records.
    prompts = frozen.get("prompts")
    if prompts is None and isinstance(frozen.get("corpus"), list):
        prompts = frozen["corpus"]
    if not isinstance(prompts, list) or not all(
        isinstance(prompt, str) for prompt in prompts
    ):
        raise ValueError(
            f"{path}: expected materialized strings in `prompts` or `corpus`"
        )
    return prompts, frozen


def percentile(values: Iterable[float], probability: float) -> float:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        raise ValueError("cannot take a percentile of no values")
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def timing_summary(engine: str, seconds: Iterable[float]) -> dict[str, Any]:
    values = [float(value) for value in seconds]
    if not values:
        raise ValueError("cannot summarize no prompt timings")
    steady = values[1:] if len(values) > 1 else values
    steady_median = statistics.median(steady)
    drift_pct = 100.0 * (values[-1] / steady_median - 1.0)
    return {
        "kind": "summary",
        "engine": engine,
        "n_prompts": len(values),
        "total_seconds": sum(values),
        "per_prompt_median": statistics.median(values),
        "per_prompt_mean": statistics.fmean(values),
        "per_prompt_p90": percentile(values, 0.90),
        "first_prompt_s": values[0],
        "last_prompt_s": values[-1],
        "drift_pct": drift_pct,
    }


def write_jsonl_line(handle: TextIO, record: dict[str, Any]) -> None:
    handle.write(json.dumps(record, sort_keys=True) + "\n")
    handle.flush()
