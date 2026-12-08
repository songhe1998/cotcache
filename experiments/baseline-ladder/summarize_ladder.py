#!/usr/bin/env python3
"""Summarize baseline-ladder JSON-lines logs as Markdown and JSON."""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


EXPERIMENT_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT = EXPERIMENT_DIR / "artifacts" / "ladder_summary.json"
CONFIG_ORDER = {
    name: index
    for index, name in enumerate(
        (
            "official-default",
            "official-no-tax",
            "dim-batch-16",
            "dim-batch-32",
            "fla-backward",
            "compile",
            "fullfast",
        )
    )
}


def parse_json_lines(paths: Iterable[Path]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in paths:
        with path.open(encoding="utf-8", errors="replace") as handle:
            for line_number, line in enumerate(handle, start=1):
                candidate = line.strip()
                if not candidate.startswith("{"):
                    continue
                try:
                    value = json.loads(candidate)
                except json.JSONDecodeError:
                    continue
                if isinstance(value, dict) and "kind" in value:
                    value["_source"] = f"{path}:{line_number}"
                    records.append(value)
    return records


def summarize_records(
    records: Iterable[dict[str, Any]], peak_tflops: float
) -> dict[str, Any]:
    if peak_tflops <= 0:
        raise ValueError("--peak-tflops must be positive")

    prompts: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    flops: dict[tuple[str, str], dict[str, Any]] = {}
    sources: set[str] = set()
    for record in records:
        source = record.get("_source")
        if source:
            sources.add(str(source).rsplit(":", 1)[0])
        kind = record.get("kind")
        model = record.get("model")
        config = record.get("config")
        if not isinstance(model, str) or not isinstance(config, str):
            continue
        key = (model, config)
        if kind == "prompt":
            prompts[key].append(record)
        elif kind == "flops_model":
            previous = flops.get(key)
            if previous is not None and (
                previous.get("per_prompt_flops") != record.get("per_prompt_flops")
            ):
                raise ValueError(f"conflicting FLOP models for {model} / {config}")
            flops[key] = record

    if not prompts:
        raise ValueError("no JSON prompt records found in the supplied logs")

    medians = {
        key: statistics.median(float(item["seconds"]) for item in items)
        for key, items in prompts.items()
    }
    rows: list[dict[str, Any]] = []
    for key in sorted(
        prompts,
        key=lambda item: (item[0], CONFIG_ORDER.get(item[1], len(CONFIG_ORDER)), item[1]),
    ):
        model, config = key
        baseline_key = (model, "official-default")
        if baseline_key not in medians:
            raise ValueError(f"missing official-default baseline for {model}")
        median_seconds = medians[key]
        hbm_gib = max(float(item["peak_allocated_gib"]) for item in prompts[key])
        flop_record = flops.get(key)
        per_prompt_flops = (
            float(flop_record["per_prompt_flops"]) if flop_record is not None else None
        )
        achieved_tflops = (
            per_prompt_flops / median_seconds / 1e12
            if per_prompt_flops is not None
            else None
        )
        roofline_fraction = (
            achieved_tflops / peak_tflops if achieved_tflops is not None else None
        )
        rows.append(
            {
                "model": model,
                "config": config,
                "n_prompts": len(prompts[key]),
                "median_seconds": median_seconds,
                "speedup_vs_official_default": medians[baseline_key] / median_seconds,
                "peak_allocated_gib": hbm_gib,
                "per_prompt_flops": per_prompt_flops,
                "per_prompt_pflops": (
                    per_prompt_flops / 1e15 if per_prompt_flops is not None else None
                ),
                "achieved_tflops": achieved_tflops,
                "roofline_fraction": roofline_fraction,
            }
        )

    return {
        "peak_tflops": peak_tflops,
        "source_logs": sorted(sources),
        "rows": rows,
    }


def format_number(value: float | None, digits: int = 2) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def markdown_table(summary: dict[str, Any]) -> str:
    lines = [
        "| Model | Config | Median s/prompt | Speedup | HBM peak GiB | "
        "Analytic PFLOP | Achieved TFLOP/s | Fraction of roofline |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary["rows"]:
        fraction = row["roofline_fraction"]
        fraction_text = "—" if fraction is None else f"{100 * fraction:.1f}%"
        lines.append(
            f"| {row['model']} | {row['config']} | "
            f"{format_number(row['median_seconds'])} | "
            f"{format_number(row['speedup_vs_official_default'])}× | "
            f"{format_number(row['peak_allocated_gib'])} | "
            f"{format_number(row['per_prompt_pflops'], 3)} | "
            f"{format_number(row['achieved_tflops'], 1)} | {fraction_text} |"
        )
    return "\n".join(lines)


def write_summary(summary: dict[str, Any], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(f"{output}.tmp")
    temporary.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(output)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument(
        "--peak-tflops",
        type=float,
        default=556.0,
        help="measured GEMM peak in TFLOP/s (default: 556)",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    records = parse_json_lines(args.logs)
    summary = summarize_records(records, args.peak_tflops)
    write_summary(summary, args.output)
    print(markdown_table(summary))
    print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()
