from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Callable

import torch


PAIRS = (
    ("a", "b"),
    ("a", "c"),
    ("b", "c"),
    ("a", "d"),
    ("b", "d"),
    ("c", "d"),
)
COMPONENTS = ("dq", "dk", "dv", "dg", "dbeta", "d_x")
CORE_COMPONENTS = COMPONENTS[:-1]
POSITION_BANDS = (
    ("[0:16)", 0, 16),
    ("[16:64)", 16, 64),
    ("[64:127)", 64, 127),
    ("{127}", 127, 128),
)


def emit(kind: str, **values: object) -> None:
    print(json.dumps({"kind": kind, **values}, sort_keys=True), flush=True)


@torch.no_grad()
def tensor_metrics(
    actual: torch.Tensor, expected: torch.Tensor
) -> dict[str, float | bool | int]:
    if actual.shape != expected.shape:
        raise ValueError(
            f"shape mismatch: {tuple(actual.shape)} != {tuple(expected.shape)}"
        )
    if actual.numel() == 0:
        return {
            "rel_fro": 0.0,
            "cosine": 1.0,
            "max_abs": 0.0,
            "equal": True,
            "numel": 0,
        }
    af = actual.float()
    ef = expected.float()
    difference = af - ef
    a_norm = torch.linalg.vector_norm(af)
    e_norm = torch.linalg.vector_norm(ef)
    denominator = e_norm.clamp_min(1e-30)
    cosine_denominator = (a_norm * e_norm).clamp_min(1e-30)
    return {
        "rel_fro": float(
            (torch.linalg.vector_norm(difference) / denominator).item()
        ),
        "cosine": float(
            ((af.reshape(-1) @ ef.reshape(-1)) / cosine_denominator).item()
        ),
        "max_abs": float(difference.abs().max().item()),
        "equal": bool(torch.equal(actual, expected)),
        "numel": actual.numel(),
    }


def comparison_tensor(
    dump: dict[str, Any], path: str, component: str
) -> tuple[torch.Tensor, str]:
    if component == "d_x":
        return dump["paths"][path][component], "boundary-after-invalid-mask"
    native = dump.get("native_core_grads")
    if native is not None:
        return native[path][component], "native-core-gradient"
    return dump["paths"][path][component], "shell-cast-core-gradient"


def compare_dump(
    dump: dict[str, Any],
    emit_fn: Callable[..., None] = emit,
) -> dict[str, Any]:
    if int(dump.get("schema", -1)) != 1:
        raise ValueError(f"unsupported DIAG schema: {dump.get('schema')}")
    paths = dump.get("paths", {})
    missing_paths = sorted(set("abcd") - set(paths))
    if missing_paths:
        raise ValueError(f"missing DIAG paths: {missing_paths}")

    records: dict[tuple[str, str], dict[str, float | bool | int]] = {}
    pair_scores = {}
    all_pairwise_equal = True
    for left, right in PAIRS:
        pair = f"{left}-{right}"
        pair_scores[pair] = 0.0
        for component in COMPONENTS:
            actual, tier = comparison_tensor(dump, left, component)
            expected, expected_tier = comparison_tensor(
                dump, right, component
            )
            if tier != expected_tier:
                raise ValueError(
                    f"{pair} {component}: tier mismatch "
                    f"{tier!r} != {expected_tier!r}"
                )
            value = tensor_metrics(actual, expected)
            records[(pair, component)] = value
            pair_scores[pair] = max(
                pair_scores[pair], float(value["rel_fro"])
            )
            all_pairwise_equal = (
                all_pairwise_equal and bool(value["equal"])
            )
            emit_fn(
                "diag_comparison",
                block=dump.get("block"),
                pair=pair,
                component=component,
                tier=tier,
                **value,
            )

    worst_pair = max(
        pair_scores, key=lambda pair: (pair_scores[pair], pair)
    )
    emit_fn(
        "diag_worst_pair",
        block=dump.get("block"),
        pair=worst_pair,
        worst_component_rel_fro=pair_scores[worst_pair],
    )
    left, right = worst_pair.split("-")
    for component in COMPONENTS:
        actual, tier = comparison_tensor(dump, left, component)
        expected, _ = comparison_tensor(dump, right, component)
        if actual.ndim < 2:
            raise ValueError(
                f"{worst_pair} {component}: no position axis in "
                f"shape {tuple(actual.shape)}"
            )
        length = actual.shape[1]
        for band, start, stop in POSITION_BANDS:
            bounded_start = min(start, length)
            bounded_stop = min(stop, length)
            value = tensor_metrics(
                actual[:, bounded_start:bounded_stop],
                expected[:, bounded_start:bounded_stop],
            )
            emit_fn(
                "diag_band_comparison",
                block=dump.get("block"),
                pair=worst_pair,
                component=component,
                tier=tier,
                band=band,
                effective_range=[bounded_start, bounded_stop],
                **value,
            )

    worst_core_component = max(
        CORE_COMPONENTS,
        key=lambda component: (
            float(records[(worst_pair, component)]["rel_fro"]),
            component,
        ),
    )
    actual, tier = comparison_tensor(dump, left, worst_core_component)
    expected, _ = comparison_tensor(dump, right, worst_core_component)
    if actual.ndim < 3:
        raise ValueError(
            f"{worst_pair} {worst_core_component}: no head axis in "
            f"shape {tuple(actual.shape)}"
        )
    head_values = []
    for head in range(actual.shape[2]):
        value = tensor_metrics(actual[:, :, head], expected[:, :, head])
        head_values.append((float(value["rel_fro"]), head, value))
    for rank, (_, head, value) in enumerate(
        sorted(head_values, reverse=True)[:3], start=1
    ):
        gate = (
            dump.get("primals", {})
            .get("wrapper_raw", {})
            .get("g")
        )
        gate_range = None
        if torch.is_tensor(gate) and gate.ndim >= 2 and head < gate.shape[1]:
            gate_range = {
                "g_min": float(gate[:, head].min().item()),
                "g_max": float(gate[:, head].max().item()),
            }
        emit_fn(
            "diag_head_comparison",
            block=dump.get("block"),
            pair=worst_pair,
            component=worst_core_component,
            tier=tier,
            rank=rank,
            head=head,
            gate_range=gate_range,
            **value,
        )

    for name, statistics in dump.get("norm_stats", {}).items():
        emit_fn(
            "diag_norm_stats",
            block=dump.get("block"),
            tensor=name,
            statistics=statistics,
        )
    emit_fn(
        "diag_input_relations",
        block=dump.get("block"),
        checks=dump.get("input_checks", {}),
    )
    summary = {
        "block": dump.get("block"),
        "worst_pair": worst_pair,
        "worst_pair_rel_fro": pair_scores[worst_pair],
        "worst_core_component": worst_core_component,
        "all_pairwise_equal": all_pairwise_equal,
    }
    emit_fn("diag_compare_summary", **summary)
    return summary


def resolve_dump_path(value: str | None) -> Path:
    path = Path(value or os.environ.get("DIAG_DIR", "diag"))
    if path.is_file():
        return path
    block = os.environ.get("DIAG_BLOCK")
    if block:
        candidate = path / f"diag_block_{int(block)}.pt"
        if candidate.exists():
            return candidate
    candidates = sorted(path.glob("diag_block_*.pt"))
    if len(candidates) != 1:
        raise FileNotFoundError(
            f"expected one DIAG dump under {path}, found {len(candidates)}"
        )
    return candidates[0]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare the four single-block e2e DIAG paths."
    )
    parser.add_argument(
        "dump",
        nargs="?",
        help="diag_block_N.pt or its containing DIAG_DIR",
    )
    args = parser.parse_args()
    path = resolve_dump_path(args.dump)
    dump = torch.load(path, map_location="cpu", weights_only=True)
    emit("diag_compare_input", path=str(path), bytes=path.stat().st_size)
    compare_dump(dump)


if __name__ == "__main__":
    main()
