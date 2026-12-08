#!/usr/bin/env python3
"""Measure the honest DeltaNet-1.3B taped-to-analytic baseline ladder.

This runner deliberately imports (without modifying) the DeltaNet port so that
model loading, valid positions, taped row construction, analytic replay, and
the 23-boundary comparator have one implementation.  It runs one warm prompt
and three timed prompts from the frozen corpus for every reported measurement.
"""

from __future__ import annotations

import argparse
import gc
import importlib
import importlib.util
import inspect
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Mapping


HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent.parent
PORT_PATH = WORKSPACE / "prototypes/deltanet-port/extract.py"
DEFAULT_PROMPTS = WORKSPACE / "experiments/prompts_wikitext103_810.json"
DEFAULT_OUTPUT = HERE / "artifacts/ladder_deltanet_summary.json"
MODEL = "fla-hub/delta_net-1.3B-100B"
SEQ_LEN = 128
SKIP_FIRST = 16
WARMUP_PROMPTS = 1
TIMED_PROMPTS = 3
WIDTHS = (8, 16, 32)
ROW_TOLERANCE = 2.0e-2
# Keep the established baseline-ladder roofline convention (the measured
# H200 GEMM peak used by summarize_ladder.py), rather than changing schemas.
H200_BF16_PEAK_TFLOPS = 556.0


def emit(kind: str, **values: Any) -> None:
    print(json.dumps({"kind": kind, **values}, sort_keys=True), flush=True)


def load_port() -> Any:
    """Load the read-only port as a module from its canonical path."""
    spec = importlib.util.spec_from_file_location("jlens_deltanet_port", PORT_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not import DeltaNet port from {PORT_PATH}")
    module = importlib.util.module_from_spec(spec)
    # Dataclasses resolve annotations through sys.modules while executing.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def configure_numerics(torch: Any, port: Any) -> None:
    port.configure_ieee_fp32()
    if torch.backends.cuda.matmul.allow_tf32:
        raise AssertionError("TF32 must remain disabled for every ladder rung")
    if torch.get_float32_matmul_precision() != "highest":
        raise AssertionError("float32 matmul precision must be 'highest'")


def load_frozen_prompts(path: Path) -> tuple[list[str], dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        frozen = json.load(handle)
    prompts = frozen.get("prompts")
    required = WARMUP_PROMPTS + TIMED_PROMPTS
    if not isinstance(prompts, list) or len(prompts) < required:
        raise RuntimeError(f"{path} must contain at least {required} prompts")
    selected = prompts[:required]
    if not all(isinstance(prompt, str) for prompt in selected):
        raise TypeError("frozen prompt entries must be strings")
    return selected, {
        "path": str(path),
        "loader": frozen.get("loader"),
        "selection": f"first {required} frozen prompts (1 warmup + 3 timed)",
    }


def unwrap_block(block: Any) -> Any:
    return getattr(block, "_orig_mod", block)


def audit_fla_chunk_backend(model: Any) -> dict[str, Any]:
    """Prove that the reference tape already reaches FLA's chunk backward."""
    chunk_module = importlib.import_module("fla.ops.delta_rule.chunk")
    backward = getattr(chunk_module, "chunk_delta_rule_bwd", None)
    function = getattr(chunk_module, "ChunkDeltaRuleFunction", None)
    if backward is None or function is None:
        raise RuntimeError("installed FLA lacks DeltaNet chunk backward symbols")
    modes = []
    mixer_types = []
    for block in model.layers:
        mixer = unwrap_block(block).attn
        modes.append(str(mixer.mode))
        mixer_types.append(type(mixer).__name__)
    if set(modes) != {"chunk"} or set(mixer_types) != {"DeltaNet"}:
        raise RuntimeError(
            f"expected 24 pure DeltaNet chunk blocks, got modes={set(modes)}, "
            f"types={set(mixer_types)}"
        )
    backward_source = inspect.getsourcefile(backward)
    return {
        "blocks": len(modes),
        "mixer": "DeltaNet",
        "mode": "chunk",
        "autograd_function": f"{function.__module__}.{function.__name__}",
        "backward": f"{backward.__module__}.{backward.__name__}",
        "backward_source": backward_source,
        "reference_already_uses_fused_chunk_backward": True,
    }


def compile_blocks(torch: Any, model: Any) -> None:
    for index in range(len(model.layers)):
        model.layers[index] = torch.compile(
            model.layers[index], mode="default", dynamic=False
        )


def full_taped_rows(
    torch: Any, port: Any, model: Any, prompt: str, dim_batch: int
) -> tuple[Any, dict[str, Any]]:
    """Port reference-row driver, extended from gate rows to all d rows."""
    started = time.perf_counter()
    ids = model.encode(prompt, max_length=SEQ_LEN)
    if int(ids.shape[1]) != SEQ_LEN:
        raise AssertionError(f"expected {SEQ_LEN} tokens, got {ids.shape[1]}")
    handles: list[Any] = []
    try:
        port.sync()
        with torch.enable_grad():
            forward_started = time.perf_counter()
            activations, handles = port.graph_capture(
                model, ids.expand(dim_batch, -1)
            )
            port.sync()
            forward_seconds = time.perf_counter() - forward_started
            rows, backward_seconds, batch_seconds = port.official_taped_rows(
                activations, model, model.d_model, dim_batch
            )
        port.sync()
        seconds = time.perf_counter() - started
    finally:
        for handle in handles:
            handle.remove()
    del activations
    return rows, {
        "seconds": seconds,
        "forward_seconds": forward_seconds,
        "backward_seconds": backward_seconds,
        "backward_passes": len(batch_seconds),
        "seq_len": int(ids.shape[1]),
        "n_valid": int(port.valid_positions(ids.shape[1]).numel()),
    }


def compare_to_reference(
    port: Any,
    actual: Any,
    expected: Any,
    *,
    config: str,
    prompt_index: int,
) -> dict[str, Any]:
    gate = f"ladder_rows::{config}::prompt_{prompt_index}"
    result = port.compare_rows(
        actual,
        expected,
        gate=gate,
        reference="same-prompt-full-d-taped-reference",
        asserted=True,
        tolerance=ROW_TOLERANCE,
    )
    if result["passed"] is not True:
        raise AssertionError(f"{gate} left the 23-seam envelope: {result}")
    return result


def weight_shape_flops(model: Any, dim_batch: int) -> dict[str, Any]:
    """Dense projection FLOPs derived from the checkpoint's weight shapes."""
    per_token_macs = 0
    names = ("q_proj", "k_proj", "v_proj", "b_proj", "o_proj")
    for wrapped in model.layers:
        block = unwrap_block(wrapped)
        per_token_macs += sum(
            int(getattr(block.attn, name).weight.numel()) for name in names
        )
        per_token_macs += sum(
            int(getattr(block.mlp, name).weight.numel())
            for name in ("gate_proj", "up_proj", "down_proj")
        )
    forward_flops_per_example = 2 * SEQ_LEN * per_token_macs
    backward_passes = math.ceil(model.d_model / dim_batch)
    per_prompt_flops = (
        forward_flops_per_example * dim_batch * (backward_passes + 1)
    )
    return {
        "method": "checkpoint projection weight shapes",
        "formula": "2*S*sum(projection_weight_numel)*B*(ceil(d/B)+1)",
        "per_token_macs": per_token_macs,
        "forward_flops_per_example": forward_flops_per_example,
        "backward_passes": backward_passes,
        "per_prompt_flops": per_prompt_flops,
    }


def clean_cuda(torch: Any) -> None:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()


def run_taped_config(
    *,
    torch: Any,
    port: Any,
    prompts: list[str],
    config: str,
    dim_batch: int,
    compile_enabled: bool,
    reference_rows: list[Any] | None,
    keep_rows: bool,
) -> dict[str, Any]:
    load_started = time.perf_counter()
    hf_model, _tokenizer, model = port.load_model(MODEL)
    configure_numerics(torch, port)
    geometry = port.geometry(model)
    backend = audit_fla_chunk_backend(model)
    if compile_enabled:
        compile_blocks(torch, model)
    port.sync()
    load_seconds = time.perf_counter() - load_started
    flops = weight_shape_flops(model, dim_batch)
    emit(
        "config",
        model=MODEL,
        config=config,
        dim_batch=dim_batch,
        compile=compile_enabled,
        tf32=False,
        max_seq_len=SEQ_LEN,
        skip_first=SKIP_FIRST,
        valid_positions="16..T-2",
        warmup_prompts=WARMUP_PROMPTS,
        timed_prompts=TIMED_PROMPTS,
    )
    emit(
        "environment",
        model=MODEL,
        config=config,
        load_seconds=load_seconds,
        geometry=geometry,
        delta_backend=backend,
    )
    emit("flops_model", model=MODEL, config=config, dim_batch=dim_batch, **flops)

    # Full warmup includes lazy CUDA loading, Triton autotuning, and AOTAutograd.
    warm_rows, _ = full_taped_rows(torch, port, model, prompts[0], dim_batch)
    del warm_rows
    clean_cuda(torch)
    emit("warmup_complete", model=MODEL, config=config, prompt_index=0)

    results: list[dict[str, Any]] = []
    saved_rows: list[Any] = []
    gate_worst = 0.0
    for prompt_index, prompt in enumerate(prompts[1:], start=1):
        clean_cuda(torch)
        torch.cuda.reset_peak_memory_stats()
        rows, timing = full_taped_rows(torch, port, model, prompt, dim_batch)
        # Print the comparator for the reference too: its exact self-check
        # makes the per-rung numerical guard explicit rather than implicit.
        expected = (
            rows
            if reference_rows is None
            else reference_rows[prompt_index - 1]
        )
        gate = compare_to_reference(
            port,
            rows,
            expected,
            config=config,
            prompt_index=prompt_index,
        )
        gate_worst = max(gate_worst, float(gate["worst_rel_fro"]))
        record = {
            "kind": "prompt",
            "model": MODEL,
            "config": config,
            "prompt_index": prompt_index,
            "dim_batch": dim_batch,
            "compile": compile_enabled,
            **timing,
            "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
            "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
            "row_gate_passed": gate["passed"],
            "row_gate_worst_rel_fro": gate["worst_rel_fro"],
        }
        print(json.dumps(record, sort_keys=True), flush=True)
        results.append(record)
        if keep_rows:
            saved_rows.append(rows)
        else:
            del rows

    seconds = [float(record["seconds"]) for record in results]
    summary = {
        "config": config,
        "status": "measured",
        "n_prompts": len(results),
        "dim_batch": dim_batch,
        "compile": compile_enabled,
        "median_seconds": statistics.median(seconds),
        "min_seconds": min(seconds),
        "max_seconds": max(seconds),
        "peak_allocated_gib": max(record["peak_allocated_gib"] for record in results),
        "per_prompt_flops": flops["per_prompt_flops"],
        "row_gate_passed": True,
        "row_gate_worst_rel_fro": gate_worst,
        "backend": backend,
    }
    emit("summary", model=MODEL, **summary)
    del model, hf_model
    clean_cuda(torch)
    return {"summary": summary, "rows": saved_rows}


def analytic_prompt(torch: Any, port: Any, model: Any, prompt: str) -> tuple[Any, dict[str, Any]]:
    ids = model.encode(prompt, max_length=SEQ_LEN)
    if int(ids.shape[1]) != SEQ_LEN:
        raise AssertionError(f"expected {SEQ_LEN} tokens, got {ids.shape[1]}")
    total_started = time.perf_counter()
    capture = port.phase0_capture(model, ids)
    caches, cache_seconds = port.build_phase_caches(model, capture)
    warm = port.make_cotangent(8, capture.seq_len, model.d_model, torch.bfloat16)
    port.block_pullback(warm, caches[model.n_layers - 1], model.layers[-1], fp32=False)
    del warm
    port.sync()
    with port.cuda_timer() as elapsed:
        rows = port.analytic_sweep(
            model,
            caches,
            rows=model.d_model,
            seq_len=capture.seq_len,
            fp32=False,
            emit_blocks=False,
        )
    reverse_seconds = elapsed()
    port.sync()
    total_seconds = time.perf_counter() - total_started
    del caches, capture
    return rows, {
        # This is the scope of the existing 5.21-second port number.
        "seconds": reverse_seconds,
        "reverse_seconds": reverse_seconds,
        "end_to_end_seconds": total_seconds,
        "cache_build_seconds": cache_seconds,
        "timing_scope": "reverse sweep; excludes phase0 capture and cache build",
    }


def run_analytic_port(
    torch: Any, port: Any, prompts: list[str], reference_rows: list[Any]
) -> dict[str, Any]:
    hf_model, _tokenizer, model = port.load_model(MODEL)
    configure_numerics(torch, port)
    port.geometry(model)
    backend = audit_fla_chunk_backend(model)
    emit(
        "config",
        model=MODEL,
        config="analytic-port",
        tf32=False,
        max_seq_len=SEQ_LEN,
        skip_first=SKIP_FIRST,
        warmup_prompts=1,
        timed_prompts=3,
        timing_scope="same as existing 5.21 s: reverse sweep only",
    )
    warm_rows, _ = analytic_prompt(torch, port, model, prompts[0])
    del warm_rows
    clean_cuda(torch)
    emit("warmup_complete", model=MODEL, config="analytic-port", prompt_index=0)

    records = []
    worst = 0.0
    for prompt_index, prompt in enumerate(prompts[1:], start=1):
        clean_cuda(torch)
        torch.cuda.reset_peak_memory_stats()
        rows, timing = analytic_prompt(torch, port, model, prompt)
        gate = compare_to_reference(
            port,
            rows,
            reference_rows[prompt_index - 1],
            config="analytic-port",
            prompt_index=prompt_index,
        )
        worst = max(worst, float(gate["worst_rel_fro"]))
        record = {
            "kind": "prompt",
            "model": MODEL,
            "config": "analytic-port",
            "prompt_index": prompt_index,
            **timing,
            "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
            "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
            "row_gate_passed": gate["passed"],
            "row_gate_worst_rel_fro": gate["worst_rel_fro"],
        }
        print(json.dumps(record, sort_keys=True), flush=True)
        records.append(record)
        del rows
    reverse = [float(record["reverse_seconds"]) for record in records]
    end_to_end = [float(record["end_to_end_seconds"]) for record in records]
    # The timed analytic scope excludes phase-0 forward/cache construction and
    # applies the dense shell weights to all d cotangents once.  Do not count
    # the excluded capture as the extra "+1" used by taped replay's model.
    taped_shape_flops = weight_shape_flops(model, model.d_model)
    analytic_flops = (
        taped_shape_flops["forward_flops_per_example"] * model.d_model
    )
    summary = {
        "config": "analytic-port",
        "status": "measured",
        "n_prompts": len(records),
        "dim_batch": model.d_model,
        "compile": False,
        "median_seconds": statistics.median(reverse),
        "median_end_to_end_seconds": statistics.median(end_to_end),
        "min_seconds": min(reverse),
        "max_seconds": max(reverse),
        "peak_allocated_gib": max(record["peak_allocated_gib"] for record in records),
        "per_prompt_flops": analytic_flops,
        "row_gate_passed": True,
        "row_gate_worst_rel_fro": worst,
        "backend": backend,
        "timing_scope": "reverse sweep; excludes phase0 capture and cache build",
    }
    emit("summary", model=MODEL, **summary)
    del model, hf_model
    clean_cuda(torch)
    return summary


def failed_summary(config: str, exc: BaseException, **values: Any) -> dict[str, Any]:
    result = {
        "config": config,
        "status": "failed",
        "median_seconds": None,
        "error_type": type(exc).__name__,
        "error": str(exc),
        **values,
    }
    emit("rung_failed", model=MODEL, **result)
    return result


def public_row(summary: Mapping[str, Any], reference_seconds: float) -> dict[str, Any]:
    seconds = summary.get("median_seconds")
    flops = summary.get("per_prompt_flops")
    achieved = (
        float(flops) / float(seconds) / 1e12
        if seconds is not None and flops is not None
        else None
    )
    return {
        "model": MODEL,
        "config": summary["config"],
        "status": summary.get("status", "measured"),
        "n_prompts": summary.get("n_prompts", 0),
        "median_seconds": seconds,
        "speedup_vs_reference": (
            reference_seconds / float(seconds) if seconds is not None else None
        ),
        # Compatibility with the established ladder_summary.json schema.
        "speedup_vs_official_default": (
            reference_seconds / float(seconds) if seconds is not None else None
        ),
        "peak_allocated_gib": summary.get("peak_allocated_gib"),
        "per_prompt_flops": flops,
        "per_prompt_pflops": None if flops is None else float(flops) / 1e15,
        "achieved_tflops": achieved,
        "roofline_fraction": None if achieved is None else achieved / H200_BF16_PEAK_TFLOPS,
        "dim_batch": summary.get("dim_batch"),
        "compile": summary.get("compile"),
        "row_gate_passed": summary.get("row_gate_passed"),
        "row_gate_worst_rel_fro": summary.get("row_gate_worst_rel_fro"),
        **(
            {"median_end_to_end_seconds": summary["median_end_to_end_seconds"]}
            if "median_end_to_end_seconds" in summary
            else {}
        ),
        **(
            {"note": summary["note"]} if "note" in summary else {}
        ),
        **(
            {"error": summary["error"]} if "error" in summary else {}
        ),
    }


def write_json_atomic(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def schema_preview() -> dict[str, Any]:
    row = {
        "model": MODEL,
        "config": "<reference | + dim-batch | + fused kernel bwd | + per-block compile | tuned-replay | analytic-port>",
        "status": "<measured | failed>",
        "n_prompts": 3,
        "median_seconds": "<float|null>",
        "speedup_vs_reference": "<float|null>",
        "speedup_vs_official_default": "<float|null>",
        "peak_allocated_gib": "<float|null>",
        "per_prompt_flops": "<float|null>",
        "per_prompt_pflops": "<float|null>",
        "achieved_tflops": "<float|null>",
        "roofline_fraction": "<float|null>",
        "dim_batch": "<int|null>",
        "compile": "<bool|null>",
        "row_gate_passed": "<true|'reference'|null>",
        "row_gate_worst_rel_fro": "<float|null>",
    }
    return {
        "schema": 1,
        "model": MODEL,
        "estimand": {"seq_len": 128, "skip_first": 16, "valid_positions": "16..T-2", "boundaries": 23, "rows": 2048},
        "corpus": {"warmup_prompts": 1, "timed_prompts": 3},
        "dim_batch_sweep": [{"dim_batch": "<8|16|32>", "median_seconds": "<float|null>", "status": "<measured|failed>"}],
        "rows": [row],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prompts-file",
        type=Path,
        default=Path(os.environ.get("PROMPTS_FILE", DEFAULT_PROMPTS)),
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--print-schema", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.print_schema:
        print(json.dumps(schema_preview(), indent=2))
        return

    import torch

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required; run this benchmark on one H200")
    port = load_port()
    configure_numerics(torch, port)
    prompts, corpus = load_frozen_prompts(args.prompts_file)
    emit(
        "provenance",
        model=MODEL,
        port_source=str(PORT_PATH),
        reference_row_driver="extract.py::official_taped_rows",
        analytic_driver="extract.py::analytic_sweep",
        comparator="extract.py::compare_rows",
        corpus=corpus,
        tf32=torch.backends.cuda.matmul.allow_tf32,
        float32_matmul_precision=torch.get_float32_matmul_precision(),
    )

    reference_run = run_taped_config(
        torch=torch,
        port=port,
        prompts=prompts,
        config="reference",
        dim_batch=8,
        compile_enabled=False,
        reference_rows=None,
        keep_rows=True,
    )
    references = reference_run["rows"]
    reference_summary = reference_run["summary"]

    width_results: dict[int, dict[str, Any]] = {8: reference_summary}
    for width in (16, 32):
        try:
            width_results[width] = run_taped_config(
                torch=torch,
                port=port,
                prompts=prompts,
                config=f"dim-batch-{width}-sweep",
                dim_batch=width,
                compile_enabled=False,
                reference_rows=references,
                keep_rows=False,
            )["summary"]
        except (torch.OutOfMemoryError, RuntimeError) as exc:
            width_results[width] = failed_summary(
                f"dim-batch-{width}-sweep", exc, dim_batch=width, compile=False
            )
            clean_cuda(torch)
    successful_widths = {
        width: result
        for width, result in width_results.items()
        if result.get("median_seconds") is not None
    }
    if not successful_widths:
        raise RuntimeError("all dimension-batch widths failed")
    best_width, best_width_measurement = min(
        successful_widths.items(), key=lambda item: float(item[1]["median_seconds"])
    )
    dim_batch_summary = dict(best_width_measurement)
    dim_batch_summary.update(
        {
            "config": "+ dim-batch",
            "dim_batch": best_width,
            "note": f"best measured width from {WIDTHS}",
        }
    )

    # This is a deliberately repeated measurement: the audit proves that the
    # reference and width sweep already use this kernel, so any difference is
    # run-to-run noise rather than a backend change.
    fused_summary = run_taped_config(
        torch=torch,
        port=port,
        prompts=prompts,
        config="+ fused kernel bwd",
        dim_batch=best_width,
        compile_enabled=False,
        reference_rows=references,
        keep_rows=False,
    )["summary"]
    fused_summary["note"] = (
        "audit/no-op: reference already invokes fla.ops.delta_rule chunk backward"
    )

    try:
        compile_summary = run_taped_config(
            torch=torch,
            port=port,
            prompts=prompts,
            config="+ per-block compile",
            dim_batch=best_width,
            compile_enabled=True,
            reference_rows=references,
            keep_rows=False,
        )["summary"]
    except (torch.OutOfMemoryError, RuntimeError) as exc:
        compile_summary = failed_summary(
            "+ per-block compile", exc, dim_batch=best_width, compile=True
        )
        clean_cuda(torch)

    candidates = [fused_summary]
    if compile_summary.get("median_seconds") is not None:
        candidates.append(compile_summary)
    winning_composition = min(
        candidates, key=lambda item: float(item["median_seconds"])
    )
    tuned_compile = bool(winning_composition.get("compile", False))
    tuned_summary = run_taped_config(
        torch=torch,
        port=port,
        prompts=prompts,
        config="tuned-replay",
        dim_batch=best_width,
        compile_enabled=tuned_compile,
        reference_rows=references,
        keep_rows=False,
    )["summary"]
    tuned_summary["note"] = (
        f"best composition selected from measured rungs: dim_batch={best_width}, "
        f"FLA chunk backward, compile={tuned_compile}"
    )

    analytic_summary = run_analytic_port(torch, port, prompts, references)
    reference_seconds = float(reference_summary["median_seconds"])
    primary = [
        reference_summary,
        dim_batch_summary,
        fused_summary,
        compile_summary,
        tuned_summary,
        analytic_summary,
    ]
    artifact = {
        "schema": 1,
        "model": MODEL,
        "estimand": {
            "seq_len": SEQ_LEN,
            "skip_first": SKIP_FIRST,
            "valid_positions": "16..T-2",
            "boundaries": 23,
            "rows": 2048,
            "row_tolerance": ROW_TOLERANCE,
        },
        "corpus": corpus,
        "numerics": {
            "allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
        },
        "peak_tflops": H200_BF16_PEAK_TFLOPS,
        "dim_batch_sweep": [
            public_row(width_results[width], reference_seconds) for width in WIDTHS
        ],
        "selection": {
            "best_dim_batch": best_width,
            "compile_kept": tuned_compile,
            "tuned_replay_composition": tuned_summary["note"],
        },
        "rows": [public_row(result, reference_seconds) for result in primary],
    }
    write_json_atomic(args.output, artifact)
    emit("artifact", path=str(args.output), rows=len(artifact["rows"]))
    print(json.dumps(artifact, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
