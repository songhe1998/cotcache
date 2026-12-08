#!/usr/bin/env python3
"""Time cc-v2 over distinct frozen prompts with prompt-local row gates."""

from __future__ import annotations

import gc
import hashlib
import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

from corpus_timing import (
    load_frozen_prompts,
    timing_summary,
    validate_n_prompts,
    write_jsonl_line,
)


HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent.parent
SWEEP_DIR = WORKSPACE / "prototypes/e2e-analytic-shell"
sys.path.insert(0, str(SWEEP_DIR))
import sweep as engine  # noqa: E402


def prompt_local_gate_rows(model: Any, phase: Any, config: Any) -> Any:
    """Compute exact eager gate rows for one corpus prompt."""
    d_model = model.d_model
    boundaries = model.n_layers - 1
    seq_len = phase.blocks[1].input_x.shape[1]
    active_positions = seq_len - engine.VALID_START - 1
    adjoint = engine.make_cotangent(config.gate_rows, active_positions, d_model, 0)
    rows = engine.torch.zeros(
        boundaries,
        config.gate_rows,
        d_model,
        device="cuda",
        dtype=engine.torch.float32,
    )
    for block in range(model.n_layers - 1, 0, -1):
        layer = model.layers[block]
        cache = phase.blocks[block]
        incoming = adjoint.to(engine.torch.bfloat16)
        outgoing = engine.probe_mlp_reference(layer, cache, incoming)
        adjoint.copy_(outgoing)
        del incoming, outgoing

        incoming = adjoint.to(engine.torch.bfloat16)
        outgoing = engine.autograd_mixer_reference(
            layer,
            cache.input_x,
            cache.tail,
            cache.kwargs,
            incoming,
        )
        adjoint.copy_(outgoing)
        rows[block - 1].copy_(adjoint.mean(dim=1))
        del incoming, outgoing
    engine.sync()
    result = rows.cpu()
    del adjoint, rows
    return result


def run_prompt(
    model: Any,
    jlens: Any,
    ids: Any,
    config: Any,
    compiler: Any,
    *,
    emit_flops: bool,
    run_gate: bool,
) -> dict[str, Any]:
    """Time one all-row sweep. Optionally gate it (outside the timed interval).

    The per-prompt gate runs eager autograd through FLA's fused backward
    (Triton-autotuned); its workspace does not fully release via empty_cache
    and, stacked on the sweep's 135.8-GiB peak, OOMs the NEXT prompt
    (job 20153266). So the gate is OFF by default in the timing loop: exactness
    on WikiText is already evidenced (job 20153266 warmup: worst 0.0182 <=
    0.03) and certified end to end on the repeated and natural prompts (E4).
    This loop measures wall time only.
    """
    engine.sync()
    prompt_start = time.perf_counter()
    capture = engine.phase0_capture(model, ids, jlens)
    phase = engine.build_phase_caches(model, capture, config, compiler)
    if emit_flops:
        engine.emit_flop_model(
            engine.runtime_flop_dimensions(model, capture, phase), config
        )
    (
        candidate_rows,
        stage,
        probes_passed,
        sweep_peak,
        sweep_seconds,
    ) = engine.run_reverse_sweeps(model, capture, phase, config, compiler)
    engine.sync()
    wall_seconds = time.perf_counter() - prompt_start

    gate_status = "off"
    gate_passed: Any = None
    gate_worst: Any = None
    if run_gate:
        # Prove correctness on a WikiText prompt once (the warmup): the row
        # estimand vs an exact prompt-local eager-autograd reference must sit
        # inside the seam-noise envelope. Best-effort — if the eager reference
        # OOMs on top of the resident caches, record and skip; the timing is
        # what this job delivers.
        gc.collect()
        engine.torch.cuda.empty_cache()
        gate_status = "ok"
        try:
            reference_rows = prompt_local_gate_rows(model, phase, config)
            gate = engine.compare_gate_rows(
                candidate_rows,
                reference_rows,
                config=config,
                gate_name="A2_v2_rows",
                tier="prompt-local-chain-rounding-envelope",
                reference="prompt-local-eager-autograd-rows",
                asserted=False,
                tolerance=config.row_tolerance,
            )
            gate_worst = gate.worst_rel_fro
            gate_passed = gate_worst <= config.row_tolerance
            del reference_rows
        except (RuntimeError, engine.torch.cuda.OutOfMemoryError) as exc:
            if "out of memory" not in str(exc).lower():
                raise
            gate_status = "skipped_oom"
            engine.torch.cuda.empty_cache()
    result = {
        "seconds": wall_seconds,
        "certified_e2e_seconds": capture.seconds + sweep_seconds,
        "phase0_seconds": capture.seconds,
        "cache_build_seconds": phase.seconds,
        "phaseB_seconds": sweep_seconds,
        "peak_hbm_gib": max(capture.peak_gib, phase.peak_gib, sweep_peak),
        "gate_passed": gate_passed,
        "gate_status": gate_status,
        "gate_worst_rel_fro": gate_worst,
        "component_probes_passed": probes_passed,
        "stage": stage,
    }
    del candidate_rows, capture, phase
    gc.collect()
    engine.torch.cuda.empty_cache()
    return result


def validate_production_config(config: Any, corpus_n: int) -> int:
    corpus_n = validate_n_prompts(corpus_n)
    expected_model = "Qwen/Qwen3.6-27B"
    if config.model_name != expected_model:
        raise ValueError(f"CORPUS_N requires MODEL_NAME={expected_model}")
    if config.green_apply != "legacy":
        raise ValueError(
            "CORPUS_N requires GREEN_APPLY=legacy (the certified 83.6-s path)"
        )
    if config.prompt_batch != 1:
        raise ValueError("CORPUS_N requires PROMPT_BATCH=1")
    if config.max_slabs != 0:
        raise ValueError("CORPUS_N requires MAX_SLABS=0 (all 5120 rows)")
    if config.gate_rows != 8:
        raise ValueError("CORPUS_N requires GATE_ROWS=8")
    return corpus_n


def main() -> None:
    config = engine.Config()
    config.validate()
    corpus_n = validate_production_config(
        config, int(os.environ.get("CORPUS_N", os.environ.get("N_PROMPTS", "24")))
    )
    if not engine.torch.cuda.is_available():
        raise RuntimeError("run_cc_v2.py requires CUDA")

    prompts_file = os.environ.get("PROMPTS_FILE")
    if not prompts_file:
        raise ValueError("CORPUS_N requires PROMPTS_FILE")
    prompts_path = Path(prompts_file)
    prompts, frozen = load_frozen_prompts(prompts_path)
    needed = corpus_n + 1
    if len(prompts) < needed:
        raise ValueError(
            f"{prompts_path} has {len(prompts)} materialized prompts; "
            f"need {needed} for one warmup plus CORPUS_N={corpus_n}"
        )
    selected = prompts[:needed]

    job_id = os.environ.get("SLURM_JOB_ID", "local")
    output_path = Path(
        os.environ.get("CORPUS_OUTPUT", HERE / f"corpus_timing_cc-v2_{job_id}.jsonl")
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    transformers, jlens = engine.load_runtime_dependencies()
    engine.torch.set_float32_matmul_precision("highest")
    engine.torch.backends.cuda.matmul.allow_tf32 = False
    transformers.logging.set_verbosity_error()
    engine.emit(
        "corpus_environment",
        engine="cc-v2",
        corpus_n=corpus_n,
        warmup_prompts=1,
        prompts_file=str(prompts_path),
        available_pool=frozen.get("count"),
        materialized_prompts=len(prompts),
        output=str(output_path),
        model=config.model_name,
        green_apply=config.green_apply,
        gate_rows=config.gate_rows,
        seed_slab=config.seed_slab,
        work_seed_tile=config.work_seed_tile,
        position_tile=config.position_tile,
        allow_tf32=engine.torch.backends.cuda.matmul.allow_tf32,
        float32_matmul_precision=engine.torch.get_float32_matmul_precision(),
    )

    (hf, load_seconds) = engine.timed(
        lambda: transformers.AutoModelForCausalLM.from_pretrained(
            config.model_name,
            dtype=engine.torch.bfloat16,
            local_files_only=True,
        ).cuda()
    )
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        config.model_name, local_files_only=True
    )
    model = jlens.from_hf(hf, tokenizer, compile=False)
    if (
        model.d_model != engine.DEFAULT_D_MODEL
        or model.n_layers != engine.DEFAULT_LAYERS
    ):
        raise ValueError(
            "CORPUS_N requires the 27B production shape "
            f"(d_model={engine.DEFAULT_D_MODEL}, layers={engine.DEFAULT_LAYERS}); "
            f"got d_model={model.d_model}, layers={model.n_layers}"
        )
    engine.emit(
        "model",
        load_seconds=load_seconds,
        layers=model.n_layers,
        d_model=model.d_model,
        parameter_gib=sum(
            parameter.numel() * parameter.element_size()
            for parameter in hf.parameters()
        )
        / 2**30,
    )

    compiler = engine.CompileManager(config.sweep_compile, config.sweep_compile_only)
    timings: list[float] = []
    failed_gates: list[int] = []
    with output_path.open("w", encoding="utf-8") as timing_file:
        for corpus_index, prompt in enumerate(selected):
            prompt_config = replace(config, prompt=prompt, prompt_mode="frozen_corpus")
            ids = model.encode(prompt, max_length=engine.DEFAULT_SEQUENCE_LENGTH)
            if ids.shape[1] != engine.DEFAULT_SEQUENCE_LENGTH:
                raise RuntimeError(
                    f"corpus prompt {corpus_index}: expected "
                    f"{engine.DEFAULT_SEQUENCE_LENGTH} tokens, got {ids.shape[1]}"
                )
            # Zero gates by default: the eager-autograd reference's Triton/FLA
            # workspace does not release via empty_cache and, stacked on the
            # sweep's 135.8-GiB peak, OOMs later prompts (job 20153266 died on
            # prompt 1 after the warmup gate). Correctness on WikiText is
            # already evidenced (job 20153266 warmup gate: worst 0.0182 <=
            # 0.03, inside the seam envelope) and certified end to end on the
            # repeated and natural prompts (E4). This job measures wall time
            # only. CORPUS_GATE_ALL=1 re-gates every prompt (slower, may OOM).
            gate_all = os.environ.get("CORPUS_GATE_ALL", "0") == "1"
            result = run_prompt(
                model,
                jlens,
                ids,
                prompt_config,
                compiler,
                emit_flops=corpus_index == 0,
                run_gate=gate_all,
            )
            if corpus_index == 0:
                engine.emit(
                    "corpus_warmup_complete",
                    corpus_index=0,
                    gate_passed=result["gate_passed"],
                    gate_status=result["gate_status"],
                )
                # A genuine gate FAILURE aborts; an OOM-skipped gate does not
                # (this is a timing run; exactness is certified elsewhere).
                if result["gate_status"] == "ok" and result["gate_passed"] is False:
                    raise AssertionError("corpus warmup prompt failed its gate")
                continue

            timing = {
                "kind": "prompt_timing",
                "engine": "cc-v2",
                "index": corpus_index - 1,
                "corpus_index": corpus_index,
                "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest()[
                    :16
                ],
                "seconds": result["seconds"],
                "certified_e2e_seconds": result["certified_e2e_seconds"],
                "gate_passed": result["gate_passed"],
                "gate_status": result["gate_status"],
                "gate_worst_rel_fro": result["gate_worst_rel_fro"],
                "component_probes_passed": result["component_probes_passed"],
                "phase0_seconds": result["phase0_seconds"],
                "cache_build_seconds": result["cache_build_seconds"],
                "phaseB_seconds": result["phaseB_seconds"],
                "peak_hbm_gib": result["peak_hbm_gib"],
            }
            timings.append(float(result["seconds"]))
            # Only a genuine failure counts; OOM-skipped gates are not failures.
            if result["gate_status"] == "ok" and result["gate_passed"] is False:
                failed_gates.append(corpus_index)
            write_jsonl_line(timing_file, timing)
            print(json.dumps(timing, sort_keys=True), flush=True)

        summary = timing_summary("cc-v2", timings)
        write_jsonl_line(timing_file, summary)
        print(json.dumps(summary, sort_keys=True), flush=True)
    compiler.emit_stats()
    if failed_gates:
        raise AssertionError(
            f"A2_v2/component gates failed for corpus prompts {failed_gates}"
        )


if __name__ == "__main__":
    main()
