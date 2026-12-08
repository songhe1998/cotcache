#!/usr/bin/env python3
"""Run one reproducible Jacobian-lens baseline-ladder configuration.

The estimator loop below is lifted from
``source/anthropic-jacobian-lens/jlens/fitting.py::jacobian_for_prompt``.
Its cotangents, valid-position reduction, source/target layer convention, and
fp32 row conversion are unchanged.  The benchmark adds timing and permits the
same rows to be accumulated directly into an fp32 CUDA running sum.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import resource
import statistics
import sys
import time
from pathlib import Path
from typing import Any


EXPERIMENT_DIR = Path(__file__).resolve().parent
WORKSPACE = EXPERIMENT_DIR.parent.parent
OFFICIAL_REPO = Path(
    os.environ.get("JLENS_REPO", WORKSPACE / "source/anthropic-jacobian-lens")
)
SEQ_LEN = 128
SKIP_FIRST = 16
HUGE_CHECKPOINT_EVERY = 1_000_000_000

MODEL_CONFIGS: dict[str, dict[str, Any]] = {
    "Qwen/Qwen3.5-4B": {
        "allowed": (
            "official-default",
            "official-no-tax",
            "dim-batch-16",
            "dim-batch-32",
            "fla-backward",
            "compile",
            "fullfast",
        ),
        "fullfast": {"dim_batch": 32, "compile": True},
    },
    "Qwen/Qwen3.6-27B": {
        "allowed": (
            "official-default",
            "official-no-tax",
            "fullfast",
            "exact-compile-8",
            "exact-tuned-12",
            "exact-tuned-16",
            "exact-tuned-24",
            "exact-tuned-32",
        ),
        # Provenance: experiments/logs/bench_27b_fullfast_20016786.log.
        "fullfast": {"dim_batch": 24, "compile": False},
    },
}

BASE_CONFIGS: dict[str, dict[str, Any]] = {
    "official-default": {
        "dim_batch": 8,
        "fla_backward": False,
        "compile": False,
        "accumulation": "cpu",
        "checkpoint_every": 1,
    },
    "official-no-tax": {
        "dim_batch": 8,
        "fla_backward": False,
        "compile": False,
        "accumulation": "gpu",
        "checkpoint_every": HUGE_CHECKPOINT_EVERY,
    },
    "dim-batch-16": {
        "dim_batch": 16,
        "fla_backward": False,
        "compile": False,
        "accumulation": "cpu",
        "checkpoint_every": 1,
    },
    "dim-batch-32": {
        "dim_batch": 32,
        "fla_backward": False,
        "compile": False,
        "accumulation": "cpu",
        "checkpoint_every": 1,
    },
    "exact-compile-8": {
        "dim_batch": 8,
        "fla_backward": False,
        "compile": True,
        "accumulation": "gpu",
        "checkpoint_every": HUGE_CHECKPOINT_EVERY,
    },
    "exact-tuned-12": {
        "dim_batch": 12,
        "fla_backward": False,
        "compile": False,
        "accumulation": "gpu",
        "checkpoint_every": HUGE_CHECKPOINT_EVERY,
    },
    "exact-tuned-16": {
        "dim_batch": 16,
        "fla_backward": False,
        "compile": False,
        "accumulation": "gpu",
        "checkpoint_every": HUGE_CHECKPOINT_EVERY,
    },
    "exact-tuned-24": {
        "dim_batch": 24,
        "fla_backward": False,
        "compile": False,
        "accumulation": "gpu",
        "checkpoint_every": HUGE_CHECKPOINT_EVERY,
    },
    "exact-tuned-32": {
        "dim_batch": 32,
        "fla_backward": False,
        "compile": False,
        "accumulation": "gpu",
        "checkpoint_every": HUGE_CHECKPOINT_EVERY,
    },
    "fla-backward": {
        "dim_batch": 8,
        "fla_backward": True,
        "compile": False,
        "accumulation": "cpu",
        "checkpoint_every": 1,
    },
    "compile": {
        "dim_batch": 8,
        "fla_backward": False,
        "compile": True,
        "accumulation": "cpu",
        "checkpoint_every": 1,
    },
    "fullfast": {
        "dim_batch": None,
        "fla_backward": True,
        "compile": None,
        "accumulation": "gpu",
        "checkpoint_every": HUGE_CHECKPOINT_EVERY,
    },
}


def emit(kind: str, **values: Any) -> None:
    print(json.dumps({"kind": kind, **values}, sort_keys=True), flush=True)


def model_slug(model_id: str) -> str:
    return model_id.rsplit("/", 1)[-1].lower().replace(".", "_")


def resolve_config(model_id: str, config_name: str, n_prompts: int) -> dict[str, Any]:
    if model_id not in MODEL_CONFIGS:
        raise ValueError(
            f"unsupported model {model_id!r}; choose one of {sorted(MODEL_CONFIGS)}"
        )
    allowed = MODEL_CONFIGS[model_id]["allowed"]
    if config_name not in allowed:
        raise ValueError(
            f"config {config_name!r} is not budget-approved for {model_id}; "
            f"choose one of {list(allowed)}"
        )
    resolved = dict(BASE_CONFIGS[config_name])
    if config_name == "fullfast":
        resolved.update(MODEL_CONFIGS[model_id]["fullfast"])
    checkpoint_enabled = resolved["checkpoint_every"] <= n_prompts
    resolved.update(
        {
            "name": config_name,
            "model": model_id,
            "max_seq_len": SEQ_LEN,
            "skip_first": SKIP_FIRST,
            "seed": 0,
            "warmup_prompts": 1,
            "timed_prompts": n_prompts,
            "checkpoint_enabled": checkpoint_enabled,
            "checkpoint_path": str(
                EXPERIMENT_DIR
                / "scratch"
                / model_slug(model_id)
                / f"{config_name}.pt"
            ),
            "corpus": "Salesforce/wikitext:wikitext-103-raw-v1:train",
            "corpus_selection": f"first {n_prompts + 1} records with >=600 chars",
        }
    )
    validate_config(resolved)
    return resolved


def validate_config(config: dict[str, Any]) -> None:
    if config["dim_batch"] <= 0:
        raise ValueError("dim_batch must be positive")
    if config["accumulation"] not in {"cpu", "gpu"}:
        raise ValueError(f"unknown accumulation mode {config['accumulation']!r}")
    if config["compile"] and config.get("is_grads_batched", False):
        raise ValueError(
            "torch.compile and is_grads_batched are mutually exclusive in this "
            "benchmark; refusing to change estimator semantics silently"
        )


def print_config_matrix(n_prompts: int) -> None:
    rows = []
    for model_id, model_info in MODEL_CONFIGS.items():
        for name in model_info["allowed"]:
            rows.append(resolve_config(model_id, name, n_prompts))
    print(json.dumps(rows, indent=2, sort_keys=True))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=tuple(MODEL_CONFIGS))
    parser.add_argument("--config", choices=tuple(BASE_CONFIGS))
    parser.add_argument("--list-configs", action="store_true")
    return parser.parse_args()


def atomic_save(torch: Any, obj: object, path: Path) -> None:
    """Lifted from official ``jlens.fitting._atomic_save`` unchanged."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = Path(f"{path}.tmp.{os.getpid()}")
    torch.save(obj, tmp_path)
    os.replace(tmp_path, path)


def select_gdn_backend(layers: Any, use_fla: bool) -> dict[str, Any]:
    """Force and verify the Qwen GDN backend instead of trusting the venv."""
    try:
        from transformers.models.qwen3_5 import modeling_qwen3_5
    except ImportError as exc:
        raise RuntimeError("Transformers Qwen3.5 implementation is unavailable") from exc

    fallback = modeling_qwen3_5.torch_chunk_gated_delta_rule
    seen = 0
    selected_names: set[str] = set()
    for layer in layers:
        mixer = getattr(layer, "linear_attn", None)
        if mixer is None or not hasattr(mixer, "chunk_gated_delta_rule"):
            continue
        seen += 1
        current = mixer.chunk_gated_delta_rule
        if use_fla:
            if getattr(current, "__name__", "") == fallback.__name__:
                raise RuntimeError(
                    "fla-backward requested, but Transformers selected "
                    "torch_chunk_gated_delta_rule. Activate the jlens-h200-fla "
                    "venv with FLA and causal-conv1d installed."
                )
        else:
            mixer.chunk_gated_delta_rule = fallback
            current = fallback
        selected_names.add(
            f"{getattr(current, '__module__', '?')}.{getattr(current, '__name__', '?')}"
        )
    if seen == 0:
        raise RuntimeError("found no Qwen GatedDeltaNet layers to configure")
    return {"gdn_layers": seen, "implementations": sorted(selected_names)}


def allocate_accumulator(
    torch: Any,
    source_layers: list[int],
    d_model: int,
    mode: str,
) -> Any:
    if mode == "gpu":
        return torch.zeros(
            len(source_layers),
            d_model,
            d_model,
            dtype=torch.float32,
            device="cuda",
        )
    return {
        layer: torch.zeros(d_model, d_model, dtype=torch.float32)
        for layer in source_layers
    }


def zero_accumulator(accumulator: Any, mode: str) -> None:
    if mode == "gpu":
        accumulator.zero_()
    else:
        for value in accumulator.values():
            value.zero_()


def accumulate_prompt(
    *,
    torch: Any,
    ActivationRecorder: Any,
    valid_position_mask: Any,
    model: Any,
    prompt: str,
    source_layers: list[int],
    config: dict[str, Any],
    accumulator: Any,
    n_done: int,
) -> dict[str, Any]:
    """Official estimator arithmetic with selectable row placement."""
    dim_batch = config["dim_batch"]
    d_model = model.d_model
    stage_start = time.perf_counter()
    input_ids = model.encode(prompt, max_length=SEQ_LEN)
    seq_len = int(input_ids.shape[1])
    position_mask = valid_position_mask(seq_len, skip_first=SKIP_FIRST)
    n_valid = int(position_mask.sum())
    encode_seconds = time.perf_counter() - stage_start
    target_layer = model.n_layers - 1
    n_passes = math.ceil(d_model / dim_batch)

    cpu_rows = None
    if config["accumulation"] == "cpu":
        cpu_rows = {
            layer: torch.zeros(d_model, d_model, dtype=torch.float32)
            for layer in source_layers
        }
    prompt_sq = []
    diff_sq = []
    mean_sq = []
    if config["accumulation"] == "gpu":
        prompt_sq = [
            torch.zeros((), dtype=torch.float32, device="cuda")
            for _ in source_layers
        ]
        diff_sq = [
            torch.zeros((), dtype=torch.float32, device="cuda")
            for _ in source_layers
        ]
        mean_sq = [
            torch.zeros((), dtype=torch.float32, device="cuda")
            for _ in source_layers
        ]

    with ActivationRecorder(
        model.layers,
        at=[*source_layers, target_layer],
        start_graph_at=min(source_layers),
    ) as recorder, torch.enable_grad():
        replicated_ids = input_ids.expand(dim_batch, -1)
        torch.cuda.synchronize()
        forward_start = time.perf_counter()
        model.forward(replicated_ids)
        torch.cuda.synchronize()
        forward_seconds = time.perf_counter() - forward_start

        target = recorder.activations[target_layer]
        sources = [recorder.activations[layer] for layer in source_layers]
        valid = position_mask.nonzero(as_tuple=True)[0].to(target.device)
        batch = torch.arange(dim_batch, device=target.device)
        cotangent = torch.zeros_like(target)

        core_start = time.perf_counter()
        for pass_idx, dim_start in enumerate(range(0, d_model, dim_batch)):
            n_this = min(dim_batch, d_model - dim_start)
            cotangent.zero_()
            cotangent[
                batch[:n_this, None],
                valid[None, :],
                dim_start + batch[:n_this, None],
            ] = 1.0
            grads = torch.autograd.grad(
                outputs=target,
                inputs=sources,
                grad_outputs=cotangent,
                retain_graph=(pass_idx < n_passes - 1),
            )
            for source_idx, (layer, grad) in enumerate(
                zip(source_layers, grads, strict=True)
            ):
                positions = valid.to(grad.device, non_blocking=True)
                rows = grad[:n_this, positions, :].float().mean(dim=1)
                if config["accumulation"] == "gpu":
                    prompt_sq[source_idx].add_((rows * rows).sum())
                    if n_done:
                        old_mean = accumulator[
                            source_idx, dim_start : dim_start + n_this, :
                        ] / n_done
                        difference = rows - old_mean
                        diff_sq[source_idx].add_((difference * difference).sum())
                        mean_sq[source_idx].add_((old_mean * old_mean).sum())
                    accumulator[
                        source_idx, dim_start : dim_start + n_this, :
                    ].add_(rows)
                else:
                    cpu_rows[layer][dim_start : dim_start + n_this, :].copy_(
                        rows.cpu()
                    )
            del grads
        torch.cuda.synchronize()
        core_seconds = time.perf_counter() - core_start

    accumulation_start = time.perf_counter()
    if cpu_rows is not None:
        sqrt_d = math.sqrt(d_model)
        prompt_norm = max(
            cpu_rows[layer].norm().item() for layer in source_layers
        ) / sqrt_d
        if n_done:
            mean_rel_change = max(
                (
                    (cpu_rows[layer] - accumulator[layer] / n_done).norm()
                    / ((n_done + 1) * (accumulator[layer] / n_done).norm())
                ).item()
                for layer in source_layers
            )
        else:
            mean_rel_change = None
        for layer in source_layers:
            accumulator[layer].add_(cpu_rows[layer])
    else:
        prompt_norm = max(value.sqrt().item() for value in prompt_sq) / math.sqrt(
            d_model
        )
        if n_done:
            mean_rel_change = max(
                (
                    diff_sq[index].sqrt()
                    / ((n_done + 1) * mean_sq[index].sqrt())
                ).item()
                for index in range(len(source_layers))
            )
        else:
            mean_rel_change = None
    accumulation_seconds = time.perf_counter() - accumulation_start
    return {
        "seq_len": seq_len,
        "n_valid": n_valid,
        "backward_passes": n_passes,
        "encode_seconds": encode_seconds,
        "forward_seconds": forward_seconds,
        "backward_reduce_transfer_seconds": core_seconds,
        "accumulation_seconds": accumulation_seconds,
        "prompt_norm_over_sqrt_d": prompt_norm,
        "mean_relative_change": mean_rel_change,
    }


def write_checkpoint(
    torch: Any,
    accumulator: Any,
    source_layers: list[int],
    n_done: int,
    config: dict[str, Any],
) -> float:
    if n_done % config["checkpoint_every"] != 0:
        return 0.0
    if config["accumulation"] != "cpu":
        raise RuntimeError("checkpointing a GPU accumulator is not a configured rung")
    start = time.perf_counter()
    atomic_save(
        torch,
        {
            "jacobian_sum": accumulator,
            "n_done": n_done,
            "next_idx": n_done,
            "source_layers": source_layers,
            "target_layer": source_layers[-1] + 1,
            "skip_first": SKIP_FIRST,
        },
        Path(config["checkpoint_path"]),
    )
    return time.perf_counter() - start


def analytic_flops(
    *,
    model_id: str,
    config_name: str,
    text_config: Any,
    dim_batch: int,
) -> dict[str, Any]:
    """Dense-decoder roofline arithmetic requested by the campaign spec."""
    layers = int(text_config.num_hidden_layers)
    d_model = int(text_config.hidden_size)
    d_ff = int(text_config.intermediate_size)
    backward_passes = math.ceil(d_model / dim_batch)
    # Two FLOPs per multiply-accumulate.  Four dxd attention/GDN projections
    # and three dxd_ff SwiGLU projections are the existing roofline model.
    forward_flops_per_example = (
        2 * SEQ_LEN * layers * (4 * d_model**2 + 3 * d_model * d_ff)
    )
    backward_equivalent_forwards = backward_passes + 1
    per_prompt_flops = (
        forward_flops_per_example
        * dim_batch
        * backward_equivalent_forwards
    )
    return {
        "kind": "flops_model",
        "model": model_id,
        "config": config_name,
        "layers": layers,
        "d_model": d_model,
        "d_ff": d_ff,
        "seq_len": SEQ_LEN,
        "dim_batch": dim_batch,
        "backward_passes": backward_passes,
        "backward_equivalent_forwards": backward_equivalent_forwards,
        "forward_flops_per_example": forward_flops_per_example,
        "per_prompt_flops": per_prompt_flops,
        "per_prompt_pflops": per_prompt_flops / 1e15,
        "formula": "2*S*L*(4*d^2+3*d*d_ff)*B*(ceil(d/B)+1)",
    }


def main() -> None:
    args = parse_args()
    n_prompts = int(os.environ.get("N_PROMPTS", "3"))
    if not 1 <= n_prompts <= 810:
        raise SystemExit("N_PROMPTS must be in [1, 810]")
    if args.list_configs:
        print_config_matrix(n_prompts)
        return
    if args.model is None or args.config is None:
        raise SystemExit("--model and --config are required unless --list-configs is used")

    try:
        config = resolve_config(args.model, args.config, n_prompts)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    # This is deliberately the first JSON line.
    emit("config", **config)

    import torch
    import transformers

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required (the production target is one H200)")
    torch.manual_seed(config["seed"])
    torch.cuda.manual_seed_all(config["seed"])
    sys.path.insert(0, str(OFFICIAL_REPO))
    import jlens
    from jlens.examples import load_wikitext_prompts
    from jlens.fitting import valid_position_mask
    from jlens.hooks import ActivationRecorder

    checkpoint_path = Path(config["checkpoint_path"])
    checkpoint_path.unlink(missing_ok=True)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    load_start = time.perf_counter()
    hf_model = transformers.AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    ).cuda()
    tokenizer = transformers.AutoTokenizer.from_pretrained(args.model)
    model = jlens.from_hf(hf_model, tokenizer, compile=False)
    backend = select_gdn_backend(model.layers, config["fla_backward"])
    if config["compile"]:
        for layer_idx in range(len(model.layers)):
            model.layers[layer_idx] = torch.compile(
                model.layers[layer_idx], mode="default", dynamic=False
            )
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - load_start
    source_layers = list(range(model.n_layers - 1))
    text_config = hf_model.config.get_text_config()

    emit(
        "environment",
        model=args.model,
        config=args.config,
        torch=torch.__version__,
        transformers=transformers.__version__,
        cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(0),
        total_vram_gib=torch.cuda.get_device_properties(0).total_memory / 2**30,
        load_seconds=load_seconds,
        n_layers=model.n_layers,
        d_model=model.d_model,
        source_layer_count=len(source_layers),
        gdn_backend=backend,
    )
    print(
        json.dumps(
            analytic_flops(
                model_id=args.model,
                config_name=args.config,
                text_config=text_config,
                dim_batch=config["dim_batch"],
            ),
            sort_keys=True,
        ),
        flush=True,
    )

    prompts_file = os.environ.get("PROMPTS_FILE")
    if prompts_file:
        # Frozen corpus materialized once by the official loader
        # (experiments/materialize_prompts.sh): the `datasets` dependency is
        # unresolvable against the NGC system site-packages on compute nodes,
        # and a frozen file is more reproducible anyway.
        with open(prompts_file, "r", encoding="utf-8") as handle:
            frozen = json.load(handle)
        prompts = frozen["prompts"][: n_prompts + 1]
        emit(
            "corpus_frozen",
            path=prompts_file,
            loader=frozen.get("loader"),
            taken=len(prompts),
        )
    else:
        prompts = load_wikitext_prompts(n_prompts + 1, min_chars=600)
    if len(prompts) != n_prompts + 1:
        raise RuntimeError(
            f"corpus returned {len(prompts)} prompts, expected {n_prompts + 1}"
        )
    prompt_token_prefixes = [
        model.encode(prompt, max_length=SEQ_LEN)[0, :8].tolist() for prompt in prompts
    ]
    emit(
        "corpus",
        model=args.model,
        config=args.config,
        n_loaded=len(prompts),
        token_prefixes=prompt_token_prefixes,
    )

    accumulator = allocate_accumulator(
        torch, source_layers, model.d_model, config["accumulation"]
    )

    # Full untimed prompt: CUDA lazy loading, FLA autotuning, compile, and the
    # checkpoint path (where applicable) are all warm before measurement.
    accumulate_prompt(
        torch=torch,
        ActivationRecorder=ActivationRecorder,
        valid_position_mask=valid_position_mask,
        model=model,
        prompt=prompts[0],
        source_layers=source_layers,
        config=config,
        accumulator=accumulator,
        n_done=0,
    )
    write_checkpoint(torch, accumulator, source_layers, 1, config)
    if config["checkpoint_enabled"]:
        # Official fit() writes at checkpoint_every and once again on return.
        write_checkpoint(torch, accumulator, source_layers, 1, config)
    torch.cuda.synchronize()
    zero_accumulator(accumulator, config["accumulation"])
    torch.cuda.synchronize()
    checkpoint_path.unlink(missing_ok=True)
    gc.collect()
    torch.cuda.empty_cache()
    emit("warmup_complete", model=args.model, config=args.config, prompt_index=0)

    results: list[dict[str, Any]] = []
    for timed_idx, prompt in enumerate(prompts[1:], start=1):
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        baseline_allocated = torch.cuda.memory_allocated()
        baseline_reserved = torch.cuda.memory_reserved()
        prompt_start = time.perf_counter()
        try:
            stages = accumulate_prompt(
                torch=torch,
                ActivationRecorder=ActivationRecorder,
                valid_position_mask=valid_position_mask,
                model=model,
                prompt=prompt,
                source_layers=source_layers,
                config=config,
                accumulator=accumulator,
                n_done=timed_idx - 1,
            )
            checkpoint_seconds = write_checkpoint(
                torch, accumulator, source_layers, timed_idx, config
            )
            if timed_idx == n_prompts and config["checkpoint_enabled"]:
                checkpoint_seconds += write_checkpoint(
                    torch, accumulator, source_layers, timed_idx, config
                )
            torch.cuda.synchronize()
        except torch.OutOfMemoryError as exc:
            torch.cuda.synchronize()
            emit(
                "oom",
                model=args.model,
                config=args.config,
                prompt_index=timed_idx,
                elapsed_seconds=time.perf_counter() - prompt_start,
                peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                message=str(exc),
            )
            raise
        seconds = time.perf_counter() - prompt_start
        result = {
            "kind": "prompt",
            "model": args.model,
            "config": args.config,
            "prompt_index": timed_idx,
            "seconds": seconds,
            **stages,
            "checkpoint_seconds": checkpoint_seconds,
            "baseline_allocated_gib": baseline_allocated / 2**30,
            "baseline_reserved_gib": baseline_reserved / 2**30,
            "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
            "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
            "process_max_rss_gib": (
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
            ),
        }
        results.append(result)
        print(json.dumps(result, sort_keys=True), flush=True)

    seconds_values = [result["seconds"] for result in results]
    emit(
        "summary",
        model=args.model,
        config=args.config,
        n_prompts=len(results),
        median_seconds=statistics.median(seconds_values),
        min_seconds=min(seconds_values),
        max_seconds=max(seconds_values),
        peak_allocated_gib=max(r["peak_allocated_gib"] for r in results),
        peak_reserved_gib=max(r["peak_reserved_gib"] for r in results),
    )
    checkpoint_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
