from __future__ import annotations

import gc
import json
import math
import os
import statistics
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(__file__))
import benchmark as base  # noqa: E402


NAMES = ("q", "k", "v", "g", "beta")


def emit(kind: str, **values: object) -> None:
    print(json.dumps({"kind": kind, **values}, sort_keys=True), flush=True)


def set_precision(mode: str) -> None:
    if mode == "ieee":
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
    elif mode == "tf32":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
    else:
        raise ValueError(mode)


def timed(fn):
    torch.cuda.synchronize()
    start = time.perf_counter()
    result = fn()
    torch.cuda.synchronize()
    return result, time.perf_counter() - start


def timed_median(fn, repeats: int = 3):
    result = None
    samples = []
    for _ in range(repeats):
        if result is not None:
            del result
        result, seconds = timed(fn)
        samples.append(seconds)
    return result, statistics.median(samples), samples


def tensor_bytes(tensor: torch.Tensor) -> int:
    return tensor.numel() * tensor.element_size()


def object_tensor_bytes(obj) -> int:
    return sum(tensor_bytes(value) for value in vars(obj).values())


def quantiles(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)

    def q(frac: float) -> float:
        position = frac * (len(ordered) - 1)
        lo = int(math.floor(position))
        hi = int(math.ceil(position))
        if lo == hi:
            return ordered[lo]
        weight = position - lo
        return ordered[lo] * (1 - weight) + ordered[hi] * weight

    return {"min": ordered[0], "p50": q(0.5), "p90": q(0.9), "max": ordered[-1]}


device = torch.device("cuda")
artifact = torch.load(os.environ["INPUT_PATH"], map_location="cpu", weights_only=True)
all_layers: dict[int, dict[str, torch.Tensor]] = artifact["layers"]
# Layer 0's output is the ActivationRecorder graph root.  Its own GDN is not
# traversed by any lens pullback, so the actual reverse stack contains 47 GDNs.
layer_indices = [index for index in sorted(all_layers) if index != 0]
c_values = tuple(int(value) for value in os.environ.get("C_VALUES", "8,64").split(","))
max_c = max(c_values)
n = next(iter(all_layers.values()))["q"].shape[0] - 17
h = next(iter(all_layers.values()))["q"].shape[1]
v_width = next(iter(all_layers.values()))["v"].shape[-1]
generator = torch.Generator(device=device).manual_seed(20260712)
do_max = torch.randn(
    max_c, n, h, v_width, generator=generator, device=device
) / math.sqrt(n * h * v_width)
records: list[dict[str, object]] = []

emit(
    "sweep_environment",
    gpu=torch.cuda.get_device_name(),
    artifact_metadata=artifact.get("metadata"),
    reverse_layers=layer_indices,
    count=len(layer_indices),
    C_values=c_values,
)

for ordinal, layer_index in enumerate(layer_indices):
    cpu = all_layers[layer_index]
    q_unscaled = cpu["q"].to(device=device, dtype=torch.float32)
    q = q_unscaled * (q_unscaled.shape[-1] ** -0.5)
    k, v, g, beta = (
        cpu[name].to(device=device, dtype=torch.float32)
        for name in ("k", "v", "g", "beta")
    )
    start, end = 16, q.shape[0] - 1
    valid_g = g[start:end]
    cumulative_min = min(
        valid_g[offset : offset + 64].cumsum(0).min().item()
        for offset in range(0, valid_g.shape[0], 64)
    )

    set_precision("ieee")
    p, primal_s = timed(lambda: base.build_primals(q, k, v, g, beta, start, end))
    before_cache = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    cache, cache_s = timed(lambda: base.build_greens(p))
    cache_bytes = sum(tensor_bytes(value) for value in cache)
    cache_alloc_delta = torch.cuda.memory_allocated() - before_cache
    cache_peak_delta = torch.cuda.max_memory_allocated() - before_cache
    w, z, u = cache

    # The prototype Primals object deliberately stores redundant states to make
    # formulas auditable.  The deployable exact cache needs only one state
    # trajectory: hdecay = h - k outer delta, and h = hdecay + k outer delta.
    state_trajectory_bytes = tensor_bytes(p.h)
    raw_and_small_bytes = sum(
        tensor_bytes(value)
        for value in (p.q, p.k, p.v, p.g, p.beta, p.residual, p.delta)
    )
    minimal_unpacked_bytes = cache_bytes + state_trajectory_bytes + raw_and_small_bytes
    triangular_fraction = (n + 1) / (2 * n)
    z_bytes = tensor_bytes(z)
    packed_cache_bytes = int(
        (tensor_bytes(w) + tensor_bytes(u)) * triangular_fraction + z_bytes
    )
    minimal_packed_bytes = packed_cache_bytes + state_trajectory_bytes + raw_and_small_bytes

    layer_record: dict[str, object] = {
        "layer": layer_index,
        "ordinal": ordinal,
        "stats": {
            "g_min_full": g.min().item(),
            "g_min_valid": valid_g.min().item(),
            "g_mean_valid": valid_g.mean().item(),
            "chunk_cumsum_min": cumulative_min,
            "chunk_decay_floor": math.exp(max(cumulative_min, -100.0)),
            "beta_min": beta[start:end].min().item(),
            "beta_max": beta[start:end].max().item(),
            "v_norm": v[start:end].norm().item(),
            "W_norm": w.norm().item(),
            "W_max": w.abs().max().item(),
            "Z_norm": z.norm().item(),
            "U_norm": u.norm().item(),
            "U_max": u.abs().max().item(),
        },
        "cache": {
            "primal_build_seconds": primal_s,
            "green_build_seconds": cache_s,
            "green_gib": cache_bytes / 2**30,
            "green_alloc_delta_gib": cache_alloc_delta / 2**30,
            "green_peak_delta_gib": cache_peak_delta / 2**30,
            "prototype_primal_gib": object_tensor_bytes(p) / 2**30,
            "minimal_unpacked_gib": minimal_unpacked_bytes / 2**30,
            "minimal_triangular_packed_gib": minimal_packed_bytes / 2**30,
        },
        "runs": {},
    }

    for c in c_values:
        do = do_max[:c]
        set_precision("ieee")
        reference, ref_s = timed(lambda: base.sequential_pullback(p, do))

        # Warm both GEMM policies for this shape before measuring.
        strict_warm = base.greens_pullback(p, do, cache)
        del strict_warm
        torch.cuda.synchronize()
        base_allocated = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        strict, strict_s, strict_samples = timed_median(
            lambda: base.greens_pullback(p, do, cache)
        )
        strict_peak_delta = torch.cuda.max_memory_allocated() - base_allocated
        strict_errors = {
            name: base.err(actual, expected)
            for name, actual, expected in zip(NAMES, strict, reference, strict=True)
        }

        set_precision("tf32")
        tf32_warm = base.greens_pullback(p, do, cache)
        del tf32_warm
        torch.cuda.synchronize()
        base_allocated = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        tf32, tf32_s, tf32_samples = timed_median(
            lambda: base.greens_pullback(p, do, cache)
        )
        tf32_peak_delta = torch.cuda.max_memory_allocated() - base_allocated
        tf32_errors = {
            name: base.err(actual, expected)
            for name, actual, expected in zip(NAMES, tf32, reference, strict=True)
        }

        layer_record["runs"][str(c)] = {
            "sequential_ieee_seconds": ref_s,
            "ieee": {
                "seconds": strict_s,
                "samples": strict_samples,
                "peak_delta_gib": strict_peak_delta / 2**30,
                "errors": strict_errors,
            },
            "tf32_apply_strict_cache": {
                "seconds": tf32_s,
                "samples": tf32_samples,
                "peak_delta_gib": tf32_peak_delta / 2**30,
                "errors": tf32_errors,
            },
        }
        del reference, strict, tf32

    records.append(layer_record)
    emit("layer", **layer_record)
    del p, cache, w, z, u, q_unscaled, q, k, v, g, beta
    gc.collect()
    torch.cuda.empty_cache()


def summarize_mode(c: int, mode: str) -> dict[str, object]:
    result: dict[str, object] = {}
    for name in NAMES:
        values = [
            record["runs"][str(c)][mode]["errors"][name]["rel_fro"]
            for record in records
        ]
        worst_position = max(range(len(values)), key=values.__getitem__)
        result[name] = {
            **quantiles(values),
            "worst_layer": records[worst_position]["layer"],
        }
    times = [record["runs"][str(c)][mode]["seconds"] for record in records]
    passes = math.ceil(5120 / c)
    result["timing"] = {
        **quantiles(times),
        "sum_one_tile_seconds": sum(times),
        "projected_47_layers_5120_rows_seconds": sum(times) * passes,
        "passes": passes,
    }
    return result


summary = {
    "layers": len(records),
    "extreme_g": sorted(
        (
            {
                "layer": record["layer"],
                "g_min_valid": record["stats"]["g_min_valid"],
                "chunk_cumsum_min": record["stats"]["chunk_cumsum_min"],
            }
            for record in records
        ),
        key=lambda item: item["g_min_valid"],
    )[:8],
    "cache": {
        "green_build_seconds": quantiles(
            [record["cache"]["green_build_seconds"] for record in records]
        ),
        "primal_build_seconds": quantiles(
            [record["cache"]["primal_build_seconds"] for record in records]
        ),
        "all47_green_gib": sum(record["cache"]["green_gib"] for record in records),
        "all47_minimal_unpacked_gib": sum(
            record["cache"]["minimal_unpacked_gib"] for record in records
        ),
        "all47_minimal_triangular_packed_gib": sum(
            record["cache"]["minimal_triangular_packed_gib"] for record in records
        ),
    },
    "modes": {
        str(c): {
            "ieee": summarize_mode(c, "ieee"),
            "tf32_apply_strict_cache": summarize_mode(
                c, "tf32_apply_strict_cache"
            ),
        }
        for c in c_values
    },
}
emit("summary", **summary)

