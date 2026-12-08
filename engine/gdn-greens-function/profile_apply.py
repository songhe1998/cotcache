from __future__ import annotations

import gc
import json
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(__file__))
import benchmark as base  # noqa: E402


def emit(kind: str, **values: object) -> None:
    print(json.dumps({"kind": kind, **values}, sort_keys=True), flush=True)


def timed(fn):
    torch.cuda.synchronize()
    start = time.perf_counter()
    result = fn()
    torch.cuda.synchronize()
    return result, time.perf_counter() - start


torch.set_float32_matmul_precision("high")
torch.backends.cuda.matmul.allow_tf32 = True
device = torch.device("cuda")
data = torch.load(os.environ["INPUT_PATH"], map_location=device, weights_only=True)
q = data["q"].float() * (data["q"].shape[-1] ** -0.5)
k, v, g, beta = (data[name].float() for name in ("k", "v", "g", "beta"))
start, end = 16, q.shape[0] - 1
p = base.build_primals(q, k, v, g, beta, start, end)
cache = base.build_greens(p)
w, z, u = cache
alpha = p.g.exp()
generator = torch.Generator(device=device).manual_seed(20260711)


def component_run(do: torch.Tensor, record: bool):
    pairs: list[tuple[str, torch.cuda.Event, torch.cuda.Event]] = []

    def begin(name: str):
        if not record:
            return None
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        return name, event

    def finish(token):
        if token is None:
            return
        name, start_event = token
        end_event = torch.cuda.Event(enable_timing=True)
        end_event.record()
        pairs.append((name, start_event, end_event))

    token = begin("delta_bar_Z_do")
    delta_bar = torch.einsum("htj,cjhv->cthv", z, do)
    finish(token)

    token = begin("scaled_dv_db_pointwise")
    scaled = delta_bar * p.beta[None, :, :, None]
    dv = scaled
    db = torch.sum(delta_bar * p.residual[None], dim=-1)
    finish(token)

    token = begin("temporal_dot_do_delta")
    temporal_dot = torch.einsum("cjhv,thv->ctjh", do, p.delta)
    finish(token)

    token = begin("dk_outer_W_temporal")
    dk_outer = torch.einsum("htjk,ctjh->cthk", w, temporal_dot)
    finish(token)

    token = begin("dk_memory_and_add")
    dk = dk_outer - torch.einsum("thkv,cthv->cthk", p.hdecay, scaled)
    finish(token)

    token = begin("dq_H_do")
    dq = torch.einsum("thkv,cthv->cthk", p.h, do)
    finish(token)

    token = begin("dg_U_do_epilogue")
    dg = alpha[None] * torch.einsum("cjhv,htjv->cth", do, u)
    finish(token)
    return (dq, dk, dv, dg, db), pairs


for c in (int(x) for x in os.environ.get("C_VALUES", "64,1024").split(",")):
    do = torch.randn(
        c,
        end - start,
        q.shape[1],
        v.shape[-1],
        generator=generator,
        device=device,
    ) / math.sqrt((end - start) * q.shape[1] * v.shape[-1])
    warm, _ = component_run(do, False)
    del warm
    torch.cuda.synchronize()

    repeats = 20 if c <= 64 else 8
    all_pairs: list[tuple[str, torch.cuda.Event, torch.cuda.Event]] = []
    last = None
    torch.cuda.reset_peak_memory_stats()
    total_start = torch.cuda.Event(enable_timing=True)
    total_end = torch.cuda.Event(enable_timing=True)
    total_start.record()
    for _ in range(repeats):
        last, pairs = component_run(do, True)
        all_pairs.extend(pairs)
    total_end.record()
    torch.cuda.synchronize()

    totals_ms: dict[str, float] = {}
    for name, event_start, event_end in all_pairs:
        totals_ms[name] = totals_ms.get(name, 0.0) + event_start.elapsed_time(event_end)
    average_ms = {name: value / repeats for name, value in totals_ms.items()}
    total_ms = total_start.elapsed_time(total_end) / repeats
    emit(
        "profile",
        C=c,
        repeats=repeats,
        total_ms=total_ms,
        components_ms=average_ms,
        measured_component_sum_ms=sum(average_ms.values()),
        fractions={name: value / total_ms for name, value in average_ms.items()},
        peak_gib=torch.cuda.max_memory_allocated() / 2**30,
        temporal_dot_gib=(c * (end - start) ** 2 * q.shape[1] * 4 / 2**30),
    )
    del do, last
    gc.collect()
    torch.cuda.empty_cache()

