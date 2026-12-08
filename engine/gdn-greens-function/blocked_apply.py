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


def timed(fn):
    torch.cuda.synchronize()
    start = time.perf_counter()
    result = fn()
    torch.cuda.synchronize()
    return result, time.perf_counter() - start


def median_time(fn, repeats: int = 5):
    result = None
    samples = []
    for _ in range(repeats):
        if result is not None:
            del result
        result, seconds = timed(fn)
        samples.append(seconds)
    return result, statistics.median(samples), samples


@torch.no_grad()
def blocked_pullback(
    p: base.Primals,
    do: torch.Tensor,
    cache: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    block: int,
) -> tuple[torch.Tensor, ...]:
    """Stream over causal t-blocks and crop every j reduction to j >= block start.

    This is a pure-PyTorch lower bound for a packed causal Triton/CUTLASS
    implementation.  It still pays one launch and one output copy per block,
    but already removes most lower-triangle zero FLOPs and bounds the large
    [C,T,J,H] temporal-dot scratch by [C,block,J_tail,H].
    """
    w, z, u = cache
    c, n, h, value_width = do.shape
    key_width = p.q.shape[-1]
    dq = torch.empty(c, n, h, key_width, device=do.device, dtype=torch.float32)
    dk = torch.empty_like(dq)
    dv = torch.empty(c, n, h, value_width, device=do.device, dtype=torch.float32)
    dg = torch.empty(c, n, h, device=do.device, dtype=torch.float32)
    db = torch.empty_like(dg)
    alpha = p.g.exp()

    for start in range(0, n, block):
        end = min(start + block, n)
        # Rows within this block still contain their small intra-block zero
        # triangle.  Across blocks, all impossible j < start work is removed.
        do_tail = do[:, start:]
        delta_bar = torch.einsum(
            "hbj,cjhv->cbhv", z[:, start:end, start:], do_tail
        )
        scaled = delta_bar * p.beta[None, start:end, :, None]
        dv[:, start:end].copy_(scaled)
        db[:, start:end].copy_(
            torch.sum(delta_bar * p.residual[None, start:end], dim=-1)
        )

        temporal_dot = torch.einsum(
            "cjhv,bhv->cbjh", do_tail, p.delta[start:end]
        )
        dk_outer = torch.einsum(
            "hbjk,cbjh->cbhk", w[:, start:end, start:], temporal_dot
        )
        dk[:, start:end].copy_(
            dk_outer
            - torch.einsum(
                "bhkv,cbhv->cbhk", p.hdecay[start:end], scaled
            )
        )
        dq[:, start:end].copy_(
            torch.einsum("bhkv,cbhv->cbhk", p.h[start:end], do[:, start:end])
        )
        dg[:, start:end].copy_(
            alpha[None, start:end]
            * torch.einsum("cjhv,hbjv->cbh", do_tail, u[:, start:end, start:])
        )
    return dq, dk, dv, dg, db


torch.set_float32_matmul_precision("high")
torch.backends.cuda.matmul.allow_tf32 = True
device = torch.device("cuda")
data = torch.load(os.environ["INPUT_PATH"], map_location=device, weights_only=True)
q = data["q"].float() * (data["q"].shape[-1] ** -0.5)
k, v, g, beta = (data[name].float() for name in ("k", "v", "g", "beta"))
start, end = 16, q.shape[0] - 1
p = base.build_primals(q, k, v, g, beta, start, end)
cache = base.build_greens(p)
generator = torch.Generator(device=device).manual_seed(20260713)

for c in (int(value) for value in os.environ.get("C_VALUES", "64,1024").split(",")):
    do = torch.randn(
        c,
        end - start,
        q.shape[1],
        v.shape[-1],
        generator=generator,
        device=device,
    ) / math.sqrt((end - start) * q.shape[1] * v.shape[-1])

    dense_warm = base.greens_pullback(p, do, cache)
    del dense_warm
    dense, dense_s, dense_samples = median_time(
        lambda: base.greens_pullback(p, do, cache)
    )
    emit(
        "dense",
        C=c,
        seconds=dense_s,
        samples=dense_samples,
        peak_gib=torch.cuda.max_memory_allocated() / 2**30,
    )

    for block in (8, 16, 32, 64, end - start):
        warm = blocked_pullback(p, do, cache, block)
        del warm
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        actual, seconds, samples = median_time(
            lambda block=block: blocked_pullback(p, do, cache, block)
        )
        peak_delta = torch.cuda.max_memory_allocated() - before
        errors = {
            name: base.err(a, b)
            for name, a, b in zip(NAMES, actual, dense, strict=True)
        }
        # Fraction of dense j work retained by block cropping, including the
        # harmless intra-block triangle that a packed kernel would also skip.
        n = end - start
        retained = sum(
            (min(offset + block, n) - offset) * (n - offset)
            for offset in range(0, n, block)
        ) / (n * n)
        emit(
            "blocked",
            C=c,
            block=block,
            seconds=seconds,
            samples=samples,
            speedup=dense_s / seconds,
            retained_dense_j_fraction=retained,
            peak_delta_gib=peak_delta / 2**30,
            projected_47_layers_5120_rows=seconds * math.ceil(5120 / c) * 47,
            errors_vs_dense=errors,
        )
        del actual
    del dense, do
    gc.collect()
    torch.cuda.empty_cache()

