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


def set_precision(mode: str) -> None:
    if mode == "ieee":
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
    elif mode == "tf32":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
    else:
        raise ValueError(mode)


@torch.no_grad()
def build_w(p: base.Primals) -> torch.Tensor:
    n, h, k = p.q.shape
    w = torch.zeros(h, n, n, k, device=p.q.device, dtype=torch.float32)
    for t in range(n - 1, -1, -1):
        w[:, t, t] = p.q[t]
        if t + 1 < n:
            source = w[:, t + 1, t + 1 :]
            kt = p.k[t + 1]
            projection = torch.einsum("hjk,hk->hj", source, kt)
            w[:, t, t + 1 :] = p.g[t + 1].exp()[:, None, None] * (
                source
                - p.beta[t + 1, :, None, None]
                * kt[:, None, :]
                * projection[:, :, None]
            )
    return w


@torch.no_grad()
def build_zu(
    p: base.Primals, w: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    z = torch.einsum("htjk,thk->htj", w, p.k)
    raw = torch.einsum("htjk,thkv->htjv", w, p.hprev)
    k_hprev = torch.einsum("thk,thkv->thv", p.k, p.hprev)
    u = raw - (
        p.beta.T[:, :, None, None]
        * z[:, :, :, None]
        * k_hprev.permute(1, 0, 2)[:, :, None, :]
    )
    return z, u


def timed(fn):
    torch.cuda.synchronize()
    start = time.perf_counter()
    result = fn()
    torch.cuda.synchronize()
    return result, time.perf_counter() - start


device = torch.device("cuda")
data = torch.load(os.environ["INPUT_PATH"], map_location=device, weights_only=True)
q = data["q"].float() * (data["q"].shape[-1] ** -0.5)
k, v, g, beta = (data[name].float() for name in ("k", "v", "g", "beta"))
start, end = 16, q.shape[0] - 1
c = int(os.environ.get("C", "64"))

# The oracle and all baseline primals are strict IEEE.  This prevents the
# precision choice under test from silently changing both sides at once.
set_precision("ieee")
p_strict, primal_strict_s = timed(
    lambda: base.build_primals(q, k, v, g, beta, start, end)
)
generator = torch.Generator(device=device).manual_seed(20260709)
do = torch.randn(
    c,
    end - start,
    q.shape[1],
    v.shape[-1],
    generator=generator,
    device=device,
) / math.sqrt((end - start) * q.shape[1] * v.shape[-1])
reference, reference_s = timed(lambda: base.sequential_pullback(p_strict, do))
w_strict, w_strict_s = timed(lambda: build_w(p_strict))
(z_strict, u_strict), zu_strict_s = timed(lambda: build_zu(p_strict, w_strict))
strict_cache = (w_strict, z_strict, u_strict)
emit(
    "oracle",
    C=c,
    primal_seconds=primal_strict_s,
    sequential_seconds=reference_s,
    w_seconds=w_strict_s,
    zu_seconds=zu_strict_s,
)


def run_variant(
    name: str,
    *,
    primal_mode: str = "ieee",
    w_mode: str = "ieee",
    zu_mode: str = "ieee",
    apply_mode: str = "ieee",
) -> None:
    if primal_mode == "ieee":
        p = p_strict
        primal_s = 0.0
    else:
        set_precision(primal_mode)
        p, primal_s = timed(lambda: base.build_primals(q, k, v, g, beta, start, end))

    if p is p_strict and w_mode == "ieee":
        w = w_strict
        w_s = 0.0
    else:
        set_precision(w_mode)
        w, w_s = timed(lambda: build_w(p))

    if p is p_strict and w is w_strict and zu_mode == "ieee":
        z, u = z_strict, u_strict
        zu_s = 0.0
    else:
        set_precision(zu_mode)
        (z, u), zu_s = timed(lambda: build_zu(p, w))

    set_precision(apply_mode)
    warm = base.greens_pullback(p, do, (w, z, u))
    del warm
    actual, apply_s = timed(lambda: base.greens_pullback(p, do, (w, z, u)))
    errors = {
        tensor_name: base.err(a, b)
        for tensor_name, a, b in zip(
            ("q", "k", "v", "g", "beta"), actual, reference, strict=True
        )
    }
    cache_errors = {
        "W": base.err(w, w_strict),
        "Z": base.err(z, z_strict),
        "U": base.err(u, u_strict),
    }
    emit(
        "variant",
        name=name,
        modes={
            "primal": primal_mode,
            "W": w_mode,
            "ZU": zu_mode,
            "apply": apply_mode,
        },
        seconds={
            "primal": primal_s,
            "W": w_s,
            "ZU": zu_s,
            "apply": apply_s,
        },
        errors=errors,
        cache_errors=cache_errors,
    )
    del actual
    if w is not w_strict:
        del w, z, u
    if p is not p_strict:
        del p
    gc.collect()


run_variant("strict")
run_variant("W_tf32", w_mode="tf32")
run_variant("ZU_tf32", zu_mode="tf32")
run_variant("apply_tf32", apply_mode="tf32")
run_variant("primal_tf32", primal_mode="tf32")
run_variant("green_all_tf32", w_mode="tf32", zu_mode="tf32", apply_mode="tf32")
run_variant(
    "pipeline_all_tf32",
    primal_mode="tf32",
    w_mode="tf32",
    zu_mode="tf32",
    apply_mode="tf32",
)
