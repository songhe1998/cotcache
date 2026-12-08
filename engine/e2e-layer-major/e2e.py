from __future__ import annotations

import copy
import gc
import hashlib
import importlib.util
import json
import math
import os
import sys
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn.functional as F
import transformers

from v2_shells import (
    FAShellCache,
    GDNShellCache,
    build_shell_cache,
    fa_shell_pullback,
    gdn_shell_pullback,
    pack_projection_weights,
)
from v2_sweep import run_resident_sweep
from v3_ops import (
    bf16_matmul_fp32,
    cuda_matmul_scope,
    green_position_bmm_pullback,
    tf32x3_bmm,
)


HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent.parent
JLENS_REPO = Path(
    os.environ.get(
        "JLENS_REPO",
        "/path/to/workspace/jacobian-lens-workspace/source/"
        "anthropic-jacobian-lens",
    )
)
sys.path.insert(0, str(JLENS_REPO))
import jlens  # noqa: E402


def _load_green_module():
    path = WORKSPACE / "prototypes/gdn-greens-function/benchmark.py"
    spec = importlib.util.spec_from_file_location("e2e_green_core", path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


green = _load_green_module()
REPEATED_PROMPT = (
    "A careful engineering experiment separates arithmetic, synchronization, "
    "memory traffic, compilation, and persistent storage costs. "
) * 100
NATURAL_PROMPT = (
    "The Atlantic Ocean influences weather far beyond its shores because water "
    "stores and transports heat efficiently. Near the equator, sunlight warms "
    "the surface, prevailing winds push currents westward, and evaporation adds "
    "moisture to the atmosphere. Farther north, the Gulf Stream carries warm "
    "water toward Europe while colder, saltier water becomes dense enough to "
    "sink. This overturning circulation exchanges energy between the ocean and "
    "air over decades. Satellites measure sea-surface height and temperature, "
    "research vessels sample chemistry at depth, and drifting instruments report "
    "salinity, pressure, and velocity throughout the year. These observations "
    "help scientists distinguish daily weather from long-term climate trends. "
    "The resulting records support forecasts, navigation, fisheries, and careful "
    "coastal planning."
)
PROMPT_MODE = os.environ.get("PROMPT_MODE", "repeated")
if "PROMPT" in os.environ:
    PROMPT = os.environ["PROMPT"]
elif PROMPT_MODE == "natural":
    PROMPT = NATURAL_PROMPT
elif PROMPT_MODE == "repeated":
    PROMPT = REPEATED_PROMPT
else:
    raise ValueError(f"PROMPT_MODE={PROMPT_MODE!r}; expected repeated or natural")

NAMES = ("q", "k", "v", "g", "beta")
GRAD_NAMES = ("dq", "dk", "dv", "dg", "dbeta")
VALID_START = 16
CAPTURE_BATCH = 8
# DIAG job 20034327 established that end-to-end row drift (~1.9e-2) is benign
# rounding compounded through 47 pullbacks. It is recorded, never gated.
G2_CORE_TOLERANCE = 1e-5
FUSION_GATE_TOL_MLP = float(
    os.environ.get("FUSION_GATE_TOL_MLP", "5e-5")
)
FUSION_GATE_TOL_SHELL = float(
    os.environ.get("FUSION_GATE_TOL_SHELL", "5e-4")
)
BATCH_DRIFT_TOLERANCE = 3e-2
GREEN_RECONSTRUCT_CHUNK = 16
ARTIFACT_SCHEMA = 2
_disable_compile = getattr(
    getattr(torch, "compiler", None), "disable", lambda fn: fn
)


def emit(kind: str, **values: object) -> None:
    print(json.dumps({"kind": kind, **values}, sort_keys=True), flush=True)


def sync() -> None:
    torch.cuda.synchronize()


def timed(fn: Callable[[], Any]) -> tuple[Any, float]:
    sync()
    start = time.perf_counter()
    result = fn()
    sync()
    return result, time.perf_counter() - start


def peak_gib() -> float:
    return torch.cuda.max_memory_allocated() / 2**30


@torch.no_grad()
def _benchmark_cuda_op(
    fn: Callable[[], torch.Tensor], *, warmup: int, repeats: int
) -> float:
    for _ in range(warmup):
        fn()
    sync()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(repeats):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / 1000.0 / repeats


@torch.no_grad()
def startup_matmul_microbenchmark(size: int = 4096) -> dict[str, Any]:
    """Prove the active IEEE, TF32, and BF16 matmul execution classes."""
    left = torch.randn(size, size, device="cuda", dtype=torch.float32)
    right = torch.randn_like(left)
    flop = 2 * size**3
    rows: dict[str, Any] = {}
    cases = (
        ("fp32_ieee", False, "highest", left, right),
        ("tf32", True, "high", left, right),
        (
            "bf16",
            False,
            "highest",
            left.to(torch.bfloat16),
            right.to(torch.bfloat16),
        ),
    )
    for name, allow_tf32, precision, lhs, rhs in cases:
        op = (
            (lambda lhs=lhs, rhs=rhs: bf16_matmul_fp32(lhs, rhs))
            if name == "bf16"
            else (lambda lhs=lhs, rhs=rhs: lhs @ rhs)
        )
        with cuda_matmul_scope(
            allow_tf32=allow_tf32, precision=precision
        ):
            seconds = _benchmark_cuda_op(
                op, warmup=2, repeats=5
            )
        rows[name] = {
            "seconds": seconds,
            "achieved_tflops": flop / seconds / 1e12,
            "allow_tf32": allow_tf32,
            "float32_matmul_precision": precision,
            "input_dtype": str(lhs.dtype),
            "output_dtype": (
                "torch.float32" if name == "bf16" else str(lhs.dtype)
            ),
        }
    emit(
        "matmul_microbenchmark",
        shape=[size, size, size],
        flop=flop,
        modes=rows,
        restored_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
        restored_float32_matmul_precision=(
            torch.get_float32_matmul_precision()
        ),
    )
    del left, right
    return rows


@torch.no_grad()
def resolve_green_tf32x3_auto(
    model, config: "Config", *, seq_len: int
) -> None:
    """Benchmark all four compensated Green contraction shapes."""
    if config.green_tf32x3_mode != "auto":
        return
    gdn_layer = next(
        (
            layer
            for layer in model.layers
            if hasattr(layer, "linear_attn")
        ),
        None,
    )
    if gdn_layer is None:
        config.green_tf32x3 = False
        config.green_tf32x3_fallback = True
        emit(
            "green_tf32x3_selection",
            requested="auto",
            selected="ieee",
            reason="model_has_no_gdn_layer",
        )
        return
    mixer = gdn_layer.linear_attn
    heads = int(mixer.num_v_heads)
    valid_tokens = seq_len - VALID_START - 1
    key_width = int(mixer.head_k_dim)
    value_width = int(mixer.head_v_dim)
    rows = (
        min(config.pullback_chunk, config.resident_seeds)
        if config.resident_seeds > 0
        else config.c_tile
    )
    specs = (
        (
            "delta_bar",
            (heads, valid_tokens, valid_tokens),
            (heads, valid_tokens, rows * value_width),
        ),
        (
            "temporal",
            (heads, valid_tokens, value_width),
            (heads, value_width, valid_tokens * rows),
        ),
        (
            "dk_outer",
            (heads * valid_tokens, key_width, valid_tokens),
            (heads * valid_tokens, valid_tokens, rows),
        ),
        (
            "dq",
            (heads * valid_tokens, key_width, value_width),
            (heads * valid_tokens, value_width, rows),
        ),
    )
    ieee_seconds = 0.0
    tf32x3_seconds = 0.0
    algorithmic_flops = 0
    cases = []
    for name, left_shape, right_shape in specs:
        left = torch.randn(
            *left_shape, device="cuda", dtype=torch.float32
        )
        right = torch.randn(
            *right_shape, device="cuda", dtype=torch.float32
        )
        flop = (
            2
            * left_shape[0]
            * left_shape[1]
            * left_shape[2]
            * right_shape[2]
        )
        with cuda_matmul_scope(allow_tf32=False, precision="highest"):
            case_ieee = _benchmark_cuda_op(
                lambda: torch.bmm(left, right), warmup=1, repeats=3
            )
        case_tf32x3 = _benchmark_cuda_op(
            lambda: tf32x3_bmm(left, right), warmup=1, repeats=3
        )
        ieee_seconds += case_ieee
        tf32x3_seconds += case_tf32x3
        algorithmic_flops += flop
        cases.append(
            {
                "name": name,
                "left_shape": list(left_shape),
                "right_shape": list(right_shape),
                "flop_per_product": flop,
                "ieee_seconds": case_ieee,
                "tf32x3_seconds": case_tf32x3,
            }
        )
        del left, right
    config.green_tf32x3 = tf32x3_seconds < ieee_seconds
    config.green_tf32x3_fallback = not config.green_tf32x3
    emit(
        "green_tf32x3_selection",
        requested="auto",
        selected=("tf32x3" if config.green_tf32x3 else "ieee"),
        reason=(
            "tf32x3_faster_at_green_shape"
            if config.green_tf32x3
            else "tf32x3_not_faster_at_green_shape"
        ),
        heads=heads,
        valid_tokens=valid_tokens,
        rows=rows,
        cases=cases,
        algorithmic_flops=algorithmic_flops,
        ieee_seconds=ieee_seconds,
        ieee_achieved_tflops=(
            algorithmic_flops / ieee_seconds / 1e12
        ),
        tf32x3_seconds=tf32x3_seconds,
        tf32x3_executed_tflops=(
            3 * algorithmic_flops / tf32x3_seconds / 1e12
        ),
        speedup=ieee_seconds / tf32x3_seconds,
    )


@torch.no_grad()
def metrics(actual: torch.Tensor, expected: torch.Tensor) -> dict[str, float | bool]:
    af, ef = actual.float(), expected.float()
    diff = af - ef
    return {
        "equal": bool(torch.equal(actual, expected)),
        "equal_fraction": float((actual == expected).sum().item()) / actual.numel(),
        "max_abs": float(diff.abs().max().item()),
        "rel_fro": float(
            (
                torch.linalg.vector_norm(diff)
                / torch.linalg.vector_norm(ef).clamp_min(1e-30)
            ).item()
        ),
        "cosine": float(
            F.cosine_similarity(af.reshape(-1), ef.reshape(-1), dim=0).item()
        ),
    }


def collapse_capture_tree(
    value: Any,
    label: str,
    replica_checks: dict[str, torch.Tensor],
) -> Any:
    """Offload a capture tree, collapsing tensors whose leading axis is B8."""
    if torch.is_tensor(value):
        detached = value.detach()
        if detached.ndim > 0 and detached.shape[0] == CAPTURE_BATCH:
            replica_checks[label] = torch.count_nonzero(
                detached != detached[:1].expand_as(detached)
            )
            detached = detached[:1]
        return detached.cpu()
    if isinstance(value, tuple):
        return tuple(
            collapse_capture_tree(x, f"{label}[{i}]", replica_checks)
            for i, x in enumerate(value)
        )
    if isinstance(value, list):
        return [
            collapse_capture_tree(x, f"{label}[{i}]", replica_checks)
            for i, x in enumerate(value)
        ]
    if isinstance(value, Mapping):
        return type(value)(
            (
                key,
                collapse_capture_tree(
                    item, f"{label}.{key}", replica_checks
                ),
            )
            for key, item in value.items()
        )
    return value


def capture_replica_zero(
    value: torch.Tensor,
    label: str,
    replica_checks: dict[str, torch.Tensor],
) -> torch.Tensor:
    if value.ndim == 0 or value.shape[0] != CAPTURE_BATCH:
        raise RuntimeError(
            f"{label} has shape {tuple(value.shape)}, expected leading "
            f"capture batch {CAPTURE_BATCH}"
        )
    detached = value.detach()
    replica_checks[label] = torch.count_nonzero(
        detached != detached[:1].expand_as(detached)
    )
    return detached[:1].clone()


def detach_tree(value: Any) -> Any:
    if torch.is_tensor(value):
        return value.detach()
    if isinstance(value, tuple):
        return tuple(detach_tree(x) for x in value)
    if isinstance(value, list):
        return [detach_tree(x) for x in value]
    if isinstance(value, Mapping):
        return type(value)((k, detach_tree(v)) for k, v in value.items())
    return value


def tree_to_cuda(value: Any) -> Any:
    if torch.is_tensor(value):
        return value.cuda(non_blocking=True)
    if isinstance(value, tuple):
        return tuple(tree_to_cuda(x) for x in value)
    if isinstance(value, list):
        return [tree_to_cuda(x) for x in value]
    if isinstance(value, Mapping):
        return type(value)((k, tree_to_cuda(v)) for k, v in value.items())
    return value


def bytes_of(obj: Any) -> int:
    seen: set[int] = set()

    def visit(value: Any) -> int:
        if torch.is_tensor(value):
            key = value.untyped_storage().data_ptr()
            if key in seen:
                return 0
            seen.add(key)
            return value.untyped_storage().nbytes()
        if hasattr(value, "__dict__"):
            return visit(vars(value))
        if isinstance(value, Mapping):
            return sum(visit(x) for x in value.values())
        if isinstance(value, (tuple, list)):
            return sum(visit(x) for x in value)
        return 0

    return visit(obj)


def fallback_l2norm(x: torch.Tensor) -> torch.Tensor:
    """Exact HF fallback primitive order; deliberately remains in input dtype."""
    inv = torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + 1e-6)
    return x * inv


@torch.no_grad()
def fallback_l2norm_to_fp32(x: torch.Tensor) -> torch.Tensor:
    return fallback_l2norm(x).float()


def fp32_chunk_gated_delta_fallback(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    chunk_size: int = 64,
) -> torch.Tensor:
    """Exact HF chunk fallback with an explicitly FP32 operation graph."""
    inputs = (query, key, value, g, beta)
    if any(x.dtype != torch.float32 for x in inputs):
        raise AssertionError(
            f"fp32 core received dtypes {[str(x.dtype) for x in inputs]}"
        )
    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous() for x in (query, key, value, beta, g)
    ]
    batch, heads, sequence_length, key_width = key.shape
    value_width = value.shape[-1]
    pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
    query = F.pad(query, (0, 0, 0, pad_size))
    key = F.pad(key, (0, 0, 0, pad_size))
    value = F.pad(value, (0, 0, 0, pad_size))
    beta = F.pad(beta, (0, pad_size))
    g = F.pad(g, (0, pad_size))
    total_length = sequence_length + pad_size
    query = query * (key_width**-0.5)

    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)
    query, key, value, k_beta, v_beta = [
        x.reshape(batch, heads, -1, chunk_size, x.shape[-1])
        for x in (query, key, value, k_beta, v_beta)
    ]
    g = g.reshape(batch, heads, -1, chunk_size).cumsum(dim=-1)
    decay = ((g.unsqueeze(-1) - g.unsqueeze(-2)).tril().exp()).tril()
    upper_and_diag = torch.triu(
        torch.ones(
            chunk_size, chunk_size, dtype=torch.bool, device=query.device
        ),
        diagonal=0,
    )
    attn = -((k_beta @ key.transpose(-1, -2)) * decay).masked_fill(
        upper_and_diag, 0
    )
    for index in range(1, chunk_size):
        row = attn[..., index, :index].clone()
        sub = attn[..., :index, :index].clone()
        attn[..., index, :index] = row + (row.unsqueeze(-1) * sub).sum(-2)
    attn = attn + torch.eye(
        chunk_size, dtype=torch.float32, device=query.device
    )
    value = attn @ v_beta
    k_cumdecay = attn @ (k_beta * g.exp().unsqueeze(-1))
    state = torch.zeros(
        batch,
        heads,
        key_width,
        value_width,
        dtype=torch.float32,
        device=query.device,
    )
    outputs = torch.zeros_like(value)
    for index in range(total_length // chunk_size):
        q_i, k_i, v_i = (
            query[:, :, index],
            key[:, :, index],
            value[:, :, index],
        )
        local = (q_i @ k_i.transpose(-1, -2)) * decay[:, :, index]
        v_new = v_i - k_cumdecay[:, :, index] @ state
        inter = (q_i * g[:, :, index, :, None].exp()) @ state
        outputs[:, :, index] = inter + local @ v_new
        state = (
            state * g[:, :, index, -1, None, None].exp()
            + (
                k_i
                * (
                    g[:, :, index, -1, None] - g[:, :, index]
                ).exp()[..., None]
            ).transpose(-1, -2)
            @ v_new
        )
    return (
        outputs.reshape(batch, heads, total_length, value_width)[
            :, :, :sequence_length
        ]
        .transpose(1, 2)
        .contiguous()
    )


# Copied verbatim from prototypes/layer-major-chain/hybrid_mlp_chain.py.
# Its primitive order was bitwise exact on every real-model boundary.
@torch.no_grad()
def build_mlp_primals(
    x: torch.Tensor,
    layer,
) -> tuple[torch.Tensor, ...]:
    """Primitive-order cache proven exact by qwen27_b8_calibrated_local_exactness.

    x is one B8 replica [1,S,D]. The B8 replicas are bitwise identical, and
    the official B8 norm/MLP local map was previously verified against this
    B1 cache on all 63 source layers.
    """
    norm = layer.post_attention_layernorm
    x32 = x.float()
    inv_rms = torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + norm.eps)
    weight = 1.0 + norm.weight.float()
    normalized = ((x32 * inv_rms) * weight).to(x.dtype)
    mlp = layer.mlp
    gate = F.linear(normalized, mlp.gate_proj.weight, mlp.gate_proj.bias)
    up = F.linear(normalized, mlp.up_proj.weight, mlp.up_proj.bias)
    activated = F.silu(gate)
    return x32, inv_rms, weight, gate, up, activated


@torch.no_grad()
def exact_mlp_residual_pullback(
    dy: torch.Tensor,
    cache: tuple[torch.Tensor, ...],
    layer,
    *,
    mlp_concat: bool | None = None,
    concat_weight: torch.Tensor | None = None,
    fp32_carried: bool = False,
) -> torch.Tensor:
    """VJP of x + MLP(RMSNorm(x)), preserving official primitive ordering.

    ``fp32_carried`` is the legacy flag name; true now means BF16 GEMM inputs
    with FP32 GEMM outputs and an FP32 elementwise chain.
    """
    x32, inv_rms, weight, gate, up, activated = cache
    mlp = layer.mlp

    cotangent = dy.float() if fp32_carried else dy
    d_hidden = (
        bf16_matmul_fp32(cotangent, mlp.down_proj.weight)
        if fp32_carried
        else cotangent @ mlp.down_proj.weight
    )
    gate_primal = gate.float() if fp32_carried else gate
    up_primal = up.float() if fp32_carried else up
    activated_primal = (
        activated.float() if fp32_carried else activated
    )
    d_gate = torch.ops.aten.silu_backward(
        d_hidden * up_primal, gate_primal
    )
    d_up = d_hidden * activated_primal
    use_concat = concat_weight is not None if mlp_concat is None else mlp_concat
    if use_concat:
        if concat_weight is None:
            raise RuntimeError("MLP concat weight was not built for block")
        # ATen exposes silu_backward as one elementwise kernel, but has no
        # public fused SwiGLU-backward primitive. The two elementwise branches
        # remain eager; only their two input-gradient GEMMs are concatenated.
        d_projection = torch.cat((d_gate, d_up), dim=-1)
        dz = (
            bf16_matmul_fp32(d_projection, concat_weight)
            if fp32_carried
            else d_projection @ concat_weight
        )
        del d_projection
    else:
        # Frozen V2 reference order.
        if fp32_carried:
            dz = bf16_matmul_fp32(d_gate, mlp.gate_proj.weight)
            dz.add_(bf16_matmul_fp32(d_up, mlp.up_proj.weight))
        else:
            dz = (
                d_gate @ mlp.gate_proj.weight
                + d_up @ mlp.up_proj.weight
            )

    # Primitive-order RMSNorm VJP. In particular, keep sum, -0.5, expand,
    # divide, multiply-by-2 as distinct operations; the compact dot/D formula
    # is mathematically equivalent but not bitwise equivalent.
    d_normalized = dz.float() * weight
    direct = d_normalized * inv_rms
    d_inv_rms = (d_normalized * x32).sum(-1, keepdim=True)
    d_variance = (-0.5 * d_inv_rms) * inv_rms.pow(3)
    # Cotangent batch is 8 while the frozen primal cache has batch 1. Expand
    # only the feature axis; x32 then broadcasts across the cotangent batch.
    d_square = d_variance.expand(-1, -1, x32.shape[-1]) / x32.shape[-1]
    through_variance = (d_square * 2) * x32
    dx_branch_float = direct + through_variance
    dx_branch = (
        dx_branch_float
        if fp32_carried
        else dx_branch_float.to(dy.dtype)
    )
    return cotangent + dx_branch


class StopAtPostAttention(Exception):
    def __init__(self, tensor: torch.Tensor):
        super().__init__("intentional stop before MLP")
        self.tensor = tensor


def replay_mixer_to_hmid(layer, x, tail, kwargs) -> torch.Tensor:
    """Run the official block only through its attention/GDN residual add."""

    def stop_hook(_module, args):
        raise StopAtPostAttention(args[0])

    handle = layer.post_attention_layernorm.register_forward_pre_hook(stop_hook)
    try:
        layer(x, *tail, **kwargs)
    except StopAtPostAttention as stop:
        return stop.tensor
    finally:
        handle.remove()
    raise RuntimeError("post-attention norm hook did not fire")


# The following bridge cache and VJP are copied from
# prototypes/gdn-official-chunk-bridge/bridge.py. They intentionally mirror
# the HF fallback one primitive at a time.
@torch.no_grad()
def build_calibrated_cache(
    q0: torch.Tensor,
    k0: torch.Tensor,
    v0: torch.Tensor,
    g0: torch.Tensor,
    beta0: torch.Tensor,
    *,
    chunk_size: int = 64,
    physical_batch: int = 8,
) -> tuple[dict[str, object], torch.Tensor]:
    factors = (q0, k0, v0, beta0, g0)
    q, k, v, beta, g = [
        x.unsqueeze(0)
        .expand(physical_batch, *x.shape)
        .contiguous()
        .transpose(1, 2)
        .contiguous()
        .float()
        for x in factors
    ]
    b, h, t, key_width = k.shape
    value_width = v.shape[-1]
    assert t % chunk_size == 0, (t, chunk_size)
    chunks = t // chunk_size
    scale = key_width**-0.5
    q = q * scale

    v_beta = v * beta.unsqueeze(-1)
    k_beta = k * beta.unsqueeze(-1)
    q, k, v, k_beta, v_beta = [
        x.reshape(b, h, chunks, chunk_size, x.shape[-1])
        for x in (q, k, v, k_beta, v_beta)
    ]
    beta = beta.reshape(b, h, chunks, chunk_size)
    g_input = g.reshape(b, h, chunks, chunk_size)
    g = g_input.cumsum(dim=-1)
    decay = ((g.unsqueeze(-1) - g.unsqueeze(-2)).tril().exp().float()).tril()
    upper_and_diag = torch.triu(
        torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=q.device),
        diagonal=0,
    )
    dot_x = k_beta @ k.transpose(-1, -2)
    x = -(dot_x * decay).masked_fill(upper_and_diag, 0)
    strict = x.clone()
    for i in range(1, chunk_size):
        row = strict[..., i, :i].clone()
        sub = strict[..., :i, :i].clone()
        strict[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
    a_matrix = strict + torch.eye(chunk_size, dtype=strict.dtype, device=strict.device)
    value_tilde = a_matrix @ v_beta
    kb_exp = k_beta * g.exp().unsqueeze(-1)
    k_cumdecay = a_matrix @ kb_exp

    state = torch.zeros(
        b, h, key_width, value_width, dtype=torch.float32, device=q.device
    )
    outputs = []
    state_prev = []
    p_values, r_values, local_attn, v_new_values, a_values = [], [], [], [], []
    qk_values = []
    for ci in range(chunks):
        qi, ki = q[:, :, ci], k[:, :, ci]
        state_prev.append(state)
        qk = qi @ ki.transpose(-1, -2)
        local = qk * decay[:, :, ci]
        v_prime = k_cumdecay[:, :, ci] @ state
        v_new = value_tilde[:, :, ci] - v_prime
        p = qi * g[:, :, ci, :, None].exp()
        output = p @ state + local @ v_new
        r = ki * (g[:, :, ci, -1, None] - g[:, :, ci]).exp()[..., None]
        a = g[:, :, ci, -1].exp()
        state = state * a[..., None, None] + r.transpose(-1, -2) @ v_new
        outputs.append(output)
        p_values.append(p)
        r_values.append(r)
        local_attn.append(local)
        v_new_values.append(v_new)
        a_values.append(a)
        qk_values.append(qk)

    def first(value: torch.Tensor) -> torch.Tensor:
        return value[0].contiguous()

    cache: dict[str, object] = {
        "scale": scale,
        "chunk_size": chunk_size,
        "chunks": chunks,
        "q": first(q),
        "k": first(k),
        "v": first(v),
        "beta": first(beta),
        "g_input": first(g_input),
        "G": first(g),
        "decay": first(decay),
        "dot_x": first(dot_x),
        "X": first(x),
        "N": first(strict),
        "A": first(a_matrix),
        "v_beta": first(v_beta),
        "k_beta": first(k_beta),
        "kb_exp": first(kb_exp),
        "value_tilde": first(value_tilde),
        "k_cumdecay": first(k_cumdecay),
        "state_prev": [first(value) for value in state_prev],
        "P": [first(value) for value in p_values],
        "R": [first(value) for value in r_values],
        "local": [first(value) for value in local_attn],
        "v_new": [first(value) for value in v_new_values],
        "a": [first(value) for value in a_values],
        "qk": [first(value) for value in qk_values],
    }
    output0 = (
        torch.stack(outputs, dim=2)[0]
        .reshape(h, t, value_width)
        .transpose(0, 1)
        .contiguous()
    )
    return cache, output0


@torch.no_grad()
def triangular_vjp_inverse(d_a: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    at = a.transpose(-1, -2).unsqueeze(0)
    return torch.tril(torch.matmul(torch.matmul(at, d_a), at), diagonal=-1)


@torch.no_grad()
def chunk_shared_pullback(
    cache: dict[str, object], do: torch.Tensor, *, triangular_mode: str
) -> tuple[torch.Tensor, ...]:
    q = cache["q"]
    k = cache["k"]
    v = cache["v"]
    beta = cache["beta"]
    g = cache["G"]
    decay = cache["decay"]
    a_matrix = cache["A"]
    v_beta = cache["v_beta"]
    k_beta = cache["k_beta"]
    kb_exp = cache["kb_exp"]
    k_cumdecay = cache["k_cumdecay"]
    chunks = int(cache["chunks"])
    width = int(cache["chunk_size"])
    scale = float(cache["scale"])
    c, t, h, value_width = do.shape
    key_width = q.shape[-1]
    assert t == chunks * width

    do_chunks = do.reshape(c, chunks, width, h, value_width).permute(0, 3, 1, 2, 4)
    dq = torch.empty(
        c, h, chunks, width, key_width, device=do.device, dtype=torch.float32
    )
    dk = torch.empty_like(dq)
    dv = torch.empty(
        c, h, chunks, width, value_width, device=do.device, dtype=torch.float32
    )
    dg = torch.empty(c, h, chunks, width, device=do.device, dtype=torch.float32)
    db = torch.empty_like(dg)
    d_state_next = torch.zeros(
        c, h, key_width, value_width, device=do.device, dtype=torch.float32
    )

    for ci in range(chunks - 1, -1, -1):
        do_i = do_chunks[:, :, ci]
        qi, ki, vi = q[:, ci], k[:, ci], v[:, ci]
        bi, gi = beta[:, ci], g[:, ci]
        ei = decay[:, ci]
        ai = a_matrix[:, ci]
        vbi, kbi, kbei = v_beta[:, ci], k_beta[:, ci], kb_exp[:, ci]
        kci = k_cumdecay[:, ci]
        state = cache["state_prev"][ci]
        p = cache["P"][ci]
        r = cache["R"][ci]
        local = cache["local"][ci]
        vnew = cache["v_new"][ci]
        scalar_a = cache["a"][ci]
        qk = cache["qk"][ci]

        d_p = torch.einsum("chlv,hkv->chlk", do_i, state)
        d_state = torch.einsum("hlk,chlv->chkv", p, do_i)
        d_local = torch.einsum("chlv,hmv->chlm", do_i, vnew)
        d_vnew = torch.einsum("hlm,chlv->chmv", local, do_i)

        d_state.add_(scalar_a[None, :, None, None] * d_state_next)
        d_r = torch.einsum("hlv,chkv->chlk", vnew, d_state_next)
        d_vnew.add_(torch.einsum("hlk,chkv->chlv", r, d_state_next))
        d_scalar_a = torch.sum(d_state_next * state[None], dim=(-1, -2))

        d_kcum = -torch.einsum("chlv,hkv->chlk", d_vnew, state)
        d_state.add_(-torch.einsum("hlk,chlv->chkv", kci, d_vnew))

        d_q = d_p * gi.exp()[None, :, :, None]
        d_g = torch.sum(d_p * p[None], dim=-1)

        r_dot = torch.sum(d_r * r[None], dim=-1)
        d_k = d_r * (gi[:, -1, None] - gi).exp()[None, :, :, None]
        d_g.add_(-r_dot)
        d_g[:, :, -1].add_(r_dot.sum(dim=-1))
        d_g[:, :, -1].add_(d_scalar_a * scalar_a[None])

        d_qk = d_local * ei[None]
        d_q.add_(torch.einsum("chlm,hmk->chlk", d_qk, ki))
        d_k.add_(torch.einsum("chlm,hlk->chmk", d_qk, qi))
        d_e = d_local * qk[None]

        d_a = torch.einsum("chlv,hmv->chlm", d_vnew, vbi)
        d_a.add_(torch.einsum("chlk,hmk->chlm", d_kcum, kbei))
        d_vbeta = torch.einsum("hlm,chlv->chmv", ai, d_vnew)
        d_kbexp = torch.einsum("hlm,chlk->chmk", ai, d_kcum)

        if triangular_mode != "inverse":
            raise ValueError(triangular_mode)
        d_x = triangular_vjp_inverse(d_a, ai)

        d_dot_x = -d_x * ei[None]
        d_e.add_(-d_x * cache["dot_x"][:, ci][None])
        d_kbeta = torch.einsum("chlm,hmk->chlk", d_dot_x, ki)
        d_k.add_(torch.einsum("chlm,hlk->chmk", d_dot_x, kbi))

        d_v = d_vbeta * bi[None, :, :, None]
        d_b = torch.sum(d_vbeta * vi[None], dim=-1)
        exp_g = gi.exp()
        d_k.add_(d_kbexp * (bi * exp_g)[None, :, :, None])
        d_b.add_(torch.sum(d_kbexp * (ki * exp_g[..., None])[None], dim=-1))
        d_g.add_(torch.sum(d_kbexp * kbei[None], dim=-1))
        d_k.add_(d_kbeta * bi[None, :, :, None])
        d_b.add_(torch.sum(d_kbeta * ki[None], dim=-1))

        decay_dot = d_e * ei[None]
        d_g.add_(decay_dot.sum(dim=-1) - decay_dot.sum(dim=-2))
        d_g_input = torch.flip(
            torch.cumsum(torch.flip(d_g, dims=(-1,)), dim=-1), dims=(-1,)
        )

        dq[:, :, ci] = d_q * scale
        dk[:, :, ci] = d_k
        dv[:, :, ci] = d_v
        dg[:, :, ci] = d_g_input
        db[:, :, ci] = d_b
        d_state_next = d_state

    def unchunk(value: torch.Tensor) -> torch.Tensor:
        tail = value.shape[4:]
        return value.permute(0, 2, 3, 1, *range(4, value.ndim)).reshape(c, t, h, *tail)

    return unchunk(dq), unchunk(dk), unchunk(dv), unchunk(dg), unchunk(db)


@dataclass
class Config:
    model_name: str = os.environ.get("MODEL_NAME", "Qwen/Qwen3.6-27B")
    core_mode: str = os.environ.get("CORE_MODE", "green")
    core_oracle_precision: str = os.environ.get(
        "CORE_ORACLE_PRECISION", "bf16"
    )
    shell_mode: str = os.environ.get("SHELL_MODE", "analytic")
    c_tile: int = int(os.environ.get("C_TILE", "64"))
    resident_seeds: int = int(os.environ.get("RESIDENT_SEEDS", "0"))
    seed_range_text: str | None = os.environ.get("SEED_RANGE")
    seed_range: tuple[int, int] | None = field(init=False)
    pullback_chunk: int = int(os.environ.get("PULLBACK_CHUNK", "1024"))
    mlp_concat: bool = os.environ.get("MLP_CONCAT", "0") == "1"
    shell_concat: bool = os.environ.get("SHELL_CONCAT", "0") == "1"
    green_tf32x3_mode: str = os.environ.get("GREEN_TF32X3", "1")
    green_tf32x3: bool = field(init=False)
    green_tf32x3_fallback: bool = field(init=False, default=False)
    compile_pullbacks: bool = (
        os.environ.get("COMPILE_PULLBACKS", "1") == "1"
    )
    shadow_audit: bool = os.environ.get("SHADOW_AUDIT", "0") == "1"
    shadow_audit_block: int = int(
        os.environ.get("SHADOW_AUDIT_BLOCK", "62")
    )
    resident_double_buffer: bool = (
        os.environ.get("RESIDENT_DOUBLE_BUFFER", "0") == "1"
    )
    shell_gate_block: int = int(os.environ.get("SHELL_GATE_BLOCK", "62"))
    max_tiles: int = int(os.environ.get("MAX_TILES", "0"))
    gate_rows: int = int(os.environ.get("GATE_ROWS", "8"))
    # G2 is the fixed per-block, pre-shell-cast FP32 core gate.
    g2_tolerance: float = G2_CORE_TOLERANCE
    # Oracle 20042295 certified the zero-sentinel compact path bitwise across
    # all five modes. Launch scripts default it on; direct runs stay explicit.
    green_compact: bool = os.environ.get("GREEN_COMPACT", "0") == "1"
    compact_witness_block: int = int(
        os.environ.get("COMPACT_WITNESS_BLOCK", "62")
    )
    artifact_path: Path = Path(
        os.environ.get(
            "ARTIFACT_PATH",
            "/path/to/workspace/jacobian-lens-workspace/"
            "prototypes/e2e-layer-major/oracle_rows.pt",
        )
    )
    save_full_j: bool = os.environ.get("SAVE_FULL_J", "0") == "1"
    run_official: bool = os.environ.get("RUN_OFFICIAL", "0") == "1"
    clean_each_tile: bool = os.environ.get("CLEAN_EACH_TILE", "0") == "1"
    save_adjoint_tiles: bool = os.environ.get("SAVE_ADJOINT_TILES", "0") == "1"
    adjoint_dump_dir: Path = Path(
        os.environ.get(
            "ADJOINT_DUMP_DIR",
            "/path/to/workspace/jacobian-lens-workspace/"
            "prototypes/e2e-layer-major/adjoint_tiles",
        )
    )
    diag_block: int | None = (
        int(os.environ["DIAG_BLOCK"])
        if os.environ.get("DIAG_BLOCK")
        else None
    )
    diag_dir: Path = Path(
        os.environ.get("DIAG_DIR", str(HERE / "diag"))
    )

    def __post_init__(self) -> None:
        self.green_tf32x3 = self.green_tf32x3_mode in {"1", "auto"}
        if self.seed_range_text is None:
            self.seed_range = None
        else:
            pieces = self.seed_range_text.split(":")
            if len(pieces) != 2:
                raise ValueError(
                    f"SEED_RANGE={self.seed_range_text!r}; expected start:end"
                )
            try:
                start, end = (int(piece) for piece in pieces)
            except ValueError as error:
                raise ValueError(
                    f"SEED_RANGE={self.seed_range_text!r}; expected integers"
                ) from error
            if start < 0 or end <= start:
                raise ValueError(
                    f"SEED_RANGE={self.seed_range_text!r}; require 0 <= start < end"
                )
            self.seed_range = (start, end)

    def resolved_seed_range(self, d_model: int) -> tuple[int, int]:
        start, end = self.seed_range or (0, d_model)
        if end > d_model:
            raise ValueError(
                f"SEED_RANGE={start}:{end} exceeds d_model={d_model}"
            )
        return start, end

    @property
    def shell_precision_tier(self) -> str:
        if self.shell_mode == "analytic" and (
            self.mlp_concat or self.shell_concat
        ):
            return "bf16-in-fp32-chain-fused-ablation"
        return "bf16-faithful-unfused"

    @property
    def compile_pullbacks_active(self) -> bool:
        return (
            self.compile_pullbacks
            and self.shell_mode == "analytic"
            and self.resident_seeds > 0
            and not (self.mlp_concat or self.shell_concat)
        )

    def validate(self) -> None:
        if self.core_mode not in {"green", "bridge", "autograd"}:
            raise ValueError(f"CORE_MODE={self.core_mode}")
        if self.core_oracle_precision not in {"bf16", "fp32"}:
            raise ValueError(
                "CORE_ORACLE_PRECISION="
                f"{self.core_oracle_precision!r}; expected bf16 or fp32"
            )
        if self.shell_mode not in {"autograd", "analytic"}:
            raise ValueError(f"SHELL_MODE={self.shell_mode!r}")
        if self.shell_mode == "analytic" and self.core_mode != "green":
            raise ValueError("SHELL_MODE=analytic currently requires CORE_MODE=green")
        if (
            (self.mlp_concat or self.shell_concat)
            and self.shell_mode != "analytic"
        ):
            raise ValueError(
                "MLP_CONCAT=1 or SHELL_CONCAT=1 requires SHELL_MODE=analytic"
            )
        if self.resident_seeds and self.shell_mode != "analytic":
            raise ValueError("RESIDENT_SEEDS>0 requires SHELL_MODE=analytic")
        if self.diag_block is not None and self.shell_mode != "autograd":
            raise ValueError("DIAG_BLOCK is a V1 autograd-shell diagnostic")
        if (
            self.c_tile <= 0
            or self.resident_seeds < 0
            or self.pullback_chunk <= 0
            or self.shell_gate_block < 0
            or self.shadow_audit_block < 0
            or self.max_tiles < 0
            or self.gate_rows <= 0
            or self.g2_tolerance <= 0
            or self.compact_witness_block < -1
        ):
            raise ValueError(self)
        if self.save_full_j and self.max_tiles != 0:
            raise ValueError("SAVE_FULL_J=1 requires MAX_TILES=0")
        if self.resident_seeds > 0 and self.resident_seeds > 5120:
            raise ValueError("RESIDENT_SEEDS cannot exceed the 5120 model width")
        for name in (
            "MLP_CONCAT",
            "SHELL_CONCAT",
            "SHADOW_AUDIT",
            "COMPILE_PULLBACKS",
        ):
            if os.environ.get(name, "0") not in {"0", "1"}:
                raise ValueError(f"{name} must be 0 or 1")
        if self.green_tf32x3_mode not in {"0", "1", "auto"}:
            raise ValueError("GREEN_TF32X3 must be 0, 1, or auto")
        if self.green_tf32x3 and self.core_mode != "green":
            raise ValueError(
                "GREEN_TF32X3=1|auto requires CORE_MODE=green"
            )
        if self.shadow_audit and self.resident_seeds <= 0:
            raise ValueError("SHADOW_AUDIT=1 requires RESIDENT_SEEDS>0")
        if self.shadow_audit and not (self.mlp_concat or self.shell_concat):
            raise ValueError(
                "SHADOW_AUDIT=1 requires MLP_CONCAT=1 or SHELL_CONCAT=1"
            )
        if os.environ.get("RESIDENT_DOUBLE_BUFFER", "0") not in {"0", "1"}:
            raise ValueError(
                "RESIDENT_DOUBLE_BUFFER must be 0 or 1, got "
                f"{os.environ.get('RESIDENT_DOUBLE_BUFFER')!r}"
            )
        if self.diag_block is not None:
            if self.diag_block <= 0:
                raise ValueError(f"DIAG_BLOCK={self.diag_block}; expected > 0")
            required = {
                "CORE_MODE": (self.core_mode, "autograd"),
                "CORE_ORACLE_PRECISION": (
                    self.core_oracle_precision,
                    "bf16",
                ),
                "C_TILE": (self.c_tile, CAPTURE_BATCH),
                "MAX_TILES": (self.max_tiles, 1),
                "RUN_OFFICIAL": (self.run_official, False),
            }
            wrong = {
                name: {"actual": actual, "required": expected}
                for name, (actual, expected) in required.items()
                if actual != expected
            }
            if wrong:
                raise ValueError(f"DIAG mode configuration mismatch: {wrong}")


@dataclass
class ForwardCapture:
    activations: dict[int, torch.Tensor]
    hmid: dict[int, torch.Tensor]
    templates: dict[int, tuple[tuple[Any, ...], dict[str, Any]]]
    shells: dict[int, dict[str, torch.Tensor]]
    gdn: dict[int, dict[str, torch.Tensor]]
    core_output: dict[int, torch.Tensor]
    diag: dict[str, Any] | None
    seconds: float
    peak_gib: float


def phase0_capture(
    model, ids: torch.Tensor, *, diag_block: int | None = None
) -> ForwardCapture:
    phase_start = time.perf_counter()
    all_layers = list(range(model.n_layers))
    templates: dict[int, tuple[tuple[Any, ...], dict[str, Any]]] = {}
    hmid_graph: dict[int, torch.Tensor] = {}
    captured: dict[int, dict[str, torch.Tensor]] = {}
    core_outputs: dict[int, torch.Tensor] = {}
    shell_captured: dict[int, dict[str, torch.Tensor]] = {}
    diag_captured: dict[str, dict[str, torch.Tensor]] = {}
    replica_checks: dict[str, torch.Tensor] = {}
    handles = []
    originals: dict[int, tuple[Any, Any]] = {}

    def save_shell_tensor(
        index: int, name: str, value: torch.Tensor
    ) -> None:
        values = shell_captured.setdefault(index, {})
        if name not in values:
            values[name] = capture_replica_zero(
                value, f"shell.{index}.{name}", replica_checks
            )

    def make_block_pre(index: int):
        def hook(_module, args, kwargs):
            hidden = kwargs.get(
                "hidden_states", args[0] if args else None
            )
            if hidden is None:
                raise RuntimeError(
                    f"layer {index}: hidden_states missing from Phase-0 hook"
                )
            save_shell_tensor(index, "input", hidden)
            if args:
                templates[index] = (
                    tuple(detach_tree(x) for x in args[1:]),
                    {k: detach_tree(v) for k, v in kwargs.items()},
                )
            else:
                templates[index] = (
                    (),
                    {
                        k: detach_tree(v)
                        for k, v in kwargs.items()
                        if k != "hidden_states"
                    },
                )

        return hook

    def make_hmid_hook(index: int):
        def hook(_module, args):
            hmid_graph[index] = args[0]
            save_shell_tensor(index, "hmid", args[0])

        return hook

    def make_shell_output_hook(index: int, name: str):
        def hook(_module, _args, output):
            if not torch.is_tensor(output):
                raise TypeError(
                    f"shell capture {index}.{name} returned "
                    f"{type(output).__name__}"
                )
            save_shell_tensor(index, name, output)

        return hook

    def make_gated_output_hook(index: int):
        def hook(_module, _args, output):
            mixer = model.layers[index].linear_attn
            shaped = output.reshape(
                CAPTURE_BATCH, -1, mixer.value_dim
            )
            save_shell_tensor(index, "gated_output", shaped)

        return hook

    def make_core_wrapper(index: int, original):
        def wrapper(q, k, v, g, beta, *args, **kwargs):
            values = (q, k, v, g, beta)
            if index == diag_block and "entry" not in diag_captured:
                diag_captured["entry"] = {
                    name: capture_replica_zero(
                        value, f"diag.{index}.entry.{name}", replica_checks
                    )[0]
                    for name, value in zip(NAMES, values, strict=True)
                }
            result = original(q, k, v, g, beta, *args, **kwargs)
            if index == diag_block and "post_call" not in diag_captured:
                diag_captured["post_call"] = {
                    name: capture_replica_zero(
                        value,
                        f"diag.{index}.post_call.{name}",
                        replica_checks,
                    )[0]
                    for name, value in zip(NAMES, values, strict=True)
                }
            if index not in captured:
                captured[index] = {
                    name: capture_replica_zero(
                        value, f"gdn.{index}.{name}", replica_checks
                    )[0]
                    for name, value in zip(
                        NAMES, values, strict=True
                    )
                }
                core_outputs[index] = capture_replica_zero(
                    result[0], f"gdn.{index}.output", replica_checks
                )
                for name, value in zip(
                    ("query", "key", "value", "g", "beta"),
                    values,
                    strict=True,
                ):
                    save_shell_tensor(index, name, value)
                save_shell_tensor(index, "core_output", result[0])
            return result

        return wrapper

    attention_interfaces: dict[int, Callable[..., Any]] = {}
    attention_configs: dict[int, tuple[Any, str]] = {}
    for layer in model.layers:
        attention = getattr(layer, "self_attn", None)
        if attention is None:
            continue
        backend = getattr(attention.config, "_attn_implementation", None)
        if backend not in {"eager", "sdpa"}:
            raise RuntimeError(
                "Phase-0 analytic shell capture supports eager or sdpa "
                f"attention, got {backend!r}"
            )
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
        from transformers.models.qwen3_5.modeling_qwen3_5 import (
            eager_attention_forward,
        )

        attention_interfaces[id(attention)] = (
            eager_attention_forward
            if backend == "eager"
            else ALL_ATTENTION_FUNCTIONS.get_interface(
                backend, eager_attention_forward
            )
        )
        attention_configs.setdefault(
            id(attention.config), (attention.config, backend)
        )

    capture_interface_name = f"jlens_phase0_capture_{id(model)}"

    def capture_attention_interface(
        module, query, key, value, attention_mask, *args, **kwargs
    ):
        original = attention_interfaces[id(module)]
        result = original(
            module,
            query,
            key,
            value,
            attention_mask,
            *args,
            **kwargs,
        )
        index = module.layer_idx
        for name, tensor in (
            ("query", query),
            ("key", key),
            ("value", value),
            ("core", result[0]),
        ):
            save_shell_tensor(index, name, tensor)
        return result

    if attention_interfaces:
        ALL_ATTENTION_FUNCTIONS.register(
            capture_interface_name, capture_attention_interface
        )
        for attention_config, _backend in attention_configs.values():
            attention_config._attn_implementation = capture_interface_name

    for index, layer in enumerate(model.layers):
        handles.append(
            layer.register_forward_pre_hook(make_block_pre(index), with_kwargs=True)
        )
        handles.append(
            layer.post_attention_layernorm.register_forward_pre_hook(
                make_hmid_hook(index)
            )
        )
        handles.append(
            layer.input_layernorm.register_forward_hook(
                make_shell_output_hook(index, "normalized")
            )
        )
        mixer = getattr(layer, "linear_attn", None)
        if mixer is not None:
            original = mixer.chunk_gated_delta_rule
            originals[index] = (mixer, original)
            mixer.chunk_gated_delta_rule = make_core_wrapper(index, original)
            for name, module in (
                ("projected_qkv", mixer.in_proj_qkv),
                ("z", mixer.in_proj_z),
                ("b", mixer.in_proj_b),
                ("a", mixer.in_proj_a),
                ("conv_full", mixer.conv1d),
            ):
                handles.append(
                    module.register_forward_hook(
                        make_shell_output_hook(index, name)
                    )
                )
            handles.append(
                mixer.norm.register_forward_hook(
                    make_gated_output_hook(index)
                )
            )
        attention = getattr(layer, "self_attn", None)
        if attention is not None:
            for name, module in (
                ("q_projection", attention.q_proj),
                ("k_projection", attention.k_proj),
                ("v_projection", attention.v_proj),
                ("q_normalized", attention.q_norm),
                ("k_normalized", attention.k_norm),
            ):
                handles.append(
                    module.register_forward_hook(
                        make_shell_output_hook(index, name)
                    )
                )

    recorder = jlens.ActivationRecorder(model.layers, at=all_layers)
    torch.cuda.reset_peak_memory_stats()
    try:
        (returned, forward_seconds) = timed(
            lambda recorder=recorder: _forward_with_recorder(
                model, ids.expand(CAPTURE_BATCH, -1), recorder
            )
        )
    finally:
        for handle in handles:
            handle.remove()
        for mixer, original in originals.values():
            mixer.chunk_gated_delta_rule = original
        if attention_interfaces:
            for attention_config, backend in attention_configs.values():
                attention_config._attn_implementation = backend
            ALL_ATTENTION_FUNCTIONS._global_mapping.pop(
                capture_interface_name, None
            )

    del returned
    missing = sorted(set(originals) - set(captured))
    if missing:
        raise RuntimeError(f"uncaptured GDN layers: {missing}")
    activations = {}
    for index in all_layers:
        activations[index] = capture_replica_zero(
            recorder.activations[index],
            f"activation.{index}",
            replica_checks,
        ).cpu()
    hmid = {
        index: capture_replica_zero(
            hmid_graph[index],
            f"hmid.{index}",
            replica_checks,
        ).cpu()
        for index in range(1, model.n_layers)
    }
    # Block zero's h_mid is not needed by the reverse stack, but it is part of
    # the capture audit and must obey the same replica invariant.
    capture_replica_zero(hmid_graph[0], "hmid.0", replica_checks)
    templates_cpu = {
        index: collapse_capture_tree(
            value, f"template.{index}", replica_checks
        )
        for index, value in templates.items()
    }
    gdn_cpu = {}
    for index, values in captured.items():
        gdn_cpu[index] = {
            "q": fallback_l2norm_to_fp32(values["q"]).cpu(),
            "k": fallback_l2norm_to_fp32(values["k"]).cpu(),
            "v": values["v"].float().cpu(),
            "g": values["g"].float().cpu(),
            "beta": values["beta"].float().cpu(),
        }
    diag_cpu = None
    if diag_block is not None:
        if set(diag_captured) != {"entry", "post_call"}:
            raise RuntimeError(
                f"DIAG_BLOCK={diag_block} was not captured as a GDN block"
            )
        diag_cpu = {
            point: {
                name: value.float().cpu()
                for name, value in values.items()
            }
            for point, values in diag_captured.items()
        }
        diag_cpu["phase_a_inputs"] = {
            name: value.clone() for name, value in gdn_cpu[diag_block].items()
        }
    core_outputs_cpu = {index: value.cpu() for index, value in core_outputs.items()}
    shell_required = {
        "gdn": {
            "input",
            "hmid",
            "normalized",
            "projected_qkv",
            "z",
            "b",
            "a",
            "conv_full",
            "query",
            "key",
            "value",
            "g",
            "beta",
            "core_output",
            "gated_output",
        },
        "fa": {
            "input",
            "hmid",
            "normalized",
            "q_projection",
            "k_projection",
            "v_projection",
            "q_normalized",
            "k_normalized",
            "query",
            "key",
            "value",
            "core",
        },
    }
    for index, values in shell_captured.items():
        kind = "gdn" if index in captured else "fa"
        missing_shell = sorted(shell_required[kind] - set(values))
        if missing_shell:
            raise RuntimeError(
                f"layer {index}: incomplete Phase-0 {kind} shell capture "
                f"{missing_shell}"
            )
    shells_cpu = {
        index: {
            name: value.cpu() for name, value in values.items()
        }
        for index, values in shell_captured.items()
    }
    nonidentical = {
        label: int(count.item())
        for label, count in replica_checks.items()
        if int(count.item()) != 0
    }
    emit(
        "capture",
        batch=CAPTURE_BATCH,
        no_grad=True,
        replica_tensors_checked=len(replica_checks),
        all_replicas_bitwise_identical=not nonidentical,
        nonidentical=nonidentical,
    )
    if nonidentical:
        raise AssertionError(f"Phase-0 replica audit failed: {nonidentical}")
    gdn_layers = sorted(captured)
    recorder.activations.clear()
    hmid_graph.clear()
    captured.clear()
    core_outputs.clear()
    templates.clear()
    del recorder
    gc.collect()
    torch.cuda.empty_cache()
    sync()
    seconds = time.perf_counter() - phase_start
    phase_peak_gib = peak_gib()
    emit(
        "graph_severed",
        allocated_gib=torch.cuda.memory_allocated() / 2**30,
    )
    emit(
        "timing",
        phase="phase0",
        seconds=seconds,
        forward_seconds=forward_seconds,
        peak_gib=phase_peak_gib,
        peak_hbm_gib=phase_peak_gib,
        gdn_layers=gdn_layers,
        gdn_count=len(gdn_layers),
        templates=len(templates_cpu),
        shell_captures=len(shells_cpu),
        capture_batch=CAPTURE_BATCH,
    )
    return ForwardCapture(
        activations=activations,
        hmid=hmid,
        templates=templates_cpu,
        shells=shells_cpu,
        gdn=gdn_cpu,
        core_output=core_outputs_cpu,
        diag=diag_cpu,
        seconds=seconds,
        peak_gib=phase_peak_gib,
    )


def _forward_with_recorder(model, ids, recorder):
    with recorder, torch.no_grad():
        return model.forward(ids)


@dataclass
class DiagRuntime:
    block: int
    captured: dict[str, Any]
    bridge_cache: Any = None
    green_primals: Any = None
    green_cache: Any = None
    green_scale: float = 1.0
    wrapper_raw: dict[str, torch.Tensor] = field(default_factory=dict)
    wrapper_normalized: dict[str, torch.Tensor] = field(default_factory=dict)
    do_core: torch.Tensor | None = None
    native_grads: dict[str, tuple[torch.Tensor, ...]] = field(
        default_factory=dict
    )
    return_path: str = "a"
    incoming_adjoint: torch.Tensor | None = None
    d_hmid: torch.Tensor | None = None
    d_x: dict[str, torch.Tensor] = field(default_factory=dict)
    d_x_unmasked: dict[str, torch.Tensor] = field(default_factory=dict)
    dumped: bool = False


@dataclass
class CoreRuntime:
    layer: int
    mode: str
    oracle_precision: str
    original_core: Callable[..., Any]
    output: torch.Tensor
    primal_inputs: dict[str, torch.Tensor]
    oracle_inputs: dict[str, torch.Tensor] = field(default_factory=dict)
    cache: Any = None
    primals: Any = None
    scale: float = 1.0
    end: int = 0
    checked_batches: set[int] = field(default_factory=set)
    required_check_batches: set[int] = field(default_factory=set)
    injection_emitted: bool = False
    event_pairs: list[tuple[torch.cuda.Event, torch.cuda.Event]] = field(
        default_factory=list
    )
    core_seconds: float = 0.0
    core_flops: int = 0
    # Branch-execution accounting: the fp32 oracle is expected to reproduce the
    # bf16 oracle bitwise (see run_gate G2b), so row equality can no longer
    # prove the fp32 branch actually ran. These counters restore that proof.
    bf16_backward_calls: int = 0
    fp32_backward_calls: int = 0
    # Per-block G2 result (bridge/green C=8 gate runs only).
    g2_metrics: Any = None
    g2_tolerance: float = G2_CORE_TOLERANCE
    green_compact: bool = False
    green_tf32x3: bool = False
    green_tf32x3_fallback_reason: str | None = None
    compact_witness_block: int = 62
    diag: DiagRuntime | None = None

    @torch.no_grad()
    def check_inputs(self, values: tuple[torch.Tensor, ...]) -> None:
        batch = values[0].shape[0]
        if batch in self.checked_batches:
            return
        if not self.primal_inputs:
            raise RuntimeError(
                f"layer {self.layer}: capture inputs were released before "
                f"checking replay batch {batch}"
            )
        checks: dict[str, dict[str, float | bool]] = {}
        replicas: dict[str, bool] = {}
        for name, value in zip(NAMES, values, strict=True):
            checks[name] = metrics(value[0].float(), self.primal_inputs[name])
            if value.shape[0] > 1:
                replicas[name] = bool(
                    torch.equal(value, value[:1].expand_as(value))
                )
        tier = (
            "fixed-batch-bitwise"
            if batch == CAPTURE_BATCH
            else "batch-drift"
        )
        if batch == CAPTURE_BATCH:
            passed = all(bool(item["equal"]) for item in checks.values())
            passed = passed and all(replicas.values())
        else:
            passed = all(
                float(item["rel_fro"]) <= BATCH_DRIFT_TOLERANCE
                for item in checks.values()
            )
        emit(
            "seam",
            seam="core_inputs",
            layer=self.layer,
            batch=batch,
            tier=tier,
            tolerance=(
                0.0
                if batch == CAPTURE_BATCH
                else BATCH_DRIFT_TOLERANCE
            ),
            passed=passed,
            checks=checks,
            replicas_equal=replicas,
        )
        if not passed:
            raise AssertionError(
                f"core input seam failed at layer {self.layer}, batch {batch}"
            )
        self.checked_batches.add(batch)
        if self.checked_batches.issuperset(self.required_check_batches):
            self.primal_inputs = {}

    def flush_events(self) -> None:
        for start, end in self.event_pairs:
            self.core_seconds += start.elapsed_time(end) / 1000.0
        self.event_pairs.clear()


def run_g2_block_comparison(
    runtime: "CoreRuntime", do: torch.Tensor, grads: tuple[torch.Tensor, ...]
) -> bool:
    """G2: compare one mode pullback with splice autograd on the same do_core.

    Both sides are FP32 leaves/cotangents/gradients and are compared before the
    common BF16 shell cast. Only [16:end) is asserted. The excluded [0:16)
    prefix is still recorded because Green deliberately zero-fills it.
    """
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    if set(runtime.oracle_inputs) != set(NAMES):
        raise RuntimeError(
            f"layer {runtime.layer}: G2 requires captured FP32 inputs"
        )
    end = runtime.end
    with torch.enable_grad():
        leaves = tuple(
            runtime.oracle_inputs[name]
            .unsqueeze(0)
            .expand(do.shape[0], *runtime.oracle_inputs[name].shape)
            .contiguous()
            .detach()
            .requires_grad_(True)
            for name in NAMES
        )
        output = fp32_chunk_gated_delta_fallback(*leaves)
        reference = torch.autograd.grad(
            output, leaves, grad_outputs=do.float()
        )
    checks: dict[str, dict[str, float | bool]] = {}
    excluded_prefix_checks: dict[str, dict[str, float | bool]] = {}
    worst = 0.0
    worst_component = None
    for name, actual, expected in zip(
        GRAD_NAMES, grads, reference, strict=True
    ):
        if actual.dtype != torch.float32 or expected.dtype != torch.float32:
            raise AssertionError(
                f"layer {runtime.layer} {name}: G2 comparator received "
                f"{actual.dtype} and {expected.dtype}; expected pre-cast FP32"
            )
        value = metrics(
            actual[:, VALID_START:end],
            expected[:, VALID_START:end],
        )
        checks[name] = value
        excluded_prefix_checks[name] = metrics(
            actual[:, :VALID_START],
            expected[:, :VALID_START],
        )
        component_rel = float(value["rel_fro"])
        if component_rel > worst:
            worst = component_rel
            worst_component = name
    passed = all(
        float(value["rel_fro"]) <= runtime.g2_tolerance
        for value in checks.values()
    )
    runtime.g2_metrics = {
        "checks": checks,
        "excluded_prefix_checks": excluded_prefix_checks,
        "worst_rel_fro": worst,
        "worst_component": worst_component,
        "passed": passed,
    }
    emit(
        "gate",
        gate="G2",
        tier="per-block-fp32-pre-cast",
        reference="splice-autograd-fp32-leaves",
        block=runtime.layer,
        mode=runtime.mode,
        green_tf32x3=runtime.green_tf32x3,
        batch=do.shape[0],
        asserted=True,
        tolerance=runtime.g2_tolerance,
        valid_positions=[VALID_START, end],
        excluded_prefix_positions=[0, VALID_START],
        passed=passed,
        worst_rel_fro=worst,
        worst_component=worst_component,
        checks=checks,
        excluded_prefix_checks=excluded_prefix_checks,
    )
    return passed


def build_diag_core_grads(
    runtime: "CoreRuntime",
    saved: tuple[torch.Tensor, ...],
    do: torch.Tensor,
    splice_autograd: tuple[torch.Tensor, ...],
) -> None:
    """Compute all DIAG core VJPs on the exact splice cotangent."""
    diag = runtime.diag
    if diag is None:
        raise RuntimeError("DIAG gradients requested without a DIAG runtime")
    if diag.bridge_cache is None or diag.green_primals is None:
        raise RuntimeError(
            f"layer {runtime.layer}: DIAG Phase-A caches are incomplete"
        )

    bridge = chunk_shared_pullback(
        diag.bridge_cache, do.float(), triangular_mode="inverse"
    )
    valid = apply_green_pullback(
        diag.green_primals,
        do[:, VALID_START : runtime.end].float(),
        diag.green_cache,
        compact=runtime.green_compact,
        tf32x3=runtime.green_tf32x3,
    )
    valid = (valid[0] * diag.green_scale, *valid[1:])
    green_full = []
    for shape, value in zip(
        (tuple(x.shape) for x in saved), valid, strict=True
    ):
        full = torch.zeros(shape, device=do.device, dtype=torch.float32)
        full[:, VALID_START : runtime.end] = value
        green_full.append(full)

    # Match bridge.py::official_vjps: q is unscaled at the FP32 leaf and the
    # raw HF fallback applies K**-0.5 internally.
    with torch.enable_grad():
        audit_leaves = tuple(
            value[0]
            .detach()
            .float()
            .unsqueeze(0)
            .expand(do.shape[0], *value.shape[1:])
            .contiguous()
            .requires_grad_(True)
            for value in saved
        )
        audit_output = runtime.original_core(
            *audit_leaves,
            chunk_size=64,
            initial_state=None,
            output_final_state=False,
            use_qk_l2norm_in_kernel=False,
        )[0]
        audit = torch.autograd.grad(
            audit_output,
            audit_leaves,
            grad_outputs=do.float(),
        )

    diag.do_core = do.detach().clone()
    diag.native_grads = {
        "a": tuple(value.detach() for value in splice_autograd),
        "b": tuple(value.detach() for value in bridge),
        "c": tuple(value.detach() for value in green_full),
        "d": tuple(value.detach() for value in audit),
    }
    emit(
        "diag",
        event="core_paths_computed",
        block=runtime.layer,
        batch=do.shape[0],
        q_scale_convention={
            "leaf_is_unscaled": True,
            "fallback_applies_scale": True,
            "scale": saved[0].shape[-1] ** -0.5,
        },
    )


class CoreSplice(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, g, beta, runtime: CoreRuntime):
        ctx.runtime = runtime
        ctx.dtypes = tuple(x.dtype for x in (q, k, v, g, beta))
        ctx.shapes = tuple(tuple(x.shape) for x in (q, k, v, g, beta))
        if runtime.mode == "autograd":
            ctx.save_for_backward(q, k, v, g, beta)
        runtime.check_inputs((q, k, v, g, beta))
        # Forward is pure injection. The output was captured from the official
        # B8 Phase-0 call and audited replica-by-replica before replica zero was
        # retained. No differently shaped core GEMM runs in this path.
        if not runtime.injection_emitted:
            emit(
                "seam",
                seam="core_output_injected",
                layer=runtime.layer,
                capture_batch=CAPTURE_BATCH,
                replay_batch=q.shape[0],
                output_shape=list(runtime.output.shape),
            )
            runtime.injection_emitted = True
        return runtime.output.expand(q.shape[0], *runtime.output.shape[1:])

    @staticmethod
    def backward(ctx, do):
        runtime: CoreRuntime = ctx.runtime
        diag = runtime.diag
        end = runtime.end
        invalid = torch.count_nonzero(do[:, :VALID_START]).item()
        invalid += torch.count_nonzero(do[:, end:]).item()
        assert invalid == 0, (
            f"layer {runtime.layer}: core cotangent has {invalid} nonzero "
            "entries outside valid positions"
        )
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        start_event.record()

        if diag is not None and diag.native_grads:
            if diag.do_core is None or not torch.equal(do, diag.do_core):
                raise AssertionError(
                    f"layer {runtime.layer}: repeated DIAG shell backward "
                    "changed do_core"
                )
            grads = diag.native_grads[diag.return_path]
        elif runtime.mode == "autograd":
            saved = ctx.saved_tensors
            with torch.enable_grad():
                if runtime.oracle_precision == "bf16":
                    runtime.bf16_backward_calls += 1
                    leaves = tuple(
                        x.detach().requires_grad_(True) for x in saved
                    )
                    grad_output = do
                elif runtime.oracle_precision == "fp32":
                    runtime.fp32_backward_calls += 1
                    # Match bridge/Green's IEEE-fp32 core math and their shell
                    # handoff convention: compute fp32 input cotangents, then
                    # use the common cast below to return them to the bf16
                    # shell graph.
                    torch.set_float32_matmul_precision("highest")
                    torch.backends.cuda.matmul.allow_tf32 = False
                    if set(runtime.oracle_inputs) != set(NAMES):
                        raise RuntimeError(
                            f"layer {runtime.layer}: captured FP32 oracle "
                            "inputs were released or incomplete"
                        )
                    leaves = tuple(
                        runtime.oracle_inputs[name]
                        .unsqueeze(0)
                        .expand(saved[0].shape[0], *runtime.oracle_inputs[name].shape)
                        .contiguous()
                        .detach()
                        .requires_grad_(True)
                        for name in NAMES
                    )
                    grad_output = do.float()
                else:
                    raise ValueError(runtime.oracle_precision)
                if runtime.oracle_precision == "fp32":
                    output = fp32_chunk_gated_delta_fallback(*leaves)
                    if output.dtype != torch.float32:
                        raise AssertionError(
                            f"layer {runtime.layer}: fp32 core produced "
                            f"{output.dtype}"
                        )
                else:
                    q, k, v, g, beta = leaves
                    output = runtime.original_core(
                        q,
                        k,
                        v,
                        g=g,
                        beta=beta,
                        initial_state=None,
                        output_final_state=False,
                        use_qk_l2norm_in_kernel=False,
                        cu_seqlens=None,
                    )[0]
                grads = torch.autograd.grad(
                    output, leaves, grad_outputs=grad_output
                )
                if runtime.oracle_precision == "fp32" and any(
                    value.dtype != torch.float32 for value in grads
                ):
                    raise AssertionError(
                        f"layer {runtime.layer}: fp32 core produced gradient "
                        f"dtypes {[str(value.dtype) for value in grads]}"
                    )
            if diag is not None:
                if runtime.oracle_precision != "bf16":
                    raise AssertionError(
                        "DIAG path (a) must be the G1-proven bf16 oracle"
                    )
                build_diag_core_grads(runtime, saved, do, grads)
                grads = diag.native_grads[diag.return_path]
        elif runtime.mode == "bridge":
            grads = chunk_shared_pullback(
                runtime.cache, do.float(), triangular_mode="inverse"
            )
        elif runtime.mode == "green":
            do_core = do[:, VALID_START:end].float()
            valid = apply_green_pullback(
                runtime.primals,
                do_core,
                runtime.cache,
                compact=runtime.green_compact,
                tf32x3=runtime.green_tf32x3,
            )
            runtime.core_flops += green_pullback_flops(
                do_core,
                runtime.primals,
                tf32x3=runtime.green_tf32x3,
            )
            valid = (valid[0] * runtime.scale, *valid[1:])
            grads_list = []
            for shape, value in zip(ctx.shapes, valid, strict=True):
                full = torch.zeros(shape, device=do.device, dtype=torch.float32)
                full[:, VALID_START:end] = value
                grads_list.append(full)
            grads = tuple(grads_list)
        else:
            raise ValueError(runtime.mode)

        end_event.record()
        runtime.event_pairs.append((start_event, end_event))
        if (
            runtime.mode == "green"
            and not runtime.green_compact
            and runtime.layer == runtime.compact_witness_block
            and runtime.oracle_inputs
            and runtime.g2_metrics is None
        ):
            compacted_primals = copy.deepcopy(runtime.primals)
            compact_green_primals(compacted_primals)
            compacted = apply_green_pullback(
                compacted_primals,
                do_core,
                runtime.cache,
                compact=True,
                tf32x3=runtime.green_tf32x3,
            )
            compacted = (compacted[0] * runtime.scale, *compacted[1:])
            emit(
                "compact_witness",
                block=runtime.layer,
                mode=runtime.mode,
                batch=do.shape[0],
                asserted=False,
                reference="uncompacted-green",
                valid_positions=[VALID_START, end],
                checks={
                    name: metrics(compact_value, full_value)
                    for name, compact_value, full_value in zip(
                        GRAD_NAMES, compacted, valid, strict=True
                    )
                },
            )
            del compacted, compacted_primals
        if (
            runtime.mode in ("bridge", "green")
            and runtime.oracle_inputs
            and runtime.g2_metrics is None
        ):
            passed = run_g2_block_comparison(runtime, do, grads)
            if (
                not passed
                and runtime.mode == "green"
                and runtime.green_tf32x3
            ):
                failed = runtime.g2_metrics
                runtime.green_tf32x3 = False
                runtime.green_tf32x3_fallback_reason = (
                    "per_block_G2_exceeded_1e-5"
                )
                emit(
                    "green_tf32x3_fallback",
                    block=runtime.layer,
                    from_mode="tf32x3",
                    to_mode="fp32_ieee",
                    reason=runtime.green_tf32x3_fallback_reason,
                    failed_worst_rel_fro=failed["worst_rel_fro"],
                    failed_worst_component=failed["worst_component"],
                )
                fallback_start = torch.cuda.Event(enable_timing=True)
                fallback_end = torch.cuda.Event(enable_timing=True)
                fallback_start.record()
                valid = apply_green_pullback(
                    runtime.primals,
                    do_core,
                    runtime.cache,
                    compact=runtime.green_compact,
                    tf32x3=False,
                )
                runtime.core_flops += green_pullback_flops(
                    do_core, runtime.primals, tf32x3=False
                )
                valid = (valid[0] * runtime.scale, *valid[1:])
                fallback_grads = []
                for shape, value in zip(
                    ctx.shapes, valid, strict=True
                ):
                    full = torch.zeros(
                        shape, device=do.device, dtype=torch.float32
                    )
                    full[:, VALID_START:end] = value
                    fallback_grads.append(full)
                grads = tuple(fallback_grads)
                fallback_end.record()
                runtime.event_pairs.append(
                    (fallback_start, fallback_end)
                )
                if not run_g2_block_comparison(runtime, do, grads):
                    raise AssertionError(
                        f"block {runtime.layer}: IEEE Green fallback failed G2"
                    )
        cast = tuple(
            value.to(dtype) for value, dtype in zip(grads, ctx.dtypes, strict=True)
        )
        return (*cast, None)


def install_splice(
    layer,
    runtime: CoreRuntime,
    trace: dict[str, torch.Tensor] | None = None,
):
    mixer = layer.linear_attn
    original = mixer.chunk_gated_delta_rule

    def wrapper(q, k, v, g, beta, *args, **kwargs):
        if args:
            raise RuntimeError(f"unexpected positional core options: {args}")
        if kwargs.get("initial_state") is not None:
            raise RuntimeError("the e2e splice requires an empty recurrent state")
        if kwargs.get("output_final_state", False):
            raise RuntimeError("the e2e splice does not return a final state")
        if kwargs.get("use_qk_l2norm_in_kernel") is not True:
            raise RuntimeError("the e2e splice requires the official Q/K L2 norm")
        if kwargs.get("cu_seqlens") is not None:
            raise RuntimeError("packed sequences are outside this prompt fit")
        if trace is not None:
            for name, value in zip(
                ("q_raw", "k_raw", "v", "g", "beta"),
                (q, k, v, g, beta),
                strict=True,
            ):
                value.retain_grad()
                trace[name] = value
        q_normalized = fallback_l2norm(q)
        k_normalized = fallback_l2norm(k)
        if trace is not None:
            q_normalized.retain_grad()
            k_normalized.retain_grad()
            trace["q_normalized"] = q_normalized
            trace["k_normalized"] = k_normalized
        if runtime.diag is not None and not runtime.diag.wrapper_normalized:
            runtime.diag.wrapper_raw = {
                name: value[0].detach().clone()
                for name, value in zip(
                    NAMES, (q, k, v, g, beta), strict=True
                )
            }
            runtime.diag.wrapper_normalized = {
                "q": q_normalized[0].detach().clone(),
                "k": k_normalized[0].detach().clone(),
            }
        output = CoreSplice.apply(q_normalized, k_normalized, v, g, beta, runtime)
        if trace is not None:
            output.retain_grad()
            trace["core_output"] = output
        return output, None

    mixer.chunk_gated_delta_rule = wrapper
    return mixer, original


@_disable_compile
@torch.no_grad()
def analytic_green_core_pullback(
    runtime: CoreRuntime,
    do: torch.Tensor,
    dtypes: tuple[torch.dtype, ...],
    shapes: tuple[tuple[int, ...], ...],
    *,
    fp32_carried: bool = False,
) -> tuple[torch.Tensor, ...]:
    """Run Green directly; only the lineage tier casts at the core seam."""
    end = runtime.end
    invalid = torch.count_nonzero(do[:, :VALID_START]).item()
    invalid += torch.count_nonzero(do[:, end:]).item()
    if invalid:
        raise AssertionError(
            f"layer {runtime.layer}: analytic core cotangent has {invalid} "
            "nonzeros outside valid positions"
        )
    do_core = do[:, VALID_START:end].float()

    def execute(*, tf32x3: bool) -> tuple[torch.Tensor, ...]:
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        start_event.record()
        valid = apply_green_pullback(
            runtime.primals,
            do_core,
            runtime.cache,
            compact=runtime.green_compact,
            tf32x3=tf32x3,
        )
        runtime.core_flops += green_pullback_flops(
            do_core, runtime.primals, tf32x3=tf32x3
        )
        valid = (valid[0] * runtime.scale, *valid[1:])
        grads_list = []
        for shape, value in zip(shapes, valid, strict=True):
            full = torch.zeros(
                shape, device=do.device, dtype=torch.float32
            )
            full[:, VALID_START:end] = value
            grads_list.append(full)
        end_event.record()
        runtime.event_pairs.append((start_event, end_event))
        return tuple(grads_list)

    grads = execute(tf32x3=runtime.green_tf32x3)

    if (
        runtime.oracle_inputs
        and runtime.g2_metrics is None
    ):
        passed = run_g2_block_comparison(runtime, do, grads)
        if not passed and runtime.green_tf32x3:
            failed = runtime.g2_metrics
            runtime.green_tf32x3 = False
            runtime.green_tf32x3_fallback_reason = (
                "per_block_G2_exceeded_1e-5"
            )
            emit(
                "green_tf32x3_fallback",
                block=runtime.layer,
                from_mode="tf32x3",
                to_mode="fp32_ieee",
                reason=runtime.green_tf32x3_fallback_reason,
                failed_worst_rel_fro=failed["worst_rel_fro"],
                failed_worst_component=failed["worst_component"],
            )
            grads = execute(tf32x3=False)
            if not run_g2_block_comparison(runtime, do, grads):
                raise AssertionError(
                    f"block {runtime.layer}: IEEE Green fallback failed G2"
                )
    if fp32_carried:
        return grads
    return tuple(
        value.to(dtype)
        for value, dtype in zip(grads, dtypes, strict=True)
    )


def _capture_output_grad(
    trace: dict[str, torch.Tensor], name: str
):
    def hook(_module, _args, output):
        if not torch.is_tensor(output):
            raise TypeError(
                f"shell trace {name} returned {type(output).__name__}"
            )
        output.retain_grad()
        trace[name] = output

    return hook


def autograd_shell_reference(
    layer,
    runtime: CoreRuntime | None,
    x_primal: torch.Tensor,
    tail: tuple[Any, ...],
    kwargs: dict[str, Any],
    dy: torch.Tensor,
    *,
    capture_trace: bool,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """Replay the unchanged V1 shell and optionally retain branch cotangents."""
    c = dy.shape[0]
    x = (
        x_primal.expand(c, -1, -1)
        .contiguous()
        .requires_grad_(True)
    )
    tensors: dict[str, torch.Tensor] = {}
    handles = []
    if capture_trace:
        handles.append(
            layer.input_layernorm.register_forward_hook(
                _capture_output_grad(tensors, "input_rms")
            )
        )
        mixer = layer.linear_attn
        for name, module in (
            ("in_proj_qkv", mixer.in_proj_qkv),
            ("in_proj_z", mixer.in_proj_z),
            ("in_proj_b", mixer.in_proj_b),
            ("in_proj_a", mixer.in_proj_a),
            ("conv1d", mixer.conv1d),
            ("gated_norm", mixer.norm),
            ("out_proj", mixer.out_proj),
        ):
            handles.append(
                module.register_forward_hook(
                    _capture_output_grad(tensors, name)
                )
            )
    installed = (
        install_splice(
            layer, runtime, tensors if capture_trace else None
        )
        if runtime is not None
        else None
    )
    try:
        hmid = _grad_replay(layer, x, tail, kwargs)
        d_input = torch.autograd.grad(hmid, x, dy)[0]
    finally:
        for handle in handles:
            handle.remove()
        if installed is not None:
            mixer, original = installed
            mixer.chunk_gated_delta_rule = original
    if not capture_trace:
        return d_input, hmid, {}
    trace = {
        name: value.grad
        for name, value in tensors.items()
        if value.grad is not None
    }
    trace["residual"] = dy
    trace["input"] = d_input
    return d_input, hmid, trace


def gate_analytic_shell(
    *,
    block: int,
    layer_type: str,
    actual: torch.Tensor,
    expected: torch.Tensor,
    actual_trace: dict[str, torch.Tensor],
    expected_trace: dict[str, torch.Tensor],
    valid_end: int,
) -> None:
    value = metrics(
        actual[:, VALID_START:valid_end],
        expected[:, VALID_START:valid_end],
    )
    passed = float(value["rel_fro"]) <= G2_CORE_TOLERANCE
    if actual_trace:
        missing = sorted(set(actual_trace) ^ set(expected_trace))
        if missing:
            raise RuntimeError(
                f"block {block}: shell trace mismatch {missing}"
            )
        for branch in actual_trace:
            branch_metrics = metrics(
                actual_trace[branch], expected_trace[branch]
            )
            # Every currently exposed GDN branch reproduces the reference
            # primitive and dtype sequence, including the internally-FP32 g
            # path. Its contract is therefore bitwise. A <=1e-6 tier is
            # reserved for a future trace that remains FP32 on both sides and
            # necessarily changes association; none does today.
            branch_passed = bool(branch_metrics["equal"])
            emit(
                "shell_gate",
                branch=branch,
                block=block,
                passed=branch_passed,
                metrics=branch_metrics,
                gate="G2_v2_shell_branch",
                tier="bitwise",
                reference="v1-autograd-replayed-shell",
                layer_type=layer_type,
                tolerance=0.0,
            )
            if not branch_passed:
                raise AssertionError(
                    f"analytic shell branch {branch} failed at block "
                    f"{block}: {branch_metrics}"
                )
    emit(
        "gate",
        gate="G2_v2_shell",
        tier="per-block-total-path-fp32-metrics",
        reference="v1-autograd-replayed-shell",
        block=block,
        layer_type=layer_type,
        valid_positions=[VALID_START, valid_end],
        tolerance=G2_CORE_TOLERANCE,
        passed=passed,
        metrics=value,
    )
    if not passed:
        raise AssertionError(
            f"analytic shell G2 failed at block {block}: {value}"
        )


def gate_fp32_carried_fusion(
    *,
    block: int,
    layer_type: str,
    actual_hmid: torch.Tensor,
    reference_hmid: torch.Tensor,
    actual_input: torch.Tensor,
    reference_input: torch.Tensor,
    bf16_faithful_input: torch.Tensor,
    actual_fusion_groups: dict[str, torch.Tensor],
    reference_fusion_groups: dict[str, torch.Tensor],
    valid_end: int,
) -> None:
    """Gate fused order against BF16-in/FP32-chain unfused order."""
    if any(
        value.dtype != torch.float32
        for value in (
            actual_hmid,
            reference_hmid,
            actual_input,
            reference_input,
        )
    ):
        raise AssertionError(
            f"block {block}: fusion gate requires FP32 pre-boundary tensors"
        )
    valid = slice(VALID_START, valid_end)
    checks = {
        "mlp": metrics(
            actual_hmid[:, valid], reference_hmid[:, valid]
        ),
        "mlp_shell": metrics(
            actual_input[:, valid], reference_input[:, valid]
        ),
    }
    tolerances = {
        "mlp": FUSION_GATE_TOL_MLP,
        "mlp_shell": FUSION_GATE_TOL_SHELL,
    }
    passed = all(
        float(checks[name]["rel_fro"]) <= tolerance
        for name, tolerance in tolerances.items()
    )
    if actual_fusion_groups.keys() != reference_fusion_groups.keys():
        raise RuntimeError(
            f"block {block}: fusion-group mismatch "
            f"{sorted(actual_fusion_groups)} vs "
            f"{sorted(reference_fusion_groups)}"
        )
    group_checks = {}
    sequence_length = actual_hmid.shape[1]
    for name in actual_fusion_groups:
        actual_group = actual_fusion_groups[name].reshape(
            actual_hmid.shape[0], sequence_length, -1
        )
        reference_group = reference_fusion_groups[name].reshape(
            actual_hmid.shape[0], sequence_length, -1
        )
        group_checks[name] = metrics(
            actual_group[:, valid], reference_group[:, valid]
        )
    emit(
        "gate",
        gate="G2_v3_fusion",
        tier="per-block-fp32-pre-boundary-cast",
        reference="bf16-in-fp32-chain-unfused-shell",
        block=block,
        layer_type=layer_type,
        valid_positions=[VALID_START, valid_end],
        asserted=True,
        tolerances=tolerances,
        passed=passed,
        checks=checks,
        fusion_group_checks=group_checks,
    )
    rounding = metrics(
        actual_input[:, valid], bf16_faithful_input[:, valid].float()
    )
    emit(
        "gate",
        gate="fusion_rounding_envelope",
        tier="fusion-rounding-envelope",
        reference="bf16-faithful-unfused-shell",
        block=block,
        layer_type=layer_type,
        valid_positions=[VALID_START, valid_end],
        asserted=False,
        tolerance=None,
        passed=None,
        metrics=rounding,
    )
    if not passed:
        raise AssertionError(
            f"BF16-in/FP32-chain fusion gate failed at block {block}: {checks}"
        )


def compact_green_primals(primals) -> None:
    """Drop build-only tensors and the reconstructible `h` trajectory.

    Oracle 20042295 certified the zero-sentinel implementation bitwise on all
    five components. The older failure used uninitialized full-shape storage
    for compacted-away fields.
    """
    # LOUD INVARIANT: compacted-away fields must never retain original-shape
    # uninitialized storage. A zero-length sentinel makes any accidental
    # consumer fail loudly instead of silently reading allocator garbage.
    invalid = torch.zeros(0, device=primals.g.device, dtype=torch.float32)
    primals.q = invalid
    primals.v = invalid
    primals.hprev = invalid
    primals.h = invalid


# Adapted from prototypes/gdn-greens-function/benchmark.py::greens_pullback.
# The only mathematical change is reconstructing
# h = hdecay + k[..., None] * delta[..., None, :] in short time chunks for dq,
# so the redundant full `h` state trajectory need not remain resident.
@torch.no_grad()
def compacted_greens_pullback(
    p,
    do: torch.Tensor,
    cache: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> tuple[torch.Tensor, ...]:
    W, Z, U = cache
    delta_bar = torch.einsum("htj,cjhv->cthv", Z, do)
    scaled = delta_bar * p.beta[None, :, :, None]
    dv = scaled
    db = torch.sum(delta_bar * p.residual[None], dim=-1)

    temporal_dot = torch.einsum("cjhv,thv->ctjh", do, p.delta)
    dk_outer = torch.einsum("htjk,ctjh->cthk", W, temporal_dot)
    dk = dk_outer - torch.einsum("thkv,cthv->cthk", p.hdecay, scaled)

    c, n, heads, _ = do.shape
    key_width = p.k.shape[-1]
    dq = torch.empty(
        c, n, heads, key_width, device=do.device, dtype=torch.float32
    )
    for start in range(0, n, GREEN_RECONSTRUCT_CHUNK):
        stop = min(start + GREEN_RECONSTRUCT_CHUNK, n)
        h = p.hdecay[start:stop] + (
            p.k[start:stop, :, :, None] * p.delta[start:stop, :, None, :]
        )
        dq[:, start:stop] = torch.einsum(
            "thkv,cthv->cthk", h, do[:, start:stop]
        )

    dg = p.g.exp()[None] * torch.einsum("cjhv,htjv->cth", do, U)
    return dq, dk, dv, dg, db


@dataclass
class GreenBMMCache:
    """Green cache with W transposed once for regular per-head BMMs."""

    wt: torch.Tensor  # [H,T,K,J]
    z: torch.Tensor  # [H,T,J]
    u: torch.Tensor  # [H,T,J,V]
    beta: torch.Tensor  # [H,T]
    residual: torch.Tensor  # [H,T,V]
    delta: torch.Tensor  # [H,T,V]
    hdecay: torch.Tensor  # [H,T,K,V]
    gexp: torch.Tensor  # [H,T]


@torch.no_grad()
def build_green_bmm_cache(
    p,
    cache: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> GreenBMMCache:
    w, z, u = cache
    beta = p.beta.permute(1, 0).contiguous()
    residual = p.residual.permute(1, 0, 2).contiguous()
    delta = p.delta.permute(1, 0, 2).contiguous()
    hdecay = p.hdecay.permute(1, 0, 2, 3).contiguous()
    # Rebind the primal fields to views of the packed head-major storage. This
    # removes the old storage after packing and keeps compact reconstruction
    # and diagnostics valid without retaining duplicate trajectories.
    p.beta = beta.permute(1, 0)
    p.residual = residual.permute(1, 0, 2)
    p.delta = delta.permute(1, 0, 2)
    p.hdecay = hdecay.permute(1, 0, 2, 3)
    return GreenBMMCache(
        wt=w.permute(0, 1, 3, 2).contiguous(),
        z=z,
        u=u,
        beta=beta,
        residual=residual,
        delta=delta,
        hdecay=hdecay,
        gexp=p.g.exp().T.contiguous(),
    )


@torch.no_grad()
def tf32x3_greens_pullback(
    p,
    do: torch.Tensor,
    cache: GreenBMMCache,
    *,
    compact: bool,
) -> tuple[torch.Tensor, ...]:
    """Head-major Green apply with four compensated dominant BMMs."""
    if compact:
        h = cache.hdecay + (
            p.k.permute(1, 0, 2)[..., None]
            * cache.delta[:, :, None, :]
        )
    else:
        h = p.h.permute(1, 0, 2, 3)
    return green_position_bmm_pullback(
        do,
        z=cache.z,
        beta=cache.beta,
        residual=cache.residual,
        delta=cache.delta,
        wt=cache.wt,
        hdecay=cache.hdecay,
        h=h,
        u=cache.u,
        gexp=cache.gexp,
        compensated=True,
    )


@torch.no_grad()
def ieee_bmm_greens_pullback(
    p,
    do: torch.Tensor,
    cache: GreenBMMCache,
    *,
    compact: bool,
) -> tuple[torch.Tensor, ...]:
    """Identical V4 layouts with IEEE arithmetic for per-block fallback."""
    if compact:
        h = cache.hdecay + (
            p.k.permute(1, 0, 2)[..., None]
            * cache.delta[:, :, None, :]
        )
    else:
        h = p.h.permute(1, 0, 2, 3)
    return green_position_bmm_pullback(
        do,
        z=cache.z,
        beta=cache.beta,
        residual=cache.residual,
        delta=cache.delta,
        wt=cache.wt,
        hdecay=cache.hdecay,
        h=h,
        u=cache.u,
        gexp=cache.gexp,
        compensated=False,
    )


@torch.no_grad()
def apply_green_pullback(
    p,
    do: torch.Tensor,
    cache: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    *,
    compact: bool,
    tf32x3: bool = False,
) -> tuple[torch.Tensor, ...]:
    if tf32x3:
        if not isinstance(cache, GreenBMMCache):
            raise TypeError("tf32x3 Green apply requires GreenBMMCache")
        return tf32x3_greens_pullback(p, do, cache, compact=compact)
    if isinstance(cache, GreenBMMCache):
        return ieee_bmm_greens_pullback(p, do, cache, compact=compact)
    if compact:
        return compacted_greens_pullback(p, do, cache)
    return green.greens_pullback(p, do, cache)


def green_pullback_flops(
    do: torch.Tensor, p, *, tf32x3: bool
) -> int:
    """Executed contraction FLOPs for one Green pullback."""
    c, tokens, heads, value_width = do.shape
    key_width = p.k.shape[-1]
    temporal = 2 * c * heads * tokens * tokens * value_width
    dk_outer = 2 * c * heads * tokens * tokens * key_width
    state = 2 * c * heads * tokens * key_width * value_width
    if tf32x3:
        # delta-bar, temporal, dk-outer, and dq each execute three products;
        # the local correction and dg remain one-pass IEEE.
        return 7 * temporal + 3 * dk_outer + 4 * state
    return 3 * temporal + dk_outer + 2 * state


@dataclass
class PhaseA:
    activations: dict[int, torch.Tensor]
    templates: dict[int, tuple[tuple[Any, ...], dict[str, Any]]]
    mlp: dict[int, tuple[torch.Tensor, ...]]
    runtimes: dict[int, CoreRuntime]
    shells: dict[int, GDNShellCache | FAShellCache]
    seconds: float
    mlp_seconds: float
    core_cache_seconds: float
    shell_cache_seconds: float
    peak_gib: float


@torch.no_grad()
def reconstruction_metrics(
    predicted_fp32: torch.Tensor,
    captured: torch.Tensor,
) -> dict[str, Any]:
    raw_fp32 = metrics(predicted_fp32, captured.float())
    bf16_cast = metrics(predicted_fp32.to(captured.dtype), captured)
    # Green/bridge rebuild the core forward in IEEE fp32 with einsum/chunked
    # operation order while the HF fallback uses loop order; after casting both
    # to bf16 the reassociation residue measured <= 1.7e-4 across all 47 GDN
    # layers (job 20031699, H200, NGC 25.03), so 5e-4 bounds it with margin.
    # raw_fp32 against the bf16 capture is dominated by capture quantization
    # (~1.6e-3) and stays informational.
    tolerance = 5e-4
    return {
        "raw_fp32": raw_fp32,
        "bf16_cast": bf16_cast,
        "tolerance": tolerance,
        "passed": float(bf16_cast["rel_fro"]) <= tolerance,
    }


def phase_a(model, capture: ForwardCapture, config: Config) -> PhaseA:
    torch.cuda.reset_peak_memory_stats()
    phase_start = time.perf_counter()
    activations = {
        index: value.cuda(non_blocking=True)
        for index, value in capture.activations.items()
        if index < model.n_layers - 1
    }
    templates = {
        index: (tree_to_cuda(tail), tree_to_cuda(kwargs))
        for index, (tail, kwargs) in capture.templates.items()
        if index > 0
    }
    shell_captured = {
        index: {
            name: value.cuda(non_blocking=True)
            for name, value in values.items()
        }
        for index, values in capture.shells.items()
        if index > 0
    }
    mlp_caches = {}
    mlp_seconds = 0.0
    for index in range(1, model.n_layers):
        hmid = capture.hmid[index].cuda(non_blocking=True)
        cache, seconds = timed(
            lambda hmid=hmid, index=index: build_mlp_primals(
                hmid, model.layers[index]
            )
        )
        mlp_caches[index] = cache
        mlp_seconds += seconds
        emit(
            "timing",
            phase="phaseA_mlp",
            layer=index,
            seconds=seconds,
            peak_gib=peak_gib(),
        )
        del hmid

    runtimes = {}
    core_cache_seconds = 0.0
    reverse_gdn = [index for index in sorted(capture.gdn) if 0 < index < model.n_layers]
    for index in reverse_gdn:
        inputs = {
            name: value.cuda(non_blocking=True)
            for name, value in capture.gdn[index].items()
        }
        output = capture.core_output[index].cuda(non_blocking=True)
        original = model.layers[index].linear_attn.chunk_gated_delta_rule
        requires_fallback = (
            config.core_mode != "autograd"
            or config.core_oracle_precision == "fp32"
            or index == config.diag_block
        )
        if requires_fallback and (
            original.__name__ != "torch_chunk_gated_delta_rule"
            or "qwen3_5" not in original.__module__
        ):
            raise RuntimeError(
                f"layer {index} uses {original.__module__}.{original.__name__}; "
                "bridge/green and the fp32 oracle are calibrated to the "
                "HF torch fallback"
            )
        runtime = CoreRuntime(
            layer=index,
            mode=config.core_mode,
            oracle_precision=config.core_oracle_precision,
            original_core=original,
            output=output,
            primal_inputs=inputs,
            oracle_inputs=(
                inputs
                if (
                    config.core_mode == "autograd"
                    and config.core_oracle_precision == "fp32"
                )
                or (
                    # Arm per-block G2 on C=8 gate runs; production C=64
                    # sweeps rely on the separately completed G2 mode runs.
                    config.core_mode in ("bridge", "green")
                    and config.c_tile == CAPTURE_BATCH
                    and config.resident_seeds == 0
                )
                else {}
            ),
            end=inputs["q"].shape[0] - 1,
            required_check_batches=(
                {config.c_tile, CAPTURE_BATCH}
                if config.c_tile == 64
                else {config.c_tile}
            ),
            g2_tolerance=config.g2_tolerance,
            green_compact=config.green_compact,
            green_tf32x3=config.green_tf32x3,
            compact_witness_block=config.compact_witness_block,
            diag=(
                DiagRuntime(block=index, captured=capture.diag)
                if index == config.diag_block and capture.diag is not None
                else None
            ),
        )

        def build_core():
            if runtime.diag is not None:
                runtime.diag.bridge_cache, bridge_predicted = (
                    build_calibrated_cache(
                        *(inputs[name] for name in NAMES)
                    )
                )
                scale = inputs["q"].shape[-1] ** -0.5
                primals = green.build_primals(
                    inputs["q"] * scale,
                    inputs["k"],
                    inputs["v"],
                    inputs["g"],
                    inputs["beta"],
                    VALID_START,
                    runtime.end,
                )
                green_cache = green.build_greens(primals)
                runtime.diag.green_cache = (
                    build_green_bmm_cache(primals, green_cache)
                    if config.green_tf32x3
                    else green_cache
                )
                green_predicted = torch.einsum(
                    "thkv,thk->thv", primals.h, primals.q
                )
                bridge_error = reconstruction_metrics(
                    bridge_predicted, output[0]
                )
                green_error = reconstruction_metrics(
                    green_predicted,
                    output[0, VALID_START : runtime.end],
                )
                if config.green_compact:
                    compact_green_primals(primals)
                runtime.diag.green_primals = primals
                runtime.diag.green_scale = scale
                runtime.diag.captured["phase_a_reconstruction"] = {
                    "bridge": bridge_error,
                    "green": green_error,
                }
                emit(
                    "diag",
                    event="phase_a_caches_built",
                    block=index,
                    bridge_reconstruction=bridge_error,
                    green_reconstruction=green_error,
                    resident_cache_gib=bytes_of(
                        (
                            runtime.diag.bridge_cache,
                            runtime.diag.green_primals,
                            runtime.diag.green_cache,
                        )
                    )
                    / 2**30,
                )
            if config.core_mode == "green":
                scale = inputs["q"].shape[-1] ** -0.5
                primals = green.build_primals(
                    inputs["q"] * scale,
                    inputs["k"],
                    inputs["v"],
                    inputs["g"],
                    inputs["beta"],
                    VALID_START,
                    runtime.end,
                )
                cache = green.build_greens(primals)
                if config.green_tf32x3:
                    cache = build_green_bmm_cache(primals, cache)
                predicted = torch.einsum("thkv,thk->thv", primals.h, primals.q)
                forward_error = reconstruction_metrics(
                    predicted, output[0, VALID_START : runtime.end]
                )
                if config.green_compact:
                    compact_green_primals(primals)
                runtime.scale = scale
                runtime.primals = primals
                runtime.cache = cache
                return forward_error
            if config.core_mode == "bridge":
                runtime.cache, predicted = build_calibrated_cache(
                    *(inputs[name] for name in NAMES)
                )
                return reconstruction_metrics(predicted, output[0])
            return {
                "raw_fp32": {"equal": True, "rel_fro": 0.0, "max_abs": 0.0},
                "bf16_cast": {"equal": True, "rel_fro": 0.0, "max_abs": 0.0},
                "tolerance": 1e-6,
                "passed": True,
            }

        forward_error, seconds = timed(build_core)
        core_cache_seconds += seconds
        runtimes[index] = runtime
        resident_cache_gib = bytes_of((runtime.primals, runtime.cache)) / 2**30
        emit(
            "timing",
            phase="phaseA_core",
            layer=index,
            mode=config.core_mode,
            seconds=seconds,
            cache_gib=resident_cache_gib,
            resident_cache_gib=resident_cache_gib,
            forward_error=forward_error,
            peak_gib=peak_gib(),
        )
        if not forward_error["passed"]:
            emit(
                "gate",
                gate="phaseA_forward_reconstruction",
                mode=config.core_mode,
                layer=index,
                passed=False,
                continued=True,
                tolerance=forward_error["tolerance"],
                metrics=forward_error["bf16_cast"],
            )

    shell_caches: dict[int, GDNShellCache | FAShellCache] = {}
    shell_cache_seconds = 0.0
    if config.shell_mode == "analytic":
        for index in range(1, model.n_layers):
            tail, kwargs = templates[index]
            runtime = runtimes.get(index)
            cache, seconds = timed(
                lambda index=index, tail=tail, kwargs=kwargs: (
                    build_shell_cache(
                        shell_captured[index],
                        model.layers[index],
                        tail,
                        kwargs,
                    )
                )
            )
            shell_caches[index] = cache
            shell_cache_seconds += seconds
            hmid_expected = capture.hmid[index][0].cuda(
                non_blocking=True
            )
            hmid_metrics = metrics(cache.hmid[0], hmid_expected)
            hmid_passed = bool(hmid_metrics["equal"])
            emit(
                "seam",
                seam="analytic_hmid_cache",
                block=index,
                batch=1,
                reference_batch=CAPTURE_BATCH,
                tier="bitwise",
                tolerance=0.0,
                layer_type=(
                    "gdn" if isinstance(cache, GDNShellCache) else "fa"
                ),
                metrics=hmid_metrics,
                passed=hmid_passed,
            )
            if not hmid_passed:
                raise AssertionError(
                    f"analytic hmid cache seam failed at block {index}: "
                    f"{hmid_metrics}"
                )
            emit(
                "timing",
                phase="phaseA_shell",
                layer=index,
                layer_type=(
                    "gdn" if isinstance(cache, GDNShellCache) else "fa"
                ),
                seconds=seconds,
                cache_gib=bytes_of(cache) / 2**30,
                peak_gib=peak_gib(),
            )

    sync()
    phase_seconds = time.perf_counter() - phase_start
    phase_peak_gib = peak_gib()
    per_layer_cache_gib = {
        index: bytes_of((runtime.primals, runtime.cache)) / 2**30
        for index, runtime in runtimes.items()
    }
    resident_core_cache_gib = sum(per_layer_cache_gib.values())
    emit(
        "timing",
        phase="phaseA",
        seconds=phase_seconds,
        mlp_cache_seconds=mlp_seconds,
        core_cache_seconds=core_cache_seconds,
        shell_cache_seconds=shell_cache_seconds,
        resident_core_cache_gib=resident_core_cache_gib,
        resident_core_cache_per_layer_gib=per_layer_cache_gib,
        resident_core_cache_mean_gib=(
            resident_core_cache_gib / len(per_layer_cache_gib)
            if per_layer_cache_gib
            else 0.0
        ),
        resident_core_cache_max_gib=(
            max(per_layer_cache_gib.values()) if per_layer_cache_gib else 0.0
        ),
        peak_gib=phase_peak_gib,
        peak_hbm_gib=phase_peak_gib,
    )
    return PhaseA(
        activations=activations,
        templates=templates,
        mlp=mlp_caches,
        runtimes=runtimes,
        shells=shell_caches,
        seconds=phase_seconds,
        mlp_seconds=mlp_seconds,
        core_cache_seconds=core_cache_seconds,
        shell_cache_seconds=shell_cache_seconds,
        peak_gib=phase_peak_gib,
    )


def make_cotangent(c: int, seq_len: int, d_model: int, dim_start: int) -> torch.Tensor:
    out = torch.zeros(c, seq_len, d_model, device="cuda", dtype=torch.bfloat16)
    rows = torch.arange(c, device="cuda")
    valid = torch.arange(VALID_START, seq_len - 1, device="cuda")
    out[rows[:, None], valid[None, :], dim_start + rows[:, None]] = 1
    return out


@torch.no_grad()
def zero_invalid_(adjoint: torch.Tensor, end: int) -> None:
    adjoint[:, :VALID_START].zero_()
    adjoint[:, end:].zero_()


@dataclass
class SweepResult:
    gate_rows: torch.Tensor
    gate_seed_start: int
    gate_seed_end: int
    row_norms: torch.Tensor
    full_j: torch.Tensor | None
    seed_start: int
    seed_end: int
    completed_rows: int
    total_tiles: int
    tiles_run: int
    seconds: float
    stage: dict[str, float]
    peak_gib: float
    batch_probe: dict[str, Any] | None


def seam_tier(batch: int) -> tuple[str, float]:
    if batch == CAPTURE_BATCH:
        return "fixed-batch-bitwise", 0.0
    return "batch-drift", BATCH_DRIFT_TOLERANCE


@torch.no_grad()
def gate_replay_seam(
    *,
    seam: str,
    block: int,
    batch: int,
    actual: torch.Tensor,
    expected: torch.Tensor,
    context: str,
    layer_type: str,
    replicas_equal: bool | None = None,
    reassociated: bool = False,
) -> None:
    tier, tolerance = seam_tier(batch)
    value = metrics(actual, expected)
    if reassociated:
        tier = "per-block-fp32-reassociated"
        tolerance = G2_CORE_TOLERANCE
        passed = float(value["rel_fro"]) <= tolerance
        if replicas_equal is not None:
            passed = passed and replicas_equal
    elif batch == CAPTURE_BATCH:
        passed = bool(value["equal"])
        if replicas_equal is not None:
            passed = passed and replicas_equal
    else:
        passed = float(value["rel_fro"]) <= tolerance
    emit(
        "seam",
        seam=seam,
        block=block,
        batch=batch,
        context=context,
        tier=tier,
        tolerance=tolerance,
        layer_type=layer_type,
        metrics=value,
        replicas_equal=replicas_equal,
        passed=passed,
    )
    if not passed:
        raise AssertionError(
            f"{seam} seam failed at block {block}, batch {batch}"
        )


def reference_mlp_pullback(
    hmid: torch.Tensor, adjoint: torch.Tensor, layer
) -> torch.Tensor:
    with torch.enable_grad():
        reference_input = hmid.detach().requires_grad_(True)
        reference_output = reference_input + layer.mlp(
            layer.post_attention_layernorm(reference_input)
        )
        return torch.autograd.grad(
            reference_output, reference_input, grad_outputs=adjoint
        )[0]


@torch.no_grad()
def diag_percentiles(value: torch.Tensor) -> dict[str, float]:
    flat = value.detach().double().reshape(-1).cpu()
    points = {
        "p0": 0.0,
        "p1": 0.01,
        "p10": 0.10,
        "p50": 0.50,
        "p90": 0.90,
        "p99": 0.99,
        "p100": 1.0,
    }
    return {
        name: float(torch.quantile(flat, quantile).item())
        for name, quantile in points.items()
    }


@torch.no_grad()
def finalize_diag_dump(
    config: Config,
    capture: ForwardCapture,
    runtime: CoreRuntime,
) -> None:
    diag = runtime.diag
    if diag is None or diag.dumped:
        return
    required = {
        "incoming_adjoint": diag.incoming_adjoint,
        "d_hmid": diag.d_hmid,
        "do_core": diag.do_core,
    }
    missing = [name for name, value in required.items() if value is None]
    if missing or set(diag.native_grads) != {"a", "b", "c", "d"}:
        raise RuntimeError(
            f"layer {runtime.layer}: incomplete DIAG state: "
            f"missing={missing}, paths={sorted(diag.native_grads)}"
        )
    if set(diag.d_x) != {"a", "b", "c", "d"}:
        raise RuntimeError(
            f"layer {runtime.layer}: incomplete DIAG shell paths "
            f"{sorted(diag.d_x)}"
        )

    raw_entry = diag.captured["entry"]
    raw_post = diag.captured["post_call"]
    phase_a_inputs = diag.captured["phase_a_inputs"]
    wrapper_raw = {
        name: value.float().cpu()
        for name, value in diag.wrapper_raw.items()
    }
    wrapper_normalized = {
        name: value.float().cpu()
        for name, value in diag.wrapper_normalized.items()
    }
    input_checks = {}
    for name in NAMES:
        expected = (
            wrapper_normalized[name]
            if name in {"q", "k"}
            else wrapper_raw[name]
        )
        input_checks[name] = {
            "phase0_entry_vs_post_call": metrics(
                raw_entry[name], raw_post[name]
            ),
            "phase0_entry_vs_phaseB_wrapper_raw": metrics(
                raw_entry[name], wrapper_raw[name]
            ),
            "phaseA_vs_phaseB_core_input": metrics(
                phase_a_inputs[name], expected
            ),
        }
    emit(
        "diag",
        event="input_relations",
        block=runtime.layer,
        checks=input_checks,
    )

    norm_tensors = {}
    norm_stats = {}
    for name in ("q", "k"):
        raw = raw_entry[name]
        normalized = wrapper_normalized[name]
        raw_norm = torch.linalg.vector_norm(raw, dim=-1)
        normalized_norm = torch.linalg.vector_norm(normalized, dim=-1)
        relative_change = (
            torch.linalg.vector_norm(normalized - raw, dim=-1)
            / raw_norm.clamp_min(1e-30)
        )
        raw_head_norm = torch.linalg.vector_norm(
            raw.permute(1, 0, 2).reshape(raw.shape[1], -1), dim=-1
        )
        normalized_head_norm = torch.linalg.vector_norm(
            normalized.permute(1, 0, 2).reshape(normalized.shape[1], -1),
            dim=-1,
        )
        relative_head_change = (
            torch.linalg.vector_norm(
                (normalized - raw).permute(1, 0, 2).reshape(raw.shape[1], -1),
                dim=-1,
            )
            / raw_head_norm.clamp_min(1e-30)
        )
        norm_tensors[name] = {
            "raw_norm_per_position_head": raw_norm.float().cpu(),
            "normalized_norm_per_position_head": (
                normalized_norm.float().cpu()
            ),
            "relative_change_per_position_head": (
                relative_change.float().cpu()
            ),
            "raw_norm_per_head": raw_head_norm.float().cpu(),
            "normalized_norm_per_head": normalized_head_norm.float().cpu(),
            "relative_change_per_head": relative_head_change.float().cpu(),
        }
        norm_stats[name] = {
            key: diag_percentiles(value)
            for key, value in norm_tensors[name].items()
        }
    emit(
        "diag_norm_stats",
        block=runtime.layer,
        statistics=norm_stats,
    )

    source_dtypes = (
        diag.wrapper_normalized["q"].dtype,
        diag.wrapper_normalized["k"].dtype,
        diag.wrapper_raw["v"].dtype,
        diag.wrapper_raw["g"].dtype,
        diag.wrapper_raw["beta"].dtype,
    )
    component_names = ("dq", "dk", "dv", "dg", "dbeta")
    paths = {}
    native_paths = {}
    for path_name, native in diag.native_grads.items():
        paths[path_name] = {
            name: value.to(dtype).float().cpu()
            for name, value, dtype in zip(
                component_names, native, source_dtypes, strict=True
            )
        }
        native_paths[path_name] = {
            name: value.float().cpu()
            for name, value in zip(component_names, native, strict=True)
        }
        paths[path_name]["d_x"] = diag.d_x[path_name]

    payload = {
        "schema": 1,
        "block": runtime.layer,
        "metadata": {
            "paths": {
                "a": "splice-autograd",
                "b": "phaseA-bridge",
                "c": "phaseA-green",
                "d": "audit-hf-fallback-fp32-leaves",
            },
            "core_grad_tier": "cast-to-shell-dtype-then-saved-fp32",
            "native_core_grads_included": True,
            "audit_q_leaf_is_unscaled": True,
            "audit_fallback_applies_q_scale": True,
            "q_scale": diag.wrapper_normalized["q"].shape[-1] ** -0.5,
            "valid_positions": [VALID_START, runtime.end],
            "capture_batch": CAPTURE_BATCH,
            "phase_a_reconstruction": diag.captured.get(
                "phase_a_reconstruction"
            ),
        },
        "adjoints": {
            "incoming_adjoint": diag.incoming_adjoint,
            "d_hmid": diag.d_hmid,
            "do_core": diag.do_core.float().cpu(),
        },
        "primals": {
            "captured_raw_entry": raw_entry,
            "captured_raw_post_call": raw_post,
            "phase_a_inputs": phase_a_inputs,
            "wrapper_raw": wrapper_raw,
            "wrapper_normalized": wrapper_normalized,
            "captured_core_output": (
                capture.core_output[runtime.layer].float().cpu()
            ),
        },
        "paths": paths,
        "native_core_grads": native_paths,
        "d_x_unmasked": diag.d_x_unmasked,
        "norm_tensors": norm_tensors,
        "norm_stats": norm_stats,
        "input_checks": input_checks,
    }
    resident_bytes = bytes_of(payload)
    if resident_bytes >= 2 * 2**30:
        raise RuntimeError(
            f"DIAG dump would exceed 2 GiB: {resident_bytes / 2**30:.3f} GiB"
        )
    path = config.diag_dir / f"diag_block_{runtime.layer}.pt"
    atomic_save(payload, path)
    diag.dumped = True
    emit(
        "saved",
        artifact="diag_block",
        block=runtime.layer,
        path=str(path),
        bytes=path.stat().st_size,
        resident_tensor_bytes=resident_bytes,
    )


@dataclass
class BlockWeightPacks:
    mlp: torch.Tensor | None
    shell: torch.Tensor | None


@dataclass
class CompiledPullback:
    """One static-shape per-block callable with local graph accounting."""

    block: int
    region: str
    eager: Callable[[torch.Tensor], torch.Tensor]
    graphs: int = 0
    calls: int = 0
    graphs_after_first_call: int = 0
    recompiled_after_first_call: bool = False
    compiled: Callable[[torch.Tensor], torch.Tensor] = field(init=False)

    def __post_init__(self) -> None:
        self.compiled = torch.compile(
            self.eager,
            backend=self._backend,
            mode="default",
            dynamic=False,
        )

    def _backend(self, graph, example_inputs):
        self.graphs += 1
        return torch._inductor.compile(graph, example_inputs)

    def __call__(self, value: torch.Tensor) -> torch.Tensor:
        before = self.graphs
        result = self.compiled(value)
        self.calls += 1
        if self.calls == 1:
            self.graphs_after_first_call = self.graphs
        elif self.graphs > before:
            self.recompiled_after_first_call = True
        return result

    def record(self) -> dict[str, Any]:
        return {
            "block": self.block,
            "region": self.region,
            "calls": self.calls,
            "graphs": self.graphs,
            "graphs_after_first_call": self.graphs_after_first_call,
            "recompiled_after_first_call": (
                self.recompiled_after_first_call
            ),
        }


@torch.no_grad()
def build_block_weight_packs(
    layer,
    shell_cache: GDNShellCache | FAShellCache | None,
    config: Config,
) -> BlockWeightPacks:
    """Build the fused BF16 weight packs for one Phase-B block."""
    mlp = (
        torch.cat(
            (layer.mlp.gate_proj.weight, layer.mlp.up_proj.weight),
            dim=0,
        )
        if config.mlp_concat
        else None
    )
    shell = None
    if config.shell_concat and shell_cache is not None:
        if isinstance(shell_cache, GDNShellCache):
            mixer = layer.linear_attn
            shell = pack_projection_weights(
                (mixer.in_proj_z, mixer.in_proj_a, mixer.in_proj_b)
            )
        else:
            attn = layer.self_attn
            shell = pack_projection_weights((attn.v_proj, attn.k_proj))
    return BlockWeightPacks(mlp=mlp, shell=shell)


def _run_reverse_tile(
    model,
    capture: ForwardCapture,
    phase: PhaseA,
    config: Config,
    *,
    tile: int,
    dim_start: int,
    c: int,
    stage: dict[str, float],
    gate_rows: torch.Tensor | None,
    norm_sq: torch.Tensor | None,
    full_j: torch.Tensor | None,
    full_j_seed_start: int,
    collect_rows: int,
    gate_seed_start: int,
    gate_seed_end: int,
    check_seams: bool,
    context: str,
    dump_adjoint: bool,
) -> torch.Tensor | None:
    d_model = model.d_model
    seq_len = next(iter(capture.activations.values())).shape[1]
    end = seq_len - 1
    dims = torch.arange(dim_start, dim_start + c, device="cuda")
    adjoint = make_cotangent(c, seq_len, d_model, dim_start)
    fp32_carried_fusion = (
        config.shell_mode == "analytic"
        and (config.mlp_concat or config.shell_concat)
    )
    collected = None
    if collect_rows:
        collected = torch.empty(
            model.n_layers - 1,
            collect_rows,
            d_model,
            device="cuda",
            dtype=torch.float32,
        )

    for block in range(model.n_layers - 1, 0, -1):
        input_boundary = block - 1
        layer = model.layers[block]
        shell_cache = (
            phase.shells[block]
            if config.shell_mode == "analytic"
            else None
        )
        weight_packs = build_block_weight_packs(
            layer, shell_cache, config
        )
        is_diag_block = (
            config.diag_block == block
            and tile == 0
            and context == "main"
        )
        runtime = phase.runtimes.get(block)
        if is_diag_block:
            if runtime is None or runtime.diag is None:
                raise RuntimeError(
                    f"DIAG_BLOCK={block} is not a captured GDN runtime"
                )
            runtime.diag.incoming_adjoint = adjoint.float().cpu()
        d_hmid, seconds = timed(
            lambda adjoint=adjoint, block=block, layer=layer: (
                exact_mlp_residual_pullback(
                    adjoint,
                    phase.mlp[block],
                    layer,
                    concat_weight=weight_packs.mlp,
                    fp32_carried=fp32_carried_fusion,
                )
            )
        )
        stage["mlp_pullback_total"] += seconds
        stage["mlp_pullback_total_flops"] += mlp_pullback_flops(
            adjoint, layer
        )
        if is_diag_block:
            runtime.diag.d_hmid = d_hmid.float().cpu()

        tail, kwargs = phase.templates[block]
        should_gate_shell = False
        bf16_reference_hmid = None
        if config.shell_mode == "analytic":
            assert shell_cache is not None
            core_before = runtime.core_seconds if runtime is not None else 0.0

            def analytic_step(
                shell_dy=d_hmid,
                *,
                shell_concat: bool | None = None,
                fp32_carried: bool = fp32_carried_fusion,
                return_trace: bool = False,
                return_fusion_groups: bool = False,
            ):
                if isinstance(shell_cache, GDNShellCache):
                    if runtime is None:
                        raise RuntimeError(
                            f"block {block}: GDN cache lacks core runtime"
                        )
                    return gdn_shell_pullback(
                        shell_dy,
                        shell_cache,
                        layer,
                        lambda do, dtypes, shapes: (
                            analytic_green_core_pullback(
                                runtime,
                                do,
                                dtypes,
                                shapes,
                                fp32_carried=fp32_carried,
                            )
                        ),
                        return_trace=return_trace,
                        return_fusion_groups=return_fusion_groups,
                        shell_concat=shell_concat,
                        concat_weight=weight_packs.shell,
                        fp32_carried=fp32_carried,
                    )
                fa_result = fa_shell_pullback(
                    shell_dy,
                    shell_cache,
                    layer,
                    shell_concat=shell_concat,
                    concat_weight=weight_packs.shell,
                    fp32_carried=fp32_carried,
                    return_fusion_groups=return_fusion_groups,
                )
                return fa_result if return_fusion_groups else (fa_result, {})

            capture_trace = (
                block == config.shell_gate_block
                and c == CAPTURE_BATCH
                and tile == 0
                and context == "main"
            )
            should_gate_shell = (
                c == CAPTURE_BATCH
                and config.resident_seeds == 0
                and tile == 0
                and context == "main"
            )
            (analytic_result, shell_seconds) = timed(
                lambda: analytic_step(
                    shell_concat=(
                        config.shell_concat
                        if fp32_carried_fusion
                        else None
                    ),
                    return_trace=(
                        capture_trace and not fp32_carried_fusion
                    ),
                    return_fusion_groups=(
                        should_gate_shell and fp32_carried_fusion
                    ),
                )
            )
            d_input, analytic_trace = analytic_result
            core_seconds = 0.0
            if runtime is not None:
                runtime.flush_events()
                core_seconds = runtime.core_seconds - core_before
            shell_only_seconds = max(0.0, shell_seconds - core_seconds)
            stage["shell_pullback_total"] += shell_only_seconds
            shell_flops = shell_pullback_flops(
                d_hmid, shell_cache, layer
            )
            stage["shell_pullback_total_flops"] += shell_flops
            if isinstance(shell_cache, GDNShellCache):
                stage["shell_pullback_gdn_total"] += shell_only_seconds
                stage["shell_pullback_gdn_total_flops"] += shell_flops
            else:
                stage["shell_pullback_fa_total"] += shell_only_seconds
                stage["shell_pullback_fa_total_flops"] += shell_flops
                stage["fa_block_total"] += shell_only_seconds

            hmid = (
                capture.hmid[block]
                .cuda(non_blocking=True)
                .expand(c, -1, -1)
            )
            if should_gate_shell:
                assert c == CAPTURE_BATCH, (
                    f"analytic shell gate requires C={CAPTURE_BATCH}, got {c}"
                )
                assert d_hmid.shape[0] == CAPTURE_BATCH, (
                    "analytic shell gate cotangent did not retain the C8 "
                    f"adjoint tile batch: {tuple(d_hmid.shape)}"
                )
                if fp32_carried_fusion:
                    fp32_reference_hmid = exact_mlp_residual_pullback(
                        adjoint,
                        phase.mlp[block],
                        layer,
                        mlp_concat=False,
                        fp32_carried=True,
                    )
                    (
                        fp32_reference_input,
                        fp32_reference_fusion_groups,
                    ) = analytic_step(
                        fp32_reference_hmid,
                        shell_concat=False,
                        fp32_carried=True,
                        return_fusion_groups=True,
                    )
                    bf16_reference_hmid = exact_mlp_residual_pullback(
                        adjoint,
                        phase.mlp[block],
                        layer,
                        mlp_concat=False,
                        fp32_carried=False,
                    )
                    (
                        bf16_reference_input,
                        bf16_reference_trace,
                    ) = analytic_step(
                        bf16_reference_hmid,
                        shell_concat=False,
                        fp32_carried=False,
                        return_trace=capture_trace,
                    )
                else:
                    bf16_reference_input = d_input
                    bf16_reference_trace = analytic_trace
                reference_result, gate_seconds = timed(
                    lambda capture_trace=capture_trace: (
                        autograd_shell_reference(
                            layer,
                            runtime,
                            phase.activations[input_boundary],
                            tail,
                            kwargs,
                            (
                                bf16_reference_hmid
                                if bf16_reference_hmid is not None
                                else d_hmid
                            ),
                            capture_trace=capture_trace,
                        )
                    )
                )
                reference_input, replayed_hmid, reference_trace = (
                    reference_result
                )
                stage["shell_gate_oracle_total"] += gate_seconds
                layer_type = getattr(
                    layer,
                    "layer_type",
                    getattr(layer, "block_type", "unknown"),
                )
                gate_analytic_shell(
                    block=block,
                    layer_type=layer_type,
                    actual=bf16_reference_input,
                    expected=reference_input,
                    actual_trace=bf16_reference_trace,
                    expected_trace=reference_trace,
                    valid_end=end,
                )
                if fp32_carried_fusion:
                    gate_fp32_carried_fusion(
                        block=block,
                        layer_type=layer_type,
                        actual_hmid=d_hmid,
                        reference_hmid=fp32_reference_hmid,
                        actual_input=d_input,
                        reference_input=fp32_reference_input,
                        bf16_faithful_input=bf16_reference_input,
                        actual_fusion_groups=analytic_trace,
                        reference_fusion_groups=(
                            fp32_reference_fusion_groups
                        ),
                        valid_end=end,
                    )
                hmid = replayed_hmid
                del (
                    reference_input,
                    replayed_hmid,
                    reference_trace,
                    bf16_reference_input,
                    bf16_reference_trace,
                )
                if fp32_carried_fusion:
                    del (
                        fp32_reference_hmid,
                        fp32_reference_input,
                        fp32_reference_fusion_groups,
                    )
            forward_seconds = 0.0
            backward_seconds = shell_seconds
        else:
            x = (
                phase.activations[input_boundary]
                .expand(c, -1, -1)
                .contiguous()
                .requires_grad_(True)
            )
            installed = (
                install_splice(layer, runtime)
                if runtime is not None
                else None
            )
            try:
                hmid, forward_seconds = timed(
                    lambda layer=layer, x=x, tail=tail, kwargs=kwargs: (
                        _grad_replay(layer, x, tail, kwargs)
                    )
                )
                if is_diag_block:
                    d_inputs = {}
                    backward_seconds = 0.0
                    path_names = ("a", "b", "c", "d")
                    for path_index, path_name in enumerate(path_names):
                        runtime.diag.return_path = path_name
                        value, path_seconds = timed(
                            lambda retain=path_index + 1 < len(path_names): (
                                torch.autograd.grad(
                                    hmid,
                                    x,
                                    d_hmid,
                                    retain_graph=retain,
                                )[0]
                            )
                        )
                        d_inputs[path_name] = value
                        backward_seconds += path_seconds
                    runtime.diag.return_path = "a"
                    d_input = d_inputs["a"]
                    for path_name, value in d_inputs.items():
                        runtime.diag.d_x_unmasked[path_name] = (
                            value.float().cpu()
                        )
                        masked = value.detach().clone()
                        zero_invalid_(masked, end)
                        runtime.diag.d_x[path_name] = masked.float().cpu()
                    finalize_diag_dump(config, capture, runtime)
                    del d_inputs
                else:
                    d_input, backward_seconds = timed(
                        lambda hmid=hmid, x=x, d_hmid=d_hmid: (
                            torch.autograd.grad(
                                hmid, x, d_hmid
                            )[0]
                        )
                    )
            finally:
                if installed is not None:
                    mixer, original = installed
                    mixer.chunk_gated_delta_rule = original

            stage["mixer_forward_total"] += forward_seconds
            stage["mixer_backward_total"] += backward_seconds
            stage["mixer_replay_total"] += (
                forward_seconds + backward_seconds
            )
            if runtime is not None:
                runtime.flush_events()
            else:
                stage["fa_block_total"] += (
                    forward_seconds + backward_seconds
                )

        if check_seams:
            layer_type = getattr(
                layer, "layer_type", getattr(layer, "block_type", "unknown")
            )
            if fp32_carried_fusion and bf16_reference_hmid is None:
                # Keep the frozen MLP lineage seam on its original precision
                # tier even for C64/resident probes that do not run the full
                # per-block fused-shell oracle.
                bf16_reference_hmid = exact_mlp_residual_pullback(
                    adjoint,
                    phase.mlp[block],
                    layer,
                    mlp_concat=False,
                    fp32_carried=False,
                )
            expected_hmid = capture.hmid[block][0].cuda(non_blocking=True)
            if config.shell_mode == "autograd" or should_gate_shell:
                gate_replay_seam(
                    seam="hmid_replay",
                    block=block,
                    batch=c,
                    actual=hmid[0],
                    expected=expected_hmid,
                    context=context,
                    layer_type=layer_type,
                    replicas_equal=bool(
                        torch.equal(hmid, hmid[:1].expand_as(hmid))
                    ),
                )
            expected_d_hmid = reference_mlp_pullback(hmid, adjoint, layer)
            gate_replay_seam(
                seam="mlp_mid",
                block=block,
                batch=c,
                actual=(
                    bf16_reference_hmid
                    if bf16_reference_hmid is not None
                    else d_hmid
                ),
                expected=expected_d_hmid,
                context=context,
                layer_type=layer_type,
                reassociated=(
                    config.mlp_concat
                    and not fp32_carried_fusion
                ),
            )
            del expected_hmid, expected_d_hmid
            if bf16_reference_hmid is not None:
                del bf16_reference_hmid

        if fp32_carried_fusion:
            if d_input.dtype != torch.float32:
                raise AssertionError(
                    f"block {block}: fused pullback reached boundary as "
                    f"{d_input.dtype}, expected float32"
                )
            d_input = d_input.to(adjoint.dtype)

        del weight_packs

        if gate_rows is not None:
            rows, accum_seconds = timed(
                lambda d_input=d_input, input_boundary=input_boundary, dims=dims: (
                    _accumulate_rows(
                        d_input,
                        input_boundary,
                        dims,
                        end,
                        gate_rows,
                        norm_sq,
                        full_j,
                        full_j_seed_start,
                        gate_seed_start,
                        gate_seed_end,
                    )
                )
            )
            stage["j_accum_total"] += accum_seconds
            if collected is not None:
                collected[input_boundary] = rows[:collect_rows]
            del rows
        elif collected is not None:
            rows, accum_seconds = timed(
                lambda d_input=d_input: (
                    d_input[:, VALID_START:end].float().mean(dim=1)
                )
            )
            stage["j_accum_total"] += accum_seconds
            collected[input_boundary] = rows[:collect_rows]
            del rows

        zero_invalid_(d_input, end)
        if (
            dump_adjoint
            and config.save_adjoint_tiles
            and config.c_tile == 64
            and tile in {0, 40}
            and input_boundary in {60, 45, 25, 10}
        ):
            path = config.adjoint_dump_dir / (
                f"adjoint_t{tile}_b{input_boundary}.pt"
            )
            atomic_save(d_input.float().cpu(), path)
            emit(
                "saved",
                artifact="adjoint_tile",
                tile=tile,
                boundary=input_boundary,
                shape=list(d_input.shape),
                dtype="float32",
                path=str(path),
                bytes=path.stat().st_size,
            )
        adjoint = d_input.detach()
        if config.shell_mode == "autograd":
            del x
        del hmid, d_hmid, d_input

    del adjoint
    return collected


def distribution_summary(values: list[float]) -> dict[str, float]:
    tensor = torch.tensor(values, dtype=torch.float64)
    return {
        "p50": float(torch.quantile(tensor, 0.50).item()),
        "p90": float(torch.quantile(tensor, 0.90).item()),
        "max": float(tensor.max().item()),
    }


@torch.no_grad()
def compare_batch_probe(
    c8_rows: torch.Tensor,
    candidate_rows: torch.Tensor,
    *,
    actual_batch: int = 64,
    reference_batch: int = CAPTURE_BATCH,
    record_kind: str = "c8_vs_c64",
) -> dict[str, Any]:
    drift = []
    first_failure = None
    for boundary in range(c8_rows.shape[0] - 1, -1, -1):
        value = metrics(candidate_rows[boundary], c8_rows[boundary])
        passed = float(value["rel_fro"]) <= BATCH_DRIFT_TOLERANCE
        drift.append(float(value["rel_fro"]))
        if not passed and first_failure is None:
            first_failure = boundary
        emit(
            record_kind,
            boundary=boundary,
            actual_batch=actual_batch,
            reference_batch=reference_batch,
            tier="batch-drift",
            tolerance=BATCH_DRIFT_TOLERANCE,
            passed=passed,
            metrics=value,
        )
    percentiles = distribution_summary(drift)
    passed = first_failure is None
    summary = {
        "passed": passed,
        "tolerance": BATCH_DRIFT_TOLERANCE,
        "drift_rel_fro_percentiles": percentiles,
        "first_mismatching_boundary": first_failure,
    }
    emit(
        record_kind,
        summary=True,
        actual_batch=actual_batch,
        reference_batch=reference_batch,
        **summary,
    )
    if not passed:
        raise AssertionError(
            f"C{reference_batch}-vs-{actual_batch} self-consistency probe "
            f"exceeded batch-drift "
            f"tolerance at boundary {first_failure}: {percentiles}"
        )
    return summary


def new_stage_totals() -> dict[str, float]:
    return {
        "mlp_pullback_total": 0.0,
        "mixer_forward_total": 0.0,
        "mixer_backward_total": 0.0,
        "mixer_replay_total": 0.0,
        "shell_pullback_total": 0.0,
        "shell_pullback_gdn_total": 0.0,
        "shell_pullback_fa_total": 0.0,
        "shell_gate_oracle_total": 0.0,
        "core_pullback_autograd_total": 0.0,
        "core_pullback_bridge_total": 0.0,
        "core_pullback_green_total": 0.0,
        "fa_block_total": 0.0,
        "j_accum_total": 0.0,
        "c8_probe_total": 0.0,
        "shadow_audit_total": 0.0,
        "mlp_pullback_total_flops": 0,
        "shell_pullback_total_flops": 0,
        "shell_pullback_gdn_total_flops": 0,
        "shell_pullback_fa_total_flops": 0,
        "core_pullback_green_total_flops": 0,
    }


def mlp_pullback_flops(adjoint: torch.Tensor, layer) -> int:
    c, seq_len, d_model = adjoint.shape
    intermediate = layer.mlp.down_proj.weight.shape[1]
    return 4 * c * seq_len * d_model * intermediate


def shell_pullback_flops(
    dy: torch.Tensor,
    cache: GDNShellCache | FAShellCache,
    layer,
) -> int:
    """Model contraction FLOPs covered by the timed analytic shell stage."""
    c, seq_len, _ = dy.shape
    if isinstance(cache, GDNShellCache):
        mixer = layer.linear_attn
        weights = (
            mixer.out_proj.weight,
            mixer.in_proj_b.weight,
            mixer.in_proj_a.weight,
            mixer.in_proj_z.weight,
            mixer.in_proj_qkv.weight,
        )
        linear = 2 * c * seq_len * sum(
            weight.numel() for weight in weights
        )
        convolution = (
            2 * c * cache.seq_len * mixer.conv1d.weight.numel()
        )
        return linear + convolution
    attn = layer.self_attn
    weights = (
        attn.o_proj.weight,
        attn.v_proj.weight,
        attn.k_proj.weight,
        attn.q_proj.weight,
    )
    linear = 2 * c * seq_len * sum(
        weight.numel() for weight in weights
    )
    # QK/PV forward plus their four input-gradient GEMMs.
    attention = (
        12 * c * cache.heads * seq_len**2 * cache.head_dim
    )
    return linear + attention


def add_stage_throughput(stage: dict[str, float]) -> None:
    """Attach achieved TFLOPS to each timed stage with a FLOP counter."""
    for flop_key, flop in tuple(stage.items()):
        if not flop_key.endswith("_flops"):
            continue
        time_key = flop_key.removesuffix("_flops")
        seconds = float(stage.get(time_key, 0.0))
        achieved = (
            float(flop) / seconds / 1e12 if seconds > 0 else 0.0
        )
        stage[f"{time_key}_achieved_tflops"] = achieved
        emit(
            "stage_throughput",
            stage=time_key,
            seconds=seconds,
            flops=int(flop),
            achieved_tflops=achieved,
        )


def phase_b_resident(
    model, capture: ForwardCapture, phase: PhaseA, config: Config
) -> SweepResult:
    """V2 FP32-resident outer sweep with bounded-R per-block pullbacks."""
    d_model = model.d_model
    seed_start, seed_end = config.resolved_seed_range(d_model)
    boundaries = model.n_layers - 1
    seq_len = next(iter(capture.activations.values())).shape[1]
    full_j = None
    if config.save_full_j:
        full_j = torch.empty(
            boundaries,
            seed_end - seed_start,
            d_model,
            device="cpu",
            dtype=torch.float32,
            pin_memory=True,
        )
    stage = new_stage_totals()
    torch.cuda.reset_peak_memory_stats()
    sync()
    phase_start = time.perf_counter()
    shadow_audit_done = False
    fp32_carried_fusion = config.mlp_concat or config.shell_concat
    allocation_telemetry_blocks: set[int] = set()
    chunk_timing: dict[int, dict[str, float | int]] = {}
    compiled_regions: dict[tuple[int, str], CompiledPullback] = {}
    compiled_weight_packs: dict[int, BlockWeightPacks] = {}
    padded_remainder_calls = 0
    active_block = 0
    active_weight_packs: BlockWeightPacks | None = None

    def begin_block(block: int) -> None:
        nonlocal active_block, active_weight_packs
        shell_cache = (
            phase.shells[block]
            if config.shell_mode == "analytic"
            else None
        )
        if (
            config.compile_pullbacks_active
            and block in compiled_weight_packs
        ):
            active_weight_packs = compiled_weight_packs[block]
        else:
            active_weight_packs = build_block_weight_packs(
                model.layers[block], shell_cache, config
            )
            if config.compile_pullbacks_active:
                compiled_weight_packs[block] = active_weight_packs
        active_block = block

    def end_block(block: int) -> None:
        nonlocal active_block, active_weight_packs
        if active_block != block:
            raise RuntimeError(
                f"weight-pack lifetime mismatch: active={active_block}, "
                f"ending={block}"
            )
        if not config.compile_pullbacks_active:
            active_weight_packs = None
        active_block = 0

    def pullback(block: int, adjoint: torch.Tensor) -> torch.Tensor:
        nonlocal shadow_audit_done, padded_remainder_calls
        if active_block != block or active_weight_packs is None:
            raise RuntimeError(
                f"block {block}: transient weight packs are not active"
            )
        weight_packs = active_weight_packs
        layer = model.layers[block]
        telemetry = block not in allocation_telemetry_blocks
        allocated_before = (
            torch.cuda.memory_allocated() if telemetry else 0
        )
        def mlp_step(value: torch.Tensor) -> torch.Tensor:
            return exact_mlp_residual_pullback(
                value,
                phase.mlp[block],
                layer,
                concat_weight=weight_packs.mlp,
                fp32_carried=fp32_carried_fusion,
            )

        mlp_input = adjoint
        rows = adjoint.shape[0]
        if config.compile_pullbacks_active and rows < config.pullback_chunk:
            mlp_input = F.pad(
                adjoint,
                (0, 0, 0, 0, 0, config.pullback_chunk - rows),
            )
            padded_remainder_calls += 1
        if config.compile_pullbacks_active:
            mlp_key = (block, "mlp")
            if mlp_key not in compiled_regions:
                compiled_regions[mlp_key] = CompiledPullback(
                    block, "mlp", mlp_step
                )
            mlp_region = compiled_regions[mlp_key]
            d_hmid, mlp_seconds = timed(
                lambda: mlp_region(mlp_input)
            )
            d_hmid = d_hmid[:rows]
        else:
            d_hmid, mlp_seconds = timed(lambda: mlp_step(mlp_input))
        stage["mlp_pullback_total"] += mlp_seconds
        stage["mlp_pullback_total_flops"] += mlp_pullback_flops(
            mlp_input, layer
        )
        allocated_after_mlp = (
            torch.cuda.memory_allocated() if telemetry else 0
        )
        shell_cache = phase.shells[block]
        runtime = phase.runtimes.get(block)
        core_before = runtime.core_seconds if runtime is not None else 0.0

        def shell_step(shell_dy: torch.Tensor) -> torch.Tensor:
            if isinstance(shell_cache, GDNShellCache):
                if runtime is None:
                    raise RuntimeError(
                        f"block {block}: missing resident GDN runtime"
                    )
                value, _ = gdn_shell_pullback(
                    shell_dy,
                    shell_cache,
                    layer,
                    lambda do, dtypes, shapes: (
                            analytic_green_core_pullback(
                                runtime,
                                do,
                                dtypes,
                                shapes,
                                fp32_carried=fp32_carried_fusion,
                            )
                        ),
                    shell_concat=(
                        config.shell_concat
                        if fp32_carried_fusion
                        else None
                    ),
                    concat_weight=weight_packs.shell,
                    fp32_carried=fp32_carried_fusion,
                )
                return value
            return fa_shell_pullback(
                shell_dy,
                shell_cache,
                layer,
                shell_concat=(
                    config.shell_concat
                    if fp32_carried_fusion
                    else None
                ),
                concat_weight=weight_packs.shell,
                fp32_carried=fp32_carried_fusion,
            )

        shell_input = d_hmid
        if config.compile_pullbacks_active and rows < config.pullback_chunk:
            shell_input = F.pad(
                d_hmid,
                (0, 0, 0, 0, 0, config.pullback_chunk - rows),
            )
        if config.compile_pullbacks_active:
            shell_key = (block, "shell")
            if shell_key not in compiled_regions:
                compiled_regions[shell_key] = CompiledPullback(
                    block, "shell", shell_step
                )
            shell_region = compiled_regions[shell_key]
            d_input, shell_seconds = timed(
                lambda: shell_region(shell_input)
            )
            d_input = d_input[:rows]
        else:
            d_input, shell_seconds = timed(
                lambda: shell_step(shell_input)
            )
        allocated_after_shell = (
            torch.cuda.memory_allocated() if telemetry else 0
        )
        chunk_record = chunk_timing.setdefault(
            adjoint.shape[0],
            {"calls": 0, "mlp_seconds": 0.0, "shell_seconds": 0.0},
        )
        chunk_record["calls"] += 1
        chunk_record["mlp_seconds"] += mlp_seconds
        chunk_record["shell_seconds"] += shell_seconds
        core_seconds = 0.0
        if runtime is not None:
            runtime.flush_events()
            core_seconds = runtime.core_seconds - core_before
        shell_only = max(0.0, shell_seconds - core_seconds)
        stage["shell_pullback_total"] += shell_only
        shell_flops = shell_pullback_flops(
            shell_input, shell_cache, layer
        )
        stage["shell_pullback_total_flops"] += shell_flops
        if isinstance(shell_cache, GDNShellCache):
            stage["shell_pullback_gdn_total"] += shell_only
            stage["shell_pullback_gdn_total_flops"] += shell_flops
        else:
            stage["shell_pullback_fa_total"] += shell_only
            stage["shell_pullback_fa_total_flops"] += shell_flops
            stage["fa_block_total"] += shell_only

        if (
            config.shadow_audit
            and not shadow_audit_done
            and block == config.shadow_audit_block
        ):
            def audit_step() -> tuple[
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
            ]:
                reference_hmid = exact_mlp_residual_pullback(
                    adjoint,
                    phase.mlp[block],
                    layer,
                    mlp_concat=False,
                    fp32_carried=True,
                )
                bf16_hmid = exact_mlp_residual_pullback(
                    adjoint,
                    phase.mlp[block],
                    layer,
                    mlp_concat=False,
                    fp32_carried=False,
                )
                if isinstance(shell_cache, GDNShellCache):
                    if runtime is None:
                        raise RuntimeError(
                            f"block {block}: shadow audit lacks GDN runtime"
                        )
                    reference_input, _ = gdn_shell_pullback(
                        reference_hmid,
                        shell_cache,
                        layer,
                        lambda do, dtypes, shapes: (
                            analytic_green_core_pullback(
                                runtime,
                                do,
                                dtypes,
                                shapes,
                                fp32_carried=True,
                            )
                        ),
                        shell_concat=False,
                        fp32_carried=True,
                    )
                    bf16_input, _ = gdn_shell_pullback(
                        bf16_hmid,
                        shell_cache,
                        layer,
                        lambda do, dtypes, shapes: (
                            analytic_green_core_pullback(
                                runtime,
                                do,
                                dtypes,
                                shapes,
                                fp32_carried=False,
                            )
                        ),
                        shell_concat=False,
                        fp32_carried=False,
                    )
                else:
                    reference_input = fa_shell_pullback(
                        reference_hmid,
                        shell_cache,
                        layer,
                        shell_concat=False,
                        fp32_carried=True,
                    )
                    bf16_input = fa_shell_pullback(
                        bf16_hmid,
                        shell_cache,
                        layer,
                        shell_concat=False,
                        fp32_carried=False,
                    )
                return (
                    reference_hmid,
                    reference_input,
                    bf16_hmid,
                    bf16_input,
                )

            (
                (
                    reference_hmid,
                    reference_input,
                    bf16_hmid,
                    bf16_input,
                ),
                audit_seconds,
            ) = timed(audit_step)
            stage["shadow_audit_total"] += audit_seconds
            checks = {
                "mlp": metrics(d_hmid.float(), reference_hmid.float()),
                "mlp_shell": metrics(d_input.float(), reference_input.float()),
            }
            rounding_envelope = {
                "mlp": metrics(d_hmid.float(), bf16_hmid.float()),
                "mlp_shell": metrics(d_input.float(), bf16_input.float()),
            }
            tolerances = {
                "mlp": FUSION_GATE_TOL_MLP,
                "mlp_shell": FUSION_GATE_TOL_SHELL,
            }
            passed = all(
                float(checks[name]["rel_fro"]) <= tolerance
                for name, tolerance in tolerances.items()
            )
            emit(
                "shadow_audit",
                pattern="1-of-N",
                block=block,
                batch=adjoint.shape[0],
                asserted=True,
                tolerances=tolerances,
                comparison_dtype="float32",
                reference="bf16-in-fp32-chain-unfused-shell",
                tier="per-block-bf16-in-fp32-chain-pre-boundary-cast",
                mlp_concat=config.mlp_concat,
                shell_concat=config.shell_concat,
                checks=checks,
                fusion_rounding_envelope={
                    "asserted": False,
                    "tier": "fusion-rounding-envelope",
                    "reference": "bf16-faithful-unfused-shell",
                    "checks": rounding_envelope,
                },
                seconds=audit_seconds,
                passed=passed,
            )
            shadow_audit_done = True
            del reference_hmid, reference_input, bf16_hmid, bf16_input
            if not passed:
                raise AssertionError(
                    f"V3 shadow audit failed at block {block}: {checks}"
                )
        if fp32_carried_fusion:
            if d_input.dtype != torch.float32:
                raise AssertionError(
                    f"block {block}: resident fused pullback reached "
                    f"boundary as {d_input.dtype}, expected float32"
                )
            boundary_input = d_input.to(adjoint.dtype)
            del d_input
            d_input = boundary_input
        del d_hmid
        if telemetry:
            device_free, device_total = torch.cuda.mem_get_info()
            intermediate = layer.mlp.down_proj.weight.shape[1]
            emit(
                "memory",
                phase="phaseB_pullback_chunk",
                event="observed_chunk_allocation",
                block=block,
                rows=adjoint.shape[0],
                configured_pullback_chunk=config.pullback_chunk,
                allocated_before_gib=allocated_before / 2**30,
                allocated_after_mlp_gib=allocated_after_mlp / 2**30,
                allocated_after_shell_gib=allocated_after_shell / 2**30,
                allocated_end_of_block_gib=(
                    torch.cuda.memory_allocated() / 2**30
                ),
                largest_fp32_chain_tensor_gib=(
                    adjoint.shape[0]
                    * adjoint.shape[1]
                    * intermediate
                    * 4
                    / 2**30
                ),
                device_free_gib=device_free / 2**30,
                device_total_gib=device_total / 2**30,
                global_peak_gib=peak_gib(),
            )
            allocation_telemetry_blocks.add(block)
        return d_input

    resident = run_resident_sweep(
        d_model=d_model,
        seq_len=seq_len,
        boundaries=boundaries,
        resident_seeds=config.resident_seeds,
        pullback_chunk=config.pullback_chunk,
        gate_rows_count=config.gate_rows,
        seed_start=seed_start,
        seed_end=seed_end,
        valid_start=VALID_START,
        max_sweeps=config.max_tiles,
        pullback=pullback,
        emit=emit,
        full_j=full_j,
        full_j_seed_start=seed_start,
        begin_block=begin_block,
        end_block=end_block,
        double_buffer=config.resident_double_buffer,
        live_allocation_groups={
            "model.parameters": bytes_of(
                tuple(model._hf_model.parameters())
            ),
            "cache.activations": bytes_of(phase.activations),
            "cache.templates": bytes_of(phase.templates),
            "cache.mlp": bytes_of(phase.mlp),
            "cache.core": bytes_of(
                tuple(
                    (
                        runtime.output,
                        runtime.primal_inputs,
                        runtime.oracle_inputs,
                        runtime.primals,
                        runtime.cache,
                    )
                    for runtime in phase.runtimes.values()
                )
            ),
            "cache.shell": bytes_of(phase.shells),
        },
    )
    expected_rows = min(
        seed_end - seed_start,
        resident.sweeps_run * config.resident_seeds,
    )
    if resident.completed_rows != expected_rows:
        raise RuntimeError(
            f"resident sweep completed {resident.completed_rows} rows but "
            f"SEED_RANGE={seed_start}:{seed_end} requires {expected_rows}"
        )
    if config.shadow_audit and not shadow_audit_done:
        raise RuntimeError(
            f"shadow audit block {config.shadow_audit_block} was not visited"
        )
    for rows, values in sorted(chunk_timing.items()):
        calls = int(values["calls"])
        emit(
            "timing",
            phase="phaseB_pullback_chunk_summary",
            rows=rows,
            calls=calls,
            mlp_seconds=float(values["mlp_seconds"]),
            shell_seconds=float(values["shell_seconds"]),
            seconds_per_block_call=(
                (
                    float(values["mlp_seconds"])
                    + float(values["shell_seconds"])
                )
                / calls
            ),
        )

    probe_rows = min(CAPTURE_BATCH, seed_end - seed_start)
    probe_started = time.perf_counter()
    c8_rows = _run_reverse_tile(
        model,
        capture,
        phase,
        config,
        tile=0,
        dim_start=seed_start,
        c=probe_rows,
        stage=stage,
        gate_rows=None,
        norm_sq=None,
        full_j=None,
        full_j_seed_start=seed_start,
        collect_rows=probe_rows,
        gate_seed_start=resident.gate_seed_start,
        gate_seed_end=resident.gate_seed_end,
        check_seams=True,
        context="c8_vs_r_probe",
        dump_adjoint=False,
    )
    sync()
    probe_seconds = time.perf_counter() - probe_started
    stage["c8_probe_total"] = probe_seconds
    if c8_rows is None or resident.first_rows is None:
        raise RuntimeError("resident C8-vs-R probe did not retain rows")
    batch_probe = compare_batch_probe(
        c8_rows,
        resident.first_rows,
        actual_batch=min(
            config.pullback_chunk,
            config.resident_seeds,
            seed_end - seed_start,
        ),
        reference_batch=probe_rows,
        record_kind="c8_vs_r",
    )
    del c8_rows, resident.first_rows

    for runtime in phase.runtimes.values():
        stage[f"core_pullback_{runtime.mode}_total"] += (
            runtime.core_seconds
        )
        if runtime.mode == "green":
            stage["core_pullback_green_total_flops"] += runtime.core_flops
    compile_records = [
        region.record()
        for _, region in sorted(compiled_regions.items())
    ]
    compile_recompiled = [
        record
        for record in compile_records
        if record["recompiled_after_first_call"]
    ]
    emit(
        "compile_pullbacks",
        requested=config.compile_pullbacks,
        active=config.compile_pullbacks_active,
        mode="default",
        dynamic=False,
        remainder_policy="zero_row_padding",
        padded_remainder_calls=padded_remainder_calls,
        regions=len(compile_records),
        total_graphs=sum(
            int(record["graphs"]) for record in compile_records
        ),
        recompiled_after_first_call=len(compile_recompiled),
        passed=not compile_recompiled,
        counters=compile_records,
    )
    if compile_recompiled:
        raise AssertionError(
            "compiled pullback recompiled after its first call: "
            f"{compile_recompiled[:4]}"
        )
    add_stage_throughput(stage)
    sync()
    phase_seconds = time.perf_counter() - phase_start
    phase_peak = peak_gib()
    emit(
        "timing",
        phase="phaseB",
        mode="resident",
        seconds=phase_seconds,
        rows=resident.completed_rows,
        seed_range=[seed_start, seed_end],
        gate_seed_range=[
            resident.gate_seed_start,
            resident.gate_seed_end,
        ],
        sweeps=resident.sweeps_run,
        total_sweeps=resident.total_sweeps,
        resident_seeds=config.resident_seeds,
        pullback_chunk=config.pullback_chunk,
        resident_double_buffer=config.resident_double_buffer,
        adjoint_storage_dtype="float32",
        stage=stage,
        peak_gib=phase_peak,
        peak_hbm_gib=phase_peak,
        batch_probe=batch_probe,
    )
    return SweepResult(
        gate_rows=resident.gate_rows,
        gate_seed_start=resident.gate_seed_start,
        gate_seed_end=resident.gate_seed_end,
        row_norms=resident.row_norms,
        full_j=resident.full_j,
        seed_start=resident.seed_start,
        seed_end=resident.seed_end,
        completed_rows=resident.completed_rows,
        total_tiles=resident.total_sweeps,
        tiles_run=resident.sweeps_run,
        seconds=phase_seconds,
        stage=stage,
        peak_gib=phase_peak,
        batch_probe=batch_probe,
    )


def phase_b(
    model, capture: ForwardCapture, phase: PhaseA, config: Config
) -> SweepResult:
    if config.resident_seeds > 0:
        return phase_b_resident(model, capture, phase, config)
    d_model = model.d_model
    seed_start, seed_end = config.resolved_seed_range(d_model)
    boundaries = model.n_layers - 1
    gate_seed_start = min(seed_start, config.gate_rows)
    gate_seed_end = min(seed_end, config.gate_rows)
    gate_seed_end = max(gate_seed_start, gate_seed_end)
    total_tiles = math.ceil((seed_end - seed_start) / config.c_tile)
    tiles_run = (
        total_tiles if config.max_tiles == 0 else min(total_tiles, config.max_tiles)
    )
    gate_rows = torch.zeros(
        boundaries,
        gate_seed_end - gate_seed_start,
        d_model,
        device="cuda",
        dtype=torch.float32,
    )
    norm_sq = torch.zeros(boundaries, device="cuda", dtype=torch.float64)
    full_j = None
    if config.save_full_j:
        full_j = torch.empty(
            boundaries,
            seed_end - seed_start,
            d_model,
            device="cpu",
            dtype=torch.float32,
            pin_memory=True,
        )

    stage = new_stage_totals()
    torch.cuda.reset_peak_memory_stats()
    sync()
    phase_start = time.perf_counter()
    completed_rows = 0
    batch_probe = None

    for tile in range(tiles_run):
        dim_start = seed_start + tile * config.c_tile
        c = min(config.c_tile, seed_end - dim_start)
        tile_start = time.perf_counter()
        c64_rows = _run_reverse_tile(
            model,
            capture,
            phase,
            config,
            tile=tile,
            dim_start=dim_start,
            c=c,
            stage=stage,
            gate_rows=gate_rows,
            norm_sq=norm_sq,
            full_j=full_j,
            full_j_seed_start=seed_start,
            collect_rows=(
                min(CAPTURE_BATCH, c)
                if tile == 0 and config.c_tile == 64
                else 0
            ),
            gate_seed_start=gate_seed_start,
            gate_seed_end=gate_seed_end,
            check_seams=(tile == 0),
            context="main",
            dump_adjoint=True,
        )

        completed_rows += c
        sync()
        emit(
            "timing",
            phase="phaseB_tile",
            tile=tile,
            dim_start=dim_start,
            rows=c,
            seconds=time.perf_counter() - tile_start,
            peak_gib=peak_gib(),
        )

        if tile == 0 and config.c_tile == 64:
            probe_rows = min(CAPTURE_BATCH, c)
            probe_start = time.perf_counter()
            c8_rows = _run_reverse_tile(
                model,
                capture,
                phase,
                config,
                tile=0,
                dim_start=seed_start,
                c=probe_rows,
                stage=stage,
                gate_rows=None,
                norm_sq=None,
                full_j=None,
                full_j_seed_start=seed_start,
                collect_rows=probe_rows,
                gate_seed_start=gate_seed_start,
                gate_seed_end=gate_seed_end,
                check_seams=True,
                context="c8_probe",
                dump_adjoint=False,
            )
            sync()
            probe_seconds = time.perf_counter() - probe_start
            stage["c8_probe_total"] = probe_seconds
            emit(
                "timing",
                phase="phaseB_c8_probe",
                seconds=probe_seconds,
                rows=probe_rows,
                peak_gib=peak_gib(),
            )
            if c8_rows is None or c64_rows is None:
                raise RuntimeError("missing rows for C8-vs-C64 probe")
            batch_probe = compare_batch_probe(
                c8_rows,
                c64_rows,
                actual_batch=c,
                reference_batch=probe_rows,
            )
            del c8_rows, c64_rows

        if config.clean_each_tile:
            gc.collect()
            torch.cuda.empty_cache()

    sync()
    expected_rows = min(
        seed_end - seed_start,
        tiles_run * config.c_tile,
    )
    if completed_rows != expected_rows:
        raise RuntimeError(
            f"sweep completed {completed_rows} rows but expected {expected_rows} "
            f"from SEED_RANGE={seed_start}:{seed_end}"
        )
    for runtime in phase.runtimes.values():
        stage[f"core_pullback_{runtime.mode}_total"] += runtime.core_seconds
        if runtime.mode == "green":
            stage["core_pullback_green_total_flops"] += runtime.core_flops
    add_stage_throughput(stage)
    if config.diag_block is not None:
        diag_runtime = phase.runtimes.get(config.diag_block)
        if (
            diag_runtime is None
            or diag_runtime.diag is None
            or not diag_runtime.diag.dumped
        ):
            raise RuntimeError(
                f"DIAG_BLOCK={config.diag_block} did not produce a dump"
            )
    phase_seconds = time.perf_counter() - phase_start
    phase_peak = peak_gib()
    row_norms = norm_sq.sqrt().float().cpu()
    gate_cpu = gate_rows.cpu()
    emit(
        "timing",
        phase="phaseB",
        seconds=phase_seconds,
        rows=completed_rows,
        seed_range=[seed_start, seed_end],
        gate_seed_range=[gate_seed_start, gate_seed_end],
        tiles=tiles_run,
        total_tiles=total_tiles,
        stage=stage,
        peak_gib=phase_peak,
        peak_hbm_gib=phase_peak,
        batch_probe=batch_probe,
    )
    return SweepResult(
        gate_rows=gate_cpu,
        gate_seed_start=gate_seed_start,
        gate_seed_end=gate_seed_end,
        row_norms=row_norms,
        full_j=full_j,
        seed_start=seed_start,
        seed_end=seed_end,
        completed_rows=completed_rows,
        total_tiles=total_tiles,
        tiles_run=tiles_run,
        seconds=phase_seconds,
        stage=stage,
        peak_gib=phase_peak,
        batch_probe=batch_probe,
    )


def _grad_replay(layer, x, tail, kwargs):
    with torch.enable_grad():
        hmid = replay_mixer_to_hmid(layer, x, tail, kwargs)
    if hmid.shape[0] != x.shape[0]:
        raise AssertionError(
            "SDPA/GDN island replay changed the adjoint tile batch: "
            f"input B{x.shape[0]}, output B{hmid.shape[0]}"
        )
    return hmid


@torch.no_grad()
def _accumulate_rows(
    d_input,
    boundary,
    dims,
    end,
    gate_rows,
    norm_sq,
    full_j,
    full_j_seed_start,
    gate_seed_start,
    gate_seed_end,
):
    rows = d_input[:, VALID_START:end].float().mean(dim=1)
    wanted = (dims >= gate_seed_start) & (dims < gate_seed_end)
    if wanted.any():
        gate_rows[
            boundary, dims[wanted] - gate_seed_start
        ] = rows[wanted]
    norm_sq[boundary].add_(rows.double().square().sum())
    if full_j is not None:
        dim_start = int(dims[0].item())
        local_start = dim_start - full_j_seed_start
        full_j[
            boundary, local_start : local_start + rows.shape[0]
        ].copy_(
            rows, non_blocking=True
        )
    return rows


def atomic_save(value: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    torch.save(value, temporary)
    os.replace(temporary, path)


def rows_digest(value: torch.Tensor) -> str:
    raw = value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()[:16]


def emit_artifact_rows_digests(
    artifact: Mapping[str, Any], *, operation: str, path: Path
) -> None:
    def visit(value: Any, slot: str) -> None:
        if torch.is_tensor(value):
            emit(
                "artifact_rows_digest",
                operation=operation,
                path=str(path),
                slot=slot,
                shape=list(value.shape),
                dtype=str(value.dtype),
                sha256=rows_digest(value),
            )
        elif isinstance(value, Mapping):
            for key in sorted(value, key=str):
                visit(value[key], f"{slot}.{key}")

    if "official_rows" in artifact:
        visit(artifact["official_rows"], "official_rows")
    if "oracle_rows" in artifact:
        visit(artifact["oracle_rows"], "oracle_rows")
    for run_key, run in sorted(artifact.get("runs", {}).items()):
        if isinstance(run, Mapping) and "gate_rows" in run:
            visit(run["gate_rows"], f"runs.{run_key}.gate_rows")


def compute_official_rows(model, config: Config) -> dict[str, Any]:
    source_layers = list(range(model.n_layers - 1))
    torch.cuda.reset_peak_memory_stats()
    sync()
    start = time.perf_counter()
    jacobians, seq_len, n_valid = jlens.jacobian_for_prompt(
        model,
        PROMPT,
        source_layers=source_layers,
        dim_batch=8,
        max_seq_len=128,
    )
    sync()
    seconds = time.perf_counter() - start
    rows = {
        index: value[: config.gate_rows].clone() for index, value in jacobians.items()
    }
    del jacobians
    artifact = {
        "schema": ARTIFACT_SCHEMA,
        "metadata": {
            "model": config.model_name,
            "d_model": model.d_model,
            "n_layers": model.n_layers,
            "seq_len": seq_len,
            "n_valid": n_valid,
            "gate_rows": config.gate_rows,
            "prompt": PROMPT,
            "prompt_mode": PROMPT_MODE,
        },
        "official_rows": rows,
        "oracle_rows": {},
        "official_seconds": seconds,
        "runs": {},
    }
    emit_artifact_rows_digests(
        artifact, operation="save", path=config.artifact_path
    )
    atomic_save(artifact, config.artifact_path)
    emit(
        "timing",
        phase="official_gate",
        seconds=seconds,
        peak_gib=peak_gib(),
        artifact_path=str(config.artifact_path),
    )
    return artifact


def upgrade_oracle_artifact(artifact: dict[str, Any]) -> dict[str, Any]:
    """Read iteration-1 artifacts while writing only the keyed v2 schema."""
    schema = int(artifact.get("schema", 1))
    if schema > ARTIFACT_SCHEMA:
        raise RuntimeError(
            f"oracle artifact schema {schema} is newer than supported "
            f"schema {ARTIFACT_SCHEMA}"
        )
    if schema == ARTIFACT_SCHEMA:
        artifact.setdefault("oracle_rows", {})
        return artifact

    runs = artifact.get("runs", {})
    autograd_run = runs.get("autograd", {})
    bf16_rows = autograd_run.get("gate_rows", artifact.get("official_rows"))
    artifact["schema"] = ARTIFACT_SCHEMA
    artifact["oracle_rows"] = (
        {"bf16": bf16_rows} if bf16_rows is not None else {}
    )
    return artifact


def load_oracle(config: Config, model) -> dict[str, Any]:
    if not config.artifact_path.exists():
        raise FileNotFoundError(
            f"oracle artifact not found: {config.artifact_path}; run run_oracle.slurm"
        )
    artifact = torch.load(config.artifact_path, map_location="cpu", weights_only=True)
    artifact = upgrade_oracle_artifact(artifact)
    emit_artifact_rows_digests(
        artifact, operation="load", path=config.artifact_path
    )
    metadata = artifact["metadata"]
    expected = {
        "model": config.model_name,
        "d_model": model.d_model,
        "n_layers": model.n_layers,
        "prompt": PROMPT,
    }
    mismatches = {
        key: (metadata.get(key), value)
        for key, value in expected.items()
        if metadata.get(key) != value
    }
    if mismatches:
        raise RuntimeError(f"stale/incompatible oracle artifact: {mismatches}")
    if metadata["gate_rows"] < config.gate_rows:
        raise RuntimeError(
            f"artifact has {metadata['gate_rows']} gate rows, need {config.gate_rows}"
        )
    return artifact


def require_oracle_rows(
    artifact: dict[str, Any], precision: str
) -> dict[int, torch.Tensor]:
    rows = artifact.get("oracle_rows", {}).get(precision)
    if rows is None:
        raise RuntimeError(
            f"oracle artifact has no {precision!r} core rows; regenerate it "
            "with run_oracle.slurm"
        )
    return rows


@dataclass
class GateResult:
    name: str
    asserted: bool
    passed: bool | None
    worst_rel_fro: float
    first_failure: int | None

    @property
    def execution_passed(self) -> bool:
        return not self.asserted or self.passed is True


def compare_gate_rows(
    actual: torch.Tensor,
    expected_rows: dict[int, torch.Tensor],
    *,
    config: Config,
    gate_name: str,
    tier: str,
    reference: str,
    asserted: bool,
    tolerance: float | None,
    require_bitwise: bool = False,
    actual_seed_start: int = 0,
) -> GateResult:
    worst = -1.0
    first_failure = None
    all_pass = True
    drift_values = []
    for boundary in range(actual.shape[0] - 1, -1, -1):
        expected = expected_rows[boundary][
            actual_seed_start :
            actual_seed_start + actual.shape[1]
        ]
        if expected.shape != actual[boundary].shape:
            raise RuntimeError(
                f"{gate_name}: expected rows {actual_seed_start}:"
                f"{actual_seed_start + actual.shape[1]} have shape "
                f"{tuple(expected.shape)}, actual is "
                f"{tuple(actual[boundary].shape)}"
            )
        value = metrics(actual[boundary], expected)
        if asserted:
            passed: bool | None = (
                bool(value["equal"])
                if require_bitwise
                else float(value["rel_fro"]) <= float(tolerance)
            )
            all_pass = all_pass and passed
            if not passed and first_failure is None:
                first_failure = boundary
        else:
            passed = None
        worst = max(worst, float(value["rel_fro"]))
        drift_values.append(float(value["rel_fro"]))
        emit(
            "gate",
            gate=gate_name,
            mode=config.core_mode,
            core_oracle_precision=config.core_oracle_precision,
            boundary=boundary,
            tier=tier,
            reference=reference,
            asserted=asserted,
            passed=passed,
            tolerance=tolerance,
            seed_range=[
                actual_seed_start,
                actual_seed_start + actual.shape[1],
            ],
            metrics=value,
        )
    drift_percentiles = distribution_summary(drift_values)
    summary_passed = all_pass if asserted else None
    emit(
        "gate",
        gate=gate_name,
        mode=config.core_mode,
        core_oracle_precision=config.core_oracle_precision,
        tier=tier,
        reference=reference,
        asserted=asserted,
        summary=True,
        passed=summary_passed,
        tolerance=tolerance,
        seed_range=[
            actual_seed_start,
            actual_seed_start + actual.shape[1],
        ],
        worst_rel_fro=worst,
        boundary_drift_rel_fro_percentiles=drift_percentiles,
        first_mismatching_boundary=first_failure,
        first_mismatching_block=(
            None if first_failure is None else first_failure + 1
        ),
    )
    return GateResult(
        name=gate_name,
        asserted=asserted,
        passed=summary_passed,
        worst_rel_fro=worst,
        first_failure=first_failure,
    )


def summarize_g2_blocks(phase: PhaseA, config: Config) -> GateResult:
    missing = sorted(
        index
        for index, runtime in phase.runtimes.items()
        if runtime.g2_metrics is None
    )
    worst_block = None
    worst_component = None
    worst_value = -1.0
    first_failure = None
    failures = []
    for block in sorted(phase.runtimes, reverse=True):
        result = phase.runtimes[block].g2_metrics
        if result is None:
            continue
        for component, value in result["checks"].items():
            rel_fro = float(value["rel_fro"])
            if rel_fro > worst_value:
                worst_block = block
                worst_component = component
                worst_value = rel_fro
            if rel_fro > config.g2_tolerance:
                failures.append(
                    {
                        "block": block,
                        "component": component,
                        "rel_fro": rel_fro,
                    }
                )
                if first_failure is None:
                    first_failure = block
    passed = not missing and not failures
    fallback_blocks = {
        block: runtime.green_tf32x3_fallback_reason
        for block, runtime in phase.runtimes.items()
        if runtime.green_tf32x3_fallback_reason is not None
    }
    emit(
        "gate",
        gate="G2",
        tier="per-block-fp32-pre-cast",
        reference="splice-autograd-fp32-leaves",
        mode=config.core_mode,
        green_tf32x3=config.green_tf32x3,
        green_tf32x3_fallback_blocks=fallback_blocks,
        asserted=True,
        summary=True,
        layers=len(phase.runtimes),
        missing_blocks=missing,
        tolerance=config.g2_tolerance,
        passed=passed,
        worst_block=worst_block,
        worst_component=worst_component,
        worst_rel_fro=worst_value,
        failures=failures[:8],
    )
    return GateResult(
        name="G2",
        asserted=True,
        passed=passed,
        worst_rel_fro=worst_value,
        first_failure=first_failure,
    )


def production_run_key(config: Config) -> str:
    return (
        f"autograd:{config.core_oracle_precision}"
        if config.core_mode == "autograd"
        else (
            config.core_mode
            if (
                config.shell_mode == "autograd"
                and config.resident_seeds == 0
            )
            else (
                f"{config.core_mode}:{config.shell_mode}:"
                f"resident{config.resident_seeds}"
            )
        )
    )


def compare_seed_shard_to_single_gpu(
    actual: torch.Tensor,
    artifact: dict[str, Any],
    result: SweepResult,
    config: Config,
) -> GateResult | None:
    """Assert shard-owned gate rows against the saved unsharded run."""
    if config.seed_range is None or actual.shape[1] == 0:
        return None
    run_key = production_run_key(config)
    reference_run = artifact.get("runs", {}).get(run_key)
    if not isinstance(reference_run, Mapping):
        raise RuntimeError(
            f"seed-shard bit-exactness requires saved single-GPU run "
            f"{run_key!r} in {config.artifact_path}"
        )
    full_reference_range = [
        0,
        int(artifact["metadata"]["d_model"]),
    ]
    if reference_run.get("seed_range") not in (
        None,
        full_reference_range,
    ):
        raise RuntimeError(
            f"reference run {run_key!r} is itself sharded: "
            f"{reference_run.get('seed_range')}"
        )
    expected_config = {
        "core_mode": config.core_mode,
        "shell_mode": config.shell_mode,
        "resident_seeds": config.resident_seeds,
        "pullback_chunk": config.pullback_chunk,
        "mlp_concat": config.mlp_concat,
        "shell_concat": config.shell_concat,
        "green_tf32x3": config.green_tf32x3,
        "compile_pullbacks": config.compile_pullbacks,
    }
    mismatches = {
        name: (reference_run.get(name), expected)
        for name, expected in expected_config.items()
        if name in reference_run and reference_run.get(name) != expected
    }
    if mismatches:
        raise RuntimeError(
            f"saved single-GPU run {run_key!r} does not match shard "
            f"configuration: {mismatches}"
        )
    expected_rows = reference_run.get("gate_rows")
    if not torch.is_tensor(expected_rows):
        raise RuntimeError(
            f"reference run {run_key!r} has no gate_rows tensor"
        )
    return compare_gate_rows(
        actual,
        {
            boundary: expected_rows[boundary]
            for boundary in range(expected_rows.shape[0])
        },
        config=config,
        gate_name="seed_shard_bitexact",
        tier="same-kernel-seed-shard-bitwise",
        reference=f"runs.{run_key}.gate_rows",
        asserted=True,
        tolerance=0.0,
        require_bitwise=True,
        actual_seed_start=result.gate_seed_start,
    )


def run_gate(
    actual: torch.Tensor,
    artifact: dict[str, Any],
    config: Config,
    full_run: bool,
    gate_seed_start: int = 0,
) -> GateResult:
    if actual.shape[1] == 0:
        emit(
            "gate",
            gate="seed_shard_gate_rows",
            asserted=False,
            passed=None,
            summary=True,
            seed_range=[gate_seed_start, gate_seed_start],
            reason="seed range owns no configured gate dimensions",
        )
        return GateResult(
            name="seed_shard_gate_rows",
            asserted=False,
            passed=None,
            worst_rel_fro=0.0,
            first_failure=None,
        )
    if (
        config.c_tile == CAPTURE_BATCH
        and config.core_mode == "autograd"
        and config.core_oracle_precision == "bf16"
    ):
        return compare_gate_rows(
            actual,
            artifact["official_rows"],
            config=config,
            gate_name="G1",
            tier="fixed-batch-bitwise",
            reference="bf16-official",
            asserted=True,
            tolerance=0.0,
            require_bitwise=True,
            actual_seed_start=gate_seed_start,
        )
    if (
        config.c_tile == CAPTURE_BATCH
        and config.core_mode == "autograd"
        and config.core_oracle_precision == "fp32"
    ):
        # The HF fallback core (modeling_qwen3_5.py::torch_chunk_gated_delta_rule)
        # upcasts every input `.to(torch.float32)` at entry and casts the output
        # back to the input dtype only at exit, so the "bf16" oracle already runs
        # the core in IEEE fp32 and rounds the same fp32 gradients to bf16 once
        # at the leaves. The explicit fp32 port therefore must reproduce the
        # bf16 oracle rows bitwise; any mismatch means the port or the seam
        # conventions drifted. Proof that the fp32 branch actually executed
        # comes from the oracle_branch_execution gate, not from row inequality.
        return compare_gate_rows(
            actual,
            require_oracle_rows(artifact, "bf16"),
            config=config,
            gate_name="G2b",
            tier="fixed-batch-bitwise",
            reference="bf16-core-oracle-internally-fp32-core",
            asserted=True,
            tolerance=0.0,
            require_bitwise=True,
            actual_seed_start=gate_seed_start,
        )
    elif (
        config.c_tile == CAPTURE_BATCH
        and config.core_mode in ("bridge", "green")
    ):
        return compare_gate_rows(
            actual,
            artifact["official_rows"],
            config=config,
            gate_name="chain_drift",
            tier="chain-rounding-envelope",
            reference="bf16-official-oracle-rows",
            asserted=False,
            tolerance=None,
            actual_seed_start=gate_seed_start,
        )
    elif config.c_tile == 64 and config.core_mode == "green" and full_run:
        return compare_gate_rows(
            actual,
            artifact["official_rows"],
            config=config,
            gate_name="chain_drift",
            tier="chain-rounding-envelope",
            reference="bf16-official-oracle-rows",
            asserted=False,
            tolerance=None,
            actual_seed_start=gate_seed_start,
        )
    else:
        return compare_gate_rows(
            actual,
            artifact["official_rows"],
            config=config,
            gate_name="chain_drift",
            tier="chain-rounding-envelope",
            reference="bf16-official-oracle-rows",
            asserted=False,
            tolerance=None,
            actual_seed_start=gate_seed_start,
        )


def save_run(
    artifact: dict[str, Any],
    result: SweepResult,
    config: Config,
    timing_summary: dict[str, Any],
) -> None:
    artifact["schema"] = ARTIFACT_SCHEMA
    if (
        config.seed_range is None
        and config.core_mode == "autograd"
        and config.c_tile == CAPTURE_BATCH
    ):
        artifact.setdefault("oracle_rows", {})[
            config.core_oracle_precision
        ] = result.gate_rows
    base_run_key = production_run_key(config)
    run_key = (
        base_run_key
        if config.seed_range is None
        else (
            f"{base_run_key}:seeds"
            f"{result.seed_start}-{result.seed_end}"
        )
    )
    artifact.setdefault("runs", {})[run_key] = {
        "core_mode": config.core_mode,
        "core_oracle_precision": config.core_oracle_precision,
        "shell_mode": config.shell_mode,
        "shell_precision_tier": config.shell_precision_tier,
        "resident_seeds": config.resident_seeds,
        "seed_range": [result.seed_start, result.seed_end],
        "gate_seed_range": [
            result.gate_seed_start,
            result.gate_seed_end,
        ],
        "pullback_chunk": config.pullback_chunk,
        "mlp_concat": config.mlp_concat,
        "shell_concat": config.shell_concat,
        "green_tf32x3": config.green_tf32x3,
        "green_tf32x3_requested": config.green_tf32x3_mode,
        "green_tf32x3_fallback": config.green_tf32x3_fallback,
        "compile_pullbacks": config.compile_pullbacks,
        "compile_pullbacks_active": config.compile_pullbacks_active,
        "shadow_audit": config.shadow_audit,
        "shadow_audit_block": config.shadow_audit_block,
        "resident_double_buffer": config.resident_double_buffer,
        "gate_rows": result.gate_rows,
        "row_norms": result.row_norms,
        "completed_rows": result.completed_rows,
        "tiles_run": result.tiles_run,
        "total_tiles": result.total_tiles,
        "timing": timing_summary,
        "batch_probe": result.batch_probe,
    }
    artifact["latest_run_key"] = run_key
    emit_artifact_rows_digests(
        artifact, operation="save", path=config.artifact_path
    )
    atomic_save(artifact, config.artifact_path)
    emit(
        "saved",
        artifact="gate_rows_and_norms",
        path=str(config.artifact_path),
        bytes=config.artifact_path.stat().st_size,
    )
    if result.full_j is not None:
        full_path = Path(
            os.environ.get(
                "FULL_J_PATH",
                str(config.artifact_path.with_name("full_j.pt")),
            )
        )
        atomic_save(
            {
                "schema": ARTIFACT_SCHEMA,
                "metadata": artifact["metadata"],
                "mode": config.core_mode,
                "core_oracle_precision": config.core_oracle_precision,
                "seed_range": [result.seed_start, result.seed_end],
                "jacobians": result.full_j,
            },
            full_path,
        )
        emit(
            "saved",
            artifact="full_j",
            path=str(full_path),
            bytes=full_path.stat().st_size,
        )


def main() -> None:
    config = Config()
    config.validate()
    if not torch.cuda.is_available():
        raise RuntimeError("e2e.py requires CUDA; run selftest_cpu.py locally")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    transformers.logging.set_verbosity_error()
    emit(
        "environment",
        model=config.model_name,
        core_mode=config.core_mode,
        core_oracle_precision=config.core_oracle_precision,
        shell_mode=config.shell_mode,
        shell_precision_tier=config.shell_precision_tier,
        c_tile=config.c_tile,
        resident_seeds=config.resident_seeds,
        seed_range=(
            list(config.seed_range)
            if config.seed_range is not None
            else None
        ),
        pullback_chunk=config.pullback_chunk,
        mlp_concat=config.mlp_concat,
        shell_concat=config.shell_concat,
        green_tf32x3=config.green_tf32x3,
        green_tf32x3_requested=config.green_tf32x3_mode,
        compile_pullbacks=config.compile_pullbacks,
        compile_pullbacks_active=config.compile_pullbacks_active,
        shadow_audit=config.shadow_audit,
        shadow_audit_block=config.shadow_audit_block,
        resident_double_buffer=config.resident_double_buffer,
        shell_gate_block=config.shell_gate_block,
        max_tiles=config.max_tiles,
        gate_rows=config.gate_rows,
        g2_tolerance=config.g2_tolerance,
        green_compact=config.green_compact,
        save_full_j=config.save_full_j,
        save_adjoint_tiles=config.save_adjoint_tiles,
        adjoint_dump_dir=str(config.adjoint_dump_dir),
        capture_batch=CAPTURE_BATCH,
        prompt_mode=PROMPT_MODE,
        prompt_overridden="PROMPT" in os.environ,
        torch=torch.__version__,
        transformers=transformers.__version__,
        gpu=torch.cuda.get_device_name(),
        pytorch_cuda_alloc_conf=os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
        expandable_segments_enabled=(
            "expandable_segments:True"
            in os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "")
        ),
        allow_tf32=torch.backends.cuda.matmul.allow_tf32,
        float32_matmul_precision=torch.get_float32_matmul_precision(),
    )
    emit(
        "telemetry_comparison",
        version="V4",
        references={
            "V2_bf16_faithful": {
                "job": 20042758,
                "e2e_seconds_per_prompt": 116.4,
                "mlp_seconds": 38.6,
                "mlp_achieved_tflops": 380.0,
            },
            "V3_fused_fp32_carried": {
                "job": 20043760,
                "e2e_seconds_per_prompt": 182.5,
                "mlp_seconds": 82.7,
                "mlp_achieved_tflops": 178.0,
                "gdn_shell_seconds": 54.1,
                "gdn_shell_achieved_tflops": 132.0,
                "fa_seconds": 14.7,
                "fa_achieved_tflops": 157.0,
                "green_seconds": 24.1,
                "green_achieved_tflops": 9.6,
            },
        },
    )
    startup_matmul_microbenchmark()
    if config.diag_block is not None:
        emit(
            "diag",
            event="configured",
            block=config.diag_block,
            directory=str(config.diag_dir),
        )

    (hf, load_seconds) = timed(
        lambda: transformers.AutoModelForCausalLM.from_pretrained(
            config.model_name,
            dtype=torch.bfloat16,
            local_files_only=True,
        ).cuda()
    )
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        config.model_name, local_files_only=True
    )
    model = jlens.from_hf(hf, tokenizer, compile=False)
    if config.gate_rows > model.d_model:
        raise ValueError(
            f"GATE_ROWS={config.gate_rows} exceeds d_model={model.d_model}"
        )
    if config.diag_block is not None and config.diag_block >= model.n_layers:
        raise ValueError(
            f"DIAG_BLOCK={config.diag_block} outside "
            f"1..{model.n_layers - 1}"
        )
    ids = model.encode(PROMPT, max_length=128)
    if ids.shape[1] != 128:
        raise RuntimeError(f"expected 128 tokens, got {ids.shape[1]}")
    resolve_green_tf32x3_auto(model, config, seq_len=ids.shape[1])
    emit(
        "model",
        load_seconds=load_seconds,
        layers=model.n_layers,
        d_model=model.d_model,
        attention_implementation=getattr(
            hf.config.get_text_config(), "_attn_implementation", None
        ),
        parameter_gib=sum(
            parameter.numel() * parameter.element_size()
            for parameter in hf.parameters()
        )
        / 2**30,
        layer_types=[
            getattr(layer, "layer_type", getattr(layer, "block_type", "unknown"))
            for layer in model.layers
        ],
    )

    capture = phase0_capture(model, ids, diag_block=config.diag_block)
    if config.run_official:
        artifact = compute_official_rows(model, config)
    else:
        artifact = load_oracle(config, model)
    gc.collect()
    torch.cuda.empty_cache()
    phase = phase_a(model, capture, config)
    result = phase_b(model, capture, phase, config)
    if config.core_mode == "autograd":
        expected = config.core_oracle_precision
        fp32_total = sum(r.fp32_backward_calls for r in phase.runtimes.values())
        bf16_total = sum(r.bf16_backward_calls for r in phase.runtimes.values())
        wrong = sorted(
            index
            for index, r in phase.runtimes.items()
            if (
                (r.fp32_backward_calls == 0 or r.bf16_backward_calls > 0)
                if expected == "fp32"
                else (r.bf16_backward_calls == 0 or r.fp32_backward_calls > 0)
            )
        )
        emit(
            "gate",
            gate="oracle_branch_execution",
            mode=config.core_mode,
            precision=expected,
            layers=len(phase.runtimes),
            fp32_calls_total=fp32_total,
            bf16_calls_total=bf16_total,
            wrong_layers=wrong[:8],
            passed=not wrong,
        )
        if wrong:
            raise AssertionError(
                f"oracle_branch_execution: the {expected} oracle branch did "
                f"not exclusively drive the core backward at layers {wrong[:8]}"
            )
    g2_gate = None
    if (
        config.core_mode in ("bridge", "green")
        and config.c_tile == CAPTURE_BATCH
        and config.resident_seeds == 0
    ):
        g2_gate = summarize_g2_blocks(phase, config)
    full_run = (
        result.seed_start == 0
        and result.seed_end == model.d_model
        and result.completed_rows == model.d_model
    )
    chain_gate = run_gate(
        result.gate_rows,
        artifact,
        config,
        full_run,
        gate_seed_start=result.gate_seed_start,
    )
    shard_bitexact_gate = compare_seed_shard_to_single_gpu(
        result.gate_rows, artifact, result, config
    )
    if (
        config.seed_range is not None
        and config.resident_seeds > 0
        and config.core_mode == "green"
    ):
        if result.batch_probe is None:
            raise RuntimeError(
                "seed-sharded resident run requires the C8-vs-R seam probe"
            )
        batch_passed = bool(result.batch_probe["passed"])
        bitexact_passed = (
            True
            if shard_bitexact_gate is None
            else shard_bitexact_gate.execution_passed
        )
        gate = GateResult(
            name="G3_seed_shard",
            asserted=True,
            passed=batch_passed and bitexact_passed,
            worst_rel_fro=max(
                float(
                    result.batch_probe[
                        "drift_rel_fro_percentiles"
                    ]["max"]
                ),
                (
                    0.0
                    if shard_bitexact_gate is None
                    else shard_bitexact_gate.worst_rel_fro
                ),
            ),
            first_failure=(
                (
                    shard_bitexact_gate.first_failure
                    if shard_bitexact_gate is not None
                    and not shard_bitexact_gate.execution_passed
                    else result.batch_probe[
                        "first_mismatching_boundary"
                    ]
                )
            ),
        )
    elif (
        (
            config.c_tile == 64
            or config.resident_seeds > 0
        )
        and config.core_mode == "green"
        and full_run
    ):
        if result.batch_probe is None:
            raise RuntimeError("G3 requires the C8-vs-C64 batch probe")
        gate = GateResult(
            name="G3",
            asserted=True,
            passed=bool(result.batch_probe["passed"]),
            worst_rel_fro=float(
                result.batch_probe["drift_rel_fro_percentiles"]["max"]
            ),
            first_failure=result.batch_probe["first_mismatching_boundary"],
        )
    else:
        gate = g2_gate if g2_gate is not None else chain_gate
    e2e_seconds = capture.seconds + phase.seconds + result.seconds
    green_fallback_blocks = {
        block: runtime.green_tf32x3_fallback_reason
        for block, runtime in phase.runtimes.items()
        if runtime.green_tf32x3_fallback_reason is not None
    }
    timing_summary = {
        "phase0_seconds": capture.seconds,
        "phaseA_seconds": phase.seconds,
        "phaseB_seconds": result.seconds,
        "mlp_cache_seconds": phase.mlp_seconds,
        "core_cache_seconds": phase.core_cache_seconds,
        "shell_cache_seconds": phase.shell_cache_seconds,
        **result.stage,
        "green_tf32x3_fallback_blocks": green_fallback_blocks,
        "e2e_seconds_per_prompt": e2e_seconds,
        "peak_hbm_gib": max(capture.peak_gib, phase.peak_gib, result.peak_gib),
        "gate": gate.name,
        "gate_asserted": gate.asserted,
        "gate_passed": gate.passed,
        "gate_worst_rel_fro": gate.worst_rel_fro,
        "gate_first_mismatch": gate.first_failure,
        "chain_gate": chain_gate.name,
        "chain_gate_asserted": chain_gate.asserted,
        "chain_gate_worst_rel_fro": chain_gate.worst_rel_fro,
        "seed_range": [result.seed_start, result.seed_end],
        "gate_seed_range": [
            result.gate_seed_start,
            result.gate_seed_end,
        ],
        "shard_bitexact_gate": (
            None
            if shard_bitexact_gate is None
            else shard_bitexact_gate.name
        ),
        "shard_bitexact_passed": (
            None
            if shard_bitexact_gate is None
            else shard_bitexact_gate.passed
        ),
    }
    emit("timing", phase="summary", **timing_summary)
    save_run(artifact, result, config, timing_summary)
    if not gate.execution_passed:
        raise AssertionError(
            f"{gate.name} failed: first={gate.first_failure}, "
            f"worst_rel_fro={gate.worst_rel_fro}"
        )


if __name__ == "__main__":
    main()
