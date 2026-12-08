from __future__ import annotations

import json
from dataclasses import dataclass
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch import nn

from diag_compare import compare_dump
from v2_shells import (
    build_gdn_shell_cache,
    fa_core_pullback,
    gdn_shell_pullback,
    pack_projection_weights,
)
from v2_sweep import (
    concat_sharded_rows,
    make_resident_cotangent,
    run_resident_sweep,
)
from v3_ops import (
    bf16_matmul_fp32,
    green_position_bmm_pullback,
    tf32x3_bmm,
)


def emit(kind: str, **values: object) -> None:
    print(json.dumps({"kind": kind, **values}, sort_keys=True), flush=True)


@torch.no_grad()
def metrics(actual: torch.Tensor, expected: torch.Tensor) -> dict[str, float | bool]:
    delta = actual.float() - expected.float()
    return {
        "equal": bool(torch.equal(actual, expected)),
        "max_abs": float(delta.abs().max()),
        "rel_fro": float(delta.norm() / expected.float().norm().clamp_min(1e-30)),
    }


def chunk_gated_delta_fallback(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    chunk_size: int,
    arithmetic_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Small CPU equivalent of HF's torch_chunk_gated_delta_rule.

    Inputs are already L2-normalized, as they are at the production custom
    Function boundary. Shapes are [B,T,H,K/V] and [B,T,H].
    """
    initial_dtype = query.dtype
    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous().to(arithmetic_dtype)
        for x in (query, key, value, beta, g)
    ]
    batch, heads, length, key_width = key.shape
    value_width = value.shape[-1]
    assert length % chunk_size == 0
    chunks = length // chunk_size
    query = query * (key_width**-0.5)

    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)
    query, key, value, k_beta, v_beta = [
        x.reshape(batch, heads, chunks, chunk_size, x.shape[-1])
        for x in (query, key, value, k_beta, v_beta)
    ]
    g = g.reshape(batch, heads, chunks, chunk_size).cumsum(dim=-1)
    decay = ((g.unsqueeze(-1) - g.unsqueeze(-2)).tril().exp()).tril()
    upper = torch.triu(
        torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device),
        diagonal=0,
    )
    attn = -((k_beta @ key.transpose(-1, -2)) * decay).masked_fill(upper, 0)
    for i in range(1, chunk_size):
        row = attn[..., i, :i].clone()
        sub = attn[..., :i, :i].clone()
        attn[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
    identity = torch.eye(
        chunk_size, dtype=torch.float32, device=attn.device
    ).to(attn.dtype)
    attn = attn + identity
    value_tilde = attn @ v_beta
    k_cumdecay = attn @ (k_beta * g.exp().unsqueeze(-1))

    state = torch.zeros(
        batch,
        heads,
        key_width,
        value_width,
        dtype=arithmetic_dtype,
        device=query.device,
    )
    outputs = []
    for chunk in range(chunks):
        q_i, k_i = query[:, :, chunk], key[:, :, chunk]
        local = (q_i @ k_i.transpose(-1, -2)) * decay[:, :, chunk]
        v_new = value_tilde[:, :, chunk] - k_cumdecay[:, :, chunk] @ state
        inter = (q_i * g[:, :, chunk, :, None].exp()) @ state
        outputs.append(inter + local @ v_new)
        r = k_i * (g[:, :, chunk, -1, None] - g[:, :, chunk]).exp()[..., None]
        state = (
            state * g[:, :, chunk, -1, None, None].exp() + r.transpose(-1, -2) @ v_new
        )
    output = torch.stack(outputs, dim=2).reshape(batch, heads, length, value_width)
    return output.transpose(1, 2).contiguous().to(initial_dtype)


def diag_comparator_plumbing_test() -> None:
    """Tiny toy-GDN dump: four independent paths must compare bitwise."""
    torch.manual_seed(13)
    batch, length, width = 2, 128, 4
    heads, key_width, value_width = 2, 2, 2
    chunk_size = 8
    source = torch.randn(batch, length, width) * 0.2
    weights = {
        "q": torch.randn(width, heads * key_width) * 0.1,
        "k": torch.randn(width, heads * key_width) * 0.1,
        "v": torch.randn(width, heads * value_width) * 0.1,
        "g": torch.randn(width, heads) * 0.05,
        "beta": torch.randn(width, heads) * 0.1,
    }
    grad_output = torch.randn(
        batch, length, heads, value_width
    ) * 0.1

    def run_path() -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        x = source.detach().clone().requires_grad_(True)
        q_raw = (x @ weights["q"]).reshape(
            batch, length, heads, key_width
        )
        k_raw = (x @ weights["k"]).reshape(
            batch, length, heads, key_width
        )
        q = F.normalize(q_raw, dim=-1)
        k = F.normalize(k_raw, dim=-1)
        v = (x @ weights["v"]).reshape(
            batch, length, heads, value_width
        )
        g = -F.softplus(x @ weights["g"]) * 0.05
        beta = torch.sigmoid(x @ weights["beta"])
        core_inputs = (q, k, v, g, beta)
        output = chunk_gated_delta_fallback(
            *core_inputs, chunk_size=chunk_size
        )
        core_grads = torch.autograd.grad(
            output,
            core_inputs,
            grad_outputs=grad_output,
            retain_graph=True,
        )
        d_x = torch.autograd.grad(
            output, x, grad_outputs=grad_output
        )[0]
        d_x[:, :16].zero_()
        d_x[:, 127:].zero_()
        return (
            {
                name: value
                for name, value in zip(
                    ("dq", "dk", "dv", "dg", "dbeta"),
                    core_grads,
                )
            },
            d_x,
        )

    paths = {}
    native = {}
    for path_name in "abcd":
        core, d_x = run_path()
        native[path_name] = core
        paths[path_name] = {**core, "d_x": d_x}
    dump = {
        "schema": 1,
        "block": 1,
        "paths": paths,
        "native_core_grads": native,
        "norm_stats": {
            "q": {
                "raw_norm_per_position_head": {
                    "p0": 1.0,
                    "p50": 1.0,
                    "p100": 1.0,
                }
            }
        },
        "input_checks": {"toy": {"equal": True}},
    }
    emitted = []

    def collect(kind: str, **values: object) -> None:
        emitted.append({"kind": kind, **values})

    summary = compare_dump(dump, emit_fn=collect)
    comparison_count = sum(
        item["kind"] == "diag_comparison" for item in emitted
    )
    band_count = sum(
        item["kind"] == "diag_band_comparison" for item in emitted
    )
    emit(
        "diag_comparator_plumbing",
        comparisons=comparison_count,
        band_comparisons=band_count,
        **summary,
    )
    if (
        not summary["all_pairwise_equal"]
        or comparison_count != 36
        or band_count != 24
    ):
        raise AssertionError((summary, comparison_count, band_count))


@dataclass
class SpliceRuntime:
    chunk_size: int
    captured_output: torch.Tensor
    oracle_precision: str = "bf16"


class AutogradCoreSplice(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, g, beta, runtime: SpliceRuntime):
        ctx.runtime = runtime
        ctx.dtypes = tuple(x.dtype for x in (q, k, v, g, beta))
        ctx.save_for_backward(q, k, v, g, beta)
        return runtime.captured_output.expand(
            q.shape[0], *runtime.captured_output.shape[1:]
        )

    @staticmethod
    def backward(ctx, grad_output):
        with torch.enable_grad():
            if ctx.runtime.oracle_precision == "bf16":
                leaves = tuple(
                    value.detach().requires_grad_(True)
                    for value in ctx.saved_tensors
                )
                core_grad_output = grad_output
            elif ctx.runtime.oracle_precision == "fp32":
                torch.set_float32_matmul_precision("highest")
                leaves = tuple(
                    value.detach().float().requires_grad_(True)
                    for value in ctx.saved_tensors
                )
                core_grad_output = grad_output.float()
            else:
                raise ValueError(ctx.runtime.oracle_precision)
            output = chunk_gated_delta_fallback(
                *leaves, chunk_size=ctx.runtime.chunk_size
            )
            grads = torch.autograd.grad(output, leaves, core_grad_output)
        cast = tuple(
            value.to(dtype)
            for value, dtype in zip(grads, ctx.dtypes)
        )
        return (*cast, None)


def core_splice_test(chunk_size: int) -> None:
    torch.manual_seed(17 + chunk_size)
    batch, length, heads, key_width, value_width = 8, 8, 2, 4, 3
    base = (
        F.normalize(torch.randn(1, length, heads, key_width), dim=-1),
        F.normalize(torch.randn(1, length, heads, key_width), dim=-1),
        torch.randn(1, length, heads, value_width) * 0.2,
        -torch.rand(1, length, heads) * 0.15,
        torch.sigmoid(torch.randn(1, length, heads)),
    )
    plain_inputs = tuple(
        value.expand(batch, *value.shape[1:]).contiguous().requires_grad_(True)
        for value in base
    )
    splice_inputs = tuple(
        value.expand(batch, *value.shape[1:]).contiguous().requires_grad_(True)
        for value in base
    )
    with torch.no_grad():
        captured = chunk_gated_delta_fallback(
            *(
                value.expand(batch, *value.shape[1:]).contiguous()
                for value in base
            ),
            chunk_size=chunk_size,
        )
    if not torch.equal(captured, captured[:1].expand_as(captured)):
        raise AssertionError("synthetic B8 capture replicas differ")
    plain = chunk_gated_delta_fallback(*plain_inputs, chunk_size=chunk_size)
    splice = AutogradCoreSplice.apply(
        *splice_inputs,
        SpliceRuntime(chunk_size, captured[:1].clone()),
    )
    grad_output = torch.randn_like(plain)
    plain_grads = torch.autograd.grad(plain, plain_inputs, grad_output)
    splice_grads = torch.autograd.grad(splice, splice_inputs, grad_output)
    output_error = metrics(splice, plain)
    grad_errors = {
        name: metrics(actual, expected)
        for name, actual, expected in zip(
            ("q", "k", "v", "g", "beta"),
            splice_grads,
            plain_grads,
        )
    }
    emit(
        "core_splice",
        chunk_size=chunk_size,
        output=output_error,
        gradients=grad_errors,
    )
    if not output_error["equal"] or not all(
        value["equal"] for value in grad_errors.values()
    ):
        raise AssertionError((output_error, grad_errors))


def fp32_core_oracle_splice_test() -> None:
    torch.manual_seed(41)
    batch, length, heads, key_width, value_width = 4, 8, 2, 4, 3
    chunk_size = 4
    base = (
        F.normalize(torch.randn(1, length, heads, key_width), dim=-1),
        F.normalize(torch.randn(1, length, heads, key_width), dim=-1),
        torch.randn(1, length, heads, value_width) * 0.2,
        -torch.rand(1, length, heads) * 0.15,
        torch.sigmoid(torch.randn(1, length, heads)),
    )
    shell_inputs = tuple(
        value.to(torch.bfloat16)
        .expand(batch, *value.shape[1:])
        .contiguous()
        .requires_grad_(True)
        for value in base
    )
    with torch.no_grad():
        captured = chunk_gated_delta_fallback(
            *(value.detach() for value in shell_inputs),
            chunk_size=chunk_size,
        )
    splice = AutogradCoreSplice.apply(
        *shell_inputs,
        SpliceRuntime(
            chunk_size,
            captured[:1].clone(),
            oracle_precision="fp32",
        ),
    )
    grad_output = torch.randn_like(splice)
    splice_grads = torch.autograd.grad(
        splice, shell_inputs, grad_outputs=grad_output
    )

    with torch.enable_grad():
        fp32_leaves = tuple(
            value.detach().float().requires_grad_(True) for value in shell_inputs
        )
        fp32_output = chunk_gated_delta_fallback(
            *fp32_leaves, chunk_size=chunk_size
        )
        direct_grads = torch.autograd.grad(
            fp32_output, fp32_leaves, grad_outputs=grad_output.float()
        )
    expected_grads = tuple(
        value.to(shell.dtype)
        for value, shell in zip(direct_grads, shell_inputs)
    )
    grad_errors = {
        name: metrics(actual, expected)
        for name, actual, expected in zip(
            ("q", "k", "v", "g", "beta"),
            splice_grads,
            expected_grads,
        )
    }
    output_error = metrics(splice, captured)
    emit(
        "fp32_core_oracle_splice",
        chunk_size=chunk_size,
        output=output_error,
        gradients=grad_errors,
    )
    if not output_error["equal"] or not all(
        value["equal"] for value in grad_errors.values()
    ):
        raise AssertionError((output_error, grad_errors))


def internally_fp32_core_equivalence_test() -> None:
    """Production semantics (fix 5): the HF fallback core promotes its inputs
    to FP32 internally and casts the output back to BF16, so the BF16-oracle
    gradient (autograd through the promoting core) and the FP32-oracle gradient
    (explicit FP32 graph, cast once at the shell seam) round the same FP32
    values and must be bitwise equal — the identity observed at all 63
    boundaries in job 20031699."""
    torch.manual_seed(59)
    batch, length, heads, key_width, value_width = 4, 8, 2, 4, 3
    chunk_size = 4
    base = (
        F.normalize(torch.randn(1, length, heads, key_width), dim=-1),
        F.normalize(torch.randn(1, length, heads, key_width), dim=-1),
        torch.randn(1, length, heads, value_width) * 0.2,
        -torch.rand(1, length, heads) * 0.15,
        torch.sigmoid(torch.randn(1, length, heads)),
    )
    shell_inputs = tuple(
        value.to(torch.bfloat16)
        .expand(batch, *value.shape[1:])
        .contiguous()
        for value in base
    )
    grad_output = None

    # BF16 oracle through a promoting core: BF16 leaves, internal .float()
    # promotion, FP32 chunk math, output cast back to BF16 — the exact HF
    # fallback structure. Autograd returns BF16 leaf gradients.
    with torch.enable_grad():
        bf16_leaves = tuple(
            value.detach().requires_grad_(True) for value in shell_inputs
        )
        promoted_output = chunk_gated_delta_fallback(
            *(leaf.float() for leaf in bf16_leaves), chunk_size=chunk_size
        ).to(torch.bfloat16)
        grad_output = torch.randn_like(promoted_output)
        bf16_grads = torch.autograd.grad(
            promoted_output, bf16_leaves, grad_outputs=grad_output
        )

    # FP32 oracle: explicit FP32 leaves and graph, FP32 cotangent, gradients
    # cast to the shell dtype once at the seam.
    with torch.enable_grad():
        fp32_leaves = tuple(
            value.detach().float().requires_grad_(True)
            for value in shell_inputs
        )
        fp32_output = chunk_gated_delta_fallback(
            *fp32_leaves, chunk_size=chunk_size
        )
        fp32_grads = torch.autograd.grad(
            fp32_output, fp32_leaves, grad_outputs=grad_output.float()
        )
    seam_grads = tuple(value.to(torch.bfloat16) for value in fp32_grads)

    grad_errors = {
        name: metrics(actual, expected)
        for name, actual, expected in zip(
            ("q", "k", "v", "g", "beta"),
            seam_grads,
            bf16_grads,
        )
    }
    output_error = metrics(
        fp32_output.to(torch.bfloat16), promoted_output.detach()
    )
    emit(
        "internally_fp32_core_equivalence",
        chunk_size=chunk_size,
        output=output_error,
        gradients=grad_errors,
    )
    if not output_error["equal"] or not all(
        value["equal"] for value in grad_errors.values()
    ):
        raise AssertionError((output_error, grad_errors))


def core_precision_ordering_test() -> None:
    """BF16 and FP32 core arithmetic must separate, with FP32 nearer FP64."""
    torch.manual_seed(73)
    length, heads, key_width, value_width = 8, 2, 8, 6
    chunk_size = 4
    source = (
        F.normalize(torch.randn(1, length, heads, key_width), dim=-1),
        F.normalize(torch.randn(1, length, heads, key_width), dim=-1),
        torch.randn(1, length, heads, value_width) * 0.25,
        -torch.rand(1, length, heads) * 0.2,
        torch.sigmoid(torch.randn(1, length, heads)),
    )
    bf16_values = tuple(value.to(torch.bfloat16) for value in source)
    grad_output_bf16 = torch.randn(
        1, length, heads, value_width
    ).to(torch.bfloat16)

    def input_grads(dtype: torch.dtype) -> tuple[torch.Tensor, ...]:
        with torch.enable_grad():
            leaves = tuple(
                value.to(dtype).detach().requires_grad_(True)
                for value in bf16_values
            )
            output = chunk_gated_delta_fallback(
                *leaves,
                chunk_size=chunk_size,
                arithmetic_dtype=dtype,
            )
            return torch.autograd.grad(
                output,
                leaves,
                grad_outputs=grad_output_bf16.to(dtype),
            )

    bf16_grads = input_grads(torch.bfloat16)
    fp32_grads = input_grads(torch.float32)
    fp64_grads = input_grads(torch.float64)
    fp32_shell = tuple(value.to(torch.bfloat16) for value in fp32_grads)
    bitwise_equal = all(
        torch.equal(bf16, fp32)
        for bf16, fp32 in zip(bf16_grads, fp32_shell)
    )

    def aggregate_rel_fro(
        actual: tuple[torch.Tensor, ...],
        expected: tuple[torch.Tensor, ...],
    ) -> float:
        actual_flat = torch.cat(
            [value.double().reshape(-1) for value in actual]
        )
        expected_flat = torch.cat(
            [value.double().reshape(-1) for value in expected]
        )
        return float(
            (actual_flat - expected_flat).norm()
            / expected_flat.norm().clamp_min(1e-30)
        )

    bf16_vs_fp64 = aggregate_rel_fro(bf16_grads, fp64_grads)
    fp32_vs_fp64 = aggregate_rel_fro(fp32_grads, fp64_grads)
    emit(
        "core_precision_ordering",
        bf16_vs_fp32_bitwise_equal=bitwise_equal,
        bf16_vs_fp64_rel_fro=bf16_vs_fp64,
        fp32_vs_fp64_rel_fro=fp32_vs_fp64,
    )
    if bitwise_equal:
        raise AssertionError("BF16 and FP32 core input-grads are bitwise equal")
    if not fp32_vs_fp64 < bf16_vs_fp64:
        raise AssertionError(
            f"FP32 core is not strictly closer to FP64: "
            f"{fp32_vs_fp64} >= {bf16_vs_fp64}"
        )


class OneCenteredRMSNorm(nn.Module):
    def __init__(self, width: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.randn(width) * 0.03)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = x.float() * torch.rsqrt(
            x.float().pow(2).mean(-1, keepdim=True) + self.eps
        )
        return (output * (1.0 + self.weight.float())).to(x.dtype)


class ToyMLP(nn.Module):
    def __init__(self, width: int, hidden: int):
        super().__init__()
        self.gate_proj = nn.Linear(width, hidden, bias=False)
        self.up_proj = nn.Linear(width, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, width, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class ToyMixer(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.proj = nn.Linear(width, width, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(torch.cumsum(x, dim=1))


class ToyBlock(nn.Module):
    def __init__(self, width: int, hidden: int):
        super().__init__()
        self.input_layernorm = OneCenteredRMSNorm(width)
        self.post_attention_layernorm = OneCenteredRMSNorm(width)
        self.mixer = ToyMixer(width)
        self.mlp = ToyMLP(width, hidden)

    def mixer_to_hmid(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.mixer(self.input_layernorm(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hmid = self.mixer_to_hmid(x)
        return hmid + self.mlp(self.post_attention_layernorm(hmid))


# Kept in the same primitive order as the real-model implementation in e2e.py.
@torch.no_grad()
def build_mlp_primals(x: torch.Tensor, layer) -> tuple[torch.Tensor, ...]:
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
    dy: torch.Tensor, cache: tuple[torch.Tensor, ...], layer
) -> torch.Tensor:
    x32, inv_rms, weight, gate, up, activated = cache
    mlp = layer.mlp
    d_hidden = dy @ mlp.down_proj.weight
    d_gate = torch.ops.aten.silu_backward(d_hidden * up, gate)
    d_up = d_hidden * activated
    dz = d_gate @ mlp.gate_proj.weight + d_up @ mlp.up_proj.weight
    d_normalized = dz.float() * weight
    direct = d_normalized * inv_rms
    d_inv_rms = (d_normalized * x32).sum(-1, keepdim=True)
    d_variance = (-0.5 * d_inv_rms) * inv_rms.pow(3)
    d_square = d_variance.expand(-1, -1, x32.shape[-1]) / x32.shape[-1]
    through_variance = (d_square * 2) * x32
    return dy + (direct + through_variance).to(dy.dtype)


def _layer_major_case(
    *, batch: int, width: int, hidden: int, zero_target_mlp: bool
) -> tuple[dict[str, float | bool], dict[str, float | bool]]:
    torch.manual_seed(29 + width)
    length = 6
    blocks = nn.ModuleList([ToyBlock(width, hidden), ToyBlock(width, hidden)])
    if zero_target_mlp:
        with torch.no_grad():
            blocks[1].mlp.down_proj.weight.zero_()
    base = torch.randn(1, length, width)
    replicated = base.expand(batch, -1, -1).contiguous()
    block0_output = blocks[0](replicated)
    target = blocks[1](block0_output)
    cotangent = torch.zeros_like(target)
    rows = torch.arange(batch)
    valid = torch.arange(1, length - 1)
    cotangent[rows[:, None], valid[None], rows[:, None]] = 1
    whole_graph = torch.autograd.grad(target, block0_output, grad_outputs=cotangent)[0]

    x = (
        block0_output[:1]
        .detach()
        .expand(batch, -1, -1)
        .contiguous()
        .requires_grad_(True)
    )
    hmid = blocks[1].mixer_to_hmid(x)
    cache = build_mlp_primals(hmid[:1].detach(), blocks[1])
    d_hmid = exact_mlp_residual_pullback(cotangent, cache, blocks[1])
    layer_major = torch.autograd.grad(hmid, x, grad_outputs=d_hmid)[0]

    # This is the seam on which the production implementation claims bitwise
    # equality; both checks must therefore use torch.equal.
    with torch.enable_grad():
        hmid_ref = hmid.detach().requires_grad_(True)
        local_output = hmid_ref + blocks[1].mlp(
            blocks[1].post_attention_layernorm(hmid_ref)
        )
        d_hmid_ref = torch.autograd.grad(
            local_output, hmid_ref, grad_outputs=cotangent
        )[0]
    mid_error = metrics(d_hmid, d_hmid_ref)
    boundary_error = metrics(layer_major, whole_graph)
    return mid_error, boundary_error


def layer_major_test() -> None:
    # A nontrivial SwiGLU/RMSNorm case checks numerical agreement. CPU BLAS
    # reassociates a few reductions relative to CUDA, so this gate is 1e-6.
    mid_error, boundary_error = _layer_major_case(
        batch=4, width=4, hidden=7, zero_target_mlp=False
    )
    emit(
        "layer_major",
        blocks=2,
        case="nontrivial",
        mlp_pullback=mid_error,
        boundary=boundary_error,
    )
    if float(mid_error["rel_fro"]) > 1e-6 or float(boundary_error["rel_fro"]) > 1e-6:
        raise AssertionError((mid_error, boundary_error))

    # Width one plus a zero target MLP isolates the replay/chain bookkeeping
    # from backend GEMM reduction order and is required to be bitwise.
    mid_exact, boundary_exact = _layer_major_case(
        batch=1, width=1, hidden=1, zero_target_mlp=True
    )
    emit(
        "layer_major",
        blocks=2,
        case="bitwise_replay",
        mlp_pullback=mid_exact,
        boundary=boundary_exact,
    )
    if not mid_exact["equal"] or not boundary_exact["equal"]:
        raise AssertionError((mid_exact, boundary_exact))


def concat_pullback_equivalence_test() -> None:
    """FP32 formula checks for the V3 MLP, GDN, and FA concat GEMMs."""
    torch.manual_seed(181)
    rows, width, hidden = 23, 17, 29
    d_gate = torch.randn(rows, hidden)
    d_up = torch.randn(rows, hidden)
    w_gate = torch.randn(hidden, width)
    w_up = torch.randn(hidden, width)
    mlp_reference = d_gate @ w_gate + d_up @ w_up
    mlp_concat = torch.cat((d_gate, d_up), dim=-1) @ torch.cat(
        (w_gate, w_up), dim=0
    )

    def shell_case(
        name: str,
        branch_widths: tuple[int, ...],
        split: int,
    ) -> dict[str, float | bool]:
        cotangents = tuple(
            torch.randn(rows, branch_width) for branch_width in branch_widths
        )
        weights = tuple(
            torch.randn(branch_width, width)
            for branch_width in branch_widths
        )
        reference = cotangents[0] @ weights[0]
        for cotangent, weight in zip(cotangents[1:], weights[1:]):
            reference = reference + cotangent @ weight
        actual = (
            torch.cat(cotangents[:split], dim=-1)
            @ torch.cat(weights[:split], dim=0)
            + torch.cat(cotangents[split:], dim=-1)
            @ torch.cat(weights[split:], dim=0)
        )
        value = metrics(actual, reference)
        emit("concat_pullback", case=name, tolerance=1e-6, metrics=value)
        return value

    mlp_error = metrics(mlp_concat, mlp_reference)
    emit(
        "concat_pullback",
        case="mlp_gate_up",
        tolerance=1e-6,
        metrics=mlp_error,
    )
    errors = (
        mlp_error,
        shell_case("gdn_qkv_zab_scale_groups", (31, 11, 7, 5), 1),
        shell_case("fa_vk_q_gate_scale_groups", (13, 9, 25), 2),
    )
    if any(float(value["rel_fro"]) > 1e-6 for value in errors):
        raise AssertionError(errors)


def bf16_in_fp32_chain_fusion_precision_test() -> None:
    """Fusion and its reference share BF16 inputs and FP32 GEMM outputs."""
    torch.manual_seed(223)
    rows, width = 128, 128
    branch_widths = (64, 96, 80, 112)
    cotangents = tuple(
        torch.randn(rows, branch_width).to(torch.bfloat16)
        for branch_width in branch_widths
    )
    weights = tuple(
        (
            torch.randn(branch_width, width) / branch_width**0.5
        ).to(torch.bfloat16)
        for branch_width in branch_widths
    )

    bf16_faithful = cotangents[0] @ weights[0]
    for cotangent, weight in zip(cotangents[1:], weights[1:]):
        bf16_faithful.add_(cotangent @ weight)

    fp32_unfused = bf16_matmul_fp32(cotangents[0], weights[0])
    for cotangent, weight in zip(cotangents[1:], weights[1:]):
        fp32_unfused.add_(bf16_matmul_fp32(cotangent, weight))
    fp32_fused = (
        bf16_matmul_fp32(
            torch.cat(cotangents[:1], dim=-1),
            torch.cat(weights[:1], dim=0),
        )
        + bf16_matmul_fp32(
            torch.cat(cotangents[1:], dim=-1),
            torch.cat(weights[1:], dim=0),
        )
    )

    equivalence = metrics(fp32_fused, fp32_unfused)
    rounding_envelope = metrics(
        bf16_faithful.float(), fp32_unfused
    )
    emit(
        "bf16_in_fp32_chain_fusion_precision",
        asserted={
            "tier": "bf16-in-fp32-chain-fused-vs-unfused",
            "tolerance": 1e-6,
            "metrics": equivalence,
        },
        recorded={
            "tier": "fusion-rounding-envelope",
            "expected_scale": "1e-3",
            "metrics": rounding_envelope,
        },
    )
    if float(equivalence["rel_fro"]) > 1e-6:
        raise AssertionError(equivalence)
    if not 1e-3 <= float(rounding_envelope["rel_fro"]) <= 1e-2:
        raise AssertionError(rounding_envelope)


def tf32x3_cpu_emulation_test() -> None:
    """The explicit split permits a GPU-independent accuracy regression."""
    torch.manual_seed(193)
    left = torch.randn(4, 37, 43)
    right = torch.randn(4, 43, 31)
    reference = torch.bmm(left, right)
    actual = tf32x3_bmm(left, right)
    error = metrics(actual, reference)
    emit(
        "tf32x3_cpu_emulation",
        products=3,
        tolerance=1e-6,
        metrics=error,
    )
    if float(error["rel_fro"]) > 1e-6:
        raise AssertionError(error)


def green_position_bmm_test() -> None:
    """V4 layouts reproduce the Green einsum oracle in both arithmetic modes."""
    torch.manual_seed(197)
    c, n, heads, key_width, value_width = 3, 7, 2, 4, 5
    do = torch.randn(c, n, heads, value_width)
    z = torch.randn(heads, n, n)
    beta = torch.randn(heads, n)
    residual = torch.randn(heads, n, value_width)
    delta = torch.randn(heads, n, value_width)
    wt = torch.randn(heads, n, key_width, n)
    hdecay = torch.randn(heads, n, key_width, value_width)
    h = torch.randn_like(hdecay)
    u = torch.randn(heads, n, n, value_width)
    gexp = torch.rand(heads, n)

    delta_bar = torch.einsum("htj,cjhv->cthv", z, do)
    scaled = delta_bar * beta.T[None, :, :, None]
    temporal = torch.einsum(
        "cjhv,thv->ctjh", do, delta.permute(1, 0, 2)
    )
    w = wt.permute(0, 1, 3, 2)
    reference = (
        torch.einsum(
            "thkv,cthv->cthk", h.permute(1, 0, 2, 3), do
        ),
        (
            torch.einsum("htjk,ctjh->cthk", w, temporal)
            - torch.einsum(
                "thkv,cthv->cthk",
                hdecay.permute(1, 0, 2, 3),
                scaled,
            )
        ),
        scaled,
        gexp.T[None]
        * torch.einsum("cjhv,htjv->cth", do, u),
        torch.sum(
            delta_bar * residual.permute(1, 0, 2)[None],
            dim=-1,
        ),
    )
    for mode in (False, True):
        actual = green_position_bmm_pullback(
            do,
            z=z,
            beta=beta,
            residual=residual,
            delta=delta,
            wt=wt,
            hdecay=hdecay,
            h=h,
            u=u,
            gexp=gexp,
            compensated=mode,
        )
        errors = [
            metrics(value, expected)
            for value, expected in zip(actual, reference)
        ]
        worst = max(float(error["rel_fro"]) for error in errors)
        emit(
            "green_position_bmm",
            arithmetic=("tf32x3" if mode else "fp32_ieee"),
            tolerance=1e-6,
            worst_rel_fro=worst,
            components=errors,
        )
        if worst > 1e-6:
            raise AssertionError(errors)


class TinyGatedNorm(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(1) * 0.03 + 1.0)
        self.variance_epsilon = 1e-6

    def forward(
        self, hidden_states: torch.Tensor, gate: torch.Tensor
    ) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_float = hidden_states.float()
        variance = hidden_float.pow(2).mean(-1, keepdim=True)
        normalized = hidden_float * torch.rsqrt(
            variance + self.variance_epsilon
        )
        weighted = self.weight * normalized.to(input_dtype)
        return (weighted * F.silu(gate.float())).to(input_dtype)


def tiny_recurrent_core(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
) -> torch.Tensor:
    state = torch.zeros(
        q.shape[0], 1, 1, 1, dtype=q.dtype, device=q.device
    )
    output = []
    for position in range(q.shape[1]):
        alpha = g[:, position].exp()[:, :, None, None]
        state = state * alpha
        memory = (
            state * k[:, position, :, :, None]
        ).sum(dim=-2)
        delta = (
            v[:, position] - memory
        ) * beta[:, position, :, None]
        state = (
            state
            + k[:, position, :, :, None] * delta[:, :, None, :]
        )
        output.append(
            (
                state * q[:, position, :, :, None]
            ).sum(dim=-2)
        )
    return torch.stack(output, dim=1)


class TinyQwenGDN(nn.Module):
    def __init__(self):
        super().__init__()
        self.num_v_heads = 1
        self.num_k_heads = 1
        self.head_k_dim = 1
        self.head_v_dim = 1
        self.key_dim = 1
        self.value_dim = 1
        self.conv_dim = 3
        self.conv_kernel_size = 1
        self.in_proj_qkv = nn.Linear(1, 3, bias=False)
        self.in_proj_z = nn.Linear(1, 1, bias=True)
        self.in_proj_b = nn.Linear(1, 1, bias=False)
        self.in_proj_a = nn.Linear(1, 1, bias=False)
        self.conv1d = nn.Conv1d(
            3, 3, kernel_size=1, groups=3, bias=False
        )
        self.dt_bias = nn.Parameter(torch.randn(1) * 0.03)
        self.A_log = nn.Parameter(torch.randn(1) * 0.03)
        self.norm = TinyGatedNorm()
        self.out_proj = nn.Linear(1, 1, bias=False)
        self.causal_conv1d_fn = None

    def primitives(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        batch, length, _ = hidden_states.shape
        projected = self.in_proj_qkv(hidden_states)
        convolved = F.silu(
            self.conv1d(projected.transpose(1, 2))[
                :, :, :length
            ]
        ).transpose(1, 2)
        query, key, value = torch.split(convolved, (1, 1, 1), -1)
        query = query.reshape(batch, length, 1, 1)
        key = key.reshape(batch, length, 1, 1)
        value = value.reshape(batch, length, 1, 1)
        q_inv = torch.rsqrt(
            (query * query).sum(-1, keepdim=True) + 1e-6
        )
        k_inv = torch.rsqrt(
            (key * key).sum(-1, keepdim=True) + 1e-6
        )
        query = query * q_inv
        key = key * k_inv
        z = self.in_proj_z(hidden_states).reshape(
            batch, length, 1, 1
        )
        b = self.in_proj_b(hidden_states)
        a = self.in_proj_a(hidden_states)
        beta = b.sigmoid()
        g = -self.A_log.float().exp() * F.softplus(
            a.float() + self.dt_bias
        )
        core = tiny_recurrent_core(query, key, value, g, beta)
        gated = self.norm(
            core.reshape(-1, 1), z.reshape(-1, 1)
        ).reshape(batch, length, 1)
        return self.out_proj(gated), (query, key, value, g, beta, core)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.primitives(hidden_states)[0]


class TinyGDNBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_layernorm = OneCenteredRMSNorm(1)
        self.linear_attn = TinyQwenGDN()

    def mixer_residual(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.linear_attn(self.input_layernorm(x))


def analytic_gdn_shell_test() -> None:
    """Tiny CPU FP32 shell: every primitive is scalar, hence bitwise."""
    torch.manual_seed(211)
    batch, length = 3, 4
    layer = TinyGDNBlock()
    with torch.no_grad():
        # Keep the shell nonlinear and recurrent while making qkv the sole
        # path back to the scalar input. This removes graph-engine gradient
        # accumulation order from a test whose contract is bitwise.
        layer.linear_attn.in_proj_z.weight.zero_()
        layer.linear_attn.in_proj_z.bias.fill_(0.3)
        layer.linear_attn.in_proj_a.weight.zero_()
        layer.linear_attn.in_proj_b.weight.zero_()
    x = torch.randn(1, length, 1) * 0.2
    with torch.no_grad():
        normalized = layer.input_layernorm(x)
        mixer = layer.linear_attn
        projected_qkv = mixer.in_proj_qkv(normalized)
        conv_full = mixer.conv1d(projected_qkv.transpose(1, 2))
        mixed = F.silu(conv_full[:, :, :length]).transpose(1, 2)
        query, key, value = torch.split(mixed, (1, 1, 1), -1)
        query = query.reshape(1, length, 1, 1)
        key = key.reshape(1, length, 1, 1)
        value = value.reshape(1, length, 1, 1)
        z = mixer.in_proj_z(normalized).reshape(1, length, 1, 1)
        b = mixer.in_proj_b(normalized)
        a = mixer.in_proj_a(normalized)
        beta = b.sigmoid()
        g = -mixer.A_log.float().exp() * F.softplus(
            a.float() + mixer.dt_bias
        )
        q_normalized = query * torch.rsqrt(
            (query * query).sum(-1, keepdim=True) + 1e-6
        )
        k_normalized = key * torch.rsqrt(
            (key * key).sum(-1, keepdim=True) + 1e-6
        )
        core_output = tiny_recurrent_core(
            q_normalized, k_normalized, value, g, beta
        )
        gated_output = mixer.norm(
            core_output.reshape(-1, 1), z.reshape(-1, 1)
        ).reshape(1, length, 1)
        hmid = x + mixer.out_proj(gated_output)
        captured = {
            "input": x,
            "normalized": normalized,
            "projected_qkv": projected_qkv,
            "conv_full": conv_full,
            "query": query,
            "key": key,
            "value": value,
            "z": z,
            "b": b,
            "a": a,
            "beta": beta,
            "g": g,
            "core_output": core_output,
            "gated_output": gated_output,
            "hmid": hmid,
        }
        cache = build_gdn_shell_cache(captured, layer)
        mixer = layer.linear_attn
        shell_weight_pack = pack_projection_weights(
            (mixer.in_proj_z, mixer.in_proj_a, mixer.in_proj_b)
        )
    dy = torch.randn(batch, length, 1) * 0.1

    def core_pullback(do, dtypes, shapes):
        with torch.enable_grad():
            leaves = tuple(
                value.expand(shape).contiguous().requires_grad_(True)
                for value, shape in zip(
                    (
                        cache.q_normalized,
                        cache.k_normalized,
                        cache.value,
                        cache.g,
                        cache.beta,
                    ),
                    shapes,
                )
            )
            output = tiny_recurrent_core(*leaves)
            grads = torch.autograd.grad(output, leaves, do)
        return tuple(
            value.to(dtype)
            for value, dtype in zip(grads, dtypes)
        )

    actual, actual_groups = gdn_shell_pullback(
        dy,
        cache,
        layer,
        core_pullback,
        concat_weight=shell_weight_pack,
        return_fusion_groups=True,
    )
    unfused, reference_groups = gdn_shell_pullback(
        dy,
        cache,
        layer,
        core_pullback,
        shell_concat=False,
        return_fusion_groups=True,
    )
    fusion_error = metrics(actual.float(), unfused.float())
    emit(
        "concat_pullback",
        case="gdn_shell_integration",
        tolerance=1e-6,
        metrics=fusion_error,
    )
    if float(fusion_error["rel_fro"]) > 1e-6:
        raise AssertionError(fusion_error)
    for group in ("qkv", "zab"):
        group_error = metrics(
            actual_groups[group].float(),
            reference_groups[group].float(),
        )
        emit(
            "concat_pullback",
            case=f"gdn_shell_group_{group}",
            tolerance=1e-6,
            metrics=group_error,
        )
        if float(group_error["rel_fro"]) > 1e-6:
            raise AssertionError(group_error)
    fp32_fused, _ = gdn_shell_pullback(
        dy,
        cache,
        layer,
        core_pullback,
        concat_weight=shell_weight_pack,
        fp32_carried=True,
    )
    fp32_unfused, _ = gdn_shell_pullback(
        dy,
        cache,
        layer,
        core_pullback,
        shell_concat=False,
        fp32_carried=True,
    )
    fp32_error = metrics(fp32_fused, fp32_unfused)
    emit(
        "concat_pullback",
        case="gdn_shell_bf16_in_fp32_chain_fused_vs_unfused",
        tolerance=1e-6,
        metrics=fp32_error,
    )
    if float(fp32_error["rel_fro"]) > 1e-6:
        raise AssertionError(fp32_error)
    with torch.enable_grad():
        x_reference = (
            x.expand(batch, -1, -1)
            .contiguous()
            .requires_grad_(True)
        )
        expected = torch.autograd.grad(
            layer.mixer_residual(x_reference),
            x_reference,
            grad_outputs=dy,
        )[0]
    error = metrics(actual, expected)
    emit(
        "analytic_gdn_shell",
        case="nontrivial",
        expectation="rel_fro<=1e-6; CPU graph accumulation may reassociate",
        metrics=error,
    )
    if float(error["rel_fro"]) > 1e-6:
        raise AssertionError(error)

    with torch.no_grad():
        layer.linear_attn.out_proj.weight.zero_()
    exact, _ = gdn_shell_pullback(
        dy,
        cache,
        layer,
        core_pullback,
        concat_weight=shell_weight_pack,
    )
    with torch.enable_grad():
        x_reference = (
            x.expand(batch, -1, -1)
            .contiguous()
            .requires_grad_(True)
        )
        exact_reference = torch.autograd.grad(
            layer.mixer_residual(x_reference),
            x_reference,
            grad_outputs=dy,
        )[0]
    exact_error = metrics(exact, exact_reference)
    emit(
        "analytic_gdn_shell",
        case="bitwise_residual",
        expectation="bitwise CPU fp32",
        metrics=exact_error,
    )
    if not exact_error["equal"]:
        raise AssertionError(exact_error)


def fa_dtype_faithfulness_test() -> None:
    """A FP32 SDPA pullback must not pass for a BF16 attention reference."""
    torch.manual_seed(307)
    batch, length, heads, head_dim = 3, 7, 2, 4
    cache = SimpleNamespace(
        query=torch.randn(
            length, heads, head_dim, dtype=torch.bfloat16
        ),
        key=torch.randn(
            length, heads, head_dim, dtype=torch.bfloat16
        ),
        value=torch.randn(
            length, heads, head_dim, dtype=torch.bfloat16
        ),
        attention_backend="sdpa",
        attention_mask=None,
        groups=1,
        attention_scaling=head_dim**-0.5,
        sdpa_is_causal=True,
        sdpa_enable_gqa=False,
    )
    d_core = torch.randn(
        batch, length, heads, head_dim, dtype=torch.bfloat16
    )

    def reference(dtype: torch.dtype) -> tuple[torch.Tensor, ...]:
        with torch.enable_grad():
            query = (
                cache.query.unsqueeze(0)
                .expand(batch, -1, -1, -1)
                .contiguous()
                .transpose(1, 2)
                .contiguous()
                .to(dtype)
                .requires_grad_(True)
            )
            key = (
                cache.key.unsqueeze(0)
                .expand(batch, -1, -1, -1)
                .contiguous()
                .transpose(1, 2)
                .contiguous()
                .to(dtype)
                .requires_grad_(True)
            )
            value = (
                cache.value.unsqueeze(0)
                .expand(batch, -1, -1, -1)
                .contiguous()
                .transpose(1, 2)
                .to(dtype)
                .requires_grad_(True)
            )
            output = F.scaled_dot_product_attention(
                query,
                key,
                value,
                dropout_p=0.0,
                scale=cache.attention_scaling,
                is_causal=True,
            ).transpose(1, 2).contiguous()
            grads = torch.autograd.grad(
                output, (query, key, value), d_core.to(dtype)
            )
        return tuple(grad.transpose(1, 2) for grad in grads)

    expected = reference(torch.bfloat16)
    actual = fa_core_pullback(d_core, cache)
    fp32_actual = fa_core_pullback(
        d_core.float(), cache, fp32_carried=True
    )
    deliberately_wrong = tuple(
        grad.to(torch.bfloat16)
        for grad in reference(torch.float32)
    )
    exact_metrics = {
        name: metrics(got, wanted)
        for name, got, wanted in zip(
            ("q", "k", "v"), actual, expected
        )
    }
    wrong_metrics = {
        name: metrics(got, wanted)
        for name, got, wanted in zip(
            ("q", "k", "v"), deliberately_wrong, expected
        )
    }
    fp32_metrics = {
        name: metrics(got, wanted)
        for name, got, wanted in zip(
            ("q", "k", "v"),
            fp32_actual,
            tuple(value.float() for value in expected),
        )
    }
    emit(
        "fa_dtype_faithfulness",
        expectation=(
            "BF16 replay bitwise; FP32 chain upcasts the same BF16 outputs; "
            "deliberate IEEE-FP32 replay rejected"
        ),
        exact=exact_metrics,
        bf16_in_fp32_chain=fp32_metrics,
        fp32_wrong=wrong_metrics,
    )
    if not all(value["equal"] for value in exact_metrics.values()):
        raise AssertionError(exact_metrics)
    if all(value["equal"] for value in wrong_metrics.values()):
        raise AssertionError(
            "deliberate FP32 FA pullback escaped the BF16 regression witness"
        )
    if any(
        float(value["rel_fro"]) > 1e-6
        for value in fp32_metrics.values()
    ):
        raise AssertionError(fp32_metrics)


def resident_sweep_test() -> None:
    """Chunked, in-place resident walk must equal tiled rows bitwise."""
    d_model, seq_len, valid_start = 4, 4, 1
    pullback_chunk = 2
    call_rows: list[int] = []
    records: list[dict[str, object]] = []

    def reference_pullback(block: int, value: torch.Tensor) -> torch.Tensor:
        return value * (0.5 if block == 2 else 0.25) + value

    def chunked_pullback(block: int, value: torch.Tensor) -> torch.Tensor:
        call_rows.append(value.shape[0])
        return reference_pullback(block, value)

    def record(kind: str, **values: object) -> None:
        records.append({"kind": kind, **values})

    resident = run_resident_sweep(
        d_model=d_model,
        seq_len=seq_len,
        boundaries=2,
        resident_seeds=d_model,
        pullback_chunk=pullback_chunk,
        gate_rows_count=d_model,
        valid_start=valid_start,
        max_sweeps=0,
        pullback=chunked_pullback,
        emit=record,
        full_j=None,
        double_buffer=False,
        device="cpu",
    )
    tiled_rows = torch.empty(2, d_model, d_model)
    for seed in range(d_model):
        value = make_resident_cotangent(
            seed,
            1,
            seq_len,
            d_model,
            valid_start,
            device="cpu",
        ).to(torch.bfloat16)
        for block in (2, 1):
            value = reference_pullback(block, value)
            boundary = block - 1
            tiled_rows[boundary, seed] = value[
                :, valid_start : seq_len - 1
            ].float().mean(dim=1)[0]
    error = metrics(resident.gate_rows, tiled_rows)
    memory_record = next(
        record for record in records if record["kind"] == "memory"
    )
    emit(
        "resident_sweep",
        blocks=2,
        resident_seeds=d_model,
        pullback_chunk=pullback_chunk,
        max_pullback_rows=max(call_rows),
        resident_double_buffer=False,
        tiled_rows=1,
        expectation="bitwise",
        metrics=error,
    )
    if pullback_chunk >= d_model or max(call_rows) > pullback_chunk:
        raise AssertionError(
            f"resident pullback was not R-chunked: {call_rows}"
        )
    if memory_record["named_allocations_gib"]["resident.following"] != 0:
        raise AssertionError("in-place sweep allocated a following buffer")
    if not error["equal"]:
        raise AssertionError(error)

    shards = []
    for seed_start, seed_end in ((0, 2), (2, d_model)):
        shard = run_resident_sweep(
            d_model=d_model,
            seq_len=seq_len,
            boundaries=2,
            resident_seeds=2,
            pullback_chunk=pullback_chunk,
            gate_rows_count=d_model,
            seed_start=seed_start,
            seed_end=seed_end,
            valid_start=valid_start,
            max_sweeps=0,
            pullback=chunked_pullback,
            emit=record,
            full_j=None,
            double_buffer=False,
            device="cpu",
        )
        shards.append(
            (
                shard.gate_seed_start,
                shard.gate_seed_end,
                shard.gate_rows,
            )
        )
    merged_start, merged_end, merged_rows = concat_sharded_rows(shards)
    shard_error = metrics(merged_rows, resident.gate_rows)
    emit(
        "resident_seed_shards",
        shards=[[0, 2], [2, d_model]],
        merged_gate_range=[merged_start, merged_end],
        expectation="two-shard-concat-bitwise-equals-full-run",
        metrics=shard_error,
    )
    if (
        (merged_start, merged_end) != (0, d_model)
        or not shard_error["equal"]
    ):
        raise AssertionError(
            (merged_start, merged_end, shard_error)
        )


def main() -> None:
    if torch.cuda.is_available():
        emit("environment", warning="self-test intentionally runs on CPU")
    emit(
        "compile_pullbacks_cpu",
        skipped=True,
        reason="CUDA-only production compile path",
    )
    torch.set_num_threads(1)
    diag_comparator_plumbing_test()
    core_splice_test(chunk_size=4)
    core_splice_test(chunk_size=8)
    fp32_core_oracle_splice_test()
    internally_fp32_core_equivalence_test()
    core_precision_ordering_test()
    layer_major_test()
    concat_pullback_equivalence_test()
    bf16_in_fp32_chain_fusion_precision_test()
    tf32x3_cpu_emulation_test()
    green_position_bmm_test()
    analytic_gdn_shell_test()
    fa_dtype_faithfulness_test()
    resident_sweep_test()
    emit("selftest", passed=True, device="cpu", torch=torch.__version__)


if __name__ == "__main__":
    main()
