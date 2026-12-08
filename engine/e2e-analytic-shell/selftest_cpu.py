from __future__ import annotations

import json
import math
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Callable

import torch
import torch.nn.functional as F
from torch import nn

from bandwidth_floor import (
    build_head_rms_vjp_cache,
    causal_depthwise_conv1d_vjp_active,
    fa_gate_vjp,
    fa_input_rms_vjp,
    fa_inverse_rope_pair,
    gated_rmsnorm_vjp,
    green_dq_folded,
    green_dk_terms_bmm,
    green_pullback_single_pass,
    green_pullback_streamed,
    inverse_rope_head_rms_vjp,
    l2_vjp_pair_from_normalized,
    l2_vjp_from_normalized,
    pack_green_dk,
    pack_green_streamed,
    silu_causal_depthwise_conv1d_vjp_active,
    silu_causal_depthwise_conv1d_vjp_active_cp,
)
from gdn_shell import (
    build_gated_norm_cache,
    build_gdn_shell_primals,
    build_l2_cache,
    collapse_repeated_heads,
    gated_norm_pullback,
    gdn_shell_pullback,
    l2_pullback,
)
from sweep import (
    GDNCoreRuntime,
    GreenApplyCache,
    analytic_green_core_pullback,
    build_green_tf32x3_cache,
    green_pullback_tf32x3_with_substages,
    green_split_tf32,
    green_tf32x3_bmm_split,
)


def emit(kind: str, **values: object) -> None:
    print(json.dumps({"kind": kind, **values}, sort_keys=True), flush=True)


@torch.no_grad()
def metrics(actual: torch.Tensor, expected: torch.Tensor) -> dict[str, float | bool]:
    delta = actual.float() - expected.float()
    return {
        "equal": bool(torch.equal(actual, expected)),
        "max_abs": float(delta.abs().max()),
        "rel_fro": float(
            delta.norm() / expected.float().norm().clamp_min(1e-30)
        ),
    }


class OneCenteredRMSNorm(nn.Module):
    def __init__(self, width: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.randn(width) * 0.03)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        inv = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + self.eps)
        return (xf * inv * (1.0 + self.weight.float())).to(x.dtype)


class ToyMLP(nn.Module):
    def __init__(self, width: int, hidden: int):
        super().__init__()
        self.gate_proj = nn.Linear(width, hidden, bias=False)
        self.up_proj = nn.Linear(width, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, width, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


@dataclass
class RMSCache:
    x_float: torch.Tensor
    inv_rms: torch.Tensor
    weight: torch.Tensor


@torch.no_grad()
def build_rms_cache(x: torch.Tensor, norm: OneCenteredRMSNorm) -> RMSCache:
    xf = x.float()
    return RMSCache(
        x_float=xf,
        inv_rms=torch.rsqrt(
            xf.square().mean(dim=-1, keepdim=True) + norm.eps
        ),
        weight=1.0 + norm.weight.float(),
    )


@torch.no_grad()
def rmsnorm_pullback(dy: torch.Tensor, cache: RMSCache) -> torch.Tensor:
    """Primitive-order VJP of one-centered RMSNorm.

    This is mathematically exact. CPU GEMM/reduction choices can differ from
    autograd's generated graph, so callers gate it at relative Frobenius 1e-6,
    not bitwise equality.
    """
    u = dy.float() * cache.weight
    direct = u * cache.inv_rms
    d_inv = (u * cache.x_float).sum(dim=-1, keepdim=True)
    d_variance = (-0.5 * d_inv) * cache.inv_rms.pow(3)
    d_square = d_variance.expand(
        *d_variance.shape[:-1], cache.x_float.shape[-1]
    ) / cache.x_float.shape[-1]
    return direct + (d_square * 2) * cache.x_float


@dataclass
class MLPPrimals:
    x: torch.Tensor
    rms: RMSCache
    gate: torch.Tensor
    up: torch.Tensor
    activated: torch.Tensor


@torch.no_grad()
def build_mlp_primals(
    x: torch.Tensor, norm: OneCenteredRMSNorm, mlp: ToyMLP
) -> MLPPrimals:
    normalized = norm(x)
    gate = mlp.gate_proj(normalized)
    up = mlp.up_proj(normalized)
    return MLPPrimals(
        x=x,
        rms=build_rms_cache(x, norm),
        gate=gate,
        up=up,
        activated=F.silu(gate),
    )


@torch.no_grad()
def mlp_residual_pullback(
    dy: torch.Tensor,
    cache: MLPPrimals,
    mlp: ToyMLP,
) -> torch.Tensor:
    d_hidden = dy @ mlp.down_proj.weight
    d_gate = torch.ops.aten.silu_backward(d_hidden * cache.up, cache.gate)
    d_up = d_hidden * cache.activated
    d_normalized = (
        d_gate @ mlp.gate_proj.weight + d_up @ mlp.up_proj.weight
    )
    return dy + rmsnorm_pullback(d_normalized, cache.rms).to(dy.dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def inverse_rope_vjp(
    dy: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    z1, z2 = (dy * sin.unsqueeze(0).unsqueeze(-2)).chunk(2, dim=-1)
    rotate_adjoint = torch.cat((z2, -z1), dim=-1)
    return dy * cos.unsqueeze(0).unsqueeze(-2) + rotate_adjoint


class HeadRMSNorm(nn.Module):
    def __init__(self, width: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.randn(width) * 0.03)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        inv = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + self.eps)
        return xf * inv * (1.0 + self.weight.float())


class ToyFA(nn.Module):
    def __init__(self, width: int, heads: int = 2, kv_heads: int = 1):
        super().__init__()
        if width % heads:
            raise ValueError((width, heads))
        self.num_attention_heads = heads
        self.num_key_value_heads = kv_heads
        self.num_key_value_groups = heads // kv_heads
        self.head_dim = width // heads
        self.scaling = self.head_dim**-0.5
        self.q_proj = nn.Linear(width, 2 * heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(width, kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(width, kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(heads * self.head_dim, width, bias=False)
        self.q_norm = HeadRMSNorm(self.head_dim)
        self.k_norm = HeadRMSNorm(self.head_dim)

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        batch, length, _ = x.shape
        q_full = self.q_proj(x).view(
            batch, length, self.num_attention_heads, 2 * self.head_dim
        )
        q_pre, gate = q_full.chunk(2, dim=-1)
        k_pre = self.k_proj(x).view(
            batch, length, self.num_key_value_heads, self.head_dim
        )
        value = self.v_proj(x).view(
            batch, length, self.num_key_value_heads, self.head_dim
        )
        query = self.q_norm(q_pre)
        key = self.k_norm(k_pre)
        query = query * cos[None, :, None] + rotate_half(query) * sin[
            None, :, None
        ]
        key = key * cos[None, :, None] + rotate_half(key) * sin[None, :, None]
        key_rep = key.repeat_interleave(self.num_key_value_groups, dim=2)
        value_rep = value.repeat_interleave(self.num_key_value_groups, dim=2)
        scores = torch.einsum("bqhd,bkhd->bhqk", query, key_rep)
        scores = scores * self.scaling
        causal = torch.arange(length)[None, :] <= torch.arange(length)[:, None]
        scores = scores.masked_fill(~causal[None, None], -torch.inf)
        probability = torch.softmax(scores, dim=-1)
        core = torch.einsum("bhqk,bkhd->bqhd", probability, value_rep)
        gated = core * torch.sigmoid(gate)
        return self.o_proj(gated.reshape(batch, length, -1))


@dataclass
class FACache:
    input_rms: RMSCache
    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    q_pre: torch.Tensor
    k_pre: torch.Tensor
    gate: torch.Tensor
    cos: torch.Tensor
    sin: torch.Tensor
    probability: torch.Tensor
    core: torch.Tensor


@torch.no_grad()
def build_fa_cache(
    x: torch.Tensor,
    input_norm: OneCenteredRMSNorm,
    attn: ToyFA,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> FACache:
    normalized = input_norm(x)
    length = x.shape[1]
    q_full = attn.q_proj(normalized).view(
        1, length, attn.num_attention_heads, 2 * attn.head_dim
    )
    q_pre, gate = q_full.chunk(2, dim=-1)
    k_pre = attn.k_proj(normalized).view(
        1, length, attn.num_key_value_heads, attn.head_dim
    )
    value = attn.v_proj(normalized).view(
        1, length, attn.num_key_value_heads, attn.head_dim
    )
    query = attn.q_norm(q_pre)
    key = attn.k_norm(k_pre)
    query = query * cos[None, :, None] + rotate_half(query) * sin[
        None, :, None
    ]
    key = key * cos[None, :, None] + rotate_half(key) * sin[None, :, None]
    key_rep = key.repeat_interleave(attn.num_key_value_groups, dim=2)
    value_rep = value.repeat_interleave(attn.num_key_value_groups, dim=2)
    scores = torch.einsum("bqhd,bkhd->bhqk", query, key_rep) * attn.scaling
    causal = torch.arange(length)[None, :] <= torch.arange(length)[:, None]
    scores.masked_fill_(~causal[None, None], -torch.inf)
    probability = torch.softmax(scores, dim=-1)
    core = torch.einsum("bhqk,bkhd->bqhd", probability, value_rep)
    return FACache(
        input_rms=build_rms_cache(x, input_norm),
        q=query[0],
        k=key[0],
        v=value[0],
        q_pre=q_pre[0],
        k_pre=k_pre[0],
        gate=gate[0],
        cos=cos,
        sin=sin,
        probability=probability[0],
        core=core[0],
    )


@torch.no_grad()
def head_rmsnorm_vjp(
    dy: torch.Tensor,
    x: torch.Tensor,
    norm: HeadRMSNorm,
) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + norm.eps)
    u = dy.float() * (1.0 + norm.weight.float())
    dot_mean = (u * xf.unsqueeze(0)).mean(dim=-1, keepdim=True)
    return u * inv.unsqueeze(0) - (
        xf.unsqueeze(0) * dot_mean * inv.unsqueeze(0).pow(3)
    )


@torch.no_grad()
def fa_residual_pullback(
    dy: torch.Tensor,
    cache: FACache,
    attn: ToyFA,
) -> torch.Tensor:
    c, length, width = dy.shape
    heads, head_dim = attn.num_attention_heads, attn.head_dim
    groups = attn.num_key_value_groups
    kv_heads = attn.num_key_value_heads

    d_gated = (dy.reshape(c * length, width) @ attn.o_proj.weight).reshape(
        c, length, heads, head_dim
    )
    sigmoid_gate = torch.sigmoid(cache.gate)
    d_core = d_gated * sigmoid_gate.unsqueeze(0)
    d_gate = (
        d_gated
        * cache.core.unsqueeze(0)
        * (sigmoid_gate * (1.0 - sigmoid_gate)).unsqueeze(0)
    )

    key_rep = cache.k.repeat_interleave(groups, dim=1)
    value_rep = cache.v.repeat_interleave(groups, dim=1)
    probability = cache.probability
    d_value_rep = torch.einsum("hqk,cqhd->ckhd", probability, d_core)
    d_probability = torch.einsum("cqhd,khd->chqk", d_core, value_rep)
    d_score = probability.unsqueeze(0) * (
        d_probability
        - (d_probability * probability.unsqueeze(0)).sum(
            dim=-1, keepdim=True
        )
    )
    d_query = (
        torch.einsum("chqk,khd->cqhd", d_score, key_rep) * attn.scaling
    )
    d_key_rep = (
        torch.einsum("chqk,qhd->ckhd", d_score, cache.q) * attn.scaling
    )
    d_key = d_key_rep.reshape(
        c, length, kv_heads, groups, head_dim
    ).sum(dim=3)
    d_value = d_value_rep.reshape(
        c, length, kv_heads, groups, head_dim
    ).sum(dim=3)

    d_query = inverse_rope_vjp(d_query, cache.cos, cache.sin)
    d_key = inverse_rope_vjp(d_key, cache.cos, cache.sin)
    d_q_pre = head_rmsnorm_vjp(d_query, cache.q_pre, attn.q_norm)
    d_k_pre = head_rmsnorm_vjp(d_key, cache.k_pre, attn.k_norm)
    d_q_proj = torch.cat((d_q_pre, d_gate), dim=-1).reshape(c * length, -1)
    d_normalized = d_q_proj @ attn.q_proj.weight
    d_normalized.add_(d_k_pre.reshape(c * length, -1) @ attn.k_proj.weight)
    d_normalized.add_(d_value.reshape(c * length, -1) @ attn.v_proj.weight)
    d_normalized = d_normalized.reshape(c, length, width)
    return dy + rmsnorm_pullback(d_normalized, cache.input_rms).to(dy.dtype)


@dataclass
class CorePrimals:
    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    g: torch.Tensor
    beta: torch.Tensor
    hprev: torch.Tensor
    hdecay: torch.Tensor
    residual: torch.Tensor
    delta: torch.Tensor
    state: torch.Tensor


def gdn_core_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
) -> torch.Tensor:
    _, length, heads, key_width = q.shape
    value_width = v.shape[-1]
    state = torch.zeros(
        q.shape[0], heads, key_width, value_width, dtype=q.dtype
    )
    output = []
    for position in range(length):
        alpha = g[:, position].exp()
        decayed = state * alpha[:, :, None, None]
        memory = torch.einsum("bhkv,bhk->bhv", decayed, k[:, position])
        delta = (v[:, position] - memory) * beta[:, position, :, None]
        state = decayed + k[:, position, :, :, None] * delta[:, :, None, :]
        output.append(torch.einsum("bhk,bhkv->bhv", q[:, position], state))
    return torch.stack(output, dim=1)


@torch.no_grad()
def build_core_primals(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
) -> CorePrimals:
    length, heads, key_width = q.shape
    value_width = v.shape[-1]
    state = torch.zeros(heads, key_width, value_width)
    hp, hd, rr, dd, states = [], [], [], [], []
    for position in range(length):
        hp.append(state)
        alpha = g[position].exp()
        decayed = state * alpha[:, None, None]
        residual = v[position] - torch.einsum(
            "hkv,hk->hv", decayed, k[position]
        )
        delta = residual * beta[position, :, None]
        state = decayed + k[position, :, :, None] * delta[:, None, :]
        hd.append(decayed)
        rr.append(residual)
        dd.append(delta)
        states.append(state)
    return CorePrimals(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        hprev=torch.stack(hp),
        hdecay=torch.stack(hd),
        residual=torch.stack(rr),
        delta=torch.stack(dd),
        state=torch.stack(states),
    )


@torch.no_grad()
def gdn_core_pullback(
    primals: CorePrimals, grad_output: torch.Tensor
) -> tuple[torch.Tensor, ...]:
    c, length, heads, value_width = grad_output.shape
    key_width = primals.q.shape[-1]
    dq = torch.empty(c, length, heads, key_width)
    dk = torch.empty_like(dq)
    dv = torch.empty(c, length, heads, value_width)
    dg = torch.empty(c, length, heads)
    dbeta = torch.empty_like(dg)
    state_bar = torch.zeros(c, heads, key_width, value_width)
    for position in range(length - 1, -1, -1):
        do = grad_output[:, position]
        dq[:, position] = torch.einsum(
            "hkv,chv->chk", primals.state[position], do
        )
        state_bar.add_(
            primals.q[position][None, :, :, None] * do[:, :, None, :]
        )
        delta_bar = torch.einsum(
            "chkv,hk->chv", state_bar, primals.k[position]
        )
        dk_outer = torch.einsum(
            "chkv,hv->chk", state_bar, primals.delta[position]
        )
        scaled = delta_bar * primals.beta[position][None, :, None]
        dv[:, position] = scaled
        dbeta[:, position] = torch.sum(
            delta_bar * primals.residual[position][None], dim=-1
        )
        dk[:, position] = dk_outer - torch.einsum(
            "hkv,chv->chk", primals.hdecay[position], scaled
        )
        decayed_bar = state_bar - (
            primals.k[position][None, :, :, None]
            * scaled[:, :, None, :]
        )
        alpha = primals.g[position].exp()
        dg[:, position] = alpha[None] * torch.einsum(
            "chkv,hkv->ch", decayed_bar, primals.hprev[position]
        )
        state_bar = decayed_bar * alpha[None, :, None, None]
    return dq, dk, dv, dg, dbeta


class ToyGatedRMSNorm(nn.Module):
    def __init__(self, width: int, eps: float = 1e-6):
        super().__init__()
        self.variance_epsilon = eps
        self.weight = nn.Parameter(1.0 + torch.randn(width) * 0.03)

    def forward(
        self, hidden_states: torch.Tensor, gate: torch.Tensor
    ) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_float = hidden_states.float()
        variance = hidden_float.square().mean(dim=-1, keepdim=True)
        normalized = hidden_float * torch.rsqrt(
            variance + self.variance_epsilon
        )
        weighted = self.weight * normalized.to(input_dtype)
        return (weighted * F.silu(gate.float())).to(input_dtype)


def shell_l2norm(x: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt(
        (x * x).sum(dim=-1, keepdim=True) + 1e-6
    )


class ToyGDNShell(nn.Module):
    """Architecture-shaped fp32 Qwen GDN shell for the CPU oracle."""

    def __init__(
        self,
        width: int,
        value_heads: int = 2,
        key_heads: int = 1,
        head_dim: int = 2,
    ):
        super().__init__()
        if value_heads % key_heads:
            raise ValueError((value_heads, key_heads))
        self.num_v_heads = value_heads
        self.num_k_heads = key_heads
        self.head_k_dim = head_dim
        self.head_v_dim = head_dim
        self.key_dim = key_heads * head_dim
        self.value_dim = value_heads * head_dim
        self.conv_dim = 2 * self.key_dim + self.value_dim
        self.conv_kernel_size = 3
        self.in_proj_qkv = nn.Linear(width, self.conv_dim, bias=False)
        self.in_proj_z = nn.Linear(width, self.value_dim, bias=False)
        self.in_proj_a = nn.Linear(width, value_heads, bias=False)
        self.in_proj_b = nn.Linear(width, value_heads, bias=False)
        self.conv1d = nn.Conv1d(
            self.conv_dim,
            self.conv_dim,
            self.conv_kernel_size,
            groups=self.conv_dim,
            padding=self.conv_kernel_size - 1,
            bias=False,
        )
        self.A_log = nn.Parameter(torch.randn(value_heads) * 0.1)
        self.dt_bias = nn.Parameter(torch.randn(value_heads) * 0.1)
        self.norm = ToyGatedRMSNorm(head_dim)
        self.out_proj = nn.Linear(self.value_dim, width, bias=False)

    def shell_primals(
        self, x: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        batch, length, _ = x.shape
        projected = self.in_proj_qkv(x).transpose(1, 2)
        conv = F.silu(
            self.conv1d(projected)[:, :, :length]
        ).transpose(1, 2)
        q_raw, k_raw, value = torch.split(
            conv,
            [self.key_dim, self.key_dim, self.value_dim],
            dim=-1,
        )
        q_raw = q_raw.reshape(
            batch, length, self.num_k_heads, self.head_k_dim
        )
        k_raw = k_raw.reshape(
            batch, length, self.num_k_heads, self.head_k_dim
        )
        ratio = self.num_v_heads // self.num_k_heads
        if ratio > 1:
            q_raw = q_raw.repeat_interleave(ratio, dim=2)
            k_raw = k_raw.repeat_interleave(ratio, dim=2)
        value = value.reshape(
            batch, length, self.num_v_heads, self.head_v_dim
        )
        z = self.in_proj_z(x).reshape(
            batch, length, self.num_v_heads, self.head_v_dim
        )
        a = self.in_proj_a(x)
        b = self.in_proj_b(x)
        g = -self.A_log.float().exp() * F.softplus(
            a.float() + self.dt_bias
        )
        return {
            "q_raw": q_raw,
            "k_raw": k_raw,
            "v": value,
            "g": g,
            "beta": b.sigmoid(),
            "z": z,
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, _ = x.shape
        values = self.shell_primals(x)
        scale = self.head_k_dim**-0.5
        query = shell_l2norm(values["q_raw"]) * scale
        key = shell_l2norm(values["k_raw"])
        core = gdn_core_forward(
            query,
            key,
            values["v"],
            values["g"],
            values["beta"],
        )
        gated = self.norm(core, values["z"])
        return self.out_proj(
            gated.reshape(batch, length, self.value_dim)
        )


class ToyBlock(nn.Module):
    def __init__(
        self,
        width: int,
        hidden: int,
        mixer: nn.Module,
        *,
        cos: torch.Tensor | None = None,
        sin: torch.Tensor | None = None,
    ):
        super().__init__()
        self.input_layernorm = OneCenteredRMSNorm(width)
        self.post_attention_layernorm = OneCenteredRMSNorm(width)
        self.mixer = mixer
        self.mlp = ToyMLP(width, hidden)
        self.cos = cos
        self.sin = sin

    @property
    def is_fa(self) -> bool:
        return isinstance(self.mixer, ToyFA)

    def mixer_residual(self, x: torch.Tensor) -> torch.Tensor:
        normalized = self.input_layernorm(x)
        if self.is_fa:
            mixed = self.mixer(normalized, self.cos, self.sin)
        else:
            mixed = self.mixer(normalized)
        return x + mixed

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hmid = self.mixer_residual(x)
        return hmid + self.mlp(self.post_attention_layernorm(hmid))


def autograd_pullback(
    function: Callable[[torch.Tensor], torch.Tensor],
    x: torch.Tensor,
    dy: torch.Tensor,
) -> torch.Tensor:
    with torch.enable_grad():
        leaf = x.detach().requires_grad_(True)
        output = function(leaf)
        return torch.autograd.grad(output, leaf, grad_outputs=dy)[0]


@torch.no_grad()
def build_toy_gdn_shell_cache(
    x: torch.Tensor,
    input_norm: OneCenteredRMSNorm,
    mixer: ToyGDNShell,
):
    normalized = input_norm(x)
    values = mixer.shell_primals(normalized)
    ratio = mixer.num_v_heads // mixer.num_k_heads
    scale = mixer.head_k_dim**-0.5
    q_normalized = shell_l2norm(values["q_raw"])
    k_normalized = shell_l2norm(values["k_raw"])
    core_output = gdn_core_forward(
        q_normalized * scale,
        k_normalized,
        values["v"],
        values["g"],
        values["beta"],
    )
    core_primals = build_core_primals(
        (q_normalized * scale)[0],
        k_normalized[0],
        values["v"][0],
        values["g"][0],
        values["beta"][0],
    )
    shell_cache = build_gdn_shell_primals(
        x,
        input_norm,
        mixer,
        core_output,
        raw_q=collapse_repeated_heads(values["q_raw"][0], ratio),
        raw_k=collapse_repeated_heads(values["k_raw"][0], ratio),
        raw_v=values["v"][0],
        raw_g=values["g"][0],
        raw_beta=values["beta"][0],
        valid_start=0,
        valid_end=x.shape[1],
    )
    return shell_cache, core_primals


@torch.no_grad()
def toy_gdn_residual_pullback(
    dy: torch.Tensor,
    shell_cache,
    core_primals: CorePrimals,
    mixer: ToyGDNShell,
) -> torch.Tensor:
    scale = mixer.head_k_dim**-0.5

    def core_pullback(
        grad_output: torch.Tensor,
        dtypes: tuple[torch.dtype, ...],
    ) -> tuple[torch.Tensor, ...]:
        values = gdn_core_pullback(core_primals, grad_output.float())
        dq, dk = (
            value.reshape(
                *value.shape[:2],
                mixer.num_k_heads,
                mixer.num_v_heads // mixer.num_k_heads,
                value.shape[-1],
            ).sum(dim=3)
            for value in values[:2]
        )
        values = (dq * scale, dk, *values[2:])
        return tuple(
            value.to(dtype)
            for value, dtype in zip(values, dtypes)
        )

    return gdn_shell_pullback(
        dy, shell_cache, mixer, core_pullback
    )


def component_tests() -> None:
    torch.manual_seed(7)
    batch, length, width, hidden = 3, 6, 8, 13
    x = torch.randn(1, length, width)
    dy = torch.randn(batch, length, width)
    x_batch = x.expand(batch, -1, -1).contiguous()

    norm = OneCenteredRMSNorm(width)
    rms_actual = rmsnorm_pullback(dy, build_rms_cache(x, norm))
    rms_expected = autograd_pullback(norm, x_batch, dy)
    rms_error = metrics(rms_actual, rms_expected)
    emit(
        "component",
        component="rmsnorm",
        expectation="rel_fro<=1e-6; equivalent formula may reassociate",
        metrics=rms_error,
    )
    if float(rms_error["rel_fro"]) > 1e-6:
        raise AssertionError(rms_error)

    mlp = ToyMLP(width, hidden)
    mlp_cache = build_mlp_primals(x, norm, mlp)
    mlp_actual = mlp_residual_pullback(dy, mlp_cache, mlp)
    mlp_expected = autograd_pullback(
        lambda value: value + mlp(norm(value)), x_batch, dy
    )
    mlp_error = metrics(mlp_actual, mlp_expected)
    emit(
        "component",
        component="mlp_residual",
        expectation="rel_fro<=1e-6; explicit VJP changes reduction grouping",
        metrics=mlp_error,
    )
    if float(mlp_error["rel_fro"]) > 1e-6:
        raise AssertionError(mlp_error)

    positions = torch.arange(length, dtype=torch.float32)
    angles = positions[:, None] * torch.tensor([0.13, 0.07, 0.13, 0.07])
    cos, sin = angles.cos(), angles.sin()
    fa = ToyFA(width)
    fa_cache = build_fa_cache(x, norm, fa, cos, sin)
    fa_actual = fa_residual_pullback(dy, fa_cache, fa)
    fa_expected = autograd_pullback(
        lambda value: value + fa(norm(value), cos, sin), x_batch, dy
    )
    fa_error = metrics(fa_actual, fa_expected)
    emit(
        "component",
        component="fa_residual",
        expectation="rel_fro<=1e-6; explicit softmax/RoPE VJP reassociates",
        metrics=fa_error,
    )
    if float(fa_error["rel_fro"]) > 1e-6:
        raise AssertionError(fa_error)

    core_shape = (length, 2, 3)
    q = torch.randn(*core_shape) * 0.15
    k = F.normalize(torch.randn(*core_shape), dim=-1)
    v = torch.randn(length, 2, 2) * 0.2
    g = -torch.rand(length, 2) * 0.15
    beta = torch.sigmoid(torch.randn(length, 2))
    core_dy = torch.randn(batch, length, 2, 2)
    core_actual = gdn_core_pullback(
        build_core_primals(q, k, v, g, beta), core_dy
    )
    with torch.enable_grad():
        leaves = tuple(
            value.expand(batch, *value.shape).contiguous().requires_grad_(True)
            for value in (q, k, v, g, beta)
        )
        core_output = gdn_core_forward(*leaves)
        core_expected = torch.autograd.grad(
            core_output, leaves, grad_outputs=core_dy
        )
    core_errors = {
        name: metrics(actual, expected)
        for name, actual, expected in zip(
            ("q", "k", "v", "g", "beta"),
            core_actual,
            core_expected,
        )
    }
    emit(
        "component",
        component="gdn_core",
        expectation="rel_fro<=1e-6; explicit reverse recurrence",
        metrics=core_errors,
    )
    if max(float(value["rel_fro"]) for value in core_errors.values()) > 1e-6:
        raise AssertionError(core_errors)

    gdn = ToyGDNShell(width)

    projection_x = torch.randn(batch, length, width)
    projection_dy = torch.randn(
        batch, length, gdn.conv_dim
    )
    projection_actual = (
        projection_dy.reshape(-1, gdn.conv_dim)
        @ gdn.in_proj_qkv.weight
    ).reshape_as(projection_x)
    projection_expected = autograd_pullback(
        gdn.in_proj_qkv, projection_x, projection_dy
    )
    projection_error = metrics(
        projection_actual, projection_expected
    )
    emit(
        "component",
        component="gdn_shell.in_projection",
        expectation=(
            "bitwise; linear input VJP is the identical dy @ weight GEMM"
        ),
        metrics=projection_error,
    )
    if not projection_error["equal"]:
        raise AssertionError(projection_error)

    conv_x = torch.randn(batch, gdn.conv_dim, length)
    with torch.no_grad():
        conv_output = gdn.conv1d(conv_x)
        conv_dy = torch.randn_like(conv_output)
        conv_actual = F.conv_transpose1d(
            conv_dy,
            gdn.conv1d.weight,
            bias=None,
            stride=gdn.conv1d.stride,
            padding=gdn.conv1d.padding,
            output_padding=0,
            groups=gdn.conv1d.groups,
            dilation=gdn.conv1d.dilation,
        )
    conv_expected = autograd_pullback(
        gdn.conv1d, conv_x, conv_dy
    )
    conv_error = metrics(conv_actual, conv_expected)
    emit(
        "component",
        component="gdn_shell.causal_conv_transpose",
        expectation=(
            "bitwise; Conv1d input backward is the same grouped "
            "conv_transpose1d"
        ),
        metrics=conv_error,
    )
    if not conv_error["equal"]:
        raise AssertionError(conv_error)

    l2_x = torch.randn(
        length, gdn.num_v_heads, gdn.head_k_dim
    )
    l2_dy = torch.randn(
        batch, length, gdn.num_v_heads, gdn.head_k_dim
    )
    l2_actual = l2_pullback(l2_dy, build_l2_cache(l2_x))
    l2_expected = autograd_pullback(
        shell_l2norm,
        l2_x.expand(batch, -1, -1, -1).contiguous(),
        l2_dy,
    )
    l2_error = metrics(l2_actual, l2_expected)
    emit(
        "component",
        component="gdn_shell.qk_l2norm",
        expectation=(
            "rel_fro<=1e-6; explicit norm VJP may reassociate reductions"
        ),
        metrics=l2_error,
    )
    if float(l2_error["rel_fro"]) > 1e-6:
        raise AssertionError(l2_error)

    gated_core = torch.randn(
        length, gdn.num_v_heads, gdn.head_v_dim
    )
    gated_z = torch.randn_like(gated_core)
    gated_dy = torch.randn(
        batch, length, gdn.num_v_heads, gdn.head_v_dim
    )
    gated_actual = gated_norm_pullback(
        gated_dy,
        build_gated_norm_cache(gated_core, gated_z, gdn.norm),
    )
    with torch.enable_grad():
        core_leaf = (
            gated_core.expand(batch, -1, -1, -1)
            .contiguous()
            .requires_grad_(True)
        )
        z_leaf = (
            gated_z.expand(batch, -1, -1, -1)
            .contiguous()
            .requires_grad_(True)
        )
        gated_expected = torch.autograd.grad(
            gdn.norm(core_leaf, z_leaf),
            (core_leaf, z_leaf),
            grad_outputs=gated_dy,
        )
    gated_errors = {
        name: metrics(actual, expected)
        for name, actual, expected in zip(
            ("core", "z"), gated_actual, gated_expected
        )
    }
    emit(
        "component",
        component="gdn_shell.gated_norm",
        expectation=(
            "rel_fro<=1e-6; SiLU is primitive-identical while the "
            "explicit RMS reduction may reassociate"
        ),
        metrics=gated_errors,
    )
    if max(
        float(value["rel_fro"]) for value in gated_errors.values()
    ) > 1e-6:
        raise AssertionError(gated_errors)

    gate_a = torch.randn(length, gdn.num_v_heads)
    gate_b = torch.randn_like(gate_a)
    gate_dg = torch.randn(
        batch, length, gdn.num_v_heads
    )
    gate_dbeta = torch.randn_like(gate_dg)
    g_input = gate_a + gdn.dt_bias
    g_scale = gdn.A_log.float().exp()
    beta = gate_b.sigmoid()
    gate_actual = (
        torch.ops.aten.softplus_backward(
            gate_dg * (-g_scale), g_input, 1.0, 20.0
        ),
        torch.ops.aten.sigmoid_backward(gate_dbeta, beta),
    )
    with torch.enable_grad():
        a_leaf = (
            gate_a.expand(batch, -1, -1)
            .contiguous()
            .requires_grad_(True)
        )
        b_leaf = (
            gate_b.expand(batch, -1, -1)
            .contiguous()
            .requires_grad_(True)
        )
        gate_expected = torch.autograd.grad(
            (
                -g_scale * F.softplus(a_leaf + gdn.dt_bias),
                b_leaf.sigmoid(),
            ),
            (a_leaf, b_leaf),
            grad_outputs=(gate_dg, gate_dbeta),
        )
    gate_errors = {
        name: metrics(actual, expected)
        for name, actual, expected in zip(
            ("decay_a", "write_b"),
            gate_actual,
            gate_expected,
        )
    }
    emit(
        "component",
        component="gdn_shell.gates",
        expectation=(
            "bitwise; softplus_backward and sigmoid_backward are the "
            "same elementwise ATen primitives"
        ),
        metrics=gate_errors,
    )
    if not all(value["equal"] for value in gate_errors.values()):
        raise AssertionError(gate_errors)

    shell_cache, shell_core = build_toy_gdn_shell_cache(x, norm, gdn)
    shell_actual = toy_gdn_residual_pullback(
        dy, shell_cache, shell_core, gdn
    )
    shell_expected = autograd_pullback(
        lambda value: value + gdn(norm(value)), x_batch, dy
    )
    shell_error = metrics(shell_actual, shell_expected)
    emit(
        "component",
        component="gdn_shell_analytic",
        expectation=(
            "rel_fro<=1e-6; full shell composes bitwise linear/conv/gate "
            "pieces with reassociated norm and recurrence VJPs"
        ),
        metrics=shell_error,
    )
    if float(shell_error["rel_fro"]) > 1e-6:
        raise AssertionError(shell_error)

    bridge_a = autograd_pullback(
        lambda value: value + gdn(norm(value)), x_batch, dy
    )
    bridge_b = autograd_pullback(
        lambda value: value + gdn(norm(value)), x_batch, dy
    )
    bridge_error = metrics(bridge_a, bridge_b)
    emit(
        "component",
        component="gdn_shell_autograd_bridge",
        expectation="bitwise; identical fp32 graph and operation order",
        metrics=bridge_error,
    )
    if not bridge_error["equal"]:
        raise AssertionError(bridge_error)


def tiny_chain_test() -> None:
    torch.manual_seed(29)
    batch, length, width, hidden = 3, 6, 8, 11
    positions = torch.arange(length, dtype=torch.float32)
    angles = positions[:, None] * torch.tensor([0.11, 0.05, 0.11, 0.05])
    cos, sin = angles.cos(), angles.sin()
    blocks = nn.ModuleList(
        [
            ToyBlock(width, hidden, ToyGDNShell(width)),
            ToyBlock(width, hidden, ToyFA(width), cos=cos, sin=sin),
            ToyBlock(width, hidden, ToyGDNShell(width)),
        ]
    )
    base = torch.randn(1, length, width)
    replicated = base.expand(batch, -1, -1).contiguous().requires_grad_(True)
    activations = [base]
    hmids = []
    with torch.no_grad():
        value = base
        for block in blocks:
            hmid = block.mixer_residual(value)
            value = hmid + block.mlp(block.post_attention_layernorm(hmid))
            hmids.append(hmid)
            activations.append(value)

    target = replicated
    for block in blocks:
        target = block(target)
    cotangent = torch.randn_like(target)
    expected = torch.autograd.grad(
        target, replicated, grad_outputs=cotangent
    )[0]

    mlp_caches = [
        build_mlp_primals(hmids[index], block.post_attention_layernorm, block.mlp)
        for index, block in enumerate(blocks)
    ]
    fa_cache = build_fa_cache(
        activations[1],
        blocks[1].input_layernorm,
        blocks[1].mixer,
        cos,
        sin,
    )
    gdn_caches = {
        index: build_toy_gdn_shell_cache(
            activations[index],
            block.input_layernorm,
            block.mixer,
        )
        for index, block in enumerate(blocks)
        if not block.is_fa
    }
    adjoint = cotangent
    for index in range(len(blocks) - 1, -1, -1):
        block = blocks[index]
        adjoint = mlp_residual_pullback(
            adjoint, mlp_caches[index], block.mlp
        )
        if block.is_fa:
            adjoint = fa_residual_pullback(adjoint, fa_cache, block.mixer)
        else:
            shell_cache, core_primals = gdn_caches[index]
            adjoint = toy_gdn_residual_pullback(
                adjoint,
                shell_cache,
                core_primals,
                block.mixer,
            )

    error = metrics(adjoint, expected)
    emit(
        "tiny_chain",
        blocks=3,
        gdn_blocks=2,
        fa_blocks=1,
        mlps=3,
        gdn_shell_mode="analytic",
        expectation="rel_fro<=1e-6",
        metrics=error,
    )
    if float(error["rel_fro"]) > 1e-6:
        raise AssertionError(error)


def final_norm_test() -> None:
    torch.manual_seed(101)
    batch, length, width = 3, 5, 8
    norm = OneCenteredRMSNorm(width)
    x = torch.randn(1, length, width)
    dy = torch.randn(batch, length, width)
    actual = rmsnorm_pullback(dy, build_rms_cache(x, norm))
    expected = autograd_pullback(
        norm, x.expand(batch, -1, -1).contiguous(), dy
    )
    error = metrics(actual, expected)
    emit(
        "component",
        component="final_norm",
        expectation="rel_fro<=1e-6; same closed-form RMSNorm VJP",
        metrics=error,
    )
    if float(error["rel_fro"]) > 1e-6:
        raise AssertionError(error)


def bandwidth_floor_rewrite_tests() -> None:
    """Compare every A2c low-traffic chain with its previous fp32 form."""
    torch.manual_seed(211)
    c, positions, heads, width = 3, 7, 2, 4

    x = torch.randn(positions, heads, width)
    dy = torch.randn(c, positions, heads, width)
    inv = torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + 1e-6)
    old_l2 = dy * inv + (
        (-0.5 * (dy * x).sum(dim=-1, keepdim=True)) * inv.pow(3) * 2
    ) * x
    new_l2 = l2_vjp_from_normalized(dy, x * inv, inv)
    error = metrics(new_l2, old_l2)
    emit("rewrite", chain="qk_l2norm_vjp", tolerance=1e-6, metrics=error)
    if float(error["rel_fro"]) > 1e-6:
        raise AssertionError(error)

    kx = torch.randn_like(x)
    kdy = torch.randn_like(dy)
    kinv = torch.rsqrt((kx * kx).sum(dim=-1, keepdim=True) + 1e-6)
    pair_actual = l2_vjp_pair_from_normalized(
        dy, kdy, x * inv, kx * kinv, inv, kinv
    )
    pair_expected = (
        l2_vjp_from_normalized(dy, x * inv, inv),
        l2_vjp_from_normalized(kdy, kx * kinv, kinv),
    )
    pair_errors = {
        name: metrics(actual, expected)
        for name, actual, expected in zip(
            ("q", "k"), pair_actual, pair_expected
        )
    }
    emit("closure", chain="qk_l2norm_vjp", metrics=pair_errors)
    if not all(bool(value["equal"]) for value in pair_errors.values()):
        raise AssertionError(pair_errors)

    channels, length, kernel, active_start, active_end = 5, 11, 4, 2, 9
    weight = torch.randn(channels, 1, kernel)
    dy_active = torch.randn(c, channels, active_end - active_start)
    dy_full = torch.zeros(c, channels, length + kernel - 1)
    dy_full[:, :, active_start:active_end] = dy_active
    old_conv = F.conv_transpose1d(
        dy_full, weight, groups=channels, padding=kernel - 1
    )[:, :, active_start:active_end]
    new_conv = causal_depthwise_conv1d_vjp_active(
        dy_active,
        weight,
        active_start=active_start,
        active_end=active_end,
        input_length=length,
        padding=kernel - 1,
    )
    error = metrics(new_conv, old_conv)
    emit("rewrite", chain="conv_transpose", tolerance=1e-6, metrics=error)
    if float(error["rel_fro"]) > 1e-6:
        raise AssertionError(error)

    conv_primal = torch.randn_like(dy_active)
    d_mixed = torch.randn_like(dy_active)
    fused_conv = silu_causal_depthwise_conv1d_vjp_active(
        d_mixed,
        conv_primal,
        weight,
        active_start=active_start,
        active_end=active_end,
        input_length=length,
        padding=kernel - 1,
    )
    eager_conv = causal_depthwise_conv1d_vjp_active(
        torch.ops.aten.silu_backward(d_mixed, conv_primal),
        weight,
        active_start=active_start,
        active_end=active_end,
        input_length=length,
        padding=kernel - 1,
    )
    error = metrics(fused_conv, eager_conv)
    emit("closure", chain="conv_transpose_shift_add", metrics=error)
    if not error["equal"]:
        raise AssertionError(error)

    fused_conv_cp = silu_causal_depthwise_conv1d_vjp_active_cp(
        d_mixed.transpose(1, 2).contiguous(),
        conv_primal.transpose(1, 2).contiguous(),
        weight,
        padding=kernel - 1,
    )
    cp_error = metrics(
        fused_conv_cp, eager_conv.transpose(1, 2)
    )
    emit(
        "closure",
        chain="conv_transpose_shift_add_cp_contiguous",
        layout="[C,P,channels]",
        output_contiguous=fused_conv_cp.is_contiguous(),
        metrics=cp_error,
    )
    if not cp_error["equal"] or not fused_conv_cp.is_contiguous():
        raise AssertionError(cp_error)

    # Architecture-shaped active window: the production shift-add executes
    # target-position tiles and must read the causal-convolution source halo
    # across every internal seam. The reference is one untiled
    # conv_transpose1d over all positions.
    matrix_length = 128
    matrix_active_start = 16
    matrix_active_end = 127
    matrix_positions = matrix_active_end - matrix_active_start
    matrix_d_mixed = torch.randn(c, channels, matrix_positions)
    matrix_conv_primal = torch.randn_like(matrix_d_mixed)
    matrix_d_conv = torch.ops.aten.silu_backward(
        matrix_d_mixed, matrix_conv_primal
    )
    matrix_d_conv_full = torch.zeros(
        c, channels, matrix_length + kernel - 1
    )
    matrix_d_conv_full[
        :, :, matrix_active_start:matrix_active_end
    ] = matrix_d_conv
    matrix_reference = F.conv_transpose1d(
        matrix_d_conv_full,
        weight,
        groups=channels,
        padding=kernel - 1,
    )[:, :, matrix_active_start:matrix_active_end]
    tile_metrics = {}
    for position_tile in (16, 37, 56, 111):
        tiled = silu_causal_depthwise_conv1d_vjp_active(
            matrix_d_mixed,
            matrix_conv_primal,
            weight,
            active_start=matrix_active_start,
            active_end=matrix_active_end,
            input_length=matrix_length,
            padding=kernel - 1,
            position_tile=position_tile,
        )
        tile_metrics[position_tile] = metrics(tiled, matrix_reference)
    emit(
        "equivalence_matrix",
        chain="conv_transpose_shift_add",
        tiled="production-causal-halo-shift-add",
        reference="untiled-conv_transpose1d-whole-positions",
        position_tiles=[16, 37, 56, 111],
        expectation="bitwise-or-rel_fro<=1e-6",
        metrics=tile_metrics,
    )
    if max(
        float(value["rel_fro"]) for value in tile_metrics.values()
    ) > 1e-6:
        raise AssertionError(tile_metrics)

    norm = ToyGatedRMSNorm(width)
    core = torch.randn(positions, heads, width)
    z = torch.randn_like(core)
    cache = build_gated_norm_cache(core, z, norm)
    d_product = dy.float()
    d_weighted = (d_product * cache.silu_z).to(cache.weighted.dtype)
    d_normalized = (d_weighted * cache.weight).float()
    old_core = (
        d_normalized * cache.inv_rms
        + (
            -0.5
            * (d_normalized * cache.core_float).sum(dim=-1, keepdim=True)
            * cache.inv_rms.pow(3)
            / width
            * 2
        )
        * cache.core_float
    ).to(cache.core_dtype)
    old_z = torch.ops.aten.silu_backward(
        d_product * cache.weighted.float(), cache.z_float
    ).to(cache.z_dtype)
    new_core, new_z = gated_rmsnorm_vjp(
        dy,
        normalized=cache.normalized,
        inv_rms=cache.inv_rms,
        weighted=cache.weighted,
        z_float=cache.z_float,
        silu_z=cache.silu_z,
        weight=cache.weight,
        core_dtype=cache.core_dtype,
        z_dtype=cache.z_dtype,
    )
    errors = {"core": metrics(new_core, old_core), "z": metrics(new_z, old_z)}
    emit("rewrite", chain="gated_norm_vjp", tolerance=1e-6, metrics=errors)
    if max(float(value["rel_fro"]) for value in errors.values()) > 1e-6:
        raise AssertionError(errors)
    emit("closure", chain="gated_norm_vjp", metrics=errors)

    head_norm = HeadRMSNorm(width)
    pre = torch.randn(positions, heads, width)
    rope_dy = torch.randn(c, positions, heads, width)
    angles = torch.randn(positions, width)
    cos, sin = angles.cos(), angles.sin()
    old_rope = head_rmsnorm_vjp(
        inverse_rope_vjp(rope_dy, cos, sin), pre, head_norm
    )
    new_rope = inverse_rope_head_rms_vjp(
        rope_dy,
        cos,
        sin,
        build_head_rms_vjp_cache(pre, head_norm),
    )
    error = metrics(new_rope, old_rope)
    emit("rewrite", chain="fa_gate_norm_rope", tolerance=1e-6, metrics=error)
    if float(error["rel_fro"]) > 1e-6:
        raise AssertionError(error)

    head_cache = build_head_rms_vjp_cache(pre, head_norm)
    rope_pair = fa_inverse_rope_pair(
        rope_dy,
        rope_dy,
        cos,
        sin,
        head_cache.normalized,
        head_cache.inv_rms,
        head_cache.weight,
        head_cache.normalized,
        head_cache.inv_rms,
        head_cache.weight,
    )
    rope_pair_errors = {
        "q": metrics(rope_pair[0], new_rope),
        "k": metrics(rope_pair[1], new_rope),
    }
    emit("closure", chain="fa_rope_norm", metrics=rope_pair_errors)
    if not all(bool(value["equal"]) for value in rope_pair_errors.values()):
        raise AssertionError(rope_pair_errors)

    sigmoid_gate = torch.sigmoid(torch.randn(positions, heads, width))
    gate_core = torch.randn(positions, heads, width)
    d_gated = torch.randn(c, positions, heads, width)
    derivative = sigmoid_gate * (1.0 - sigmoid_gate)
    gate_actual = fa_gate_vjp(
        d_gated, sigmoid_gate, gate_core, derivative
    )
    gate_expected = (
        d_gated.float() * sigmoid_gate.unsqueeze(0),
        (
            d_gated.float()
            * gate_core.unsqueeze(0)
            * derivative.unsqueeze(0)
        ).to(d_gated.dtype),
    )
    gate_errors = {
        name: metrics(actual, expected)
        for name, actual, expected in zip(
            ("core", "gate"), gate_actual, gate_expected
        )
    }
    emit("closure", chain="fa_gate", metrics=gate_errors)
    if not all(bool(value["equal"]) for value in gate_errors.values()):
        raise AssertionError(gate_errors)

    input_width = heads * width
    input_dy = torch.randn(c, positions, input_width)
    input_x = torch.randn(positions, input_width)
    input_inv = torch.rand(positions, 1)
    input_weight = torch.randn(input_width)
    input_u = input_dy.float() * input_weight
    input_d_inv = (input_u * input_x).sum(dim=-1, keepdim=True)
    input_reference = (
        input_u * input_inv
        + (
            (-0.5 * input_d_inv)
            * input_inv.pow(3)
            / input_width
            * 2
        )
        * input_x
    ).to(input_dy.dtype)
    input_actual = fa_input_rms_vjp(
        input_dy, input_x, input_inv, input_weight
    )
    input_error = metrics(input_actual, input_reference)
    emit(
        "closure",
        chain="fa_input_norm",
        layout="[C*P,width]-contiguous",
        expectation="bitwise-or-rel_fro<=1e-6",
        metrics=input_error,
    )
    if float(input_error["rel_fro"]) > 1e-6:
        raise AssertionError(input_error)

    key_width, value_width, key_heads, heads_ratio = 3, 5, 2, 3
    repeated_heads = key_heads * heads_ratio
    do = torch.randn(c, positions, repeated_heads, value_width)
    delta = torch.randn(positions, repeated_heads, value_width)
    W = torch.randn(repeated_heads, positions, positions, key_width)
    hdecay = torch.randn(
        positions, repeated_heads, key_width, value_width
    )
    scaled = torch.randn(c, positions, repeated_heads, value_width)
    temporal = torch.einsum("cjhv,thv->ctjh", do, delta)
    old_dk = torch.einsum("htjk,ctjh->cthk", W, temporal) - torch.einsum(
        "thkv,cthv->cthk", hdecay, scaled
    )
    old_dk_folded = old_dk.reshape(
        c, positions, key_heads, heads_ratio, key_width
    ).sum(dim=3)
    new_dk = green_dk_terms_bmm(
        do,
        hdecay,
        scaled,
        pack_green_dk(W, delta, heads_ratio, hdecay),
    )
    error = metrics(new_dk, old_dk_folded)
    emit("rewrite", chain="green_dk_terms", tolerance=1e-6, metrics=error)
    if float(error["rel_fro"]) > 1e-6:
        raise AssertionError(error)

    h = torch.randn(
        positions, repeated_heads, key_width, value_width
    )
    old_dq = torch.einsum("thkv,cthv->cthk", h, do)
    old_dq_folded = old_dq.reshape(
        c, positions, key_heads, heads_ratio, key_width
    ).sum(dim=3)
    new_dq = green_dq_folded(h, do, heads_ratio)
    folded_errors = {
        "dq": metrics(new_dq, old_dq_folded),
        "dk": metrics(new_dk, old_dk_folded),
    }
    emit(
        "rewrite",
        chain="green_folded_head_contractions",
        convention="16-head-direct-vs-48-head-then-sum",
        tolerance=1e-6,
        metrics=folded_errors,
    )
    if max(
        float(value["rel_fro"]) for value in folded_errors.values()
    ) > 1e-6:
        raise AssertionError(folded_errors)

    # Production packs h/hdecay together and invokes this whole apply once
    # for the full seed slab. Compare every emitted cotangent with the
    # previous decomposed equations.
    Z = torch.randn(repeated_heads, positions, positions)
    U = torch.randn(
        repeated_heads, positions, positions, value_width
    )
    beta = torch.randn(positions, repeated_heads)
    residual = torch.randn(positions, repeated_heads, value_width)
    g = torch.randn(positions, repeated_heads)
    delta_bar = torch.einsum("htj,cjhv->cthv", Z, do)
    scaled_reference = delta_bar * beta[None, :, :, None]
    db_reference = torch.sum(
        delta_bar * residual[None], dim=-1
    )
    dg_reference = g.exp()[None] * torch.einsum(
        "cjhv,htjv->cth", do, U
    )
    dk_single_unfolded = torch.einsum(
        "htjk,ctjh->cthk", W, temporal
    ) - torch.einsum(
        "thkv,cthv->cthk", hdecay, scaled_reference
    )
    dk_single_reference = dk_single_unfolded.reshape(
        c, positions, key_heads, heads_ratio, key_width
    ).sum(dim=3)
    packed_single = pack_green_dk(
        W, delta, heads_ratio, hdecay, h
    )
    single_values = green_pullback_single_pass(
        do, Z, U, beta, residual, g.exp(), packed_single
    )
    single_references = (
        old_dq_folded,
        dk_single_reference,
        scaled_reference,
        dg_reference,
        db_reference,
    )
    single_errors = {
        name: metrics(actual, expected)
        for name, actual, expected in zip(
            ("dq", "dk", "dv", "dg", "db"),
            single_values,
            single_references,
        )
    }
    emit(
        "rewrite",
        chain="green_single_pass_apply",
        reference="decomposed-green-apply",
        expectation="bitwise-or-rel_fro<=1e-6",
        metrics=single_errors,
    )
    if max(
        float(value["rel_fro"]) for value in single_errors.values()
    ) > 1e-6:
        raise AssertionError(single_errors)

    # GREEN_APPLY=tf32x3 emulates each tensor-core product on CPU by applying
    # the same explicit TF32 high/residual split and accumulating the three
    # rounded products in fp32. GPU probes validate the execution-unit claim;
    # this fixture validates the compensated algebra against legacy.
    fp16_left = torch.randn(3, 17, 29)
    fp16_right = torch.randn(3, 29, 13)
    left_fp32_split = green_split_tf32(fp16_left)
    right_fp32_split = green_split_tf32(fp16_right)
    fp32_low_compensation = green_tf32x3_bmm_split(
        left_fp32_split, right_fp32_split
    )
    fp16_low_compensation = green_tf32x3_bmm_split(
        (left_fp32_split[0], left_fp32_split[1].half().float()),
        (right_fp32_split[0], right_fp32_split[1].half().float()),
    )
    fp16_low_error = metrics(
        fp16_low_compensation, fp32_low_compensation
    )
    emit(
        "rewrite",
        chain="green_tf32x3_fp16_low_compensation",
        reference="tf32-rounded-fp32-low",
        storage="pinned-cpu-fp16-low-upcast-to-fp32-at-use",
        expectation="rel_fro<=2e-7",
        metrics=fp16_low_error,
    )
    if float(fp16_low_error["rel_fro"]) > 2e-7:
        raise AssertionError(fp16_low_error)

    tf32x3_primals = SimpleNamespace(
        beta=beta.clone(),
        residual=residual.clone(),
        delta=delta.clone(),
        hdecay=hdecay.clone(),
        h=h.clone(),
        g=g.clone(),
    )
    tf32x3_cache = build_green_tf32x3_cache(
        W.clone(), Z.clone(), U.clone(), tf32x3_primals, heads_ratio
    )
    tf32x3_values = green_pullback_tf32x3_with_substages(
        tf32x3_primals,
        do,
        SimpleNamespace(tf32x3=tf32x3_cache),
    )
    tf32x3_errors = {
        name: metrics(actual, expected)
        for name, actual, expected in zip(
            ("dq", "dk", "dv", "dg", "db"),
            tf32x3_values,
            single_values,
        )
    }
    emit(
        "rewrite",
        chain="green_tf32x3_apply",
        reference="GREEN_APPLY=legacy",
        cpu_emulation="explicit-tf32-hi-lo-three-product-fp32-accumulation",
        expectation="rel_fro<=1e-6",
        metrics=tf32x3_errors,
    )
    if max(
        float(value["rel_fro"]) for value in tf32x3_errors.values()
    ) > 1e-6:
        raise AssertionError(tf32x3_errors)

    empty = torch.empty(0)
    guarded_cache = GreenApplyCache(
        w=None,
        z=empty,
        u=empty,
        g_exp=empty,
        dk=None,
        streamed=None,
        tf32x3=tf32x3_cache,
        heads_ratio=heads_ratio,
    )
    guarded_runtime = GDNCoreRuntime(
        block=0,
        output=empty,
        primals=tf32x3_primals,
        green_cache=guarded_cache,
        scale=1.0,
        green_pullback=green_pullback_tf32x3_with_substages,
    )
    guarded_values = analytic_green_core_pullback(
        guarded_runtime,
        do,
        (torch.float32,) * 5,
        record_timing=False,
    )
    guarded_errors = {
        name: metrics(actual, expected)
        for name, actual, expected in zip(
            ("dq", "dk", "dv", "dg", "db"),
            guarded_values,
            tf32x3_values,
        )
    }
    if (
        not guarded_runtime.tf32x3_probe_done
        or guarded_runtime.tf32x3_fallback
        or not all(bool(value["equal"]) for value in guarded_errors.values())
    ):
        raise AssertionError(
            {
                "probe_done": guarded_runtime.tf32x3_probe_done,
                "fallback": guarded_runtime.tf32x3_fallback,
                "metrics": guarded_errors,
            }
        )

    # GREEN_APPLY=streamed must preserve the legacy packed apply while every
    # cache/operator and true dependency is bounded by the position chunk.
    stream_chunk = 2
    streamed_operator = pack_green_streamed(
        W,
        Z,
        U,
        delta,
        h,
        hdecay,
        beta,
        residual,
        g.exp(),
        heads_ratio,
        stream_chunk,
    )
    streamed_values = green_pullback_streamed(do, streamed_operator)
    streamed_errors = {
        name: metrics(actual, expected)
        for name, actual, expected in zip(
            ("dq", "dk", "dv", "dg", "db"),
            streamed_values,
            single_values,
        )
    }
    chunk_shapes_bounded = all(
        chunk.stop - chunk.start <= stream_chunk
        and chunk.w_thgjk.shape[0] <= stream_chunk
        and chunk.z_thgj.shape[0] <= stream_chunk
        and chunk.q_local_thkgv.shape[0] <= stream_chunk
        and chunk.dk_local_thkgv.shape[0] <= stream_chunk
        and chunk.dg_thgjv.shape[0] <= stream_chunk
        for chunk in streamed_operator.chunks
    )
    emit(
        "rewrite",
        chain="green_streamed_apply",
        reference="GREEN_APPLY=legacy",
        chunk_positions=stream_chunk,
        chunk_shapes_bounded=chunk_shapes_bounded,
        expectation="bitwise-or-rel_fro<=1e-6",
        metrics=streamed_errors,
    )
    if (
        not chunk_shapes_bounded
        or max(
            float(value["rel_fro"])
            for value in streamed_errors.values()
        )
        > 1e-6
    ):
        raise AssertionError(streamed_errors)

    tiled_values = [
        green_pullback_single_pass(
            do[seed0:seed1],
            Z,
            U,
            beta,
            residual,
            g.exp(),
            packed_single,
        )
        for seed0, seed1 in ((0, 1), (1, c))
    ]
    tiled_concat = tuple(
        torch.cat([values[index] for values in tiled_values], dim=0)
        for index in range(len(single_values))
    )
    slab_errors = {
        name: metrics(actual, expected)
        for name, actual, expected in zip(
            ("dq", "dk", "dv", "dg", "db"),
            single_values,
            tiled_concat,
        )
    }
    emit(
        "closure",
        chain="green_seed_slab_apply",
        reference="concatenated-work-seed-tiles",
        expectation="bitwise-or-rel_fro<=1e-6",
        metrics=slab_errors,
    )
    if max(
        float(value["rel_fro"]) for value in slab_errors.values()
    ) > 1e-6:
        raise AssertionError(slab_errors)

    # This is the exact Green output-pullback seam used by the shell: direct
    # folded emission must equal producing the physical repeated-head
    # cotangents and summing each tied group before the L2Norm pullback.
    folded_emission = (new_dq, new_dk)
    unfolded_then_summed = (old_dq_folded, old_dk_folded)
    pullback_errors = {
        name: metrics(actual, expected)
        for name, actual, expected in zip(
            ("dq", "dk"), folded_emission, unfolded_then_summed
        )
    }
    emit(
        "component",
        component="green_output_pullback_folded_emission",
        convention="16-head-emission-vs-48-head-then-sum",
        expectation="bitwise-or-rel_fro<=1e-6",
        metrics=pullback_errors,
    )
    if max(
        float(value["rel_fro"]) for value in pullback_errors.values()
    ) > 1e-6:
        raise AssertionError(pullback_errors)


def main() -> None:
    if torch.cuda.is_available():
        emit("environment", warning="self-test intentionally runs on CPU")
    torch.set_num_threads(1)
    component_tests()
    bandwidth_floor_rewrite_tests()
    tiny_chain_test()
    final_norm_test()
    emit("selftest", passed=True, device="cpu", torch=torch.__version__)


if __name__ == "__main__":
    main()
