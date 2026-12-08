from __future__ import annotations

import os
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from typing import Any, Callable, Tuple

import torch
import torch.nn.functional as F

from bandwidth_floor import (
    gated_rmsnorm_vjp,
    l2_vjp_pair_from_normalized,
    l2_vjp_from_normalized,
    silu_causal_depthwise_conv1d_vjp_active_cp,
)
from substage_timers import substage_timer


NVTX_ENABLED = os.environ.get("NVTX", "0") == "1"
BANDWIDTH_FLOOR_REWRITES = (
    os.environ.get("SWEEP_BANDWIDTH_FLOOR", "1") == "1"
)


def nvtx_range(name: str):
    """Return an NVTX context only for explicitly profiled runs."""
    if not NVTX_ENABLED or not torch.cuda.is_available():
        return nullcontext()

    @contextmanager
    def active_range():
        torch.cuda.nvtx.range_push(name)
        try:
            yield
        finally:
            torch.cuda.nvtx.range_pop()

    return active_range()


@dataclass
class InputRMSCache:
    x_float: torch.Tensor
    inv_rms: torch.Tensor
    weight: torch.Tensor
    dtype: torch.dtype


@torch.no_grad()
def build_input_rms_cache(x: torch.Tensor, norm: Any) -> InputRMSCache:
    """Cache the one-centered Qwen residual RMSNorm."""
    x_float = x.float()
    return InputRMSCache(
        x_float=x_float,
        inv_rms=torch.rsqrt(
            x_float.square().mean(dim=-1, keepdim=True) + norm.eps
        ),
        weight=1.0 + norm.weight.float(),
        dtype=x.dtype,
    )


@torch.no_grad()
def input_rms_pullback(
    dy: torch.Tensor, cache: InputRMSCache
) -> torch.Tensor:
    d_normalized = dy.float() * cache.weight
    direct = d_normalized * cache.inv_rms
    d_inv_rms = (d_normalized * cache.x_float).sum(
        dim=-1, keepdim=True
    )
    d_variance = (-0.5 * d_inv_rms) * cache.inv_rms.pow(3)
    d_square = d_variance.expand(
        *d_variance.shape[:-1], cache.x_float.shape[-1]
    ) / cache.x_float.shape[-1]
    return (
        direct + (d_square * 2) * cache.x_float
    ).to(cache.dtype)


@dataclass
class L2Cache:
    x: torch.Tensor
    inv_norm: torch.Tensor
    normalized: torch.Tensor


@torch.no_grad()
def build_l2_cache(x: torch.Tensor) -> L2Cache:
    x_float = x.float()
    inv_norm = torch.rsqrt(
        (x_float * x_float).sum(dim=-1, keepdim=True) + 1e-6
    )
    return L2Cache(
        x=x,
        inv_norm=inv_norm,
        normalized=x_float * inv_norm,
    )


@torch.no_grad()
def l2_pullback(dy: torch.Tensor, cache: L2Cache) -> torch.Tensor:
    """VJP of x * rsqrt(sum(x*x) + 1e-6)."""
    if BANDWIDTH_FLOOR_REWRITES:
        return l2_vjp_from_normalized(
            dy, cache.normalized, cache.inv_norm
        )
    direct = dy * cache.inv_norm
    d_inv_norm = (dy * cache.x).sum(dim=-1, keepdim=True)
    d_sum = (-0.5 * d_inv_norm) * cache.inv_norm.pow(3)
    d_square = d_sum.expand(
        *d_sum.shape[:-1], cache.x.shape[-1]
    )
    return direct + (d_square * 2) * cache.x


@torch.no_grad()
def collapse_repeated_heads(
    x: torch.Tensor, heads_ratio: int
) -> torch.Tensor:
    """Select the unique source head behind each adjacent repeated group."""
    if heads_ratio <= 0 or x.shape[-2] % heads_ratio:
        raise ValueError((x.shape, heads_ratio))
    if heads_ratio == 1:
        return x
    return x.reshape(
        *x.shape[:-2], x.shape[-2] // heads_ratio, heads_ratio, x.shape[-1]
    )[..., 0, :].contiguous()


def _norm_epsilon(norm: Any) -> float:
    if hasattr(norm, "variance_epsilon"):
        return float(norm.variance_epsilon)
    if hasattr(norm, "eps"):
        return float(norm.eps)
    raise AttributeError(f"{type(norm).__name__} has no RMS epsilon")


@dataclass
class GatedNormCache:
    core_float: torch.Tensor
    normalized: torch.Tensor
    inv_rms: torch.Tensor
    weighted: torch.Tensor
    z_float: torch.Tensor
    silu_z: torch.Tensor
    weight: torch.Tensor
    core_dtype: torch.dtype
    z_dtype: torch.dtype


@torch.no_grad()
def build_gated_norm_cache(
    core: torch.Tensor,
    z: torch.Tensor,
    norm: Any,
) -> GatedNormCache:
    """Cache Qwen3.5/3.6 gated RMSNorm in literal forward order."""
    core_float = core.float()
    inv_rms = torch.rsqrt(
        core_float.square().mean(dim=-1, keepdim=True)
        + _norm_epsilon(norm)
    )
    normalized_cast = (core_float * inv_rms).to(core.dtype)
    weighted = norm.weight * normalized_cast
    z_float = z.float()
    return GatedNormCache(
        core_float=core_float,
        normalized=core_float * inv_rms,
        inv_rms=inv_rms,
        weighted=weighted,
        z_float=z_float,
        silu_z=F.silu(z_float),
        weight=norm.weight,
        core_dtype=core.dtype,
        z_dtype=z.dtype,
    )


@torch.no_grad()
def gated_norm_pullback(
    dy: torch.Tensor, cache: GatedNormCache
) -> tuple[torch.Tensor, torch.Tensor]:
    if BANDWIDTH_FLOOR_REWRITES:
        return gated_rmsnorm_vjp(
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
    d_product = dy.float()
    d_weighted = (d_product * cache.silu_z).to(cache.weighted.dtype)
    d_silu_z = d_product * cache.weighted.float()
    dz = torch.ops.aten.silu_backward(
        d_silu_z, cache.z_float
    ).to(cache.z_dtype)

    d_normalized = (d_weighted * cache.weight).float()
    direct = d_normalized * cache.inv_rms
    d_inv_rms = (d_normalized * cache.core_float).sum(
        dim=-1, keepdim=True
    )
    d_variance = (-0.5 * d_inv_rms) * cache.inv_rms.pow(3)
    d_square = d_variance.expand(
        *d_variance.shape[:-1], cache.core_float.shape[-1]
    ) / cache.core_float.shape[-1]
    dcore = (
        direct + (d_square * 2) * cache.core_float
    ).to(cache.core_dtype)
    return dcore, dz


@dataclass
class GDNShellPrimals:
    input_rms: InputRMSCache
    conv_active: torch.Tensor
    conv_active_cp: torch.Tensor
    conv_full_length: int
    q_l2: L2Cache
    k_l2: L2Cache
    core_dtypes: tuple[torch.dtype, ...]
    g_input: torch.Tensor
    g_scale: torch.Tensor
    beta: torch.Tensor
    a_dtype: torch.dtype
    gated_norm: GatedNormCache
    heads_ratio: int
    valid_start: int
    valid_end: int
    seq_len: int
    hidden_size: int
    key_dim: int
    value_dim: int
    head_k_dim: int
    head_v_dim: int


@torch.no_grad()
def build_gdn_shell_primals(
    x: torch.Tensor,
    input_norm: Any,
    mixer: Any,
    core_output: torch.Tensor,
    *,
    raw_q: torch.Tensor,
    raw_k: torch.Tensor,
    raw_v: torch.Tensor,
    raw_g: torch.Tensor,
    raw_beta: torch.Tensor,
    valid_start: int,
    valid_end: int,
) -> GDNShellPrimals:
    """Build the graph-free shell cache around an already-cached GDN core."""
    if x.ndim != 3 or x.shape[0] != 1:
        raise ValueError(f"analytic GDN shell requires B1, got {x.shape}")
    seq_len, hidden_size = x.shape[1:]
    if not 0 <= valid_start < valid_end <= seq_len:
        raise ValueError((valid_start, valid_end, seq_len))

    normalized = input_norm(x)
    projected_qkv = F.linear(
        normalized,
        mixer.in_proj_qkv.weight,
        mixer.in_proj_qkv.bias,
    )
    conv_input = projected_qkv.transpose(1, 2)
    conv_full = mixer.conv1d(conv_input)
    conv_active = conv_full[:, :, :seq_len]

    z = F.linear(
        normalized, mixer.in_proj_z.weight, mixer.in_proj_z.bias
    ).reshape(1, seq_len, mixer.num_v_heads, mixer.head_v_dim)
    a = F.linear(
        normalized, mixer.in_proj_a.weight, mixer.in_proj_a.bias
    )

    # q/k enter the recurrence repeated to value-head width, but the shell
    # cache uses the unique projection-head convention.  The Green VJP folds
    # the adjacent repeat axis into its output contractions before this seam.
    expected_q_shape = (
        seq_len,
        mixer.num_k_heads,
        mixer.head_k_dim,
    )
    expected_v_shape = (
        seq_len,
        mixer.num_v_heads,
        mixer.head_v_dim,
    )
    if tuple(raw_q.shape) != expected_q_shape:
        raise ValueError(
            f"raw q shape {tuple(raw_q.shape)} != {expected_q_shape}"
        )
    if tuple(raw_k.shape) != expected_q_shape:
        raise ValueError(
            f"raw k shape {tuple(raw_k.shape)} != {expected_q_shape}"
        )
    if tuple(raw_v.shape) != expected_v_shape:
        raise ValueError(
            f"raw v shape {tuple(raw_v.shape)} != {expected_v_shape}"
        )

    active = slice(valid_start, valid_end)
    core_active = core_output[0, active]
    z_active = z[0, active]
    return GDNShellPrimals(
        input_rms=build_input_rms_cache(x[0, active], input_norm),
        conv_active=conv_active,
        conv_active_cp=(
            conv_active[:, :, active].transpose(1, 2).contiguous()
        ),
        conv_full_length=conv_full.shape[-1],
        q_l2=build_l2_cache(raw_q[active]),
        k_l2=build_l2_cache(raw_k[active]),
        core_dtypes=(
            raw_q.dtype,
            raw_k.dtype,
            raw_v.dtype,
            raw_g.dtype,
            raw_beta.dtype,
        ),
        g_input=a[0, active].float() + mixer.dt_bias,
        g_scale=mixer.A_log.float().exp(),
        beta=raw_beta[active],
        a_dtype=a.dtype,
        gated_norm=build_gated_norm_cache(
            core_active, z_active, mixer.norm
        ),
        heads_ratio=mixer.num_v_heads // mixer.num_k_heads,
        valid_start=valid_start,
        valid_end=valid_end,
        seq_len=seq_len,
        hidden_size=hidden_size,
        key_dim=mixer.key_dim,
        value_dim=mixer.value_dim,
        head_k_dim=mixer.head_k_dim,
        head_v_dim=mixer.head_v_dim,
    )


CorePullback = Callable[
    [torch.Tensor, Tuple[torch.dtype, ...]],
    Tuple[torch.Tensor, ...],
]


@torch.no_grad()
def gdn_shell_pre_core(
    dy: torch.Tensor,
    cache: GDNShellPrimals,
    mixer: Any,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply the shell through the core cotangent seam."""
    c, positions, hidden_size = dy.shape
    expected_positions = cache.valid_end - cache.valid_start
    if (positions, hidden_size) != (
        expected_positions,
        cache.hidden_size,
    ):
        raise ValueError(
            f"dy shape {tuple(dy.shape)} is incompatible with "
            f"({expected_positions}, {cache.hidden_size})"
        )

    with nvtx_range("gdn_shell/out-proj"), substage_timer(
        "gdn_shell/out_proj_vjp"
    ):
        d_gated = (
            dy.reshape(c * positions, hidden_size)
            @ mixer.out_proj.weight
        ).reshape(c, positions, -1, cache.head_v_dim)
    with nvtx_range("gdn_shell/gated-norm"), substage_timer(
        "gdn_shell/gated_norm_vjp"
    ):
        return gated_norm_pullback(d_gated, cache.gated_norm)


@torch.no_grad()
def gdn_shell_post_core(
    dy: torch.Tensor,
    dz_heads: torch.Tensor,
    core_values: tuple[torch.Tensor, ...],
    cache: GDNShellPrimals,
    mixer: Any,
    *,
    position_tile: int | None = None,
) -> torch.Tensor:
    """Apply the shell from core cotangents back to the residual input."""
    c, positions, hidden_size = dy.shape
    dq_norm, dk_norm, dv, dg, dbeta = core_values
    expected_qk = (
        c,
        positions,
        cache.key_dim // cache.head_k_dim,
        cache.head_k_dim,
    )
    if (
        tuple(dq_norm.shape) != expected_qk
        or tuple(dk_norm.shape) != expected_qk
    ):
        raise ValueError(
            "Green dq/dk must cross the shell seam at folded key-head width: "
            f"expected {expected_qk}, got {tuple(dq_norm.shape)} and "
            f"{tuple(dk_norm.shape)}"
        )

    with nvtx_range("gdn_shell/qk-l2norm"), substage_timer(
        "gdn_shell/qk_l2norm_vjp"
    ):
        if BANDWIDTH_FLOOR_REWRITES:
            dq, dk = l2_vjp_pair_from_normalized(
                dq_norm,
                dk_norm,
                cache.q_l2.normalized,
                cache.k_l2.normalized,
                cache.q_l2.inv_norm,
                cache.k_l2.inv_norm,
            )
        else:
            dq = l2_pullback(dq_norm, cache.q_l2)
            dk = l2_pullback(dk_norm, cache.k_l2)

    # The folded q/k/v concatenation stays channel-last and contiguous from
    # this seam through the shift-add and into the in-projection GEMM.
    d_mixed_cp = torch.cat(
        (
            dq.reshape(c, positions, cache.key_dim),
            dk.reshape(c, positions, cache.key_dim),
            dv.reshape(c, positions, cache.value_dim),
        ),
        dim=-1,
    )
    active = slice(cache.valid_start, cache.valid_end)
    with nvtx_range("gdn_shell/conv-transpose"), substage_timer(
        "gdn_shell/conv_transpose"
    ):
        if BANDWIDTH_FLOOR_REWRITES:
            if (
                mixer.conv1d.stride != (1,)
                or mixer.conv1d.dilation != (1,)
                or mixer.conv1d.groups != d_mixed_cp.shape[-1]
            ):
                raise ValueError(
                    "fused conv VJP requires stride/dilation 1 and "
                    "depthwise groups"
                )
            d_projected_qkv = silu_causal_depthwise_conv1d_vjp_active_cp(
                d_mixed_cp,
                cache.conv_active_cp,
                mixer.conv1d.weight,
                padding=mixer.conv1d.padding[0],
            )
        else:
            d_mixed = d_mixed_cp.transpose(1, 2)
            d_conv_active = torch.ops.aten.silu_backward(
                d_mixed, cache.conv_active[:, :, active]
            )
            d_conv_full = torch.zeros(
                c,
                d_conv_active.shape[1],
                cache.conv_full_length,
                device=dy.device,
                dtype=d_conv_active.dtype,
            )
            d_conv_full[:, :, active] = d_conv_active
            d_projected_qkv = F.conv_transpose1d(
                d_conv_full,
                mixer.conv1d.weight,
                bias=None,
                stride=mixer.conv1d.stride,
                padding=mixer.conv1d.padding,
                output_padding=0,
                groups=mixer.conv1d.groups,
                dilation=mixer.conv1d.dilation,
            ).transpose(1, 2)[:, active]

    with nvtx_range("gdn_shell/gates"), substage_timer(
        "gdn_shell/gate_algebra"
    ):
        d_g_softplus = dg * (-cache.g_scale)
        da = torch.ops.aten.softplus_backward(
            d_g_softplus,
            cache.g_input,
            1.0,
            20.0,
        ).to(cache.a_dtype)
        db = torch.ops.aten.sigmoid_backward(dbeta, cache.beta)
        dz = dz_heads.reshape(c, positions, cache.value_dim)

    with nvtx_range("gdn_shell/in-proj"), substage_timer(
        "gdn_shell/in_proj_vjp"
    ):
        d_normalized = (
            d_projected_qkv.reshape(c * positions, -1)
            @ mixer.in_proj_qkv.weight
        )
        d_normalized.add_(
            dz.reshape(c * positions, -1) @ mixer.in_proj_z.weight
        )
        d_normalized.add_(
            db.reshape(c * positions, -1) @ mixer.in_proj_b.weight
        )
        d_normalized.add_(
            da.reshape(c * positions, -1) @ mixer.in_proj_a.weight
        )
        d_normalized = d_normalized.reshape(
            c, positions, hidden_size
        )
        return dy + input_rms_pullback(d_normalized, cache.input_rms)


@torch.no_grad()
def gdn_shell_pullback(
    dy: torch.Tensor,
    cache: GDNShellPrimals,
    mixer: Any,
    core_pullback: CorePullback,
    *,
    position_tile: int | None = None,
) -> torch.Tensor:
    """VJP of x + GDN(RMSNorm(x)) on the configured valid window."""
    dcore, dz_heads = gdn_shell_pre_core(dy, cache, mixer)
    core_values = core_pullback(dcore, cache.core_dtypes)
    return gdn_shell_post_core(
        dy,
        dz_heads,
        core_values,
        cache,
        mixer,
        position_tile=position_tile,
    )
