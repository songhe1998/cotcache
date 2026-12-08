from __future__ import annotations

import json
import os
from dataclasses import dataclass
from functools import wraps
from typing import Any, Callable, TypeVar, cast

import torch


CHAIN_COMPILE = os.environ.get("CHAIN_COMPILE", "1") == "1"
GREEN_APPLY = os.environ.get("GREEN_APPLY", "legacy")
GREEN_CHUNK = int(os.environ.get("GREEN_CHUNK", "16"))
if GREEN_APPLY not in {"streamed", "legacy", "tf32x3"}:
    raise ValueError(
        f"GREEN_APPLY={GREEN_APPLY!r}; expected 'legacy', 'streamed', "
        "or 'tf32x3'"
    )
if GREEN_CHUNK <= 0:
    raise ValueError(f"GREEN_CHUNK must be positive, got {GREEN_CHUNK}")
ChainFn = TypeVar("ChainFn", bound=Callable[..., Any])


def _compiled_chain(
    name: str,
    eager: ChainFn,
    *,
    select_fastest: bool = False,
) -> ChainFn:
    """Compile one chain, with failure and first-use performance fallbacks.

    ``select_fastest`` is reserved for the FA pointwise chains whose compiled
    variants have shown shape-dependent regressions.  Their first CUDA use
    warms the compiled graph, measures compiled and eager with events, and
    permanently dispatches to the faster variant.
    """
    if not CHAIN_COMPILE or not torch.cuda.is_available():
        return eager
    try:
        compiled = torch.compile(
            eager,
            mode="default",
            fullgraph=True,
            dynamic=False,
        )
    except Exception as error:
        print(
            json.dumps(
                {
                    "kind": "chain_compile_fallback",
                    "chain": name,
                    "phase": "torch_compile",
                    "exception": type(error).__name__,
                    "message": str(error)[:1000],
                },
                sort_keys=True,
            ),
            flush=True,
        )
        return eager

    disabled = False
    selected: str | None = None

    @wraps(eager)
    def dispatch(*args: Any, **kwargs: Any) -> Any:
        nonlocal disabled, selected
        if disabled:
            return eager(*args, **kwargs)
        if selected == "compiled":
            return compiled(*args, **kwargs)
        try:
            compiled_result = compiled(*args, **kwargs)
        except Exception as error:
            disabled = True
            selected = "eager"
            print(
                json.dumps(
                    {
                        "kind": "chain_compile_fallback",
                        "chain": name,
                        "phase": "compiled_call",
                        "exception": type(error).__name__,
                        "message": str(error)[:1000],
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
            return eager(*args, **kwargs)

        if not select_fastest:
            selected = "compiled"
            print(
                json.dumps(
                    {
                        "kind": "chain_variant_selected",
                        "chain": name,
                        "selected": selected,
                        "measurement": "compiled_call_succeeded",
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
            return compiled_result
        if selected is not None:
            return compiled_result

        # The call above pays any Dynamo/Inductor load or compilation cost.
        # Compare only warm execution and synchronize the final event once;
        # CUDA events preserve stream ordering without a device-wide barrier.
        compiled_start = torch.cuda.Event(enable_timing=True)
        compiled_end = torch.cuda.Event(enable_timing=True)
        eager_start = torch.cuda.Event(enable_timing=True)
        eager_end = torch.cuda.Event(enable_timing=True)
        try:
            compiled_start.record()
            compiled_result = compiled(*args, **kwargs)
            compiled_end.record()
            eager_start.record()
            eager_result = eager(*args, **kwargs)
            eager_end.record()
            eager_end.synchronize()
            compiled_ms = compiled_start.elapsed_time(compiled_end)
            eager_ms = eager_start.elapsed_time(eager_end)
        except Exception as error:
            disabled = True
            selected = "eager"
            print(
                json.dumps(
                    {
                        "kind": "chain_compile_fallback",
                        "chain": name,
                        "phase": "variant_benchmark",
                        "exception": type(error).__name__,
                        "message": str(error)[:1000],
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
            return eager(*args, **kwargs)

        selected = "compiled" if compiled_ms <= eager_ms else "eager"
        disabled = selected == "eager"
        print(
            json.dumps(
                {
                    "kind": "chain_variant_selected",
                    "chain": name,
                    "selected": selected,
                    "compiled_seconds": compiled_ms / 1000.0,
                    "eager_seconds": eager_ms / 1000.0,
                    "measurement": "first_cuda_use_after_compiled_warmup",
                },
                sort_keys=True,
            ),
            flush=True,
        )
        return compiled_result if selected == "compiled" else eager_result

    # CPU selftests exercise the same closure body without invoking Dynamo.
    dispatch.eager = eager  # type: ignore[attr-defined]
    return cast(ChainFn, dispatch)


@torch.no_grad()
def _l2_vjp_from_normalized(
    dy: torch.Tensor,
    normalized: torch.Tensor,
    inv_norm: torch.Tensor,
) -> torch.Tensor:
    """Low-traffic VJP for ``x / sqrt(sum(x**2) + eps)``.

    The seed-independent normalized primal and inverse norm are fp32 and are
    broadcast across the leading cotangent axis.  Only the dot reduction and
    final projection are seed-dependent.
    """
    dtype = dy.dtype
    dy_float = dy.float()
    dot = (dy_float * normalized).sum(dim=-1, keepdim=True)
    return ((dy_float - normalized * dot) * inv_norm).to(dtype)


@torch.no_grad()
def _l2_vjp_pair_from_normalized(
    dq: torch.Tensor,
    dk: torch.Tensor,
    q_normalized: torch.Tensor,
    k_normalized: torch.Tensor,
    q_inv_norm: torch.Tensor,
    k_inv_norm: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The two 16-head L2Norm VJPs as one fullgraph pointwise closure."""
    return (
        _l2_vjp_from_normalized(dq, q_normalized, q_inv_norm),
        _l2_vjp_from_normalized(dk, k_normalized, k_inv_norm),
    )


l2_vjp_from_normalized = _compiled_chain(
    "l2norm", _l2_vjp_from_normalized
)
l2_vjp_pair_from_normalized = _compiled_chain(
    "l2norm_pair", _l2_vjp_pair_from_normalized
)


@torch.no_grad()
def _gated_rmsnorm_vjp(
    dy: torch.Tensor,
    *,
    normalized: torch.Tensor,
    inv_rms: torch.Tensor,
    weighted: torch.Tensor,
    z_float: torch.Tensor,
    silu_z: torch.Tensor,
    weight: torch.Tensor,
    core_dtype: torch.dtype,
    z_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Projected one-reduction VJP of gated RMSNorm."""
    d_product = dy.float()
    d_normalized = (
        (d_product * silu_z).to(weighted.dtype) * weight
    ).float()
    width = normalized.shape[-1]
    dot_mean = (d_normalized * normalized).sum(
        dim=-1, keepdim=True
    ) / width
    dcore = ((d_normalized - normalized * dot_mean) * inv_rms).to(
        core_dtype
    )
    dz = torch.ops.aten.silu_backward(
        d_product * weighted.float(), z_float
    ).to(z_dtype)
    return dcore, dz


gated_rmsnorm_vjp = _compiled_chain(
    "gated_norm", _gated_rmsnorm_vjp
)


@torch.no_grad()
def _green_delta_dv_db(
    do: torch.Tensor,
    z: torch.Tensor,
    beta: torch.Tensor,
    residual: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Green delta contraction with its scale and beta VJP epilogue."""
    delta_bar = torch.einsum("htj,cjhv->cthv", z, do)
    scaled = delta_bar * beta[None, :, :, None]
    db = torch.sum(delta_bar * residual[None], dim=-1)
    return scaled, db


green_delta_dv_db = _compiled_chain(
    "green_delta_dv_db", _green_delta_dv_db
)


@torch.no_grad()
def _causal_depthwise_conv1d_vjp_active(
    dy_active: torch.Tensor,
    weight: torch.Tensor,
    *,
    active_start: int,
    active_end: int,
    input_length: int,
    padding: int,
    position_tile: int | None = None,
) -> torch.Tensor:
    """Width-small depthwise Conv1d input VJP for an active time window.

    The forward is PyTorch cross-correlation with stride=dilation=1 and
    groups=channels.  Only input positions in ``[active_start, active_end)``
    are returned, avoiding both the full cotangent zero-fill and cuDNN's
    transpose-convolution scratch allocation.
    """
    if weight.ndim != 3 or weight.shape[1] != 1:
        raise ValueError(f"expected depthwise [channels,1,width], got {weight.shape}")
    if dy_active.ndim != 3 or dy_active.shape[1] != weight.shape[0]:
        raise ValueError((dy_active.shape, weight.shape))
    positions = active_end - active_start
    if dy_active.shape[-1] != positions:
        raise ValueError((dy_active.shape, active_start, active_end))
    if position_tile is None:
        position_tile = positions
    if position_tile <= 0:
        raise ValueError(f"position_tile must be positive, got {position_tile}")

    result = torch.zeros(
        dy_active.shape[0],
        dy_active.shape[1],
        positions,
        device=dy_active.device,
        dtype=dy_active.dtype,
    )
    # For forward y[t] += w[k] * x[t + k - padding], the input VJP at i
    # reads dy[t=i-k+padding].  Each target-position tile therefore reads a
    # kernel-width source halo from dy_active.  Tiling target positions (and
    # clipping the source halo) means no contribution is lost at a tile seam.
    for tile_start in range(0, positions, position_tile):
        tile_end = min(positions, tile_start + position_tile)
        target_global_start = active_start + tile_start
        target_global_end = active_start + tile_end
        for kernel_index in range(weight.shape[-1]):
            offset = padding - kernel_index
            source_start = max(
                active_start, target_global_start + offset
            )
            source_end = min(active_end, target_global_end + offset)
            if source_start >= source_end:
                continue
            target_start = source_start - offset
            target_end = source_end - offset
            result[
                :,
                :,
                target_start - active_start : target_end - active_start,
            ].add_(
                dy_active[
                    :,
                    :,
                    source_start - active_start : source_end - active_start,
                ]
                * weight[:, 0, kernel_index][None, :, None]
            )
    return result


causal_depthwise_conv1d_vjp_active = _causal_depthwise_conv1d_vjp_active


@torch.no_grad()
def _silu_causal_depthwise_conv1d_vjp_active_cp(
    d_mixed_cp: torch.Tensor,
    conv_active_cp: torch.Tensor,
    weight: torch.Tensor,
    *,
    padding: int,
) -> torch.Tensor:
    """Fused width-4 SiLU/conv VJP on contiguous ``[C,P,channels]``.

    Keeping channels innermost makes every tap a contiguous vector shift-add.
    The static four-tap loop is captured as one fullgraph compiled region, so
    it does not materialize a channel-first temporary for every tap.
    """
    if d_mixed_cp.ndim != 3 or conv_active_cp.ndim != 3:
        raise ValueError((d_mixed_cp.shape, conv_active_cp.shape))
    if conv_active_cp.shape[0] not in (1, d_mixed_cp.shape[0]):
        raise ValueError(conv_active_cp.shape)
    if d_mixed_cp.shape[1:] != conv_active_cp.shape[1:]:
        raise ValueError((d_mixed_cp.shape, conv_active_cp.shape))
    if weight.shape[:2] != (d_mixed_cp.shape[-1], 1):
        raise ValueError((d_mixed_cp.shape, weight.shape))

    d_conv_cp = torch.ops.aten.silu_backward(d_mixed_cp, conv_active_cp)
    result_cp = torch.zeros_like(d_conv_cp)
    positions = d_mixed_cp.shape[1]
    # Production specializes this static loop at width 4; retaining the
    # shape-specialized loop also keeps small CPU equivalence fixtures useful.
    for kernel_index in range(weight.shape[-1]):
        offset = padding - kernel_index
        target_start = max(0, -offset)
        target_end = min(positions, positions - offset)
        if target_start >= target_end:
            continue
        source_start = target_start + offset
        source_end = target_end + offset
        result_cp[:, target_start:target_end].add_(
            d_conv_cp[:, source_start:source_end]
            * weight[:, 0, kernel_index][None, None, :]
        )
    return result_cp


silu_causal_depthwise_conv1d_vjp_active_cp = _compiled_chain(
    "conv_transpose_shift_add",
    _silu_causal_depthwise_conv1d_vjp_active_cp,
)


@torch.no_grad()
def silu_causal_depthwise_conv1d_vjp_active(
    d_mixed: torch.Tensor,
    conv_active: torch.Tensor,
    weight: torch.Tensor,
    *,
    active_start: int,
    active_end: int,
    input_length: int,
    padding: int,
    position_tile: int | None = None,
) -> torch.Tensor:
    """Compatibility wrapper around the channel-last production closure."""
    del input_length, position_tile
    if d_mixed.shape[-1] != active_end - active_start:
        raise ValueError((d_mixed.shape, active_start, active_end))
    result_cp = silu_causal_depthwise_conv1d_vjp_active_cp(
        d_mixed.transpose(1, 2).contiguous(),
        conv_active.transpose(1, 2).contiguous(),
        weight,
        padding=padding,
    )
    return result_cp.transpose(1, 2)


@dataclass(frozen=True)
class HeadRMSVJPCache:
    normalized: torch.Tensor
    inv_rms: torch.Tensor
    weight: torch.Tensor
    dtype: torch.dtype


@torch.no_grad()
def build_head_rms_vjp_cache(x: torch.Tensor, norm) -> HeadRMSVJPCache:
    x_float = x.float()
    inv_rms = torch.rsqrt(
        x_float.square().mean(dim=-1, keepdim=True) + norm.eps
    )
    return HeadRMSVJPCache(
        normalized=x_float * inv_rms,
        inv_rms=inv_rms,
        weight=1.0 + norm.weight.float(),
        dtype=x.dtype,
    )


@torch.no_grad()
def _inverse_rope_head_rms_vjp_math(
    dy: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    cache: HeadRMSVJPCache,
) -> torch.Tensor:
    return _inverse_rope_head_rms_vjp_raw(
        dy,
        cos,
        sin,
        cache.normalized,
        cache.inv_rms,
        cache.weight,
        cache.dtype,
    )


@torch.no_grad()
def _inverse_rope_head_rms_vjp_raw(
    dy: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    normalized: torch.Tensor,
    inv_rms: torch.Tensor,
    weight: torch.Tensor,
    output_dtype: torch.dtype,
) -> torch.Tensor:
    """Inverse RoPE followed by cached head-RMSNorm VJP."""
    rotary = cos.shape[-1]
    dy_float = dy.float()
    dy_rot = dy_float[..., :rotary]
    half = rotary // 2
    first, second = dy_rot[..., :half], dy_rot[..., half:]
    cos_b = cos[None, :, None, :]
    sin_b = sin[None, :, None, :]
    pre_rot = torch.cat(
        (
            first * cos_b[..., :half] + second * sin_b[..., half:],
            second * cos_b[..., half:] - first * sin_b[..., :half],
        ),
        dim=-1,
    )
    if rotary < dy.shape[-1]:
        pre = torch.cat((pre_rot, dy_float[..., rotary:]), dim=-1)
    else:
        pre = pre_rot
    u = pre * weight
    dot_mean = (u * normalized).mean(dim=-1, keepdim=True)
    return ((u - normalized * dot_mean) * inv_rms).to(output_dtype)


@torch.no_grad()
def inverse_rope_head_rms_vjp(
    dy: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    cache: HeadRMSVJPCache,
) -> torch.Tensor:
    return _inverse_rope_head_rms_vjp_math(dy, cos, sin, cache)


@torch.no_grad()
def _fa_inverse_rope_pair(
    dq: torch.Tensor,
    dk: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    q_normalized: torch.Tensor,
    q_inv_rms: torch.Tensor,
    q_weight: torch.Tensor,
    k_normalized: torch.Tensor,
    k_inv_rms: torch.Tensor,
    k_weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        _inverse_rope_head_rms_vjp_raw(
            dq,
            cos,
            sin,
            q_normalized,
            q_inv_rms,
            q_weight,
            dq.dtype,
        ),
        _inverse_rope_head_rms_vjp_raw(
            dk,
            cos,
            sin,
            k_normalized,
            k_inv_rms,
            k_weight,
            dk.dtype,
        ),
    )


fa_inverse_rope_pair = _compiled_chain(
    "fa_rope_norm", _fa_inverse_rope_pair, select_fastest=True
)


@torch.no_grad()
def _fa_gate_vjp(
    d_gated: torch.Tensor,
    sigmoid_gate: torch.Tensor,
    core: torch.Tensor,
    gate_derivative: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    d_gated_float = d_gated.float()
    return (
        d_gated_float * sigmoid_gate.unsqueeze(0),
        (
            d_gated_float
            * core.unsqueeze(0)
            * gate_derivative.unsqueeze(0)
        ).to(d_gated.dtype),
    )


fa_gate_vjp = _compiled_chain(
    "fa_gate", _fa_gate_vjp, select_fastest=True
)


@torch.no_grad()
def _fa_input_rms_vjp(
    dy: torch.Tensor,
    x_float: torch.Tensor,
    inv_rms: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    """One compiled input-RMS VJP over contiguous ``[C*P,width]`` storage."""
    u = dy.float() * weight
    direct = u * inv_rms
    d_inv = (u * x_float).sum(dim=-1, keepdim=True)
    d_variance = (-0.5 * d_inv) * inv_rms.pow(3)
    return (
        direct
        + (d_variance / x_float.shape[-1] * 2) * x_float
    ).to(dy.dtype)


fa_input_rms_vjp = _compiled_chain(
    "fa_input_norm", _fa_input_rms_vjp, select_fastest=True
)


@dataclass(frozen=True)
class PackedGreenDK:
    w_thgjk: torch.Tensor
    delta_hgtv: torch.Tensor
    hdecay_thkgv: torch.Tensor | None
    local_q_decay_thkgv: torch.Tensor | None
    heads_ratio: int


@dataclass(frozen=True)
class GreenStreamChunk:
    """One position chunk of the exact, factorized Green operator.

    A dense ``W[t,h,j,k] * delta[t,h,v]`` operator would multiply cache
    residency by ``V``.  These packed factors retain that exact rank-one
    structure while putting every reduction axis next to the seed columns
    consumed by the chunk BMMs.
    """

    start: int
    stop: int
    w_thgjk: torch.Tensor
    delta_thgv: torch.Tensor
    z_thgj: torch.Tensor
    q_local_thkgv: torch.Tensor
    dk_local_thkgv: torch.Tensor
    dg_thgjv: torch.Tensor
    beta_thg: torch.Tensor
    residual_thgv: torch.Tensor


@dataclass(frozen=True)
class StreamedGreenOperator:
    chunks: tuple[GreenStreamChunk, ...]
    heads_ratio: int
    positions: int
    chunk_positions: int


@torch.no_grad()
def pack_green_streamed(
    W: torch.Tensor,
    Z: torch.Tensor,
    U: torch.Tensor,
    delta: torch.Tensor,
    h: torch.Tensor,
    hdecay: torch.Tensor,
    beta: torch.Tensor,
    residual: torch.Tensor,
    g_exp: torch.Tensor,
    heads_ratio: int = 1,
    chunk_positions: int = GREEN_CHUNK,
) -> StreamedGreenOperator:
    """Build position-major factors for a seed-last streamed apply."""
    heads, positions, source_positions, key_width = W.shape
    if source_positions != positions or heads % heads_ratio:
        raise ValueError((W.shape, heads_ratio))
    if chunk_positions <= 0:
        raise ValueError(chunk_positions)
    key_heads = heads // heads_ratio
    value_width = delta.shape[-1]
    expected_hkv = (positions, heads, key_width, value_width)
    if h.shape != expected_hkv or hdecay.shape != expected_hkv:
        raise ValueError((h.shape, hdecay.shape, expected_hkv))
    if Z.shape != (heads, positions, positions):
        raise ValueError((Z.shape, heads, positions))
    if U.shape != (heads, positions, positions, value_width):
        raise ValueError((U.shape, heads, positions, value_width))

    # Reorder once while cache construction is untimed.  The expanded dense
    # Kronecker operator is intentionally not formed: for the production
    # shape it would be about 36 GiB per layer (about 1.66 TiB across 47).
    # Multiplying exp(g) into U is safe and removes an apply-time cache read
    # and epilogue.
    w = W.reshape(
        key_heads, heads_ratio, positions, positions, key_width
    ).permute(2, 0, 1, 3, 4).contiguous()
    delta_t = delta.reshape(
        positions, key_heads, heads_ratio, value_width
    ).contiguous()
    z = Z.reshape(
        key_heads, heads_ratio, positions, positions
    ).permute(2, 0, 1, 3).contiguous()
    q_local = h.reshape(
        positions, key_heads, heads_ratio, key_width, value_width
    ).permute(0, 1, 3, 2, 4).contiguous()
    dk_local = hdecay.reshape(
        positions, key_heads, heads_ratio, key_width, value_width
    ).permute(0, 1, 3, 2, 4).contiguous()
    dg = U.reshape(
        key_heads, heads_ratio, positions, positions, value_width
    ).permute(2, 0, 1, 3, 4).contiguous()
    dg.mul_(
        g_exp.reshape(positions, key_heads, heads_ratio)[
            :, :, :, None, None
        ]
    )
    beta_t = beta.reshape(
        positions, key_heads, heads_ratio
    ).contiguous()
    residual_t = residual.reshape(
        positions, key_heads, heads_ratio, value_width
    ).contiguous()

    chunks = tuple(
        GreenStreamChunk(
            start=start,
            stop=min(start + chunk_positions, positions),
            w_thgjk=w[start : start + chunk_positions].contiguous(),
            delta_thgv=delta_t[start : start + chunk_positions].contiguous(),
            z_thgj=z[start : start + chunk_positions].contiguous(),
            q_local_thkgv=q_local[start : start + chunk_positions].contiguous(),
            dk_local_thkgv=dk_local[start : start + chunk_positions].contiguous(),
            dg_thgjv=dg[start : start + chunk_positions].contiguous(),
            beta_thg=beta_t[start : start + chunk_positions].contiguous(),
            residual_thgv=residual_t[
                start : start + chunk_positions
            ].contiguous(),
        )
        for start in range(0, positions, chunk_positions)
    )
    return StreamedGreenOperator(
        chunks=chunks,
        heads_ratio=heads_ratio,
        positions=positions,
        chunk_positions=chunk_positions,
    )


@torch.no_grad()
def pack_green_rhs(
    do: torch.Tensor, heads_ratio: int
) -> torch.Tensor:
    """Pack ``do`` as ``[Hk,G,J,V,C]`` with seeds as GEMM columns."""
    c, positions, heads, value_width = do.shape
    if heads % heads_ratio:
        raise ValueError((do.shape, heads_ratio))
    return do.reshape(
        c, positions, heads // heads_ratio, heads_ratio, value_width
    ).permute(2, 3, 1, 4, 0).contiguous()


@torch.no_grad()
def green_stream_delta_dv_db(
    rhs_hgvjc: torch.Tensor,
    chunk: GreenStreamChunk,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Contract Z once, then immediately emit dv and db for this chunk."""
    key_heads, ratio, positions, value_width, c = rhs_hgvjc.shape
    q = chunk.stop - chunk.start
    delta_thgvc = torch.matmul(
        chunk.z_thgj.permute(1, 2, 0, 3),
        rhs_hgvjc.reshape(
            key_heads, ratio, positions, value_width * c
        ),
    ).reshape(key_heads, ratio, q, value_width, c).permute(2, 0, 1, 3, 4)
    dv_thgvc = delta_thgvc * chunk.beta_thg[:, :, :, None, None]
    db_thgc = (
        delta_thgvc * chunk.residual_thgv[:, :, :, :, None]
    ).sum(dim=3)
    return delta_thgvc, dv_thgvc, db_thgc


@torch.no_grad()
def green_stream_dk_outer(
    rhs_hgvjc: torch.Tensor,
    chunk: GreenStreamChunk,
) -> torch.Tensor:
    """Apply the exact rank-one ``W*delta`` dk operator seed-last."""
    key_heads, ratio, positions, value_width, c = rhs_hgvjc.shape
    q = chunk.stop - chunk.start
    temporal = torch.matmul(
        chunk.delta_thgv.permute(1, 2, 0, 3)[:, :, None],
        rhs_hgvjc,
    ).permute(3, 0, 1, 2, 4)
    w = chunk.w_thgjk.permute(0, 1, 4, 2, 3).reshape(
        q * key_heads, chunk.w_thgjk.shape[-1], ratio * positions
    )
    return torch.bmm(
        w,
        temporal.reshape(q * key_heads, ratio * positions, c),
    ).reshape(q, key_heads, chunk.w_thgjk.shape[-1], c)


@torch.no_grad()
def green_stream_dq_dk_local(
    do: torch.Tensor,
    delta_thgvc: torch.Tensor,
    chunk: GreenStreamChunk,
    heads_ratio: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Emit dq and the local dk correction with chunk-bounded operands."""
    c = do.shape[0]
    q = chunk.stop - chunk.start
    key_heads = chunk.q_local_thkgv.shape[1]
    key_width = chunk.q_local_thkgv.shape[2]
    value_width = do.shape[-1]
    local_do = do[:, chunk.start : chunk.stop].reshape(
        c, q, key_heads, heads_ratio, value_width
    ).permute(1, 2, 3, 4, 0).contiguous()

    def apply(operator: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
        return torch.bmm(
            operator.reshape(
                q * key_heads, key_width, heads_ratio * value_width
            ),
            rhs.reshape(q * key_heads, heads_ratio * value_width, c),
        ).reshape(q, key_heads, key_width, c)

    return apply(chunk.q_local_thkgv, local_do), apply(
        chunk.dk_local_thkgv, delta_thgvc
    )


@torch.no_grad()
def green_stream_dg(
    rhs_hgvjc: torch.Tensor,
    chunk: GreenStreamChunk,
) -> torch.Tensor:
    """Apply the build-time-scaled dg operator with seeds last."""
    key_heads, ratio, positions, value_width, c = rhs_hgvjc.shape
    q = chunk.stop - chunk.start
    return torch.matmul(
        chunk.dg_thgjv.permute(1, 2, 0, 3, 4).reshape(
            key_heads, ratio, q, positions * value_width
        ),
        rhs_hgvjc.reshape(
            key_heads, ratio, positions * value_width, c
        ),
    ).permute(2, 0, 1, 3)


@torch.no_grad()
def allocate_green_stream_outputs(
    do: torch.Tensor,
    operator: StreamedGreenOperator,
) -> tuple[torch.Tensor, ...]:
    """Allocate only the five required public outputs, once per apply."""
    first = operator.chunks[0]
    c = do.shape[0]
    key_heads = first.w_thgjk.shape[1]
    key_width = first.w_thgjk.shape[-1]
    return (
        torch.empty(
            c, operator.positions, key_heads, key_width,
            device=do.device, dtype=do.dtype,
        ),
        torch.empty(
            c, operator.positions, key_heads, key_width,
            device=do.device, dtype=do.dtype,
        ),
        torch.empty_like(do),
        torch.empty(
            *do.shape[:-1], device=do.device, dtype=do.dtype
        ),
        torch.empty(
            *do.shape[:-1], device=do.device, dtype=do.dtype
        ),
    )


@torch.no_grad()
def store_green_stream_chunk(
    outputs: tuple[torch.Tensor, ...],
    chunk: GreenStreamChunk,
    values: tuple[torch.Tensor, ...],
) -> None:
    """Write one seed-last chunk directly into its final output slices."""
    s, e = chunk.start, chunk.stop
    dq, dk, dv, dg, db = values
    outputs[0][:, s:e].copy_(dq.permute(3, 0, 1, 2))
    outputs[1][:, s:e].copy_(dk.permute(3, 0, 1, 2))
    outputs[2][:, s:e].copy_(
        dv.permute(4, 0, 1, 2, 3).flatten(2, 3)
    )
    outputs[3][:, s:e].copy_(
        dg.permute(3, 0, 1, 2).flatten(2, 3)
    )
    outputs[4][:, s:e].copy_(
        db.permute(3, 0, 1, 2).flatten(2, 3)
    )


@torch.no_grad()
def green_pullback_streamed(
    do: torch.Tensor,
    operator: StreamedGreenOperator,
) -> tuple[torch.Tensor, ...]:
    """Exact streamed Green apply with no full-position temporary."""
    rhs = pack_green_rhs(do, operator.heads_ratio)
    outputs = allocate_green_stream_outputs(do, operator)
    for chunk in operator.chunks:
        delta, dv, db = green_stream_delta_dv_db(rhs, chunk)
        outer = green_stream_dk_outer(rhs, chunk)
        dq, correction = green_stream_dq_dk_local(
            do, dv, chunk, operator.heads_ratio
        )
        dg = green_stream_dg(rhs, chunk)
        store_green_stream_chunk(
            outputs, chunk, (dq, outer - correction, dv, dg, db)
        )
    return outputs


@torch.no_grad()
def pack_green_dk(
    W: torch.Tensor,
    delta: torch.Tensor,
    heads_ratio: int = 1,
    hdecay: torch.Tensor | None = None,
    h: torch.Tensor | None = None,
) -> PackedGreenDK:
    """Repack seed-independent Green operands once at cache-build time."""
    heads, positions, _, key_width = W.shape
    if heads_ratio <= 0 or heads % heads_ratio:
        raise ValueError((heads, heads_ratio))
    if delta.shape[:2] != (positions, heads):
        raise ValueError((W.shape, delta.shape))
    key_heads = heads // heads_ratio
    value_width = delta.shape[-1]
    if hdecay is not None and hdecay.shape != (
        positions,
        heads,
        key_width,
        value_width,
    ):
        raise ValueError((W.shape, delta.shape, hdecay.shape))
    if h is not None and h.shape != (
        positions,
        heads,
        key_width,
        value_width,
    ):
        raise ValueError((W.shape, delta.shape, h.shape))
    if h is not None and hdecay is None:
        raise ValueError("packing h requires hdecay")

    local_q_decay = None
    if h is not None and hdecay is not None:
        # Replace two position/head-major caches by one streamable local
        # operator. Axis 0 selects dq (h) or the dk correction (hdecay).
        local_q_decay = torch.stack((h, hdecay), dim=0).reshape(
            2,
            positions,
            key_heads,
            heads_ratio,
            key_width,
            value_width,
        ).permute(0, 1, 2, 4, 3, 5).contiguous()
    return PackedGreenDK(
        w_thgjk=W.reshape(
            key_heads, heads_ratio, positions, positions, key_width
        ).permute(2, 0, 1, 3, 4).contiguous(),
        delta_hgtv=delta.reshape(
            positions, key_heads, heads_ratio, value_width
        ).permute(1, 2, 0, 3).contiguous(),
        hdecay_thkgv=(
            None
            if hdecay is None or h is not None
            else hdecay.reshape(
                positions,
                key_heads,
                heads_ratio,
                key_width,
                value_width,
            ).permute(0, 1, 3, 2, 4).contiguous()
        ),
        local_q_decay_thkgv=local_q_decay,
        heads_ratio=heads_ratio,
    )


@torch.no_grad()
def green_dk_outer_bmm(
    do: torch.Tensor,
    packed: PackedGreenDK,
) -> torch.Tensor:
    """Apply the packed temporal Green/delta operator for dk."""
    c, positions, heads, value_width = do.shape
    ratio = packed.heads_ratio
    key_heads = heads // ratio
    key_width = packed.w_thgjk.shape[-1]
    do_hcjv = do.reshape(
        c, positions, key_heads, ratio, value_width
    ).permute(2, 3, 0, 1, 4).reshape(
        heads, c * positions, value_width
    )
    temporal = torch.bmm(
        do_hcjv,
        packed.delta_hgtv.reshape(
            heads, positions, value_width
        ).transpose(1, 2),
    ).reshape(key_heads, ratio, c, positions, positions)
    temporal_thcgj = temporal.permute(4, 0, 2, 1, 3).contiguous()
    return torch.bmm(
        temporal_thcgj.reshape(
            positions * key_heads, c, ratio * positions
        ),
        packed.w_thgjk.reshape(
            positions * key_heads, ratio * positions, key_width
        ),
    ).reshape(positions, key_heads, c, key_width).permute(2, 0, 1, 3)


@torch.no_grad()
def green_local_q_decay_bmm(
    do: torch.Tensor,
    scaled: torch.Tensor,
    packed: PackedGreenDK,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Stream packed dq/dk-local operators in contiguous order."""
    local = packed.local_q_decay_thkgv
    if local is None:
        raise RuntimeError("single-pass Green apply requires packed h/hdecay")
    c, positions, heads, value_width = do.shape
    ratio = packed.heads_ratio
    key_heads = heads // ratio
    key_width = local.shape[3]

    def apply_local(operator: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
        rhs_thgvc = rhs.reshape(
            c, positions, key_heads, ratio, value_width
        ).permute(1, 2, 3, 4, 0).contiguous()
        return torch.bmm(
            operator.reshape(
                positions * key_heads,
                key_width,
                ratio * value_width,
            ),
            rhs_thgvc.reshape(
                positions * key_heads,
                ratio * value_width,
                c,
            ),
        ).reshape(positions, key_heads, key_width, c).permute(3, 0, 1, 2)

    # Run sequentially so slab granularity does not require a 2x stacked RHS.
    # The two operators occupy adjacent regions of one cache allocation.
    return apply_local(local[0], do), apply_local(local[1], scaled)


@torch.no_grad()
def green_pullback_single_pass(
    do: torch.Tensor,
    z: torch.Tensor,
    u: torch.Tensor,
    beta: torch.Tensor,
    residual: torch.Tensor,
    g_exp: torch.Tensor,
    packed: PackedGreenDK,
) -> tuple[torch.Tensor, ...]:
    """Whole packed Green apply used once per seed slab in production."""
    scaled, db = green_delta_dv_db(do, z, beta, residual)
    dk_outer = green_dk_outer_bmm(do, packed)
    dq, dk_correction = green_local_q_decay_bmm(do, scaled, packed)
    dk = dk_outer - dk_correction
    dg = g_exp[None] * torch.einsum("cjhv,htjv->cth", do, u)
    return dq, dk, scaled, dg, db


@torch.no_grad()
def green_dk_terms_bmm(
    do: torch.Tensor,
    hdecay: torch.Tensor,
    scaled: torch.Tensor,
    packed: PackedGreenDK,
) -> torch.Tensor:
    """Contiguous BMM form emitting already-folded key-head ``dk``."""
    c, positions, heads, value_width = do.shape
    ratio = packed.heads_ratio
    if heads % ratio:
        raise ValueError((do.shape, ratio))
    key_heads = heads // ratio
    key_width = packed.w_thgjk.shape[-1]
    outer = green_dk_outer_bmm(do, packed)
    hdecay_thkgv = packed.hdecay_thkgv
    if hdecay_thkgv is None:
        hdecay_thkgv = hdecay.reshape(
            positions, key_heads, ratio, key_width, value_width
        ).permute(0, 1, 3, 2, 4).contiguous()
    scaled_thgvc = scaled.reshape(
        c, positions, key_heads, ratio, value_width
    ).permute(1, 2, 3, 4, 0).contiguous()
    correction = torch.bmm(
        hdecay_thkgv.reshape(
            positions * key_heads, key_width, ratio * value_width
        ),
        scaled_thgvc.reshape(
            positions * key_heads, ratio * value_width, c
        ),
    ).reshape(positions, key_heads, key_width, c).permute(3, 0, 1, 2)
    return outer - correction


@torch.no_grad()
def green_dq_folded(
    h: torch.Tensor,
    do: torch.Tensor,
    heads_ratio: int,
) -> torch.Tensor:
    """Contract the repeated-head axis into the Green ``dq`` output."""
    positions, heads, key_width, value_width = h.shape
    if heads_ratio <= 0 or heads % heads_ratio:
        raise ValueError((h.shape, heads_ratio))
    key_heads = heads // heads_ratio
    h_grouped = h.reshape(
        positions, key_heads, heads_ratio, key_width, value_width
    )
    do_grouped = do.reshape(
        do.shape[0], positions, key_heads, heads_ratio, value_width
    )
    return torch.einsum("thgkv,cthgv->cthk", h_grouped, do_grouped)
