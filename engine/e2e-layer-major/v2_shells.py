from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Tuple

import torch
import torch.nn.functional as F

from v3_ops import bf16_matmul_fp32


_disable_compile = getattr(
    getattr(torch, "compiler", None), "disable", lambda fn: fn
)


@torch.no_grad()
def pack_projection_weights(linears: tuple[Any, ...]) -> torch.Tensor:
    """Build a transient row-packed projection weight."""
    return torch.cat(tuple(linear.weight for linear in linears), dim=0)


@dataclass
class RMSCache:
    x_float: torch.Tensor
    inv_rms: torch.Tensor
    weight: torch.Tensor
    dtype: torch.dtype


@torch.no_grad()
def build_rms_cache(x: torch.Tensor, norm) -> tuple[RMSCache, torch.Tensor]:
    """Cache the Qwen one-centered RMSNorm in its literal forward order."""
    x_float = x.float()
    inv_rms = torch.rsqrt(
        x_float.pow(2).mean(-1, keepdim=True) + norm.eps
    )
    weight = 1.0 + norm.weight.float()
    output = ((x_float * inv_rms) * weight).to(x.dtype)
    return RMSCache(x_float, inv_rms, weight, x.dtype), output


@torch.no_grad()
def rms_pullback(
    dy: torch.Tensor,
    cache: RMSCache,
    *,
    fp32_carried: bool = False,
) -> torch.Tensor:
    """Primitive-order VJP shared by the input and head RMSNorms."""
    d_normalized = dy.float() * cache.weight
    direct = d_normalized * cache.inv_rms
    d_inv_rms = (
        d_normalized * cache.x_float
    ).sum(-1, keepdim=True)
    d_variance = (-0.5 * d_inv_rms) * cache.inv_rms.pow(3)
    d_square = d_variance.expand(
        *d_variance.shape[:-1], cache.x_float.shape[-1]
    ) / cache.x_float.shape[-1]
    through_variance = (d_square * 2) * cache.x_float
    result = direct + through_variance
    return result if fp32_carried else result.to(cache.dtype)


@dataclass
class L2Cache:
    x: torch.Tensor
    inv_norm: torch.Tensor


@torch.no_grad()
def build_l2_cache(x: torch.Tensor) -> tuple[L2Cache, torch.Tensor]:
    inv_norm = torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + 1e-6)
    return L2Cache(x, inv_norm), x * inv_norm


@torch.no_grad()
def l2_pullback(
    dy: torch.Tensor,
    cache: L2Cache,
    *,
    fp32_carried: bool = False,
) -> torch.Tensor:
    """Literal reverse of x * rsqrt(sum(x*x) + eps), in input dtype."""
    x = cache.x.float() if fp32_carried else cache.x
    inv_norm = cache.inv_norm.float() if fp32_carried else cache.inv_norm
    cotangent = dy.float() if fp32_carried else dy
    direct = cotangent * inv_norm
    d_inv_norm = (cotangent * x).sum(dim=-1, keepdim=True)
    d_sum = (-0.5 * d_inv_norm) * inv_norm.pow(3)
    d_square = d_sum.expand(
        *d_sum.shape[:-1], x.shape[-1]
    )
    # `x * x` has two autograd edges into the same tensor. Keeping the two
    # products and their accumulation separate is observably different from
    # `(2 * d_square) * x` in BF16.
    # Autograd accumulates the first square edge into the direct edge before
    # adding the second square edge: `(direct + edge) + edge`.
    return direct + d_square * x + d_square * x


def _norm_epsilon(norm) -> float:
    if hasattr(norm, "variance_epsilon"):
        return float(norm.variance_epsilon)
    if hasattr(norm, "eps"):
        return float(norm.eps)
    raise AttributeError(f"{type(norm).__name__} has no RMS epsilon")


@dataclass
class GatedNormCache:
    core_float: torch.Tensor
    inv_rms: torch.Tensor
    normalized_cast: torch.Tensor
    weighted: torch.Tensor
    z_float: torch.Tensor
    silu_z: torch.Tensor
    weight: torch.Tensor
    core_dtype: torch.dtype
    z_dtype: torch.dtype


@torch.no_grad()
def build_gated_norm_cache(
    core: torch.Tensor, z: torch.Tensor, norm
) -> tuple[GatedNormCache, torch.Tensor]:
    """Transcribe Qwen3_5RMSNormGated.forward without algebraic fusion."""
    core_float = core.float()
    variance = core_float.pow(2).mean(-1, keepdim=True)
    inv_rms = torch.rsqrt(variance + _norm_epsilon(norm))
    normalized_float = core_float * inv_rms
    normalized_cast = normalized_float.to(core.dtype)
    weighted = norm.weight * normalized_cast
    z_float = z.float()
    silu_z = F.silu(z_float)
    product = weighted * silu_z
    output = product.to(core.dtype)
    return (
        GatedNormCache(
            core_float=core_float,
            inv_rms=inv_rms,
            normalized_cast=normalized_cast,
            weighted=weighted,
            z_float=z_float,
            silu_z=silu_z,
            weight=norm.weight,
            core_dtype=core.dtype,
            z_dtype=z.dtype,
        ),
        output,
    )


@torch.no_grad()
def gated_norm_pullback(
    dy: torch.Tensor,
    cache: GatedNormCache,
    *,
    fp32_carried: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    # output = (weighted_bf16 * silu_z_fp32).to(core_dtype)
    d_product = dy.float()
    d_weighted_float = d_product * cache.silu_z
    d_weighted = (
        d_weighted_float
        if fp32_carried
        else d_weighted_float.to(cache.weighted.dtype)
    )
    d_silu_z = d_product * cache.weighted.float()
    dz_float = torch.ops.aten.silu_backward(
        d_silu_z, cache.z_float
    )
    dz = dz_float if fp32_carried else dz_float.to(cache.z_dtype)

    # weighted = weight * normalized_float.to(core_dtype)
    d_normalized_cast = d_weighted * (
        cache.weight.float() if fp32_carried else cache.weight
    )
    d_normalized = d_normalized_cast.float()
    direct = d_normalized * cache.inv_rms
    d_inv_rms = (
        d_normalized * cache.core_float
    ).sum(-1, keepdim=True)
    d_variance = (-0.5 * d_inv_rms) * cache.inv_rms.pow(3)
    d_square = d_variance.expand(
        *d_variance.shape[:-1], cache.core_float.shape[-1]
    ) / cache.core_float.shape[-1]
    through_variance = (d_square * 2) * cache.core_float
    dcore_float = direct + through_variance
    dcore = (
        dcore_float
        if fp32_carried
        else dcore_float.to(cache.core_dtype)
    )
    return dcore, dz


@dataclass
class GDNShellCache:
    input_rms: RMSCache
    normalized: torch.Tensor
    projected_qkv: torch.Tensor
    conv_full: torch.Tensor
    conv_active: torch.Tensor
    q_l2: L2Cache
    k_l2: L2Cache
    q_normalized: torch.Tensor
    k_normalized: torch.Tensor
    value: torch.Tensor
    z: torch.Tensor
    a: torch.Tensor
    b: torch.Tensor
    g_input: torch.Tensor
    g_softplus: torch.Tensor
    g_scale: torch.Tensor
    g: torch.Tensor
    beta: torch.Tensor
    core_output: torch.Tensor
    gated_norm: GatedNormCache
    gated_output: torch.Tensor
    hmid: torch.Tensor
    heads_ratio: int
    seq_len: int
    hidden_size: int
    key_dim: int
    value_dim: int
    head_k_dim: int
    head_v_dim: int


@torch.no_grad()
def build_gdn_shell_cache(
    captured: dict[str, torch.Tensor],
    layer,
) -> GDNShellCache:
    """Assemble GDN primals captured by the batch-shaped Phase-0 forward."""
    mixer = layer.linear_attn
    x = captured["input"]
    input_rms, normalized = build_rms_cache(x, layer.input_layernorm)
    batch, seq_len, hidden_size = normalized.shape
    if batch != 1:
        raise ValueError(f"collapsed Phase-0 capture requires B1, got {batch}")
    if mixer.causal_conv1d_fn is not None:
        raise RuntimeError(
            "analytic GDN shell is calibrated to the HF Conv1d fallback; "
            "causal_conv1d_fn must be disabled"
        )
    if not torch.equal(normalized, captured["normalized"]):
        raise AssertionError("captured GDN input RMSNorm is not reproducible")

    projected_qkv = captured["projected_qkv"]
    conv_full = captured["conv_full"]
    conv_active = conv_full[:, :, :seq_len]
    query = captured["query"]
    key = captured["key"]
    value = captured["value"]
    z = captured["z"].reshape(
        batch, seq_len, mixer.num_v_heads, mixer.head_v_dim
    )
    b = captured["b"]
    a = captured["a"]
    beta = b.sigmoid()
    g_input = a.float() + mixer.dt_bias
    g_softplus = F.softplus(g_input)
    g_scale = mixer.A_log.float().exp()
    g = -g_scale * g_softplus
    heads_ratio = mixer.num_v_heads // mixer.num_k_heads
    if not torch.equal(beta, captured["beta"]):
        raise AssertionError("captured GDN beta is not reproducible")
    if not torch.equal(g, captured["g"]):
        raise AssertionError("captured GDN decay is not reproducible")
    q_l2, q_normalized = build_l2_cache(query)
    k_l2, k_normalized = build_l2_cache(key)

    core_output = captured["core_output"]
    gated_norm, gated_flat = build_gated_norm_cache(
        core_output, z, mixer.norm
    )
    gated_output = gated_flat.reshape(batch, seq_len, -1)
    if not torch.equal(gated_output, captured["gated_output"]):
        raise AssertionError("captured GDN gated norm is not reproducible")
    return GDNShellCache(
        input_rms=input_rms,
        normalized=normalized,
        projected_qkv=projected_qkv,
        conv_full=conv_full,
        conv_active=conv_active,
        q_l2=q_l2,
        k_l2=k_l2,
        q_normalized=q_normalized,
        k_normalized=k_normalized,
        value=value,
        z=z,
        a=a,
        b=b,
        g_input=g_input,
        g_softplus=g_softplus,
        g_scale=g_scale,
        g=g,
        beta=beta,
        core_output=core_output,
        gated_norm=gated_norm,
        gated_output=gated_output,
        hmid=captured["hmid"],
        heads_ratio=heads_ratio,
        seq_len=seq_len,
        hidden_size=hidden_size,
        key_dim=mixer.key_dim,
        value_dim=mixer.value_dim,
        head_k_dim=mixer.head_k_dim,
        head_v_dim=mixer.head_v_dim,
    )


CorePullback = Callable[
    [
        torch.Tensor,
        Tuple[torch.dtype, ...],
        Tuple[Tuple[int, ...], ...],
    ],
    Tuple[torch.Tensor, ...],
]


@torch.no_grad()
def gdn_shell_pullback(
    dy: torch.Tensor,
    cache: GDNShellCache,
    layer,
    core_pullback: CorePullback,
    *,
    return_trace: bool = False,
    return_fusion_groups: bool = False,
    shell_concat: bool | None = None,
    concat_weight: torch.Tensor | None = None,
    fp32_carried: bool = False,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """VJP of x + GDN(RMSNorm(x)), preserving the HF primitive sequence.

    ``fp32_carried`` is the legacy flag name for BF16-in/FP32-chain mode.
    """
    mixer = layer.linear_attn
    c = dy.shape[0]
    cotangent = dy.float() if fp32_carried else dy
    d_gated_input = cotangent.reshape(
        c * cache.seq_len, cache.hidden_size
    )
    d_gated = (
        (
            bf16_matmul_fp32(d_gated_input, mixer.out_proj.weight)
            if fp32_carried
            else d_gated_input @ mixer.out_proj.weight
        )
        .reshape(c, cache.seq_len, -1)
    )
    d_gated_heads = d_gated.reshape(
        c, cache.seq_len, -1, cache.head_v_dim
    )
    dcore, dz_heads = gated_norm_pullback(
        d_gated_heads,
        cache.gated_norm,
        fp32_carried=fp32_carried,
    )
    dz = dz_heads.reshape(c, cache.seq_len, cache.value_dim)

    core_dtypes = (
        (torch.float32,) * 5
        if fp32_carried
        else (
            cache.q_normalized.dtype,
            cache.k_normalized.dtype,
            cache.value.dtype,
            cache.g.dtype,
            cache.beta.dtype,
        )
    )
    core_shapes = (
        (c, *cache.q_normalized.shape[1:]),
        (c, *cache.k_normalized.shape[1:]),
        (c, *cache.value.shape[1:]),
        (c, *cache.g.shape[1:]),
        (c, *cache.beta.shape[1:]),
    )
    dq_norm, dk_norm, dv, dg, dbeta = core_pullback(
        dcore, core_dtypes, core_shapes
    )

    dq_repeat = l2_pullback(
        dq_norm, cache.q_l2, fp32_carried=fp32_carried
    )
    dk_repeat = l2_pullback(
        dk_norm, cache.k_l2, fp32_carried=fp32_carried
    )
    if cache.heads_ratio > 1:
        q_heads = cache.q_l2.x.shape[2] // cache.heads_ratio
        dq = dq_repeat.reshape(
            c,
            cache.seq_len,
            q_heads,
            cache.heads_ratio,
            cache.head_k_dim,
        ).sum(dim=3)
        dk = dk_repeat.reshape(
            c,
            cache.seq_len,
            q_heads,
            cache.heads_ratio,
            cache.head_k_dim,
        ).sum(dim=3)
    else:
        dq, dk = dq_repeat, dk_repeat

    d_query = dq.reshape(c, cache.seq_len, cache.key_dim)
    d_key = dk.reshape(c, cache.seq_len, cache.key_dim)
    d_value = dv.reshape(c, cache.seq_len, cache.value_dim)
    d_mixed = torch.cat((d_query, d_key, d_value), dim=-1)
    d_active = d_mixed.transpose(1, 2)
    d_conv_active = torch.ops.aten.silu_backward(
        d_active,
        cache.conv_active.float() if fp32_carried else cache.conv_active,
    )
    d_conv_full = torch.zeros(
        c,
        *cache.conv_full.shape[1:],
        device=dy.device,
        dtype=d_conv_active.dtype,
    )
    d_conv_full[:, :, : cache.seq_len] = d_conv_active
    d_projected_t = F.conv_transpose1d(
        (
            d_conv_full.to(mixer.conv1d.weight.dtype)
            if fp32_carried
            else d_conv_full
        ),
        mixer.conv1d.weight,
        bias=None,
        stride=mixer.conv1d.stride,
        padding=mixer.conv1d.padding,
        output_padding=0,
        groups=mixer.conv1d.groups,
        dilation=mixer.conv1d.dilation,
    )
    if fp32_carried:
        d_projected_t = d_projected_t.float()
    d_projected_qkv = d_projected_t.transpose(1, 2)

    d_g_softplus = dg * (-cache.g_scale)
    da_float = torch.ops.aten.softplus_backward(
        d_g_softplus,
        cache.g_input,
        1.0,
        20.0,
    )
    da = da_float if fp32_carried else da_float.to(cache.a.dtype)
    db = torch.ops.aten.sigmoid_backward(
        dbeta.float() if fp32_carried else dbeta,
        cache.beta.float() if fp32_carried else cache.beta,
    )

    use_concat = (
        concat_weight is not None
        if shell_concat is None
        else shell_concat
    )
    fusion_groups: dict[str, torch.Tensor] = {}
    if use_concat:
        if concat_weight is None:
            raise RuntimeError("GDN shell concat weight was not built for block")
        # Keep the convolutional q/k/v path separate from the z/a/b gate
        # paths. Their very different scales amplify cancellation when all
        # six conceptual branches share one reduction.
        d_zab = torch.cat(
            (
                dz.reshape(c * cache.seq_len, -1),
                da.reshape(c * cache.seq_len, -1),
                db.reshape(c * cache.seq_len, -1),
            ),
            dim=-1,
        )
        d_zab_normalized = (
            bf16_matmul_fp32(d_zab, concat_weight)
            if fp32_carried
            else d_zab @ concat_weight
        )
        qkv_input = d_projected_qkv.reshape(c * cache.seq_len, -1)
        d_qkv_normalized = (
            bf16_matmul_fp32(qkv_input, mixer.in_proj_qkv.weight)
            if fp32_carried
            else qkv_input @ mixer.in_proj_qkv.weight
        )
        d_normalized = d_zab_normalized + d_qkv_normalized
        if return_fusion_groups:
            fusion_groups = {
                "qkv": d_qkv_normalized,
                "zab": d_zab_normalized,
            }
        del d_zab
    else:
        # The autograd engine reaches the b/a branches first, then z, then
        # qkv. Preserve that accumulation sequence in the V2 reference.
        branches = (
            (db, mixer.in_proj_b),
            (da, mixer.in_proj_a),
            (dz, mixer.in_proj_z),
            (d_projected_qkv, mixer.in_proj_qkv),
        )
        first, *rest = branches
        first_value, first_linear = first
        first_input = first_value.reshape(c * cache.seq_len, -1)
        d_normalized = (
            bf16_matmul_fp32(first_input, first_linear.weight)
            if fp32_carried
            else first_input @ first_linear.weight
        )
        for value, linear in rest:
            gemm_input = value.reshape(c * cache.seq_len, -1)
            contribution = (
                bf16_matmul_fp32(gemm_input, linear.weight)
                if fp32_carried
                else gemm_input @ linear.weight
            )
            d_normalized.add_(contribution)
            if return_fusion_groups and linear is mixer.in_proj_z:
                d_zab_normalized = d_normalized.clone()
        if return_fusion_groups:
            fusion_groups = {
                "qkv": contribution,
                "zab": d_zab_normalized,
            }
    d_normalized = d_normalized.reshape(
        c, cache.seq_len, cache.hidden_size
    )
    d_branch_input = rms_pullback(
        d_normalized,
        cache.input_rms,
        fp32_carried=fp32_carried,
    )
    dx = cotangent + d_branch_input

    if not return_trace:
        return dx, fusion_groups
    trace = {
        "residual": dy,
        "out_proj": dy,
        "gated_norm": d_gated_heads.reshape(-1, cache.head_v_dim),
        "core_output": dcore,
        "q_normalized": dq_norm,
        "k_normalized": dk_norm,
        "q_raw": dq_repeat,
        "k_raw": dk_repeat,
        "v": dv,
        "g": dg,
        "beta": dbeta,
        "conv1d": d_conv_full,
        "in_proj_qkv": d_projected_qkv,
        "in_proj_z": dz.reshape(c, cache.seq_len, cache.value_dim),
        "in_proj_a": da,
        "in_proj_b": db,
        "input_rms": d_normalized,
        "input": dx,
    }
    trace.update(
        {
            f"fusion_group_{name}": value
            for name, value in fusion_groups.items()
        }
    )
    return dx, trace


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


@torch.no_grad()
def apply_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    rotary_dim = cos.shape[-1]
    x_rot, x_pass = x[..., :rotary_dim], x[..., rotary_dim:]
    embedded = (
        x_rot * cos[:, None]
        + rotate_half(x_rot) * sin[:, None]
    )
    return torch.cat((embedded, x_pass), dim=-1)


@torch.no_grad()
def rope_pullback(
    dy: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    rotary_dim = cos.shape[-1]
    dy_rot, dy_pass = dy[..., :rotary_dim], dy[..., rotary_dim:]
    z = dy_rot * sin[None, :, None]
    z1, z2 = z.chunk(2, dim=-1)
    rotate_adjoint = torch.cat((z2, -z1), dim=-1)
    dx_rot = (
        dy_rot * cos[None, :, None] + rotate_adjoint
    )
    return torch.cat((dx_rot, dy_pass), dim=-1)


@dataclass
class FAShellCache:
    input_rms: RMSCache
    q_rms: RMSCache
    k_rms: RMSCache
    query: torch.Tensor
    key: torch.Tensor
    value: torch.Tensor
    gate: torch.Tensor
    cos: torch.Tensor
    sin: torch.Tensor
    attention_mask: torch.Tensor | None
    attention_backend: str
    attention_scaling: float
    sdpa_is_causal: bool
    sdpa_enable_gqa: bool
    core: torch.Tensor
    hmid: torch.Tensor
    seq_len: int
    hidden_size: int
    heads: int
    kv_heads: int
    groups: int
    head_dim: int


def _repeat_kv_heads(
    hidden_states: torch.Tensor, groups: int
) -> torch.Tensor:
    """Literal Transformers repeat_kv, including its expand/reshape order."""
    if groups == 1:
        return hidden_states
    batch, kv_heads, seq_len, head_dim = hidden_states.shape
    expanded = hidden_states[:, :, None, :, :].expand(
        batch, kv_heads, groups, seq_len, head_dim
    )
    return expanded.reshape(
        batch, kv_heads * groups, seq_len, head_dim
    )


def _fa_attention_backend(attn) -> str:
    backend = getattr(
        getattr(attn, "config", None), "_attn_implementation", None
    )
    if backend is None:
        backend = getattr(attn, "_attn_implementation", None)
    if backend not in {"eager", "sdpa"}:
        raise RuntimeError(
            "analytic FA shell supports the exact eager graph or an SDPA "
            f"autograd island, got attention implementation {backend!r}"
        )
    return backend


def _sdpa_uses_gqa(
    attn, mask: torch.Tensor | None, value: torch.Tensor
) -> bool:
    """Mirror Transformers 5.9 sdpa_attention_forward's GQA decision."""
    if attn.num_key_value_groups == 1 or mask is not None:
        return False
    version = torch.__version__.split("+", 1)[0].split(".")
    torch_at_least_25 = tuple(map(int, version[:2])) >= (2, 5)
    return (
        torch_at_least_25
        and value.shape[-1] == attn.head_dim
        and value.shape[-1] <= 256
    )


def _run_fa_attention_core(
    *,
    backend: str,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    mask: torch.Tensor | None,
    groups: int,
    scaling: float,
    is_causal: bool,
    enable_gqa: bool,
) -> torch.Tensor:
    """Run only the HF attention interface, returning [B,S,H,D]."""
    if backend == "sdpa":
        sdpa_kwargs = {"enable_gqa": True} if enable_gqa else {}
        if groups > 1 and not enable_gqa:
            key = _repeat_kv_heads(key, groups)
            value = _repeat_kv_heads(value, groups)
        output = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=mask,
            dropout_p=0.0,
            scale=scaling,
            is_causal=is_causal,
            **sdpa_kwargs,
        )
    elif backend == "eager":
        key = _repeat_kv_heads(key, groups)
        value = _repeat_kv_heads(value, groups)
        scores = torch.matmul(query, key.transpose(2, 3)) * scaling
        if mask is not None:
            scores = scores + mask
        # This cast is part of Qwen3.5 eager attention. Autograd below replays
        # it rather than differentiating cached FP32 probabilities.
        probability = torch.softmax(
            scores, dim=-1, dtype=torch.float32
        ).to(query.dtype)
        output = torch.matmul(probability, value)
    else:
        raise ValueError(backend)
    return output.transpose(1, 2).contiguous()


def _position_embeddings(
    tail: tuple[Any, ...], kwargs: dict[str, Any]
) -> tuple[torch.Tensor, torch.Tensor]:
    value = kwargs.get("position_embeddings")
    if value is None:
        for item in tail:
            if (
                isinstance(item, tuple)
                and len(item) == 2
                and all(torch.is_tensor(x) for x in item)
            ):
                value = item
                break
    if value is None:
        raise RuntimeError("full-attention cache lacks position_embeddings")
    cos, sin = value
    return cos[0], sin[0]


def _attention_mask(
    tail: tuple[Any, ...], kwargs: dict[str, Any]
) -> torch.Tensor | None:
    if "attention_mask" in kwargs:
        return kwargs["attention_mask"]
    # position_embeddings is normally the first positional tail item and
    # attention_mask the second in the HF decoder signature.
    for item in tail:
        if torch.is_tensor(item) and item.ndim >= 2:
            return item
    return None


@torch.no_grad()
def build_fa_shell_cache(
    captured: dict[str, torch.Tensor],
    layer,
    tail: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> FAShellCache:
    """Assemble FA primals captured by the batch-shaped Phase-0 forward."""
    attn = layer.self_attn
    x = captured["input"]
    input_rms, normalized = build_rms_cache(x, layer.input_layernorm)
    batch, seq_len, hidden_size = normalized.shape
    if batch != 1:
        raise ValueError(f"collapsed Phase-0 capture requires B1, got {batch}")
    if not torch.equal(normalized, captured["normalized"]):
        raise AssertionError("captured FA input RMSNorm is not reproducible")
    head_dim = attn.head_dim
    q_full = captured["q_projection"]
    q_full = q_full.view(batch, seq_len, -1, 2 * head_dim)
    q_pre, gate = torch.chunk(q_full, 2, dim=-1)
    k_pre = captured["k_projection"]
    k_pre = k_pre.view(batch, seq_len, -1, head_dim)
    value = captured["v_projection"]
    value = value.view(batch, seq_len, -1, head_dim)
    q_rms, q_norm = build_rms_cache(q_pre, attn.q_norm)
    k_rms, k_norm = build_rms_cache(k_pre, attn.k_norm)
    if not torch.equal(q_norm, captured["q_normalized"]):
        raise AssertionError("captured FA query RMSNorm is not reproducible")
    if not torch.equal(k_norm, captured["k_normalized"]):
        raise AssertionError("captured FA key RMSNorm is not reproducible")
    cos, sin = _position_embeddings(tail, kwargs)
    query = captured["query"][0].transpose(0, 1)
    key = captured["key"][0].transpose(0, 1)
    value = value[0]
    groups = attn.num_key_value_groups
    mask = _attention_mask(tail, kwargs)
    backend = _fa_attention_backend(attn)
    enable_gqa = (
        backend == "sdpa" and _sdpa_uses_gqa(attn, mask, value)
    )
    is_causal_arg = kwargs.get("is_causal")
    sdpa_is_causal = bool(
        (getattr(attn, "is_causal", True)
         if is_causal_arg is None else is_causal_arg)
        and seq_len > 1
        and mask is None
    )
    core = captured["core"][0]
    return FAShellCache(
        input_rms=input_rms,
        q_rms=q_rms,
        k_rms=k_rms,
        query=query,
        key=key,
        value=value,
        gate=gate[0],
        cos=cos,
        sin=sin,
        attention_mask=mask,
        attention_backend=backend,
        attention_scaling=attn.scaling,
        sdpa_is_causal=sdpa_is_causal,
        sdpa_enable_gqa=enable_gqa,
        core=core,
        hmid=captured["hmid"],
        seq_len=seq_len,
        hidden_size=hidden_size,
        heads=query.shape[1],
        kv_heads=key.shape[1],
        groups=groups,
        head_dim=head_dim,
    )


@_disable_compile
def fa_core_pullback(
    d_core: torch.Tensor,
    cache: FAShellCache,
    *,
    fp32_carried: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Replay/autograd only the selected FA core in its actual dtype.

    CUDA SDPA/Flash backward rounding cannot be reproduced by an analytic
    softmax VJP. The island starts after RoPE and ends before sigmoid gating,
    leaving every projection, norm, RoPE operation, and residual analytic.
    """
    c = d_core.shape[0]

    def expanded_leaf(
        value: torch.Tensor, *, contiguous_after_transpose: bool
    ) -> torch.Tensor:
        leaf = (
            value.unsqueeze(0)
            .expand(c, -1, -1, -1)
            .contiguous()
            .transpose(1, 2)
        )
        if contiguous_after_transpose:
            leaf = leaf.contiguous()
        return leaf.detach().requires_grad_(True)

    with torch.enable_grad():
        query = expanded_leaf(
            cache.query, contiguous_after_transpose=True
        )
        key = expanded_leaf(
            cache.key, contiguous_after_transpose=True
        )
        value = expanded_leaf(
            cache.value, contiguous_after_transpose=False
        )
        core = _run_fa_attention_core(
            backend=cache.attention_backend,
            query=query,
            key=key,
            value=value,
            mask=cache.attention_mask,
            groups=cache.groups,
            scaling=cache.attention_scaling,
            is_causal=cache.sdpa_is_causal,
            enable_gqa=cache.sdpa_enable_gqa,
        )
        d_query, d_key, d_value = torch.autograd.grad(
            core,
            (query, key, value),
            d_core.to(query.dtype) if fp32_carried else d_core,
        )
    result = (
        d_query.transpose(1, 2),
        d_key.transpose(1, 2),
        d_value.transpose(1, 2),
    )
    return tuple(value.float() for value in result) if fp32_carried else result


@torch.no_grad()
def fa_shell_pullback(
    dy: torch.Tensor,
    cache: FAShellCache,
    layer,
    *,
    shell_concat: bool | None = None,
    concat_weight: torch.Tensor | None = None,
    fp32_carried: bool = False,
    return_fusion_groups: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Analytic Qwen3.5 full-attention residual VJP.

    ``fp32_carried`` is the legacy flag name for BF16-in/FP32-chain mode.
    """
    attn = layer.self_attn
    c = dy.shape[0]
    cotangent = dy.float() if fp32_carried else dy
    d_gated_input = cotangent.reshape(
        c * cache.seq_len, cache.hidden_size
    )
    d_gated = (
        (
            bf16_matmul_fp32(d_gated_input, attn.o_proj.weight)
            if fp32_carried
            else d_gated_input @ attn.o_proj.weight
        )
        .reshape(c, cache.seq_len, cache.heads, cache.head_dim)
    )
    gate_primal = cache.gate.float() if fp32_carried else cache.gate
    core_primal = cache.core.float() if fp32_carried else cache.core
    sigmoid_gate = torch.sigmoid(gate_primal)
    d_core = d_gated * sigmoid_gate.unsqueeze(0)
    d_sigmoid_gate = d_gated * core_primal.unsqueeze(0)
    d_gate = torch.ops.aten.sigmoid_backward(
        d_sigmoid_gate,
        sigmoid_gate.unsqueeze(0).expand_as(d_sigmoid_gate),
    )

    # Both tiers replay BF16 SDPA. The chain tier upcasts its BF16 outputs and
    # continues elementwise work in FP32.
    d_query, d_key, d_value = fa_core_pullback(
        d_core, cache, fp32_carried=fp32_carried
    )

    d_query = rope_pullback(
        (
            d_query.float()
            if fp32_carried
            else d_query.to(cache.query.dtype)
        ),
        cache.cos.float() if fp32_carried else cache.cos,
        cache.sin.float() if fp32_carried else cache.sin,
    )
    d_key = rope_pullback(
        (
            d_key.float()
            if fp32_carried
            else d_key.to(cache.key.dtype)
        ),
        cache.cos.float() if fp32_carried else cache.cos,
        cache.sin.float() if fp32_carried else cache.sin,
    )
    d_q_pre = rms_pullback(
        d_query, cache.q_rms, fp32_carried=fp32_carried
    )
    d_k_pre = rms_pullback(
        d_key, cache.k_rms, fp32_carried=fp32_carried
    )
    d_q_proj = torch.cat((d_q_pre, d_gate), dim=-1)
    use_concat = (
        concat_weight is not None
        if shell_concat is None
        else shell_concat
    )
    fusion_groups: dict[str, torch.Tensor] = {}
    if use_concat:
        if concat_weight is None:
            raise RuntimeError("FA shell concat weight was not built for block")
        # q_proj contains both attention-query and sigmoid-gate rows. Keep
        # that mixed-scale branch out of the v/k concat reduction.
        d_vk = torch.cat(
            (
                (
                    d_value.float()
                    if fp32_carried
                    else d_value.to(cache.value.dtype)
                ).reshape(
                    c * cache.seq_len, -1
                ),
                d_k_pre.reshape(c * cache.seq_len, -1),
            ),
            dim=-1,
        )
        d_vk_normalized = (
            bf16_matmul_fp32(d_vk, concat_weight)
            if fp32_carried
            else d_vk @ concat_weight
        )
        q_input = d_q_proj.reshape(c * cache.seq_len, -1)
        d_q_gate_normalized = (
            bf16_matmul_fp32(q_input, attn.q_proj.weight)
            if fp32_carried
            else q_input @ attn.q_proj.weight
        )
        d_normalized = d_vk_normalized + d_q_gate_normalized
        if return_fusion_groups:
            fusion_groups = {
                "vk": d_vk_normalized,
                "q_gate": d_q_gate_normalized,
            }
        del d_vk
    else:
        # Match autograd's reverse visit order for the independently projected
        # value, key, and query branches in the V2 reference.
        branches = (
            (d_value, attn.v_proj),
            (d_k_pre, attn.k_proj),
            (d_q_proj, attn.q_proj),
        )
        first_value, first_linear = branches[0]
        first_input = first_value.reshape(c * cache.seq_len, -1)
        d_normalized = (
            bf16_matmul_fp32(first_input, first_linear.weight)
            if fp32_carried
            else first_input.to(cache.value.dtype) @ first_linear.weight
        )
        for value, linear in branches[1:]:
            gemm_input = value.reshape(c * cache.seq_len, -1)
            contribution = (
                bf16_matmul_fp32(gemm_input, linear.weight)
                if fp32_carried
                else gemm_input @ linear.weight
            )
            d_normalized.add_(contribution)
            if return_fusion_groups and linear is attn.k_proj:
                d_vk_normalized = d_normalized.clone()
        if return_fusion_groups:
            fusion_groups = {
                "vk": d_vk_normalized,
                "q_gate": contribution,
            }
    d_normalized = d_normalized.reshape(
        c, cache.seq_len, cache.hidden_size
    )
    dx = cotangent + rms_pullback(
        d_normalized,
        cache.input_rms,
        fp32_carried=fp32_carried,
    )
    return (dx, fusion_groups) if return_fusion_groups else dx


@torch.no_grad()
def build_shell_cache(
    captured: dict[str, torch.Tensor],
    layer,
    tail: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> GDNShellCache | FAShellCache:
    if hasattr(layer, "linear_attn"):
        return build_gdn_shell_cache(captured, layer)
    if hasattr(layer, "self_attn"):
        return build_fa_shell_cache(
            captured,
            layer,
            tail,
            kwargs,
        )
    raise TypeError(f"unsupported mixer layer {type(layer).__name__}")
