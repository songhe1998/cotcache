from __future__ import annotations

from contextlib import contextmanager, nullcontext

import torch


@torch.no_grad()
def bf16_matmul_fp32(
    activation: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    """BF16-input tensor-core GEMM with an FP32 output/accumulator.

    Production weights must already be BF16; in particular, this helper never
    creates an FP32 weight copy. CPU uses an explicit FP32 emulation after
    BF16 input rounding because the CUDA-only ``out_dtype`` API is unavailable.
    """
    activation_bf16 = activation.to(torch.bfloat16)
    if activation.is_cuda and weight.dtype != torch.bfloat16:
        raise TypeError(
            f"CUDA bf16_matmul_fp32 requires a packed BF16 weight, got "
            f"{weight.dtype}"
        )
    weight_bf16 = (
        weight
        if weight.dtype == torch.bfloat16
        else weight.to(torch.bfloat16)
    )
    output_shape = (*activation.shape[:-1], weight.shape[-1])
    activation_2d = activation_bf16.reshape(-1, activation.shape[-1])
    if activation.is_cuda:
        # This build lacks torch.mm(..., out_dtype=). Equivalent semantics via
        # tf32 tensor cores: bf16 values are exactly representable in tf32
        # (bf16's 8-bit mantissa fits within tf32's 10), so a tf32 GEMM over
        # the fp32 upcasts of the bf16-rounded operands computes exact bf16
        # products with fp32 accumulation and fp32 output — the same numerics
        # class as the CPU emulation below, at tensor-core speed. The weight
        # upcast is transient (freed on return); never cache it (fix-11).
        with cuda_matmul_scope(allow_tf32=True, precision="high"):
            result = torch.mm(activation_2d.float(), weight_bf16.float())
    else:
        result = activation_2d.float() @ weight_bf16.float()
    return result.reshape(output_shape)


@contextmanager
def cuda_matmul_scope(*, allow_tf32: bool, precision: str):
    """Temporarily set both PyTorch controls that select FP32 matmul units."""
    old_allow_tf32 = torch.backends.cuda.matmul.allow_tf32
    old_precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision(precision)
    torch.backends.cuda.matmul.allow_tf32 = allow_tf32
    try:
        yield
    finally:
        # set_float32_matmul_precision may itself alter backend flags, so
        # restore the explicit allow flag last.
        torch.set_float32_matmul_precision(old_precision)
        torch.backends.cuda.matmul.allow_tf32 = old_allow_tf32


@torch.no_grad()
def round_to_tf32(value: torch.Tensor) -> torch.Tensor:
    """Round finite FP32 values to TF32's 10 explicit mantissa bits.

    CUDA tensor cores perform this conversion internally. Keeping it explicit
    exposes the residual needed by the three-product compensated scheme and
    also makes the arithmetic testable on CPU.
    """
    if value.dtype != torch.float32:
        raise TypeError(f"TF32 rounding requires float32, got {value.dtype}")
    contiguous = value.contiguous()
    bits = contiguous.view(torch.int32)
    exponent = bits & 0x7F800000
    finite = exponent != 0x7F800000
    rounded_bits = (
        bits + 0x00000FFF + ((bits >> 13) & 1)
    ) & -0x00002000
    rounded_bits = torch.where(finite, rounded_bits, bits)
    return rounded_bits.view(torch.float32)


@torch.no_grad()
def split_tf32(value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    high = round_to_tf32(value)
    return high, round_to_tf32(value - high)


@torch.no_grad()
def tf32x3_bmm_split(
    left: tuple[torch.Tensor, torch.Tensor],
    right: tuple[torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    """Three tensor-core BMMs from precomputed TF32 high/residual pairs."""
    left_hi, left_lo = left
    right_hi, right_lo = right
    if (
        left_hi.dtype != torch.float32
        or left_lo.dtype != torch.float32
        or right_hi.dtype != torch.float32
        or right_lo.dtype != torch.float32
    ):
        raise TypeError("tf32x3_bmm_split requires float32 components")

    if left_hi.is_cuda:
        scope = cuda_matmul_scope(allow_tf32=True, precision="high")
    else:
        scope = nullcontext()
    with scope:
        result = torch.bmm(left_hi, right_hi)
        result.add_(torch.bmm(left_lo, right_hi))
        result.add_(torch.bmm(left_hi, right_lo))
    return result


@torch.no_grad()
def tf32x3_bmm(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """Three TF32 BMMs approximating an IEEE FP32 product.

    A=(A0+A1) and B=(B0+B1), where each component is TF32-rounded. The A1*B1
    term is second order and omitted, yielding A0B0 + A1B0 + A0B1.
    """
    if left.dtype != torch.float32 or right.dtype != torch.float32:
        raise TypeError(
            f"tf32x3_bmm requires float32 operands, got "
            f"{left.dtype} and {right.dtype}"
    )
    return tf32x3_bmm_split(split_tf32(left), split_tf32(right))


@torch.no_grad()
def green_position_bmm_pullback(
    do: torch.Tensor,
    *,
    z: torch.Tensor,
    beta: torch.Tensor,
    residual: torch.Tensor,
    delta: torch.Tensor,
    wt: torch.Tensor,
    hdecay: torch.Tensor,
    h: torch.Tensor,
    u: torch.Tensor,
    gexp: torch.Tensor,
    compensated: bool,
) -> tuple[torch.Tensor, ...]:
    """Green VJP with one cotangent layout and regular contiguous BMMs.

    Cached operands are head-major. ``do`` enters as ``[C,N,H,V]`` and is
    packed once as ``[H,N,C,V]``; the dominant position contraction is the
    regular per-head ``[N,N] @ [N,C*V]`` form. The other contractions reuse
    that same packed RHS rather than independently permuting the cotangent.
    """
    c, n, heads, value_width = do.shape
    key_width = wt.shape[2]
    do_hncv = do.permute(2, 1, 0, 3).contiguous()

    def ieee_product(
        left: torch.Tensor, right: torch.Tensor
    ) -> torch.Tensor:
        if left.is_cuda:
            scope = cuda_matmul_scope(
                allow_tf32=False, precision="highest"
            )
        else:
            scope = nullcontext()
        with scope:
            return torch.bmm(left, right)

    if compensated:
        do_split = split_tf32(do_hncv)

        def product(
            left: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
            right: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        ) -> torch.Tensor:
            left_split = left if isinstance(left, tuple) else split_tf32(left)
            right_split = (
                right if isinstance(right, tuple) else split_tf32(right)
            )
            return tf32x3_bmm_split(left_split, right_split)

    else:
        do_split = None

        def product(
            left: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
            right: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        ) -> torch.Tensor:
            if isinstance(left, tuple) or isinstance(right, tuple):
                raise TypeError("IEEE Green BMM received split operands")
            return ieee_product(left, right)

    do_matrix = (
        tuple(value.reshape(heads, n, c * value_width) for value in do_split)
        if do_split is not None
        else do_hncv.reshape(heads, n, c * value_width)
    )
    delta_bar = product(z, do_matrix).reshape(
        heads, n, c, value_width
    )
    scaled = delta_bar * beta[:, :, None, None]
    db = torch.sum(
        delta_bar * residual[:, :, None, :], dim=-1
    )
    del delta_bar

    temporal_rhs = (
        tuple(
            value.reshape(heads, n * c, value_width).transpose(1, 2)
            for value in do_split
        )
        if do_split is not None
        else do_hncv.reshape(
            heads, n * c, value_width
        ).transpose(1, 2)
    )
    temporal = product(delta, temporal_rhs).reshape(heads, n, n, c)
    dk_outer = product(
        wt.reshape(heads * n, key_width, n),
        temporal.reshape(heads * n, n, c),
    ).reshape(heads, n, key_width, c)
    del temporal

    # The local correction has no position reduction and stays IEEE.
    correction = ieee_product(
        hdecay.reshape(heads * n, key_width, value_width),
        scaled.reshape(heads * n, c, value_width).transpose(1, 2),
    ).reshape(heads, n, key_width, c)
    dk = dk_outer - correction
    del dk_outer, correction

    dq_rhs = (
        tuple(
            value.reshape(
                heads * n, c, value_width
            ).transpose(1, 2)
            for value in do_split
        )
        if do_split is not None
        else do_hncv.reshape(
            heads * n, c, value_width
        ).transpose(1, 2)
    )
    dq = product(
        h.reshape(heads * n, key_width, value_width),
        dq_rhs,
    ).reshape(heads, n, key_width, c)

    # dg contracts position and value together. Reusing do_hncv avoids a
    # second full cotangent layout even though this final reduction is not an
    # [N,N] position matrix.
    if do.is_cuda:
        dg_scope = cuda_matmul_scope(
            allow_tf32=False, precision="highest"
        )
    else:
        dg_scope = nullcontext()
    with dg_scope:
        dg = torch.einsum(
            "hjcv,htjv->htc", do_hncv, u
        ) * gexp[:, :, None]

    return (
        dq.permute(3, 1, 0, 2).contiguous(),
        dk.permute(3, 1, 0, 2).contiguous(),
        scaled.permute(2, 1, 0, 3).contiguous(),
        dg.permute(2, 1, 0).contiguous(),
        db.permute(2, 1, 0).contiguous(),
    )
