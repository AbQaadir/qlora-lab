"""Double Quantization (DQ) for 4-bit block-wise quantization constants.

Implements Section 3 (Double Quantization, Equations 5 & 6) of:
    Dettmers et al. (2023), "QLoRA: Efficient Finetuning of Quantized LLMs"
    https://arxiv.org/abs/2305.14314

With first-level block size B1 = 64, storing one FP32 absmax constant per block costs
32 / 64 = 0.500 bits/param. Double Quantization subtracts the global mean (`offset`)
from the strictly positive FP32 constants and quantizes them symmetrically to 8-bit
integers in blocks of B2 = 256, reducing constant overhead to:
    8 / 64 + 32 / (64 * 256) = 0.125 + 0.001953 = 0.12695 (~0.127) bits/param,
saving ~0.373 bits/param (~3 GB on a 65B model) with negligible accuracy impact.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import torch

from .nf4 import NF4_QUANT_TABLE, dequantize_blockwise, quantize_blockwise


class DoubleQuantState(NamedTuple):
    """Quantized representation of first-level FP32 block absmax constants."""

    q_absmax: torch.Tensor  # 1D int8 tensor of length num_constants (in [-127, 127])
    c1_scales: torch.Tensor  # 1D float32 tensor of second-level block absmax scales
    offset: torch.Tensor  # Scalar float32 global mean subtracted before symmetric quantization
    blocksize2: int  # Second-level block size (default 256)
    num_constants: int  # Original number of first-level constants


class DoubleQuantizedWeight(NamedTuple):
    """Complete NF4 + Double Quantization state for a single weight tensor."""

    packed: torch.Tensor
    dq_state: DoubleQuantState
    shape: tuple[int, ...]
    blocksize1: int


def quantize_constants(
    c2_fp32: torch.Tensor,
    blocksize: int = 256,
) -> DoubleQuantState:
    """Quantize first-level FP32 absmax constants to mean-centered 8-bit integers (B2=256).

    Because first-level absmax constants `c2_fp32` are strictly non-negative, directly
    applying symmetric signed 8-bit quantization would waste half of the [-127, 127]
    dynamic range. Subtracting the global mean `offset` centers the constants around 0
    so all 255 symmetric levels are utilized.

    Args:
        c2_fp32: 1D (or arbitrary shape, flattened) float32 tensor of first-level absmax constants.
        blocksize: Second-level block size B2 (default 256, matching Dettmers et al., 2023).

    Returns:
        `DoubleQuantState(q_absmax, c1_scales, offset, blocksize2, num_constants)`.
    """
    if blocksize <= 0:
        raise ValueError(f"blocksize must be positive, got {blocksize}")

    flat = c2_fp32.detach().to(torch.float32).reshape(-1)
    num_constants = flat.numel()
    device = flat.device

    if num_constants == 0:
        return DoubleQuantState(
            q_absmax=torch.empty(0, dtype=torch.int8, device=device),
            c1_scales=torch.empty(0, dtype=torch.float32, device=device),
            offset=torch.tensor(0.0, dtype=torch.float32, device=device),
            blocksize2=blocksize,
            num_constants=0,
        )

    offset = flat.mean()
    centered = flat - offset

    num_blocks2 = math.ceil(num_constants / blocksize)
    padded_len = num_blocks2 * blocksize
    if padded_len > num_constants:
        pad = torch.zeros(padded_len - num_constants, dtype=torch.float32, device=device)
        centered_padded = torch.cat([centered, pad], dim=0)
    else:
        centered_padded = centered

    blocks = centered_padded.view(num_blocks2, blocksize)
    c1_scales = blocks.abs().amax(dim=1)  # shape: (num_blocks2,)
    safe_scales = c1_scales.clamp(min=1e-12).unsqueeze(1)

    q_blocks = torch.round((blocks / safe_scales) * 127.0).clamp(-127.0, 127.0).to(torch.int8)
    q_absmax = q_blocks.reshape(-1)[:num_constants].contiguous()

    return DoubleQuantState(
        q_absmax=q_absmax,
        c1_scales=c1_scales,
        offset=offset,
        blocksize2=blocksize,
        num_constants=num_constants,
    )


def dequantize_constants(state: DoubleQuantState) -> torch.Tensor:
    """Reconstruct first-level FP32 absmax constants from a `DoubleQuantState`.

    Inverts `quantize_constants`:
        `c2_hat = (q_absmax / 127.0) * c1_scales[block] + offset`
    and clamps tiny numerical undershoots below 0.0 since absmax values are non-negative.

    Args:
        state: `DoubleQuantState` produced by `quantize_constants`.

    Returns:
        1D `torch.float32` tensor of shape `(state.num_constants,)`.
    """
    if state.num_constants == 0:
        return torch.empty(0, dtype=torch.float32, device=state.q_absmax.device)

    device = state.q_absmax.device
    scales = (
        state.c1_scales.to(device=device, dtype=torch.float32)
        .repeat_interleave(state.blocksize2)[: state.num_constants]
    )
    q_float = state.q_absmax.to(torch.float32) / 127.0
    offset = state.offset.to(device=device, dtype=torch.float32)
    return (q_float * scales + offset).clamp(min=0.0)


def quantize_double_blockwise(
    weight: torch.Tensor,
    blocksize1: int = 64,
    blocksize2: int = 256,
    quant_table: torch.Tensor = NF4_QUANT_TABLE,
) -> DoubleQuantizedWeight:
    """Quantize a weight tensor with 4-bit block-wise NF4 + Double Quantization."""
    q = quantize_blockwise(weight, blocksize=blocksize1, quant_table=quant_table)
    dq_state = quantize_constants(q.absmax, blocksize=blocksize2)
    return DoubleQuantizedWeight(
        packed=q.packed,
        dq_state=dq_state,
        shape=q.shape,
        blocksize1=blocksize1,
    )


def dequantize_double_blockwise(
    packed: torch.Tensor,
    dq_state: DoubleQuantState,
    shape: tuple[int, ...],
    blocksize1: int = 64,
    quant_table: torch.Tensor = NF4_QUANT_TABLE,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize 4-bit packed weights whose block constants are double-quantized (Eq. 5)."""
    c2_fp32 = dequantize_constants(dq_state)
    return dequantize_blockwise(
        packed=packed,
        absmax=c2_fp32,
        shape=shape,
        blocksize=blocksize1,
        quant_table=quant_table,
        dtype=dtype,
    )


def bits_per_parameter(
    num_weights: int,
    blocksize1: int = 64,
    blocksize2: int = 256,
    double_quant: bool = True,
) -> float:
    """Compute exact average storage bits per parameter for 4-bit block-wise quantization.

    For large `num_weights` with B1 = 64, B2 = 256:
      - `double_quant=False`: 4.0 + 32 / 64 = 4.5000 bits/param
      - `double_quant=True`:  4.0 + 8 / 64 + 32 / (64 * 256) = 4.12695 (~4.127) bits/param
      - Constant overhead savings: ~0.373 bits/param.

    Args:
        num_weights: Total number of weight parameters.
        blocksize1: First-level block size B1 (default 64).
        blocksize2: Second-level block size B2 (default 256).
        double_quant: Whether Double Quantization is enabled.

    Returns:
        Average storage bits per parameter as a float.
    """
    if num_weights <= 0:
        raise ValueError(f"num_weights must be positive, got {num_weights}")
    if blocksize1 <= 0 or blocksize2 <= 0:
        raise ValueError(f"block sizes must be positive, got B1={blocksize1}, B2={blocksize2}")

    # Packed 4-bit weights: ceil(num_weights / 2) uint8 bytes = 8 bits/byte
    weight_bits = 8 * math.ceil(num_weights / 2)
    num_blocks1 = math.ceil(num_weights / blocksize1)

    if not double_quant:
        constant_bits = 32 * num_blocks1
    else:
        num_blocks2 = math.ceil(num_blocks1 / blocksize2)
        # 8-bit q_absmax per L1 block + 32-bit c1_scale per L2 block + 32-bit global offset
        constant_bits = 8 * num_blocks1 + 32 * num_blocks2 + 32

    return (weight_bits + constant_bits) / num_weights
