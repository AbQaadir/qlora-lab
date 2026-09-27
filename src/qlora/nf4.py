"""4-bit NormalFloat (NF4), FP4, Int4 block-wise quantization and 4-bit bit-packing.

Implements Section 2 & 3 (Equations 1, 2, 4) and Appendix E of:
    Dettmers et al. (2023), "QLoRA: Efficient Finetuning of Quantized LLMs"
    https://arxiv.org/abs/2305.14314
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
import torch
from scipy.stats import norm

# Exact 16 NF4 quantization levels reported in Appendix E of Dettmers et al. (2023).
APPENDIX_E_NF4_VALUES: tuple[float, ...] = (
    -1.0,
    -0.6961928009986877,
    -0.5250730514526367,
    -0.39491748809814453,
    -0.28444138169288635,
    -0.18477343022823334,
    -0.09105003625154495,
    0.0,
    0.07958029955625534,
    0.16093020141124725,
    0.24611230194568634,
    0.33791524171829224,
    0.44070982933044434,
    0.5626170039176941,
    0.7229568362236023,
    1.0,
)


def compute_nf4_quantiles(offset: float = 0.9677083) -> torch.Tensor:
    """Derive the 16 asymmetric 4-bit NormalFloat (NF4) quantile levels from N(0, 1).

    Follows Section 3 (Equation 4) and Appendix E of Dettmers et al. (2023):
    To ensure an exact representation of zero (critical for padding and sparse
    activations/weights) with k = 4 bits (16 levels), we construct an asymmetric
    quantile grid around 0:
      - Negative side: 2^(k-1) = 8 quantile bins including 0.0 -> 7 strictly negative values
      - Positive side: 2^(k-1) + 1 = 9 quantile bins including 0.0 -> 8 strictly positive values
      - Union of both sets with the duplicate 0.0 removed -> 16 total levels.

    The tail probability offset defaults to `0.9677083` (= 1 - 0.5 * (1/32 + 1/30)
    in bitsandbytes, the midpoint between the 16-bin and 15-bin tail quantiles),
    after which all 16 values are normalized by the maximum absolute value into [-1, 1].

    Args:
        offset: Upper tail CDF probability in (0.5, 1.0). Default matches
            Dettmers et al. (2023) Appendix E / bitsandbytes.

    Returns:
        1D `torch.float32` tensor of shape `(16,)` sorted ascending in `[-1.0, 1.0]`.
    """
    if not (0.5 < offset < 1.0):
        raise ValueError(f"offset must lie strictly in (0.5, 1.0), got {offset}")

    # Positive side: 2^(k-1) + 1 = 9 points from 0.5 to offset -> drop 0.5 (which is 0.0)
    pos_probs = np.linspace(0.5, offset, 9)[1:]
    pos_vals = norm.ppf(pos_probs)

    # Negative side: 2^(k-1) = 8 points from (1 - offset) to 0.5 -> drop 0.5 (which is 0.0)
    neg_probs = np.linspace(1.0 - offset, 0.5, 8)[:-1]
    neg_vals = norm.ppf(neg_probs)

    values = np.concatenate([neg_vals, np.array([0.0], dtype=np.float64), pos_vals])
    values = values / np.max(np.abs(values))
    return torch.tensor(values, dtype=torch.float32)


# 4-bit NormalFloat (NF4) lookup table (exact Appendix E levels, float32).
NF4_QUANT_TABLE: torch.Tensor = torch.tensor(APPENDIX_E_NF4_VALUES, dtype=torch.float32)

# Standard 4-bit Floating Point (FP4 E2M1: 1 sign, 2 exponent, 1 mantissa) normalized to [-1, 1].
# Magnitudes: {0, 0.5, 1, 1.5, 2, 3, 4, 6} / 6 = {0, 1/12, 1/6, 1/4, 1/3, 1/2, 2/3, 1}.
# Note: signed zero (-0.0 and +0.0) leaves 15 unique numeric levels across 16 bit patterns.
FP4_E2M1_TABLE: torch.Tensor = torch.tensor(
    [
        -1.0,
        -2.0 / 3.0,
        -1.0 / 2.0,
        -1.0 / 3.0,
        -1.0 / 4.0,
        -1.0 / 6.0,
        -1.0 / 12.0,
        0.0,
        0.0,
        1.0 / 12.0,
        1.0 / 6.0,
        1.0 / 4.0,
        1.0 / 3.0,
        1.0 / 2.0,
        2.0 / 3.0,
        1.0,
    ],
    dtype=torch.float32,
)

# Symmetric 4-bit Integer (Int4) normalized to [-1, 1] (4-bit analogue of Eq. 1: round(7 * x / absmax)).
# Levels {-7, ..., 7} / 7 with duplicate 0.0 slot to fill all 16 4-bit code indices.
INT4_TABLE: torch.Tensor = torch.tensor(
    [
        -7.0 / 7.0,
        -6.0 / 7.0,
        -5.0 / 7.0,
        -4.0 / 7.0,
        -3.0 / 7.0,
        -2.0 / 7.0,
        -1.0 / 7.0,
        0.0,
        0.0,
        1.0 / 7.0,
        2.0 / 7.0,
        3.0 / 7.0,
        4.0 / 7.0,
        5.0 / 7.0,
        6.0 / 7.0,
        7.0 / 7.0,
    ],
    dtype=torch.float32,
)

QUANT_TABLES: dict[str, torch.Tensor] = {
    "nf4": NF4_QUANT_TABLE,
    "fp4": FP4_E2M1_TABLE,
    "int4": INT4_TABLE,
}


class QuantizedWeight(NamedTuple):
    """Container for block-wise 4-bit quantized weights and FP32 block absmax constants."""

    packed: torch.Tensor
    absmax: torch.Tensor
    shape: tuple[int, ...]
    blocksize: int


def pack_4bit(indices: torch.Tensor) -> torch.Tensor:
    """Bit-pack 4-bit integer indices (0..15) into `uint8` bytes (two values per byte).

    Layout: even elements `indices[2i]` occupy the high nibble (`bits 7..4`) and odd
    elements `indices[2i + 1]` occupy the low nibble (`bits 3..0`):
        `packed[i] = (indices[2i] << 4) | indices[2i + 1]`

    If `indices.numel()` is odd, a single `0` nibble is appended as padding; the caller
    passes the original `numel` to `unpack_4bit` to slice off the padded nibble.

    Args:
        indices: Tensor of integer indices with values in `[0, 15]`.

    Returns:
        1D `torch.uint8` tensor of length `ceil(indices.numel() / 2)`.
    """
    flat = indices.reshape(-1)
    if flat.numel() == 0:
        return torch.empty(0, dtype=torch.uint8, device=indices.device)

    if flat.min().item() < 0 or flat.max().item() > 15:
        raise ValueError(
            f"4-bit indices must be in [0, 15], got [{flat.min().item()}, {flat.max().item()}]"
        )

    flat_u8 = flat.to(torch.uint8)
    if flat_u8.numel() % 2 == 1:
        pad = torch.zeros(1, dtype=torch.uint8, device=flat_u8.device)
        flat_u8 = torch.cat([flat_u8, pad], dim=0)

    high = flat_u8[0::2]
    low = flat_u8[1::2]
    return (high << 4) | low


def unpack_4bit(packed: torch.Tensor, numel: int) -> torch.Tensor:
    """Unpack a `uint8` tensor created by `pack_4bit` back to 4-bit indices in `[0, 15]`.

    Args:
        packed: 1D `torch.uint8` tensor containing two 4-bit indices per byte.
        numel: Original number of 4-bit elements before packing.

    Returns:
        1D `torch.uint8` tensor of shape `(numel,)` with values in `[0, 15]`.
    """
    if numel == 0:
        return torch.empty(0, dtype=torch.uint8, device=packed.device)
    if packed.dtype != torch.uint8:
        raise TypeError(f"Expected packed tensor of dtype uint8, got {packed.dtype}")

    expected_bytes = (numel + 1) // 2
    if packed.numel() != expected_bytes:
        raise ValueError(
            f"Expected {expected_bytes} packed bytes for numel={numel}, got {packed.numel()}"
        )

    high = (packed >> 4) & 0x0F
    low = packed & 0x0F
    unpacked = torch.stack([high, low], dim=1).reshape(-1)
    return unpacked[:numel]


def quantize_blockwise(
    weight: torch.Tensor,
    blocksize: int = 64,
    quant_table: torch.Tensor = NF4_QUANT_TABLE,
) -> QuantizedWeight:
    """Block-wise 4-bit absmax quantization with 2-per-byte `uint8` packing (Eq. 1, 2, 4).

    Splits the flattened weight tensor into contiguous blocks of size `blocksize` (default 64,
    as in Dettmers et al., 2023). Each block `b` is normalized by its absolute maximum
    `c_b = max(|W_b|)` into `[-1, 1]`, mapped to the nearest level in `quant_table`,
    and bit-packed into `uint8`.

    If `weight.numel()` is not divisible by `blocksize`, the last block is zero-padded
    only for block reshaping; the unpadded `numel` is packed and restored via `shape`.

    Args:
        weight: Floating-point tensor of any shape to quantize.
        blocksize: Number of weights sharing each FP32 absmax constant `c` (default 64).
        quant_table: 1D sorted tensor of 16 quantization levels in `[-1, 1]`.

    Returns:
        `QuantizedWeight(packed, absmax, shape, blocksize)` where:
            - `packed`: 1D `uint8` tensor of length `ceil(weight.numel() / 2)`
            - `absmax`: 1D `float32` tensor of shape `(ceil(weight.numel() / blocksize),)`
            - `shape`: original `tuple(weight.shape)`
            - `blocksize`: block size used for quantization
    """
    if blocksize <= 0:
        raise ValueError(f"blocksize must be positive, got {blocksize}")
    if quant_table.shape != (16,):
        raise ValueError(f"quant_table must have shape (16,), got {tuple(quant_table.shape)}")

    orig_shape = tuple(weight.shape)
    numel = weight.numel()
    device = weight.device

    if numel == 0:
        return QuantizedWeight(
            packed=torch.empty(0, dtype=torch.uint8, device=device),
            absmax=torch.empty(0, dtype=torch.float32, device=device),
            shape=orig_shape,
            blocksize=blocksize,
        )

    flat = weight.detach().to(torch.float32).reshape(-1)
    num_blocks = math.ceil(numel / blocksize)
    padded_numel = num_blocks * blocksize
    if padded_numel > numel:
        pad = torch.zeros(padded_numel - numel, dtype=torch.float32, device=device)
        flat_padded = torch.cat([flat, pad], dim=0)
    else:
        flat_padded = flat

    blocks = flat_padded.view(num_blocks, blocksize)

    # Eq. (2): Block-wise absmax scaling constant c_i = max(|W_i|)
    absmax = blocks.abs().amax(dim=1)  # shape: (num_blocks,)
    safe_absmax = absmax.clamp(min=1e-12).unsqueeze(1)
    normalized = (blocks / safe_absmax).clamp(-1.0, 1.0)

    # Map each normalized weight in [-1, 1] to its nearest codebook entry.
    # Because quant_table is sorted ascending, midpoint bucketization is exact
    # and avoids materializing a (numel, 16) distance matrix.
    table = quant_table.to(device=device, dtype=torch.float32)
    midpoints = 0.5 * (table[:-1] + table[1:])
    indices = torch.bucketize(normalized.reshape(-1)[:numel], midpoints).to(torch.uint8)

    packed = pack_4bit(indices)
    return QuantizedWeight(
        packed=packed,
        absmax=absmax,
        shape=orig_shape,
        blocksize=blocksize,
    )


def dequantize_blockwise(
    packed: torch.Tensor,
    absmax: torch.Tensor,
    shape: tuple[int, ...],
    blocksize: int = 64,
    quant_table: torch.Tensor = NF4_QUANT_TABLE,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize packed 4-bit weights and FP32 block absmax constants back to `dtype`.

    Implements the inverse of block-wise NF4/FP4/Int4 quantization:
        `W_hat_b = quant_table[q_b] * absmax_b`

    Args:
        packed: 1D `uint8` tensor of packed 4-bit indices.
        absmax: 1D `float32` tensor of per-block scaling constants.
        shape: Target tensor shape to restore.
        blocksize: Block size used during quantization (default 64).
        quant_table: 1D tensor of 16 quantization levels matching quantization.
        dtype: Output compute dtype (default `torch.bfloat16`, matching QLoRA Section 3).

    Returns:
        Dequantized tensor of shape `shape` and dtype `dtype`.
    """
    numel = math.prod(shape) if len(shape) > 0 else 1
    device = packed.device

    if numel == 0:
        return torch.empty(shape, dtype=dtype, device=device)

    indices = unpack_4bit(packed, numel).to(torch.long)
    table = quant_table.to(device=device, dtype=torch.float32)
    values = table[indices]

    # Repeat each block's absmax across its `blocksize` weights (trimmed to `numel`).
    scales = absmax.to(device=device, dtype=torch.float32).repeat_interleave(blocksize)[:numel]
    dequantized = (values * scales).view(shape)
    return dequantized.to(dtype)
