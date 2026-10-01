"""QLoRALinear layer with on-the-fly NF4/DQ dequantization in custom autograd.

Implements Equations (5) and (6) of:
    Dettmers et al. (2023), "QLoRA: Efficient Finetuning of Quantized LLMs"
    https://arxiv.org/abs/2305.14314

Forward (Eq. 5):
    Y^{BF16} = X^{BF16} * doubleDequant(c1^{FP32}, c2^{8-bit}, W^{NF4})^T
             + (alpha / r) * X^{BF16} * L1^{BF16} * L2^{BF16}

Backward (Eq. 6):
    Base weights W^{NF4} remain frozen; we NEVER cache the 16-bit dequantized weight
    between forward and backward. Instead, `_DequantLinearFn.backward` re-dequantizes
    W^{NF4} -> W^{BF16} on the fly solely to compute dE/dX = (dE/dY) * W^{BF16} so
    gradients flow accurately to upstream LoRA adapters, and immediately discards it.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .double_quant import (
    DoubleQuantState,
    dequantize_double_blockwise,
    quantize_double_blockwise,
)
from .nf4 import (
    QUANT_TABLES,
    dequantize_blockwise,
    quantize_blockwise,
)


def _dequantize_for_compute(
    packed_weight: torch.Tensor,
    absmax_or_q: torch.Tensor,
    c1_scales: torch.Tensor | None,
    offset: torch.Tensor | None,
    quant_table: torch.Tensor,
    weight_shape: tuple[int, int],
    blocksize1: int,
    blocksize2: int,
    double_quant: bool,
    compute_dtype: torch.dtype,
) -> torch.Tensor:
    """Reconstruct dense `(out_features, in_features)` weight in `compute_dtype` on the fly."""
    if double_quant:
        assert c1_scales is not None and offset is not None
        dq_state = DoubleQuantState(
            q_absmax=absmax_or_q,
            c1_scales=c1_scales,
            offset=offset,
            blocksize2=blocksize2,
            num_constants=absmax_or_q.numel(),
        )
        return dequantize_double_blockwise(
            packed=packed_weight,
            dq_state=dq_state,
            shape=weight_shape,
            blocksize1=blocksize1,
            quant_table=quant_table,
            dtype=compute_dtype,
        )
    return dequantize_blockwise(
        packed=packed_weight,
        absmax=absmax_or_q,
        shape=weight_shape,
        blocksize=blocksize1,
        quant_table=quant_table,
        dtype=compute_dtype,
    )


class _DequantLinearFn(torch.autograd.Function):
    """Memory-efficient autograd function for the frozen 4-bit quantized linear path.

    Key invariant: The dense 16-bit dequantized weight matrix `W_dequant` is NEVER
    saved in `ctx`. Only the compact 4-bit packed weights and quantization constants
    are retained for backward, where `W_dequant` is recomputed on the fly to compute
    `grad_x = grad_output @ W_dequant` and immediately freed.
    """

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        x: torch.Tensor,
        packed_weight: torch.Tensor,
        absmax_or_q: torch.Tensor,
        c1_scales: torch.Tensor | None,
        offset: torch.Tensor | None,
        bias: torch.Tensor | None,
        quant_table: torch.Tensor,
        weight_shape: tuple[int, int],
        blocksize1: int,
        blocksize2: int,
        double_quant: bool,
        compute_dtype: torch.dtype,
    ) -> torch.Tensor:
        # Save ONLY compact 4-bit quantized buffers (never the dequantized 16-bit weight,
        # and never `x`, since frozen base weights require no dE/dW computation).
        ctx.save_for_backward(packed_weight, absmax_or_q, c1_scales, offset, quant_table)
        ctx.weight_shape = weight_shape
        ctx.blocksize1 = blocksize1
        ctx.blocksize2 = blocksize2
        ctx.double_quant = double_quant
        ctx.compute_dtype = compute_dtype
        ctx.input_dtype = x.dtype

        w_dequant = _dequantize_for_compute(
            packed_weight=packed_weight,
            absmax_or_q=absmax_or_q,
            c1_scales=c1_scales,
            offset=offset,
            quant_table=quant_table,
            weight_shape=weight_shape,
            blocksize1=blocksize1,
            blocksize2=blocksize2,
            double_quant=double_quant,
            compute_dtype=compute_dtype,
        )
        bias_c = bias.to(compute_dtype) if bias is not None else None
        out = F.linear(x.to(compute_dtype), w_dequant, bias_c)

        # Explicitly release temporary dense weight before returning.
        del w_dequant
        return out.to(x.dtype)

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any,
        grad_output: torch.Tensor,
    ) -> tuple[torch.Tensor | None, ...]:
        if not ctx.needs_input_grad[0]:
            return (None,) * 12

        packed_weight, absmax_or_q, c1_scales, offset, quant_table = ctx.saved_tensors
        w_dequant = _dequantize_for_compute(
            packed_weight=packed_weight,
            absmax_or_q=absmax_or_q,
            c1_scales=c1_scales,
            offset=offset,
            quant_table=quant_table,
            weight_shape=ctx.weight_shape,
            blocksize1=ctx.blocksize1,
            blocksize2=ctx.blocksize2,
            double_quant=ctx.double_quant,
            compute_dtype=ctx.compute_dtype,
        )

        # Forward computed Y = X @ W^T, so dE/dX = (dE/dY) @ W.
        grad_x = torch.matmul(grad_output.to(ctx.compute_dtype), w_dequant)
        del w_dequant

        # Gradients are returned ONLY for `x`; all frozen weight buffers receive None.
        return (
            grad_x.to(ctx.input_dtype),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


class QLoRALinear(nn.Module):
    """Drop-in replacement for `nn.Linear` with frozen 4-bit NF4 (+DQ) base and LoRA adapters."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        r: int = 64,
        alpha: float = 16.0,
        dropout: float = 0.1,
        blocksize1: int = 64,
        blocksize2: int = 256,
        double_quant: bool = True,
        compute_dtype: torch.dtype = torch.bfloat16,
        adapter_dtype: torch.dtype = torch.float32,
        quant_type: str = "nf4",
    ) -> None:
        super().__init__()
        if quant_type not in QUANT_TABLES:
            raise ValueError(f"Unsupported quant_type '{quant_type}'. Choose from {list(QUANT_TABLES)}")
        if r < 0:
            raise ValueError(f"LoRA rank r must be >= 0, got {r}")
        if tuple(weight.shape) != (out_features, in_features):
            raise ValueError(
                f"Weight shape {tuple(weight.shape)} does not match ({out_features}, {in_features})"
            )

        self.in_features = in_features
        self.out_features = out_features
        self.r = r
        self.alpha = alpha
        self.scaling = (alpha / r) if r > 0 else 0.0
        self.blocksize1 = blocksize1
        self.blocksize2 = blocksize2
        self.double_quant = double_quant
        self.compute_dtype = compute_dtype
        self.adapter_dtype = adapter_dtype
        self.quant_type = quant_type

        device = weight.device
        quant_table = QUANT_TABLES[quant_type].to(device=device, dtype=torch.float32)
        self.register_buffer("quant_table", quant_table)

        # Quantize and freeze base weights as non-trainable buffers
        with torch.no_grad():
            if double_quant:
                dq = quantize_double_blockwise(
                    weight,
                    blocksize1=blocksize1,
                    blocksize2=blocksize2,
                    quant_table=quant_table,
                )
                self.register_buffer("weight_packed", dq.packed)
                self.register_buffer("dq_q_absmax", dq.dq_state.q_absmax)
                self.register_buffer("dq_c1_scales", dq.dq_state.c1_scales)
                self.register_buffer("dq_offset", dq.dq_state.offset)
                self.register_buffer("weight_absmax", None)
            else:
                q = quantize_blockwise(weight, blocksize=blocksize1, quant_table=quant_table)
                self.register_buffer("weight_packed", q.packed)
                self.register_buffer("weight_absmax", q.absmax)
                self.register_buffer("dq_q_absmax", None)
                self.register_buffer("dq_c1_scales", None)
                self.register_buffer("dq_offset", None)

            if bias is not None:
                self.register_buffer("bias", bias.detach().to(device=device, dtype=compute_dtype).clone())
            else:
                self.register_buffer("bias", None)

        # Trainable LoRA adapters: A (Kaiming uniform), B (zeros -> exact identity at init)
        self.lora_dropout = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()
        if r > 0:
            self.lora_A = nn.Parameter(torch.empty((r, in_features), device=device, dtype=adapter_dtype))
            self.lora_B = nn.Parameter(torch.zeros((out_features, r), device=device, dtype=adapter_dtype))
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        else:
            self.register_parameter("lora_A", None)
            self.register_parameter("lora_B", None)

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        r: int = 64,
        alpha: float = 16.0,
        dropout: float = 0.1,
        blocksize1: int = 64,
        blocksize2: int = 256,
        double_quant: bool = True,
        compute_dtype: torch.dtype = torch.bfloat16,
        adapter_dtype: torch.dtype = torch.float32,
        quant_type: str = "nf4",
    ) -> QLoRALinear:
        """Convert an existing `nn.Linear` module into a quantized `QLoRALinear`."""
        return cls(
            in_features=linear.in_features,
            out_features=linear.out_features,
            weight=linear.weight.detach(),
            bias=linear.bias.detach() if linear.bias is not None else None,
            r=r,
            alpha=alpha,
            dropout=dropout,
            blocksize1=blocksize1,
            blocksize2=blocksize2,
            double_quant=double_quant,
            compute_dtype=compute_dtype,
            adapter_dtype=adapter_dtype,
            quant_type=quant_type,
        )

    def dequantize_base_weight(self, dtype: torch.dtype | None = None) -> torch.Tensor:
        """Utility to materialize the frozen base weight (for testing / inspection only)."""
        target_dtype = dtype if dtype is not None else self.compute_dtype
        absmax_or_q = self.dq_q_absmax if self.double_quant else self.weight_absmax
        assert absmax_or_q is not None
        return _dequantize_for_compute(
            packed_weight=self.weight_packed,
            absmax_or_q=absmax_or_q,
            c1_scales=self.dq_c1_scales,
            offset=self.dq_offset,
            quant_table=self.quant_table,
            weight_shape=(self.out_features, self.in_features),
            blocksize1=self.blocksize1,
            blocksize2=self.blocksize2,
            double_quant=self.double_quant,
            compute_dtype=target_dtype,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        absmax_or_q = self.dq_q_absmax if self.double_quant else self.weight_absmax
        base_out = _DequantLinearFn.apply(
            x,
            self.weight_packed,
            absmax_or_q,
            self.dq_c1_scales,
            self.dq_offset,
            self.bias,
            self.quant_table,
            (self.out_features, self.in_features),
            self.blocksize1,
            self.blocksize2,
            self.double_quant,
            self.compute_dtype,
        )

        if self.r > 0 and self.lora_A is not None and self.lora_B is not None:
            x_dropped = self.lora_dropout(x.to(self.compute_dtype))
            lora_hidden = F.linear(x_dropped, self.lora_A.to(self.compute_dtype))
            lora_out = F.linear(lora_hidden, self.lora_B.to(self.compute_dtype)) * self.scaling
            return (base_out.to(self.compute_dtype) + lora_out).to(x.dtype)

        return base_out

    def memory_bytes(self) -> dict[str, float]:
        """Report exact byte storage for this quantized layer vs. its FP16 equivalent."""
        base_weight_bytes = self.weight_packed.numel() * self.weight_packed.element_size()
        if self.double_quant:
            assert (
                self.dq_q_absmax is not None
                and self.dq_c1_scales is not None
                and self.dq_offset is not None
            )
            quant_const_bytes = (
                self.dq_q_absmax.numel() * self.dq_q_absmax.element_size()
                + self.dq_c1_scales.numel() * self.dq_c1_scales.element_size()
                + self.dq_offset.numel() * self.dq_offset.element_size()
            )
        else:
            assert self.weight_absmax is not None
            quant_const_bytes = self.weight_absmax.numel() * self.weight_absmax.element_size()

        bias_bytes = (
            self.bias.numel() * self.bias.element_size() if self.bias is not None else 0
        )
        lora_bytes = 0
        if self.lora_A is not None and self.lora_B is not None:
            lora_bytes = (
                self.lora_A.numel() * self.lora_A.element_size()
                + self.lora_B.numel() * self.lora_B.element_size()
            )

        quantized_base_bytes = base_weight_bytes + quant_const_bytes + bias_bytes
        total_bytes = quantized_base_bytes + lora_bytes
        fp16_equiv_bytes = self.in_features * self.out_features * 2 + bias_bytes

        return {
            "base_weight_bytes": float(base_weight_bytes),
            "quant_const_bytes": float(quant_const_bytes),
            "bias_bytes": float(bias_bytes),
            "lora_bytes": float(lora_bytes),
            "quantized_base_bytes": float(quantized_base_bytes),
            "total_bytes": float(total_bytes),
            "fp16_equivalent_bytes": float(fp16_equiv_bytes),
            "base_compression_ratio": fp16_equiv_bytes / max(quantized_base_bytes, 1),
        }

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, r={self.r}, alpha={self.alpha}, "
            f"quant_type={self.quant_type!r}, double_quant={self.double_quant}, "
            f"compute_dtype={self.compute_dtype}"
        )
