"""Unit tests for Phase 2: Double Quantization of FP32 block constants."""

from __future__ import annotations

import pytest
import torch

from qlora.double_quant import (
    bits_per_parameter,
    dequantize_constants,
    dequantize_double_blockwise,
    quantize_constants,
    quantize_double_blockwise,
)
from qlora.nf4 import dequantize_blockwise, quantize_blockwise


class TestDoubleQuantConstants:
    @pytest.mark.parametrize("num_constants", [0, 1, 17, 255, 256, 257, 1024, 4096])
    def test_roundtrip_accuracy_and_shapes(self, num_constants: int) -> None:
        """Double-quantizing positive absmax constants preserves accuracy across arbitrary lengths."""
        gen = torch.Generator().manual_seed(100 + num_constants)
        # Realistic block absmax distribution for normal weights N(0, 0.02^2), B=64 -> ~0.04-0.08
        c2 = torch.abs(torch.randn(num_constants, generator=gen)) * 0.02 + 0.03

        state = quantize_constants(c2, blocksize=256)
        assert state.q_absmax.dtype == torch.int8
        assert state.q_absmax.shape == (num_constants,)
        assert state.c1_scales.dtype == torch.float32
        assert state.c1_scales.numel() == (num_constants + 255) // 256
        assert state.num_constants == num_constants

        c2_hat = dequantize_constants(state)
        assert c2_hat.dtype == torch.float32
        assert c2_hat.shape == (num_constants,)

        if num_constants > 0:
            # 8-bit centered quantization error should be tiny (< 1% of mean absmax)
            rel_err = (c2 - c2_hat).abs().mean().item() / c2.mean().item()
            assert rel_err < 0.01, f"Relative error too high: {rel_err:.5f}"
            assert torch.all(c2_hat >= 0.0)

    def test_mean_centering_invariance(self) -> None:
        """Shifting all constants by a large positive DC bias must not degrade precision."""
        torch.manual_seed(42)
        base = torch.rand(1024, dtype=torch.float32) * 0.05 + 0.05
        shifted = base + 10.0  # Large positive offset; without mean-centering this ruins 8-bit range

        s_base = quantize_constants(base, blocksize=256)
        s_shifted = quantize_constants(shifted, blocksize=256)

        err_base = (base - dequantize_constants(s_base)).abs().mean().item()
        err_shifted = (shifted - dequantize_constants(s_shifted)).abs().mean().item()

        # Because mean-centering removes the DC shift, absolute reconstruction error stays identical
        assert err_shifted == pytest.approx(err_base, rel=1e-2, abs=1e-5)

    def test_constant_tensor_zero_variance(self) -> None:
        """Identical absmax constants (zero variance after centering) reconstruct exactly."""
        c2 = torch.full((512,), 0.075, dtype=torch.float32)
        state = quantize_constants(c2, blocksize=256)
        c2_hat = dequantize_constants(state)
        assert torch.allclose(c2_hat, c2, atol=1e-6)
        assert not torch.isnan(c2_hat).any()


class TestDoubleQuantBitMath:
    def test_exact_paper_bits_per_parameter(self) -> None:
        """Verify QLoRA Section 3 math: 4.500 -> 4.127 bits/param (~0.373 bits/param savings)."""
        # Large tensor representing an LLM layer (e.g., 4096 x 4096 = 16,777,216 weights)
        n = 4096 * 4096

        bpp_no_dq = bits_per_parameter(n, blocksize1=64, blocksize2=256, double_quant=False)
        bpp_dq = bits_per_parameter(n, blocksize1=64, blocksize2=256, double_quant=True)

        assert bpp_no_dq == pytest.approx(4.5, abs=1e-6)
        # 4.0 + 8/64 + 32/(64*256) = 4.126953125
        expected_dq = 4.0 + 8.0 / 64.0 + 32.0 / (64.0 * 256.0)
        assert bpp_dq == pytest.approx(expected_dq, abs=1e-5)

        constant_overhead_dq = bpp_dq - 4.0
        assert constant_overhead_dq == pytest.approx(0.127, abs=5e-4)

        savings = bpp_no_dq - bpp_dq
        assert savings == pytest.approx(0.373, abs=5e-4)

    def test_invalid_args_raise(self) -> None:
        with pytest.raises(ValueError):
            bits_per_parameter(0)
        with pytest.raises(ValueError):
            bits_per_parameter(1024, blocksize1=0)


class TestDoubleQuantEndToEnd:
    def test_nf4_dq_matches_nf4_quality(self) -> None:
        """Adding Double Quantization to NF4 must degrade MSE by < 1%."""
        torch.manual_seed(7)
        w = torch.randn(512, 512, dtype=torch.float32) * 0.02

        q = quantize_blockwise(w, blocksize=64)
        w_nf4 = dequantize_blockwise(q.packed, q.absmax, q.shape, blocksize=64, dtype=torch.float32)

        dq = quantize_double_blockwise(w, blocksize1=64, blocksize2=256)
        w_dq = dequantize_double_blockwise(
            dq.packed, dq.dq_state, dq.shape, blocksize1=64, dtype=torch.float32
        )

        mse_nf4 = ((w - w_nf4) ** 2).mean().item()
        mse_dq = ((w - w_dq) ** 2).mean().item()

        # Double quantization adds virtually zero extra quantization error (< 1% relative MSE)
        assert abs(mse_dq - mse_nf4) / mse_nf4 < 0.01

    @pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS not available")
    def test_mps_double_quant_parity(self) -> None:
        """Double Quantization on MPS must match CPU reconstruction."""
        torch.manual_seed(123)
        w_cpu = torch.randn(256, 256, dtype=torch.float32) * 0.02
        w_mps = w_cpu.to("mps")

        dq_cpu = quantize_double_blockwise(w_cpu)
        dq_mps = quantize_double_blockwise(w_mps)

        hat_cpu = dequantize_double_blockwise(
            dq_cpu.packed, dq_cpu.dq_state, dq_cpu.shape, dtype=torch.float32
        )
        hat_mps = dequantize_double_blockwise(
            dq_mps.packed, dq_mps.dq_state, dq_mps.shape, dtype=torch.float32
        )
        assert torch.allclose(hat_cpu, hat_mps.cpu(), atol=1e-5)
