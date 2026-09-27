"""Unit tests for Phase 1: NF4 quantile derivation, 4-bit packing, and block-wise quantization."""

from __future__ import annotations

import pytest
import torch

from qlora.nf4 import (
    APPENDIX_E_NF4_VALUES,
    FP4_E2M1_TABLE,
    INT4_TABLE,
    NF4_QUANT_TABLE,
    compute_nf4_quantiles,
    dequantize_blockwise,
    pack_4bit,
    quantize_blockwise,
    unpack_4bit,
)


class TestNF4Quantiles:
    def test_matches_appendix_e_exact(self) -> None:
        """Derived scipy normal quantiles must match Dettmers et al. Appendix E to < 1e-6."""
        derived = compute_nf4_quantiles()
        expected = torch.tensor(APPENDIX_E_NF4_VALUES, dtype=torch.float32)

        assert derived.shape == (16,)
        assert derived.dtype == torch.float32
        max_err = (derived - expected).abs().max().item()
        assert max_err < 1e-6, f"Max error vs Appendix E too large: {max_err:.3e}"

    def test_exact_zero_and_bounds(self) -> None:
        """NF4 must include exact 0.0, endpoints -1.0 and +1.0, and asymmetric bin counts."""
        table = compute_nf4_quantiles()

        assert table[0].item() == pytest.approx(-1.0, abs=1e-7)
        assert table[-1].item() == pytest.approx(1.0, abs=1e-7)
        assert (table == 0.0).sum().item() == 1
        assert table[7].item() == 0.0

        # Asymmetric split: 7 strictly negative + 1 zero + 8 strictly positive = 16
        assert (table < 0.0).sum().item() == 7
        assert (table > 0.0).sum().item() == 8
        # Strictly ascending
        assert torch.all(table[1:] > table[:-1])

    def test_invalid_offset_raises(self) -> None:
        with pytest.raises(ValueError):
            compute_nf4_quantiles(offset=0.5)
        with pytest.raises(ValueError):
            compute_nf4_quantiles(offset=1.0)


class TestBitPacking:
    @pytest.mark.parametrize("numel", [0, 1, 2, 7, 16, 63, 64, 65, 1024, 1025])
    def test_pack_unpack_roundtrip(self, numel: int) -> None:
        """Bit-packing must round-trip losslessly for both even and odd element counts."""
        gen = torch.Generator().manual_seed(1234 + numel)
        indices = torch.randint(0, 16, (numel,), generator=gen, dtype=torch.uint8)

        packed = pack_4bit(indices)
        assert packed.dtype == torch.uint8
        assert packed.numel() == (numel + 1) // 2

        unpacked = unpack_4bit(packed, numel)
        assert unpacked.dtype == torch.uint8
        assert unpacked.shape == (numel,)
        assert torch.equal(unpacked, indices)

    def test_pack_nibble_layout(self) -> None:
        """Verify high/low nibble ordering: packed[i] = (indices[2i] << 4) | indices[2i+1]."""
        indices = torch.tensor([0xA, 0x5, 0xF, 0x0, 0x3], dtype=torch.uint8)
        packed = pack_4bit(indices)
        assert packed.tolist() == [0xA5, 0xF0, 0x30]
        assert unpack_4bit(packed, 5).tolist() == [0xA, 0x5, 0xF, 0x0, 0x3]

    def test_pack_out_of_range_raises(self) -> None:
        with pytest.raises(ValueError):
            pack_4bit(torch.tensor([0, 16], dtype=torch.int32))
        with pytest.raises(ValueError):
            pack_4bit(torch.tensor([-1, 3], dtype=torch.int32))


class TestBlockwiseQuantization:
    @pytest.mark.parametrize("shape", [(64,), (128, 64), (100, 37), (17,)])
    def test_shapes_and_memory_compression(self, shape: tuple[int, ...]) -> None:
        """Quantize/dequantize handles divisible and non-divisible shapes cleanly."""
        torch.manual_seed(0)
        w = torch.randn(shape, dtype=torch.float32)
        q = quantize_blockwise(w, blocksize=64, quant_table=NF4_QUANT_TABLE)

        numel = w.numel()
        assert q.packed.dtype == torch.uint8
        assert q.packed.numel() == (numel + 1) // 2
        assert q.absmax.dtype == torch.float32
        assert q.absmax.numel() == (numel + 63) // 64
        assert q.shape == shape

        w_hat = dequantize_blockwise(
            q.packed, q.absmax, q.shape, blocksize=q.blocksize, dtype=torch.float32
        )
        assert w_hat.shape == shape
        assert w_hat.dtype == torch.float32

        # Default compute dtype is bfloat16
        w_bf16 = dequantize_blockwise(q.packed, q.absmax, q.shape, blocksize=q.blocksize)
        assert w_bf16.dtype == torch.bfloat16

    def test_zero_tensor_exact_reconstruction(self) -> None:
        """An all-zero tensor must quantize and dequantize to exact zeros without NaN."""
        w = torch.zeros(128, 64, dtype=torch.float32)
        q = quantize_blockwise(w, blocksize=64)
        w_hat = dequantize_blockwise(q.packed, q.absmax, q.shape, dtype=torch.float32)
        assert torch.all(w_hat == 0.0)
        assert not torch.isnan(w_hat).any()

    def test_nf4_beats_fp4_beats_int4_on_normal_weights(self) -> None:
        """On N(0, sigma^2) weights, NF4 must achieve lower MSE than FP4, which beats Int4."""
        torch.manual_seed(42)
        w = torch.randn(512, 512, dtype=torch.float32) * 0.02

        mses = {}
        for name, table in [
            ("nf4", NF4_QUANT_TABLE),
            ("fp4", FP4_E2M1_TABLE),
            ("int4", INT4_TABLE),
        ]:
            q = quantize_blockwise(w, blocksize=64, quant_table=table)
            w_hat = dequantize_blockwise(
                q.packed, q.absmax, q.shape, blocksize=64, quant_table=table, dtype=torch.float32
            )
            mses[name] = ((w - w_hat) ** 2).mean().item()

        assert mses["nf4"] < mses["fp4"] < mses["int4"], (
            f"Expected NF4 < FP4 < INT4 MSE, got {mses}"
        )

    def test_blockwise_mitigates_outliers(self) -> None:
        """Block-wise quantization (B=64) must dramatically outperform per-tensor quantization under outliers."""
        torch.manual_seed(7)
        w = torch.randn(256, 256, dtype=torch.float32)
        # Inject a single 50x outlier into block 0
        w[0, 0] = 50.0

        q_block = quantize_blockwise(w, blocksize=64, quant_table=NF4_QUANT_TABLE)
        w_block = dequantize_blockwise(
            q_block.packed, q_block.absmax, q_block.shape, blocksize=64, dtype=torch.float32
        )

        q_tensor = quantize_blockwise(w, blocksize=w.numel(), quant_table=NF4_QUANT_TABLE)
        w_tensor = dequantize_blockwise(
            q_tensor.packed,
            q_tensor.absmax,
            q_tensor.shape,
            blocksize=w.numel(),
            dtype=torch.float32,
        )

        # Compare error on the non-outlier entries
        mask = torch.ones_like(w, dtype=torch.bool)
        mask[0, 0] = False
        mse_block = ((w[mask] - w_block[mask]) ** 2).mean().item()
        mse_tensor = ((w[mask] - w_tensor[mask]) ** 2).mean().item()

        assert mse_block < mse_tensor * 0.05, (
            f"Block-wise MSE ({mse_block:.6f}) should be << per-tensor MSE ({mse_tensor:.6f})"
        )

    @pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS not available")
    def test_mps_device_parity(self) -> None:
        """Quantize/dequantize on Apple Silicon MPS must match CPU output."""
        torch.manual_seed(99)
        w_cpu = torch.randn(128, 64, dtype=torch.float32)
        w_mps = w_cpu.to("mps")

        q_cpu = quantize_blockwise(w_cpu, blocksize=64)
        q_mps = quantize_blockwise(w_mps, blocksize=64)

        assert torch.equal(q_cpu.packed, q_mps.packed.cpu())
        assert torch.allclose(q_cpu.absmax, q_mps.absmax.cpu(), atol=1e-6)

        hat_cpu = dequantize_blockwise(q_cpu.packed, q_cpu.absmax, q_cpu.shape, dtype=torch.float32)
        hat_mps = dequantize_blockwise(q_mps.packed, q_mps.absmax, q_mps.shape, dtype=torch.float32)
        assert torch.allclose(hat_cpu, hat_mps.cpu(), atol=1e-6)
