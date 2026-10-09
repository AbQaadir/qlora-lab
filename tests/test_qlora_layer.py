"""Unit tests for Phase 3: QLoRALinear custom autograd, memory savings, and model injection."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from qlora.layers import QLoRALinear
from qlora.model_utils import (
    inject_qlora,
    load_lora_adapters,
    save_lora_adapters,
    summarize_memory,
)


class _ToyTransformerBlock(nn.Module):
    """Minimal Transformer-like block mirroring Qwen2/LLaMA projection naming."""

    def __init__(self, hidden: int = 128, ffn: int = 256) -> None:
        super().__init__()
        self.q_proj = nn.Linear(hidden, hidden, bias=True)
        self.k_proj = nn.Linear(hidden, hidden, bias=False)
        self.v_proj = nn.Linear(hidden, hidden, bias=True)
        self.o_proj = nn.Linear(hidden, hidden, bias=False)
        self.gate_proj = nn.Linear(hidden, ffn, bias=False)
        self.up_proj = nn.Linear(hidden, ffn, bias=False)
        self.down_proj = nn.Linear(ffn, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.o_proj(self.q_proj(x) + self.k_proj(x) + self.v_proj(x))
        return h + self.down_proj(F.silu(self.gate_proj(h)) * self.up_proj(h))


class _ToyLM(nn.Module):
    def __init__(self, vocab: int = 64, hidden: int = 128, ffn: int = 256, n_layers: int = 2) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, hidden)
        self.layers = nn.ModuleList([_ToyTransformerBlock(hidden, ffn) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(hidden)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed_tokens(input_ids)
        for layer in self.layers:
            x = layer(x)
        return self.lm_head(self.norm(x))


class TestQLoRALinearAutograd:
    @pytest.mark.parametrize("double_quant", [True, False])
    @pytest.mark.parametrize("with_bias", [True, False])
    def test_zero_init_equivalence(self, double_quant: bool, with_bias: bool) -> None:
        """At step 0 (lora_B == 0), QLoRALinear output must exactly equal dequantized base linear."""
        torch.manual_seed(0)
        lin = nn.Linear(128, 64, bias=with_bias)
        qlin = QLoRALinear.from_linear(
            lin,
            r=8,
            alpha=16.0,
            dropout=0.0,
            double_quant=double_quant,
            compute_dtype=torch.float32,
        )

        x = torch.randn(4, 16, 128, dtype=torch.float32)
        y_qlora = qlin(x)

        w_dequant = qlin.dequantize_base_weight(dtype=torch.float32)
        y_ref = F.linear(x, w_dequant, qlin.bias)
        assert torch.allclose(y_qlora, y_ref, atol=1e-6)

    @pytest.mark.parametrize("double_quant", [True, False])
    def test_exact_gradient_match_against_reference_autograd(self, double_quant: bool) -> None:
        """Custom `_DequantLinearFn` gradients (dE/dX, dE/dA, dE/dB) must match standard PyTorch autograd."""
        torch.manual_seed(42)
        lin = nn.Linear(128, 64, bias=True)
        qlin = QLoRALinear.from_linear(
            lin,
            r=8,
            alpha=16.0,
            dropout=0.0,
            double_quant=double_quant,
            compute_dtype=torch.float32,
            adapter_dtype=torch.float32,
        )
        # Set non-zero lora_B so gradients flow through both branches
        with torch.no_grad():
            qlin.lora_B.normal_(0.0, 0.05)

        x1 = torch.randn(3, 10, 128, dtype=torch.float32, requires_grad=True)
        y1 = qlin(x1)
        loss1 = (y1 ** 2).mean()
        loss1.backward()

        # Reference using standard PyTorch autograd on the exact dequantized base weight
        x2 = x1.detach().clone().requires_grad_(True)
        w_ref = qlin.dequantize_base_weight(dtype=torch.float32).detach()
        bias_ref = qlin.bias.detach()
        a_ref = qlin.lora_A.detach().clone().requires_grad_(True)
        b_ref = qlin.lora_B.detach().clone().requires_grad_(True)

        y2 = F.linear(x2, w_ref, bias_ref) + F.linear(F.linear(x2, a_ref), b_ref) * qlin.scaling
        loss2 = (y2 ** 2).mean()
        loss2.backward()

        assert torch.allclose(y1, y2, atol=1e-6)
        assert torch.allclose(x1.grad, x2.grad, atol=1e-6)
        assert torch.allclose(qlin.lora_A.grad, a_ref.grad, atol=1e-6)
        assert torch.allclose(qlin.lora_B.grad, b_ref.grad, atol=1e-6)

    def test_no_16bit_base_weight_cached_in_autograd_graph(self) -> None:
        """Verify `_DequantLinearFn` discards dense 16-bit weights and only saves compact 4-bit buffers."""
        torch.manual_seed(7)
        in_f, out_f = 256, 256
        lin = nn.Linear(in_f, out_f, bias=False)
        qlin = QLoRALinear.from_linear(
            lin, r=0, dropout=0.0, double_quant=True, compute_dtype=torch.bfloat16
        )

        saved_in_graph: list[torch.Tensor] = []

        def pack_hook(t: torch.Tensor) -> torch.Tensor:
            saved_in_graph.append(t)
            return t

        def unpack_hook(t: torch.Tensor) -> torch.Tensor:
            return t

        x = torch.randn(2, 8, in_f, dtype=torch.bfloat16, requires_grad=True)
        with torch.autograd.graph.saved_tensors_hooks(pack_hook, unpack_hook):
            y = qlin(x)

        # Ensure NO dense (out_f, in_f) BF16/FP32 weight tensor was saved on the autograd graph
        for t in saved_in_graph:
            assert t.shape != (out_f, in_f), (
                f"Dense dequantized weight {t.shape} ({t.dtype}) was leaked into autograd saved_tensors!"
            )

        # Total bytes saved by the quantized base forward must stay strictly below FP16 weight size
        saved_bytes = sum(t.numel() * t.element_size() for t in saved_in_graph)
        fp16_weight_bytes = in_f * out_f * 2
        assert saved_bytes < fp16_weight_bytes * 0.35

        # Confirm backward still computes non-zero gradients for x
        y.sum().backward()
        assert x.grad is not None and x.grad.abs().sum().item() > 0

    def test_base_weights_are_frozen_buffers_not_parameters(self) -> None:
        lin = nn.Linear(128, 64, bias=True)
        qlin = QLoRALinear.from_linear(lin, r=8, double_quant=True)

        param_names = {name for name, _ in qlin.named_parameters()}
        assert param_names == {"lora_A", "lora_B"}
        for p in qlin.parameters():
            assert p.requires_grad is True

        for buf in qlin.buffers():
            assert buf.requires_grad is False

    @pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS not available")
    def test_mps_forward_backward_bf16(self) -> None:
        """QLoRALinear forward & backward execute cleanly in BF16 on Apple Silicon MPS."""
        torch.manual_seed(11)
        lin = nn.Linear(128, 64, bias=True).to("mps")
        qlin = QLoRALinear.from_linear(
            lin, r=8, alpha=16.0, dropout=0.0, double_quant=True, compute_dtype=torch.bfloat16
        )
        x = torch.randn(2, 16, 128, device="mps", dtype=torch.bfloat16, requires_grad=True)
        y = qlin(x)
        assert y.device.type == "mps"
        assert y.dtype == torch.bfloat16

        y.float().pow(2).mean().backward()
        assert x.grad is not None and not torch.isnan(x.grad).any()
        assert qlin.lora_A.grad is not None and not torch.isnan(qlin.lora_A.grad).any()
        assert qlin.lora_B.grad is not None and not torch.isnan(qlin.lora_B.grad).any()


class TestModelInjectionAndAdapters:
    def test_inject_all_linear_excludes_lm_head(self) -> None:
        """all_linear replaces all 14 Transformer linears (7 * 2 layers) while leaving lm_head untouched."""
        model = _ToyLM(n_layers=2)
        inject_qlora(model, r=8, alpha=16.0, target_modules="all_linear", compute_dtype=torch.float32)

        assert isinstance(model.lm_head, nn.Linear)
        assert not isinstance(model.lm_head, QLoRALinear)
        assert model.lm_head.weight.requires_grad is False
        assert model.embed_tokens.weight.requires_grad is False

        qlora_mods = [m for m in model.modules() if isinstance(m, QLoRALinear)]
        assert len(qlora_mods) == 14
        assert all(m.r == 8 for m in qlora_mods)

        # End-to-end forward + backward flows gradients ONLY to LoRA A/B
        ids = torch.randint(0, 64, (2, 8))
        logits = model(ids)
        logits.pow(2).mean().backward()

        trainable = [n for n, p in model.named_parameters() if p.requires_grad]
        assert len(trainable) == 28  # 14 layers * (lora_A, lora_B)
        assert all(n.endswith(("lora_A", "lora_B")) for n in trainable)
        for n, p in model.named_parameters():
            if p.requires_grad:
                assert p.grad is not None
            else:
                assert p.grad is None

    def test_inject_attention_only_vs_ffn_only_counts(self) -> None:
        """Verify preset layer targeting counts (Figure 2 presets)."""
        m_attn = _ToyLM(n_layers=2)
        inject_qlora(m_attn, r=8, target_modules="attention_only", compute_dtype=torch.float32)
        adapted_attn = [m for m in m_attn.modules() if isinstance(m, QLoRALinear) and m.r > 0]
        quant_only_attn = [m for m in m_attn.modules() if isinstance(m, QLoRALinear) and m.r == 0]
        assert len(adapted_attn) == 4  # q_proj, v_proj * 2 layers
        assert len(quant_only_attn) == 10  # remaining 5 projections * 2 layers quantized frozen

        m_ffn = _ToyLM(n_layers=2)
        inject_qlora(m_ffn, r=8, target_modules="ffn_only", compute_dtype=torch.float32)
        adapted_ffn = [m for m in m_ffn.modules() if isinstance(m, QLoRALinear) and m.r > 0]
        assert len(adapted_ffn) == 6  # gate, up, down * 2 layers

    def test_save_and_load_lora_adapters_roundtrip(self, tmp_path: Path) -> None:
        """Saved safetensors adapters reload identically and reproduce exact forward outputs."""
        torch.manual_seed(123)
        model1 = _ToyLM(n_layers=1)
        model2 = _ToyLM(n_layers=1)
        model2.load_state_dict(model1.state_dict())

        inject_qlora(model1, r=4, alpha=8.0, dropout=0.0, compute_dtype=torch.float32)
        inject_qlora(model2, r=4, alpha=8.0, dropout=0.0, compute_dtype=torch.float32)

        # Mutate LoRA weights on model1 (simulating training)
        with torch.no_grad():
            for name, p in model1.named_parameters():
                if p.requires_grad:
                    p.normal_(0.0, 0.1)

        adapter_dir = tmp_path / "adapters"
        save_lora_adapters(model1, adapter_dir, extra_metadata={"test_tag": "ok"})
        assert (adapter_dir / "adapters.safetensors").exists()
        assert (adapter_dir / "qlora_config.json").exists()

        cfg = load_lora_adapters(model2, adapter_dir)
        assert cfg["test_tag"] == "ok"

        ids = torch.randint(0, 64, (2, 6))
        with torch.no_grad():
            assert torch.allclose(model1(ids), model2(ids), atol=1e-6)

    def test_summarize_memory_reports_compression(self) -> None:
        model = _ToyLM(hidden=256, ffn=512, n_layers=2)
        inject_qlora(model, r=8, target_modules="all_linear", compute_dtype=torch.bfloat16)
        stats = summarize_memory(model, print_summary=False)

        assert stats["qlora_layers"] == 14
        assert stats["adapted_layers"] == 14
        assert stats["linear_compression_ratio"] > 3.0
        assert stats["trainable_pct"] > 0.0

    @pytest.mark.parametrize("quant_type", ["nf4", "fp4", "int4"])
    @pytest.mark.parametrize("double_quant", [True, False])
    def test_inject_qlora_all_quant_types_forward_backward(
        self, quant_type: str, double_quant: bool
    ) -> None:
        """Verify inject_qlora supports nf4, fp4, and int4 with and without Double Quantization."""
        from qlora.nf4 import QUANT_TABLES

        torch.manual_seed(7)
        model = _ToyLM(n_layers=1)
        inject_qlora(
            model,
            r=4,
            alpha=8.0,
            dropout=0.0,
            target_modules="all_linear",
            double_quant=double_quant,
            compute_dtype=torch.float32,
            quant_type=quant_type,
        )

        qlora_mods = [m for m in model.modules() if isinstance(m, QLoRALinear)]
        assert len(qlora_mods) == 7
        for mod in qlora_mods:
            assert mod.quant_type == quant_type
            assert torch.equal(mod.quant_table, QUANT_TABLES[quant_type])

        ids = torch.randint(0, 64, (2, 8))
        logits = model(ids)
        logits.pow(2).mean().backward()
        for name, p in model.named_parameters():
            if p.requires_grad:
                assert p.grad is not None and not torch.isnan(p.grad).any(), f"Bad grad on {name}"
