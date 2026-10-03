#!/usr/bin/env python3
"""Phase 4 Memory Benchmark: 16-bit Full FT vs. 16-bit LoRA vs. 4-bit QLoRA (NF4 + DQ + GC).

Parallels Figure 1 and Figure 6 of Dettmers et al. (2023):
  - Panel A: Measured memory footprint on Apple Silicon M5 Pro running real forward +
    backward + AdamW step on `Qwen/Qwen2.5-0.5B` (broken down by weights, gradients,
    optimizer states, and activations/peak MPS allocation).
  - Panel B: Analytical memory scaling from 0.5B to 65B models showing why 4-bit QLoRA
    makes 7B-33B finetuning feasible on 24 GB Apple Silicon Unified Memory and 65B
    feasible on a single 48 GB GPU.

Saves `outputs/02_memory_breakdown.png`.
"""

from __future__ import annotations

import argparse
import gc
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM

from qlora.layers import QLoRALinear
from qlora.model_utils import inject_qlora


def _sync_and_clear(device: torch.device) -> None:
    gc.collect()
    if device.type == "mps":
        torch.mps.synchronize()
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def _current_device_mb(device: torch.device) -> float:
    if device.type == "mps":
        torch.mps.synchronize()
        return torch.mps.current_allocated_memory() / (1024.0 * 1024.0)
    if device.type == "cuda":
        torch.cuda.synchronize()
        return torch.cuda.memory_allocated() / (1024.0 * 1024.0)
    return 0.0


def _measure_tensor_breakdown_mb(model: nn.Module, optimizer: torch.optim.Optimizer) -> dict[str, float]:
    """Exact byte accounting of model weights/buffers, gradients, and AdamW states."""
    mb = 1024.0 * 1024.0
    seen_ptrs: set[int] = set()

    weight_bytes = 0
    grad_bytes = 0
    for p in model.parameters():
        if p.data_ptr() not in seen_ptrs:
            seen_ptrs.add(p.data_ptr())
            weight_bytes += p.numel() * p.element_size()
        if p.grad is not None:
            grad_bytes += p.grad.numel() * p.grad.element_size()

    for b in model.buffers():
        if b is not None and b.data_ptr() not in seen_ptrs:
            seen_ptrs.add(b.data_ptr())
            weight_bytes += b.numel() * b.element_size()

    opt_bytes = 0
    for state in optimizer.state.values():
        for v in state.values():
            if isinstance(v, torch.Tensor):
                opt_bytes += v.numel() * v.element_size()

    return {
        "weights_mb": weight_bytes / mb,
        "gradients_mb": grad_bytes / mb,
        "optimizer_mb": opt_bytes / mb,
    }


def _inject_bf16_lora_only(model: nn.Module, r: int = 64, alpha: float = 16.0) -> nn.Module:
    """Freeze base BF16 weights and attach lightweight BF16/FP32 LoRA adapters (no 4-bit quant)."""

    class _BF16LoRALinear(nn.Module):
        def __init__(self, base: nn.Linear, rank: int, alpha_val: float) -> None:
            super().__init__()
            self.base = base
            self.base.weight.requires_grad = False
            if self.base.bias is not None:
                self.base.bias.requires_grad = False
            self.scaling = alpha_val / rank
            dev = base.weight.device
            self.lora_A = nn.Parameter(torch.randn(rank, base.in_features, device=dev, dtype=torch.float32) * 0.01)
            self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, device=dev, dtype=torch.float32))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            base_out = self.base(x)
            lora_out = torch.nn.functional.linear(
                torch.nn.functional.linear(x, self.lora_A.to(x.dtype)),
                self.lora_B.to(x.dtype),
            ) * self.scaling
            return base_out + lora_out

    for p in model.parameters():
        p.requires_grad = False

    replacements: list[tuple[nn.Module, str, nn.Linear]] = []
    for full_name, mod in list(model.named_modules()):
        if isinstance(mod, nn.Linear) and "lm_head" not in full_name:
            parts = full_name.split(".")
            parent = model
            for part in parts[:-1]:
                parent = getattr(parent, part)
            replacements.append((parent, parts[-1], mod))

    for parent, leaf, lin in replacements:
        setattr(parent, leaf, _BF16LoRALinear(lin, r, alpha))
    return model


def benchmark_regime(
    regime: str,
    model_id: str,
    device: torch.device,
    batch_size: int = 2,
    seq_len: int = 256,
    r: int = 64,
) -> dict[str, float]:
    """Run one full training step (forward + backward + AdamW step) and measure memory."""
    _sync_and_clear(device)
    baseline_mb = _current_device_mb(device)

    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16)
    model.config.use_cache = False

    if regime == "16-bit Full FT":
        # Standard mixed-precision full fine-tuning (weights in FP32/BF16 trainable)
        model = model.to(device=device, dtype=torch.bfloat16)
        for p in model.parameters():
            p.requires_grad = True
    elif regime == "16-bit LoRA":
        model = model.to(device=device, dtype=torch.bfloat16)
        _inject_bf16_lora_only(model, r=r, alpha=16.0)
    elif regime == "4-bit QLoRA\n(NF4+DQ+GC)":
        # Quantize on CPU first to avoid peaking BF16+NF4 simultaneously on MPS
        inject_qlora(
            model,
            r=r,
            alpha=16.0,
            dropout=0.0,
            target_modules="all_linear",
            double_quant=True,
            compute_dtype=torch.bfloat16,
            adapter_dtype=torch.float32,
        )
        if hasattr(model, "activation_checkpointing_enable"):
            model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
        else:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model = model.to(device=device)
    else:
        raise ValueError(f"Unknown regime: {regime}")

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=2e-4, betas=(0.9, 0.999))

    # Enable input grads when gradient checkpointing is active on frozen embeddings
    if regime.startswith("4-bit QLoRA"):
        model.enable_input_require_grads()

    input_ids = torch.randint(10, 1000, (batch_size, seq_len), device=device)
    labels = input_ids.clone()

    # Step 1 (warm-up): materializes persistent AdamW optimizer states (m_t, v_t)
    optimizer.zero_grad(set_to_none=True)
    loss_warm = model(input_ids=input_ids, labels=labels).loss
    loss_warm.backward()
    optimizer.step()
    del loss_warm
    _sync_and_clear(device)

    # Step 2 (steady-state measurement): optimizer states are live during forward/backward
    optimizer.zero_grad(set_to_none=True)
    before_fwd_mb = max(0.0, _current_device_mb(device) - baseline_mb)

    outputs = model(input_ids=input_ids, labels=labels)
    loss = outputs.loss
    after_fwd_mb = max(0.0, _current_device_mb(device) - baseline_mb)
    forward_activ_mb = max(0.0, after_fwd_mb - before_fwd_mb)

    loss.backward()
    after_bwd_mb = max(0.0, _current_device_mb(device) - baseline_mb)

    optimizer.step()
    after_step_mb = max(0.0, _current_device_mb(device) - baseline_mb)

    breakdown = _measure_tensor_breakdown_mb(model, optimizer)
    peak_mps_mb = max(after_fwd_mb, after_bwd_mb, after_step_mb)
    static_mb = breakdown["weights_mb"] + breakdown["gradients_mb"] + breakdown["optimizer_mb"]
    activations_mb = forward_activ_mb

    result = {
        "weights_mb": breakdown["weights_mb"],
        "gradients_mb": breakdown["gradients_mb"],
        "optimizer_mb": breakdown["optimizer_mb"],
        "activations_mb": activations_mb,
        "total_measured_mb": static_mb + activations_mb,
        "peak_mps_mb": peak_mps_mb,
        "trainable_params": float(sum(p.numel() for p in trainable_params)),
    }

    del optimizer, model, outputs, loss, input_ids, labels
    _sync_and_clear(device)
    return result


def analytical_scaling_gb() -> dict[str, dict[str, float]]:
    """Analytical memory footprint (GB) across LLM scales (paralleling Dettmers et al. Fig. 1 & 6).

    Assumptions (standard Transformer training with seq_len=512, micro-batch=1):
      - 16-bit Full FT (AdamW FP32 states + master weights + BF16 weights + grads): ~16 B/param + activations
      - 16-bit LoRA (BF16 frozen base + ~2% LoRA adapters + AdamW states + GC): ~2.25 B/param + activations
      - 4-bit QLoRA (4.127 bits/param NF4+DQ + ~2% LoRA + AdamW states + GC): ~0.77 B/param + activations
    """
    scales = [
        ("0.5B", 0.5),
        ("3B", 3.0),
        ("7B", 7.0),
        ("13B", 13.0),
        ("33B", 33.0),
        ("65B", 65.0),
    ]
    results: dict[str, dict[str, float]] = {}
    for label, b_params in scales:
        n = b_params * 1e9
        gb = 1024.0 ** 3
        # Full FT: 2B weights + 4B FP32 master + 2B grads + 8B AdamW moments + ~8% activations
        full_ft = (n * 16.0) / gb + 0.15 * b_params + 0.4
        # 16-bit LoRA (r=64, ~2% trainable, with GC): 2B base + 0.02*12B LoRA+opt + activations
        lora_16 = (n * 2.0 + n * 0.02 * 12.0) / gb + 0.06 * b_params + 0.3
        # 4-bit QLoRA (NF4+DQ = 4.127 bits = 0.516 B/param + 0.02*12B LoRA+opt + GC activations)
        qlora_4 = (n * (4.127 / 8.0) + n * 0.02 * 12.0) / gb + 0.05 * b_params + 0.25
        results[label] = {
            "16-bit Full FT": full_ft,
            "16-bit LoRA": lora_16,
            "4-bit QLoRA (NF4+DQ)": qlora_4,
        }
    return results


def plot_memory_breakdown(
    measured: dict[str, dict[str, float]],
    scaling: dict[str, dict[str, float]],
    out_path: Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.6), dpi=150)
    fig.suptitle(
        "QLoRA Memory Footprint: Measured on Apple M5 Pro & Scaling to 65B Models",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: Measured breakdown on Qwen2.5-0.5B
    regimes = list(measured.keys())
    x = np.arange(len(regimes))
    w_mb = np.array([measured[r]["weights_mb"] for r in regimes])
    g_mb = np.array([measured[r]["gradients_mb"] for r in regimes])
    o_mb = np.array([measured[r]["optimizer_mb"] for r in regimes])
    a_mb = np.array([measured[r]["activations_mb"] for r in regimes])

    width = 0.52
    ax1.bar(x, w_mb, width, label="Model Weights (+4-bit consts)", color="#4C78A8")
    ax1.bar(x, g_mb, width, bottom=w_mb, label="Gradients", color="#F58518")
    ax1.bar(x, o_mb, width, bottom=w_mb + g_mb, label="AdamW Optimizer States", color="#E45756")
    ax1.bar(x, a_mb, width, bottom=w_mb + g_mb + o_mb, label="Activations / Workspace", color="#72B7B2")

    totals = w_mb + g_mb + o_mb + a_mb
    for idx, tot in enumerate(totals):
        saving = ""
        if idx > 0 and totals[0] > 0:
            pct = 100.0 * (1.0 - tot / totals[0])
            saving = f"\n(-{pct:.0f}%)"
        ax1.text(
            idx,
            tot + max(totals) * 0.02,
            f"{tot:,.0f} MB{saving}",
            ha="center",
            va="bottom",
            fontsize=9.2,
            fontweight="bold",
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(regimes, fontsize=9.5)
    ax1.set_ylim(0, max(totals) * 1.22)
    ax1.set_ylabel("Memory (MB)")
    ax1.set_title("A. Measured Qwen2.5-0.5B Training Step (MPS, B=2, L=256)", fontweight="bold")
    ax1.legend(loc="upper right", fontsize=8.5, frameon=True)

    # Panel B: Analytical scaling from 0.5B to 65B (log scale)
    scales = list(scaling.keys())
    sx = np.arange(len(scales))
    bar_w = 0.26
    full_vals = [scaling[s]["16-bit Full FT"] for s in scales]
    lora_vals = [scaling[s]["16-bit LoRA"] for s in scales]
    qlora_vals = [scaling[s]["4-bit QLoRA (NF4+DQ)"] for s in scales]

    ax2.bar(sx - bar_w, full_vals, bar_w, label="16-bit Full FT", color="#E45756")
    ax2.bar(sx, lora_vals, bar_w, label="16-bit LoRA", color="#F58518")
    ax2.bar(sx + bar_w, qlora_vals, bar_w, label="4-bit QLoRA (NF4+DQ)", color="#2E86AB")

    ax2.axhline(24.0, color="#2CA02C", linestyle="--", linewidth=1.5, label="24 GB Apple Silicon Unified Memory")
    ax2.axhline(48.0, color="#6C757D", linestyle=":", linewidth=1.4, label="48 GB Single GPU (QLoRA Paper Fig. 1)")

    ax2.set_yscale("log")
    ax2.set_xticks(sx)
    ax2.set_xticklabels(scales, fontsize=9.5)
    ax2.set_ylim(0.4, 2200)
    ax2.set_ylabel("Estimated Training Memory (GB, log scale)")
    ax2.set_title("B. Memory Scaling Across LLM Sizes (Fig. 1 & Fig. 6)", fontweight="bold")
    ax2.legend(loc="upper left", fontsize=8.2, frameon=True)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved memory breakdown chart to: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark QLoRA vs 16-bit LoRA vs Full FT memory.")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--rank", type=int, default=64)
    parser.add_argument("--output", type=Path, default=Path("outputs/02_memory_breakdown.png"))
    args = parser.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Running live memory benchmark on device: {device} (model={args.model}, B={args.batch_size}, L={args.seq_len})\n")

    regimes = ["16-bit Full FT", "16-bit LoRA", "4-bit QLoRA\n(NF4+DQ+GC)"]
    measured: dict[str, dict[str, float]] = {}

    for regime in regimes:
        label_clean = regime.replace("\n", " ")
        print(f"Benchmarking: {label_clean} ...")
        measured[regime] = benchmark_regime(
            regime=regime,
            model_id=args.model,
            device=device,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            r=args.rank,
        )

    print("\n" + "=" * 88)
    print(f"{'Regime':<24} | {'Weights':>9} | {'Grads':>9} | {'Optim':>9} | {'Activ':>9} | {'Total MB':>10}")
    print("-" * 88)
    for regime, m in measured.items():
        clean = regime.replace("\n", " ")
        print(
            f"{clean:<24} | {m['weights_mb']:8.1f}M | {m['gradients_mb']:8.1f}M | "
            f"{m['optimizer_mb']:8.1f}M | {m['activations_mb']:8.1f}M | {m['total_measured_mb']:9.1f}M"
        )
    print("=" * 88 + "\n")

    scaling = analytical_scaling_gb()
    plot_memory_breakdown(measured, scaling, args.output)


if __name__ == "__main__":
    main()
