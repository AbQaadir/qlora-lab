#!/usr/bin/env python3
"""Phase 2 Verification Script: NF4 Appendix E, Shapiro-Wilk Normality, & Double Quantization.

Runs directly on real pretrained `Qwen/Qwen2.5-0.5B` weights to verify:
  1. Derived NF4 quantiles match Dettmers et al. (2023) Appendix E to < 1e-6.
  2. Shapiro-Wilk normality test across 64-weight blocks (replicating Appendix F).
  3. Quantization error benchmark: NF4 + DQ vs NF4 vs FP4 vs Int4 (Table 2 / Figure 3).
  4. Saves a 4-panel visual analysis to `outputs/01_quantization_analysis.png`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import norm, shapiro
from transformers import AutoModelForCausalLM

from qlora.double_quant import (
    bits_per_parameter,
    dequantize_double_blockwise,
    quantize_double_blockwise,
)
from qlora.nf4 import (
    APPENDIX_E_NF4_VALUES,
    FP4_E2M1_TABLE,
    INT4_TABLE,
    NF4_QUANT_TABLE,
    compute_nf4_quantiles,
    dequantize_blockwise,
    quantize_blockwise,
)


def verify_appendix_e() -> float:
    derived = compute_nf4_quantiles()
    expected = torch.tensor(APPENDIX_E_NF4_VALUES, dtype=torch.float32)
    max_diff = (derived - expected).abs().max().item()

    print("=" * 72)
    print("1. NF4 Quantile Derivation vs. QLoRA Paper Appendix E")
    print("=" * 72)
    print(f"{'Idx':>3} | {'Derived (scipy)':>18} | {'Appendix E':>18} | {'Abs Diff':>10}")
    print("-" * 60)
    for i, (d, e) in enumerate(zip(derived.tolist(), expected.tolist())):
        print(f"{i:3d} | {d:18.12f} | {e:18.12f} | {abs(d - e):10.2e}")
    print(f"\nMax absolute error: {max_diff:.3e} (threshold < 1e-6: {'PASS' if max_diff < 1e-6 else 'FAIL'})\n")
    return max_diff


def run_shapiro_wilk_analysis(
    named_linears: list[tuple[str, torch.Tensor]],
    blocks_per_layer: int = 200,
    blocksize: int = 64,
    seed: int = 42,
) -> dict[str, float]:
    """Replicate Appendix F: Shapiro-Wilk normality tests on 64-weight blocks."""
    rng = np.random.default_rng(seed)
    group_passes: dict[str, list[bool]] = {}

    for name, weight in named_linears:
        # Categorize by projection type (q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj)
        proj_type = name.split(".")[-1]
        flat = weight.detach().to(torch.float32).reshape(-1).cpu().numpy()
        n_blocks = len(flat) // blocksize
        if n_blocks == 0:
            continue

        sample_count = min(blocks_per_layer, n_blocks)
        chosen = rng.choice(n_blocks, size=sample_count, replace=False)

        passes = group_passes.setdefault(proj_type, [])
        for b_idx in chosen:
            block = flat[b_idx * blocksize : (b_idx + 1) * blocksize]
            if np.std(block) < 1e-12:
                continue
            _, p_val = shapiro(block)
            passes.append(bool(p_val > 0.05))

    print("=" * 72)
    print("2. Shapiro-Wilk Normality Test on 64-Weight Blocks (Appendix F Replication)")
    print("=" * 72)
    pass_rates: dict[str, float] = {}
    all_passes: list[bool] = []
    for proj_type, flags in sorted(group_passes.items()):
        rate = 100.0 * float(np.mean(flags))
        pass_rates[proj_type] = rate
        all_passes.extend(flags)
        print(f"  {proj_type:12s}: {rate:5.1f}% blocks normal (p > 0.05, n={len(flags)})")

    overall = 100.0 * float(np.mean(all_passes))
    print(f"  {'OVERALL':12s}: {overall:5.1f}% blocks normal (p > 0.05, n={len(all_passes)})\n")
    return pass_rates


def benchmark_quantization_methods(
    named_linears: list[tuple[str, torch.Tensor]],
    blocksize1: int = 64,
    blocksize2: int = 256,
) -> dict[str, dict[str, float]]:
    """Compare NF4+DQ, NF4, FP4, and Int4 on real model linear weights."""
    methods = [
        ("NF4 + DQ", NF4_QUANT_TABLE, True),
        ("NF4", NF4_QUANT_TABLE, False),
        ("FP4 (E2M1)", FP4_E2M1_TABLE, False),
        ("Int4", INT4_TABLE, False),
    ]

    totals: dict[str, dict[str, float]] = {}
    total_weights = sum(w.numel() for _, w in named_linears)

    for label, table, use_dq in methods:
        sum_sq_err = 0.0
        sum_sq_sig = 0.0
        cos_sims: list[float] = []

        for _, weight in named_linears:
            w = weight.detach().to(torch.float32)
            if use_dq:
                dq = quantize_double_blockwise(w, blocksize1=blocksize1, blocksize2=blocksize2, quant_table=table)
                w_hat = dequantize_double_blockwise(
                    dq.packed, dq.dq_state, dq.shape, blocksize1=blocksize1, quant_table=table, dtype=torch.float32
                )
            else:
                q = quantize_blockwise(w, blocksize=blocksize1, quant_table=table)
                w_hat = dequantize_blockwise(
                    q.packed, q.absmax, q.shape, blocksize=blocksize1, quant_table=table, dtype=torch.float32
                )

            diff = w - w_hat
            sum_sq_err += (diff * diff).sum().item()
            sum_sq_sig += (w * w).sum().item()
            cos = torch.nn.functional.cosine_similarity(w.reshape(1, -1), w_hat.reshape(1, -1)).item()
            cos_sims.append(cos)

        mse = sum_sq_err / total_weights
        sqnr_db = 10.0 * np.log10(sum_sq_sig / max(sum_sq_err, 1e-18))
        bpp = bits_per_parameter(total_weights, blocksize1=blocksize1, blocksize2=blocksize2, double_quant=use_dq)

        totals[label] = {
            "mse": mse,
            "rmse": float(np.sqrt(mse)),
            "sqnr_db": float(sqnr_db),
            "cosine_sim": float(np.mean(cos_sims)),
            "bpp": bpp,
            "compression_vs_fp16": 16.0 / bpp,
        }

    print("=" * 72)
    print(f"3. Real Weight Quantization Benchmark ({total_weights:,} linear params)")
    print("=" * 72)
    print(
        f"{'Method':<12} | {'MSE':>11} | {'SQNR (dB)':>9} | {'Cos Sim':>9} | {'Bits/Param':>10} | {'vs FP16':>8}"
    )
    print("-" * 72)
    for label, m in totals.items():
        print(
            f"{label:<12} | {m['mse']:11.3e} | {m['sqnr_db']:9.2f} | "
            f"{m['cosine_sim']:9.6f} | {m['bpp']:10.4f} | {m['compression_vs_fp16']:7.2f}x"
        )
    print()
    return totals


def plot_analysis(
    sample_weights: np.ndarray,
    pass_rates: dict[str, float],
    metrics: dict[str, dict[str, float]],
    out_path: Path,
) -> None:
    """Create a 4-panel figure summarizing NF4 theory, normality, SQNR, and bit savings."""
    out_path.parent.mkdir(parents=True, exist_ok=True)

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5), dpi=150)
    fig.suptitle(
        "QLoRA Quantization Analysis on Qwen2.5-0.5B (NF4, FP4, Int4 & Double Quantization)",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: Quantization bin placement vs N(0, 1) density
    ax = axes[0, 0]
    xs = np.linspace(-1.05, 1.05, 400)
    # Show truncated/scaled N(0, 0.35^2) matching block-absmax-normalized weights
    pdf = norm.pdf(xs, loc=0.0, scale=0.35)
    ax.fill_between(xs, pdf, color="#4C78A8", alpha=0.18, label="Normalized block weight density")
    ax.plot(xs, pdf, color="#4C78A8", linewidth=1.8)

    y_offsets = [("NF4 (Appendix E)", NF4_QUANT_TABLE.numpy(), 1.05, "#E45756"),
                 ("FP4 (E2M1)", FP4_E2M1_TABLE.numpy(), 0.72, "#F58518"),
                 ("Int4 (Uniform)", INT4_TABLE.numpy(), 0.39, "#54A24B")]
    for lbl, tbl, y_pos, col in y_offsets:
        ax.scatter(tbl, np.full_like(tbl, y_pos), color=col, s=38, zorder=5, label=lbl, marker="|")
        ax.plot([-1.0, 1.0], [y_pos, y_pos], color=col, alpha=0.25, linewidth=1.0)
    ax.set_title("A. 4-Bit Quantization Levels vs. Normal Weight Density", fontweight="bold")
    ax.set_xlabel("Normalized Weight Value (w / absmax)")
    ax.set_ylabel("Density / Codebook Track")
    ax.set_xlim(-1.08, 1.08)
    ax.legend(loc="upper right", fontsize=8.5, frameon=True)

    # Panel B: Real Qwen2.5-0.5B weight histogram + Shapiro-Wilk pass rates
    ax = axes[0, 1]
    clipped = sample_weights[np.abs(sample_weights) < np.percentile(np.abs(sample_weights), 99.5)]
    mu, sigma = float(np.mean(clipped)), float(np.std(clipped))
    ax.hist(clipped, bins=80, density=True, color="#4C78A8", alpha=0.6, label="Qwen2.5-0.5B weights")
    x_grid = np.linspace(clipped.min(), clipped.max(), 300)
    ax.plot(x_grid, norm.pdf(x_grid, mu, sigma), color="#E45756", linewidth=2.0, label=f"N({mu:.3f}, {sigma:.3f}²)")
    avg_pass = float(np.mean(list(pass_rates.values())))
    ax.text(
        0.03,
        0.95,
        f"Shapiro-Wilk (B=64)\nPass rate (p > 0.05): {avg_pass:.1f}%",
        transform=ax.transAxes,
        va="top",
        fontsize=9,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#cccccc"),
    )
    ax.set_title("B. Empirical Weight Distribution (Appendix F)", fontweight="bold")
    ax.set_xlabel("Weight Value")
    ax.set_ylabel("Probability Density")
    ax.legend(loc="upper right", fontsize=8.5, frameon=True)

    # Panel C: SQNR (dB) comparison across datatypes
    ax = axes[1, 0]
    labels = list(metrics.keys())
    sqnrs = [metrics[k]["sqnr_db"] for k in labels]
    colors = ["#2E86AB", "#4C78A8", "#F58518", "#54A24B"]
    bars = ax.bar(labels, sqnrs, color=colors, width=0.55, edgecolor="black", linewidth=0.6)
    for bar, val in zip(bars, sqnrs):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 0.12,
            f"{val:.2f} dB",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )
    ax.set_ylim(min(sqnrs) - 1.5, max(sqnrs) + 1.2)
    ax.set_title("C. Signal-to-Quantization-Noise Ratio on Qwen2.5-0.5B", fontweight="bold")
    ax.set_ylabel("SQNR (dB, higher is better)")

    # Panel D: Bits-per-parameter storage breakdown
    ax = axes[1, 1]
    configs = ["FP16\n(Baseline)", "Int4\n(B1=64)", "FP4\n(B1=64)", "NF4\n(B1=64)", "NF4 + DQ\n(B1=64, B2=256)"]
    weight_bits = np.array([16.0, 4.0, 4.0, 4.0, 4.0])
    l1_bits = np.array([0.0, 0.5, 0.5, 0.5, 0.125])
    l2_bits = np.array([0.0, 0.0, 0.0, 0.0, 32.0 / (64.0 * 256.0)])

    x_idx = np.arange(len(configs))
    ax.bar(x_idx, weight_bits, label="Weight storage", color="#4C78A8", width=0.55)
    ax.bar(x_idx, l1_bits, bottom=weight_bits, label="L1 constants (c2)", color="#F58518", width=0.55)
    ax.bar(x_idx, l2_bits, bottom=weight_bits + l1_bits, label="L2 scales (c1)", color="#E45756", width=0.55)

    totals = weight_bits + l1_bits + l2_bits
    for idx, tot in enumerate(totals):
        ax.text(idx, tot + 0.25, f"{tot:.3f} b", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax.set_xticks(x_idx)
    ax.set_xticklabels(configs, fontsize=8.8)
    ax.set_ylim(0, 18.2)
    ax.set_title("D. Storage Footprint Breakdown (Bits / Parameter)", fontweight="bold")
    ax.set_ylabel("Bits per Parameter")
    ax.legend(loc="upper right", fontsize=8.5, frameon=True)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved quantization analysis chart to: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify NF4, Shapiro-Wilk normality, and Double Quantization.")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-0.5B", help="Hugging Face model ID")
    parser.add_argument("--max-layers", type=int, default=28, help="Max linear modules to benchmark (default 28 = 4 blocks)")
    parser.add_argument("--output", type=Path, default=Path("outputs/01_quantization_analysis.png"))
    args = parser.parse_args()

    verify_appendix_e()

    print(f"Loading model weights from {args.model} (CPU float32)...")
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)

    named_linears: list[tuple[str, torch.Tensor]] = []
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear) and "lm_head" not in name:
            named_linears.append((name, module.weight))

    selected = named_linears[: args.max_layers] if args.max_layers > 0 else named_linears
    print(f"Found {len(named_linears)} Transformer linear layers; evaluating {len(selected)} layers.\n")

    pass_rates = run_shapiro_wilk_analysis(selected)
    metrics = benchmark_quantization_methods(selected)

    # Sample ~200k weights across selected layers for histogram
    rng = np.random.default_rng(42)
    samples = []
    per_layer = max(1000, 200_000 // max(len(selected), 1))
    for _, w in selected:
        flat = w.detach().reshape(-1).cpu().numpy()
        idx = rng.choice(len(flat), size=min(per_layer, len(flat)), replace=False)
        samples.append(flat[idx])
    sample_weights = np.concatenate(samples)

    plot_analysis(sample_weights, pass_rates, metrics, args.output)


if __name__ == "__main__":
    main()
