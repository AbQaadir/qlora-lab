#!/usr/bin/env python3
"""Milestone 1 (Table 2 & Figure 3): Post-Quantization Model Perplexity Across 4-Bit Dtypes.

Evaluates zero-shot held-out language modeling perplexity (PPL) of `Qwen/Qwen2.5-0.5B`
on the OpenAssistant (OASST1) validation set across five precision configurations:
  1. BF16      (16.000 bits/param, unquantized reference)
  2. NF4 + DQ  ( 4.127 bits/param, blocksize1=64, blocksize2=256)
  3. NF4       ( 4.500 bits/param, blocksize1=64)
  4. FP4       ( 4.500 bits/param, E2M1, blocksize1=64)
  5. Int4      ( 4.500 bits/param, symmetric uniform, blocksize1=64)

Directly replicates Table 2 and Figure 3 of Dettmers et al. (2023) at real end-to-end
model perplexity level (not just weight MSE).

Saves:
  - `outputs/06_quantization_ppl.json`
  - `outputs/06_quantization_ppl.png`
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer

from qlora.data import QLoRACollator, load_oasst1_datasets
from qlora.double_quant import bits_per_parameter
from qlora.model_utils import inject_qlora


def _clear_device(device: torch.device) -> None:
    gc.collect()
    if device.type == "mps":
        torch.mps.synchronize()
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


@torch.no_grad()
def evaluate_token_weighted_nll(
    model: torch.nn.Module,
    val_loader: DataLoader,
    device: torch.device,
) -> tuple[float, float, int]:
    """Compute exact token-weighted mean negative log-likelihood and perplexity."""
    model.eval()
    total_nll = 0.0
    total_tokens = 0

    for batch in val_loader:
        labels = batch["labels"]
        # Causal LM shifts labels by 1 internally; count valid target tokens after shift
        n_valid = int((labels[:, 1:] != -100).sum().item())
        if n_valid == 0:
            continue
        batch = {k: v.to(device) for k, v in batch.items()}
        out = model(**batch)
        total_nll += out.loss.item() * n_valid
        total_tokens += n_valid

    mean_nll = total_nll / max(total_tokens, 1)
    ppl = math.exp(min(mean_nll, 20.0))
    return mean_nll, ppl, total_tokens


def plot_quantization_ppl(results: list[dict], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=150)
    fig.suptitle(
        "Zero-Shot Held-Out Perplexity by Quantization Datatype (Qwen2.5-0.5B on OASST1 Val — Table 2 & Fig. 3)",
        fontsize=12.8,
        fontweight="bold",
        y=0.98,
    )

    color_map = {
        "BF16 (Reference)": "#34495E",
        "NF4 + DQ": "#2E86AB",
        "NF4": "#4C78A8",
        "FP4 (E2M1)": "#F58518",
        "Int4": "#E45756",
    }

    # Panel A: Perplexity vs. Bits/Parameter (paralleling Figure 3)
    bf16_ppl = results[0]["ppl"]
    ax1.axhline(bf16_ppl, color="#34495E", linestyle="--", linewidth=1.4, alpha=0.8, label=f"BF16 Reference ({bf16_ppl:.3f})")

    offsets = {
        "NF4 + DQ": (0.65, -0.14),
        "NF4": (0.95, -0.02),
        "FP4 (E2M1)": (0.85, 0.04),
        "Int4": (0.85, 0.03),
        "BF16 (Reference)": (-1.8, 0.09),
    }

    for r in results:
        lbl = r["label"]
        col = color_map.get(lbl, "#4C78A8")
        marker = "D" if lbl == "NF4 + DQ" else ("s" if lbl.startswith("BF16") else "o")
        size = 110 if lbl in ("NF4 + DQ", "BF16 (Reference)") else 85
        ax1.scatter(r["linear_bpp"], r["ppl"], color=col, s=size, marker=marker, zorder=5, edgecolor="black", linewidth=0.7)
        dx, dy = offsets.get(lbl, (0.6, 0.03))
        ha = "right" if dx < 0 else "left"
        ax1.annotate(
            f"{lbl} ({r['ppl']:.3f})",
            xy=(r["linear_bpp"], r["ppl"]),
            xytext=(r["linear_bpp"] + dx, r["ppl"] + dy),
            fontsize=8.6,
            fontweight="bold" if lbl in ("NF4 + DQ", "BF16 (Reference)") else "normal",
            ha=ha,
            va="center",
            color=col,
            arrowprops=dict(arrowstyle="-", color=col, alpha=0.55, lw=0.9),
        )

    ax1.set_xlim(3.2, 16.8)
    ppls = [r["ppl"] for r in results]
    pad = max(0.15, (max(ppls) - min(ppls)) * 0.28)
    ax1.set_ylim(min(ppls) - pad * 0.6, max(ppls) + pad)
    ax1.set_xlabel("Linear-Layer Storage (Bits / Parameter)")
    ax1.set_ylabel("OASST1 Validation Perplexity (lower is better)")
    ax1.set_title("A. Perplexity vs. Storage Bit-Rate (Fig. 3)", fontweight="bold")
    ax1.legend(loc="upper right", fontsize=8.5, frameon=True)

    # Panel B: Bar chart of Perplexity & Delta-PPL vs BF16 (paralleling Table 2)
    labels = [r["label"].replace(" (Reference)", "\n(16-bit)") for r in results]
    vals = [r["ppl"] for r in results]
    cols = [color_map.get(r["label"], "#4C78A8") for r in results]
    bars = ax2.bar(labels, vals, color=cols, width=0.54, edgecolor="black", linewidth=0.6)

    for bar, r in zip(bars, results):
        delta = r["delta_ppl_vs_bf16"]
        delta_str = "ref" if abs(delta) < 1e-6 else f"+{delta:.3f}"
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            r["ppl"] + (max(vals) - min(vals) + 0.2) * 0.03,
            f"{r['ppl']:.3f}\n({delta_str})",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
        )

    ax2.set_ylim(min(vals) * 0.90, max(vals) + (max(vals) - min(vals) + 0.3) * 0.35)
    ax2.set_ylabel("OASST1 Validation Perplexity (lower is better)")
    ax2.set_title("B. Post-Quantization Perplexity Degradation (Table 2)", fontweight="bold")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved post-quantization PPL chart to: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate post-quantization model perplexity (Table 2 / Fig. 3).")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--val-size", type=int, default=150)
    parser.add_argument("--max-length", type=int, default=384)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-json", type=Path, default=Path("outputs/06_quantization_ppl.json"))
    parser.add_argument("--out-plot", type=Path, default=Path("outputs/06_quantization_ppl.png"))
    args = parser.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Evaluating post-quantization perplexity on {args.model} (device={device}, val_size={args.val_size})\n")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    _, val_ds = load_oasst1_datasets(
        tokenizer=tokenizer,
        lang="en",
        max_length=args.max_length,
        max_train_samples=10,
        max_val_samples=args.val_size,
        train_on_source=False,
        seed=args.seed,
    )
    collator = QLoRACollator(pad_token_id=tokenizer.pad_token_id, pad_to_multiple_of=8)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collator)
    print(f"Validation set: {len(val_ds)} OASST1 conversations (target-only tokens).\n")

    # 357,826,560 Transformer linear params in Qwen2.5-0.5B
    configs = [
        ("BF16 (Reference)", None, False),
        ("NF4 + DQ", "nf4", True),
        ("NF4", "nf4", False),
        ("FP4 (E2M1)", "fp4", False),
        ("Int4", "int4", False),
    ]

    results: list[dict] = []
    bf16_ppl: float | None = None

    for label, quant_type, double_quant in configs:
        _clear_device(device)
        t0 = time.perf_counter()
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16)
        model.config.use_cache = False

        linear_params = sum(
            m.weight.numel()
            for name, m in model.named_modules()
            if isinstance(m, torch.nn.Linear) and "lm_head" not in name
        )

        if quant_type is not None:
            inject_qlora(
                model,
                r=0,  # Zero-shot post-quantization evaluation (no LoRA adapters)
                target_modules="all_linear",
                double_quant=double_quant,
                compute_dtype=torch.bfloat16,
                quant_type=quant_type,
            )
            bpp = bits_per_parameter(linear_params, blocksize1=64, blocksize2=256, double_quant=double_quant)
        else:
            bpp = 16.0

        model = model.to(device)
        nll, ppl, n_tokens = evaluate_token_weighted_nll(model, val_loader, device)
        dt = time.perf_counter() - t0

        if bf16_ppl is None:
            bf16_ppl = ppl

        entry = {
            "label": label,
            "quant_type": quant_type or "bf16",
            "double_quant": double_quant,
            "linear_bpp": bpp,
            "val_loss": nll,
            "ppl": ppl,
            "delta_ppl_vs_bf16": ppl - bf16_ppl,
            "rel_ppl_increase_pct": 100.0 * (ppl - bf16_ppl) / bf16_ppl,
            "eval_tokens": n_tokens,
            "elapsed_seconds": dt,
        }
        results.append(entry)
        print(
            f"  {label:<18s} | bpp={bpp:6.3f} | val_loss={nll:.4f} | "
            f"PPL={ppl:.4f} (Δ={entry['delta_ppl_vs_bf16']:+.4f}, {entry['rel_ppl_increase_pct']:+.2f}%) | {dt:.1f}s"
        )

        del model
        _clear_device(device)

    payload = {
        "model_id": args.model,
        "dataset": "OpenAssistant/oasst1 (validation, en, rank==0, target-only)",
        "val_conversations": len(val_ds),
        "max_length": args.max_length,
        "device": str(device),
        "results": results,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nSaved post-quantization PPL JSON to: {args.out_json}")

    plot_quantization_ppl(results, args.out_plot)


if __name__ == "__main__":
    main()
