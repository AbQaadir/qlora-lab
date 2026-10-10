#!/usr/bin/env python3
"""Milestone 2: Complete Paper Ablations — Figure 2 (3-Way), Figure 4 (Rank Sweep), Table 10 (Masking).

Runs three controlled ablations on `Qwen/Qwen2.5-0.5B` (4-bit NF4 + DQ, OASST1, 40 steps,
effective batch size 16, identical seed and held-out target-only validation loader):
  1. Figure 2 (3-Way Target-Layer Ablation):
     `attention_only (q, v)` vs. `ffn_only (gate, up, down)` vs. `all_linear (all 7 projections)`
  2. Figure 4 (Appendix A.1 — LoRA Rank r Insensitivity Sweep):
     `r ∈ {8, 16, 32, 64}` on `all_linear` with fixed `alpha = 16`
  3. Table 10 (Appendix B.3 — Loss Masking Ablation):
     `train_on_source = False` (`-100` prompt masking) vs. `train_on_source = True` (full sequence),
     both evaluated on the exact same held-out **target-only** validation perplexity!

Saves:
  - `outputs/08_paper_ablations.json`
  - `outputs/08_paper_ablations.png`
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
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from qlora.data import LengthGroupedBatchSampler, QLoRACollator, load_oasst1_datasets
from qlora.model_utils import inject_qlora


def _enable_checkpointing(model: torch.nn.Module) -> None:
    if hasattr(model, "activation_checkpointing_enable"):
        model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
    elif hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()


def _clear_device(device: torch.device) -> None:
    gc.collect()
    if device.type == "mps":
        torch.mps.synchronize()
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


@torch.no_grad()
def evaluate_target_only_val(
    model: torch.nn.Module,
    val_loader: DataLoader,
    device: torch.device,
) -> tuple[float, float]:
    """Token-weighted validation NLL and perplexity on held-out target-only tokens."""
    model.eval()
    total_nll = 0.0
    total_tokens = 0
    for batch in val_loader:
        n_valid = int((batch["labels"][:, 1:] != -100).sum().item())
        if n_valid == 0:
            continue
        batch = {k: v.to(device) for k, v in batch.items()}
        out = model(**batch)
        total_nll += out.loss.item() * n_valid
        total_tokens += n_valid
    model.train()
    mean_nll = total_nll / max(total_tokens, 1)
    return mean_nll, math.exp(min(mean_nll, 20.0))


def run_ablation_config(
    run_label: str,
    model_id: str,
    train_ds,
    val_loader: DataLoader,
    collator: QLoRACollator,
    device: torch.device,
    target_modules: str,
    r: int,
    alpha: float,
    dropout: float,
    lr: float,
    steps: int,
    micro_batch_size: int,
    grad_accum: int,
    seed: int,
    eval_every: int,
    train_on_source: bool,
) -> dict:
    _clear_device(device)
    torch.manual_seed(seed)

    print(f"\n{'=' * 74}")
    print(
        f"Ablation Run: {run_label} | targets={target_modules} | r={r}, alpha={alpha} | "
        f"train_on_source={train_on_source} | steps={steps}"
    )
    print(f"{'=' * 74}")

    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16)
    model.config.use_cache = False
    inject_qlora(
        model,
        r=r,
        alpha=alpha,
        dropout=dropout,
        target_modules=target_modules,
        double_quant=True,
        compute_dtype=torch.bfloat16,
        adapter_dtype=torch.float32,
        quant_type="nf4",
    )
    _enable_checkpointing(model)
    model = model.to(device)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable_params)

    optimizer = torch.optim.AdamW(trainable_params, lr=lr, betas=(0.9, 0.999), weight_decay=0.0)
    warmup = max(1, int(round(steps * 0.03)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda s: float(s + 1) / float(warmup) if s < warmup else 1.0
    )

    sampler = LengthGroupedBatchSampler(
        train_ds.lengths, batch_size=micro_batch_size, mega_batch_mult=25, drop_last=True, seed=seed
    )
    train_loader = DataLoader(train_ds, batch_sampler=sampler, collate_fn=collator)

    init_loss, init_ppl = evaluate_target_only_val(model, val_loader, device)
    print(f"  Step   0 | init_val_loss={init_loss:.4f} (PPL={init_ppl:.3f}) | trainable={n_trainable:,}")

    val_steps = [0]
    val_losses = [init_loss]
    val_ppls = [init_ppl]
    train_losses: list[float] = []

    model.train()
    optimizer.zero_grad(set_to_none=True)
    data_iter = iter(train_loader)
    t0 = time.perf_counter()

    pbar = tqdm(range(1, steps + 1), desc=run_label, dynamic_ncols=True)
    for step in pbar:
        accum_loss = 0.0
        for _ in range(grad_accum):
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(train_loader)
                batch = next(data_iter)
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            loss = out.loss / grad_accum
            loss.backward()
            accum_loss += loss.item()

        torch.nn.utils.clip_grad_norm_(trainable_params, 0.3)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)

        train_losses.append(accum_loss)
        pbar.set_postfix(loss=f"{accum_loss:.4f}")

        if step % eval_every == 0 or step == steps:
            v_loss, v_ppl = evaluate_target_only_val(model, val_loader, device)
            val_steps.append(step)
            val_losses.append(v_loss)
            val_ppls.append(v_ppl)
            tqdm.write(f"  Step {step:3d} | train_loss={accum_loss:.4f} | val_loss={v_loss:.4f} (PPL={v_ppl:.3f})")

    elapsed = time.perf_counter() - t0
    best_idx = int(np.argmin(val_losses))

    result = {
        "label": run_label,
        "target_modules": target_modules,
        "r": r,
        "alpha": alpha,
        "train_on_source": train_on_source,
        "steps": steps,
        "trainable_params": n_trainable,
        "elapsed_seconds": elapsed,
        "init_val_loss": init_loss,
        "init_val_ppl": init_ppl,
        "final_val_loss": val_losses[-1],
        "final_val_ppl": val_ppls[-1],
        "best_val_loss": val_losses[best_idx],
        "best_val_ppl": val_ppls[best_idx],
        "best_step": val_steps[best_idx],
        "val_steps": val_steps,
        "val_losses": val_losses,
        "val_ppls": val_ppls,
        "train_losses": train_losses,
    }

    del optimizer, model, train_loader
    _clear_device(device)
    return result


def plot_paper_ablations(
    fig2_runs: dict[str, dict],
    fig4_runs: dict[str, dict],
    table10_runs: dict[str, dict],
    out_path: Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=150)
    fig.suptitle(
        "QLoRA Core Ablations on Qwen2.5-0.5B (4-Bit NF4 + DQ, OASST1 — Fig. 2, Fig. 4 & Table 10)",
        fontsize=13.2,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: Figure 2 — 3-Way Target-Layer Ablation
    ax = axes[0]
    fig2_styles = {
        "attention_only": ("Attention-Only (q, v)", "#F58518", "--", "^"),
        "ffn_only": ("FFN-Only (gate, up, down)", "#54A24B", "-.", "s"),
        "all_linear": ("All Linear (q,k,v,o + FFN)", "#2E86AB", "-", "o"),
    }
    for key, (lbl, col, ls, mk) in fig2_styles.items():
        r = fig2_runs[key]
        ax.plot(
            r["val_steps"],
            r["val_losses"],
            color=col,
            linestyle=ls,
            marker=mk,
            linewidth=2.2,
            markersize=6,
            label=f"{lbl}\n({r['trainable_params']/1e6:.1f}M | PPL {r['final_val_ppl']:.2f})",
        )
    ax.set_title("A. Target-Layer Ablation (Fig. 2)", fontweight="bold")
    ax.set_xlabel("Optimizer Step (B_eff = 16)")
    ax.set_ylabel("Held-Out Target Val Loss (lower is better)")
    ax.legend(loc="upper right", fontsize=8.0, frameon=True)

    # Panel B: Figure 4 — LoRA Rank r Insensitivity Sweep (fixed alpha = 16)
    ax = axes[1]
    ranks = [8, 16, 32, 64]
    ppls = [fig4_runs[f"r={r}"]["final_val_ppl"] for r in ranks]
    losses = [fig4_runs[f"r={r}"]["final_val_loss"] for r in ranks]
    params_m = [fig4_runs[f"r={r}"]["trainable_params"] / 1e6 for r in ranks]
    x_pos = np.arange(len(ranks))
    bar_cols = ["#72B7B2", "#4C78A8", "#3B75AF", "#2E86AB"]
    bars = ax.bar(x_pos, ppls, color=bar_cols, width=0.52, edgecolor="black", linewidth=0.6)
    for bar, ppl_v, loss_v, pm in zip(bars, ppls, losses, params_m):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            ppl_v + 0.015,
            f"PPL {ppl_v:.3f}\n({pm:.1f}M)",
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
        )
    spread = max(ppls) - min(ppls)
    y_min = min(ppls) - max(0.15, spread * 1.2)
    y_max = max(ppls) + max(0.18, spread * 1.4)
    ax.set_ylim(y_min, y_max)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([f"r = {r}" for r in ranks], fontsize=9.5)
    ax.set_xlabel("LoRA Rank r (All Linear, Fixed α = 16)")
    ax.set_ylabel("Final Held-Out Val Perplexity")
    ax.set_title(f"B. LoRA Rank Sweep (Fig. 4, spread Δ={spread:.3f})", fontweight="bold")

    # Panel C: Table 10 — Target-Only (-100) vs. Source+Target Loss Masking
    ax = axes[2]
    t10_styles = {
        "target_only": ("Target-Only Masked (-100, default)", "#2E86AB", "-", "o"),
        "source_and_target": ("Source + Target Unmasked", "#E45756", "--", "D"),
    }
    for key, (lbl, col, ls, mk) in t10_styles.items():
        r = table10_runs[key]
        ax.plot(
            r["val_steps"],
            r["val_losses"],
            color=col,
            linestyle=ls,
            marker=mk,
            linewidth=2.2,
            markersize=6,
            label=f"{lbl}\n(final target PPL {r['final_val_ppl']:.3f})",
        )
    ax.set_title("C. Loss Masking Ablation (Table 10)", fontweight="bold")
    ax.set_xlabel("Optimizer Step (B_eff = 16)")
    ax.set_ylabel("Held-Out Target-Only Val Loss")
    ax.legend(loc="upper right", fontsize=8.2, frameon=True)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved paper ablations chart to: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Fig. 2 (3-way), Fig. 4 (rank), and Table 10 (masking) ablations.")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--subset-size", type=int, default=500)
    parser.add_argument("--val-size", type=int, default=100)
    parser.add_argument("--max-length", type=int, default=384)
    parser.add_argument("--micro-batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-json", type=Path, default=Path("outputs/08_paper_ablations.json"))
    parser.add_argument("--out-plot", type=Path, default=Path("outputs/08_paper_ablations.png"))
    args = parser.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    eval_every = max(5, args.steps // 4)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Shared target-only datasets (used by all ablations & shared validation loader)
    train_target_only, val_target_only = load_oasst1_datasets(
        tokenizer=tokenizer,
        lang="en",
        max_length=args.max_length,
        max_train_samples=args.subset_size,
        max_val_samples=args.val_size,
        train_on_source=False,
        seed=args.seed,
    )
    # Source+Target training dataset for Table 10 (evaluated on identical val_target_only!)
    train_with_source, _ = load_oasst1_datasets(
        tokenizer=tokenizer,
        lang="en",
        max_length=args.max_length,
        max_train_samples=args.subset_size,
        max_val_samples=args.val_size,
        train_on_source=True,
        seed=args.seed,
    )

    collator = QLoRACollator(pad_token_id=tokenizer.pad_token_id, pad_to_multiple_of=8)
    val_loader = DataLoader(val_target_only, batch_size=args.micro_batch_size, shuffle=False, collate_fn=collator)

    common = dict(
        model_id=args.model,
        val_loader=val_loader,
        collator=collator,
        device=device,
        alpha=16.0,
        dropout=0.1,
        lr=args.lr,
        steps=args.steps,
        micro_batch_size=args.micro_batch_size,
        grad_accum=args.grad_accum,
        seed=args.seed,
        eval_every=eval_every,
    )

    # 1. Shared anchor run: all_linear, r=64, alpha=16, train_on_source=False
    anchor = run_ablation_config(
        run_label="all_linear (r=64, target-only)",
        train_ds=train_target_only,
        target_modules="all_linear",
        r=64,
        train_on_source=False,
        **common,
    )

    # 2. Figure 2 remaining targets: attention_only and ffn_only
    attn_only = run_ablation_config(
        run_label="attention_only (r=64)",
        train_ds=train_target_only,
        target_modules="attention_only",
        r=64,
        train_on_source=False,
        **common,
    )
    ffn_only = run_ablation_config(
        run_label="ffn_only (r=64)",
        train_ds=train_target_only,
        target_modules="ffn_only",
        r=64,
        train_on_source=False,
        **common,
    )
    fig2_runs = {
        "attention_only": attn_only,
        "ffn_only": ffn_only,
        "all_linear": anchor,
    }

    # 3. Figure 4 rank sweep: r in {8, 16, 32, 64} with fixed alpha=16
    fig4_runs: dict[str, dict] = {}
    for rank in (8, 16, 32):
        fig4_runs[f"r={rank}"] = run_ablation_config(
            run_label=f"all_linear (r={rank}, α=16)",
            train_ds=train_target_only,
            target_modules="all_linear",
            r=rank,
            train_on_source=False,
            **common,
        )
    fig4_runs["r=64"] = anchor

    # 4. Table 10 masking ablation: train_on_source=True vs False (shared target-only val)
    source_and_target = run_ablation_config(
        run_label="all_linear (r=64, source+target)",
        train_ds=train_with_source,
        target_modules="all_linear",
        r=64,
        train_on_source=True,
        **common,
    )
    table10_runs = {
        "target_only": anchor,
        "source_and_target": source_and_target,
    }

    print("\n" + "=" * 82)
    print("PAPER ABLATIONS SUMMARY (Qwen2.5-0.5B, 4-bit NF4+DQ, 40 steps)")
    print("=" * 82)
    print("1. Figure 2 — Target-Layer Ablation:")
    for k in ("attention_only", "ffn_only", "all_linear"):
        r = fig2_runs[k]
        print(f"   {k:<16s} | params={r['trainable_params']:>10,d} | val_loss={r['final_val_loss']:.4f} | PPL={r['final_val_ppl']:.3f}")
    print("2. Figure 4 — LoRA Rank Sweep (All Linear, fixed α=16):")
    for rank in (8, 16, 32, 64):
        r = fig4_runs[f"r={rank}"]
        print(f"   r={rank:<14d} | params={r['trainable_params']:>10,d} | val_loss={r['final_val_loss']:.4f} | PPL={r['final_val_ppl']:.3f}")
    print("3. Table 10 — Target-Only vs. Source+Target Masking (eval on target-only val):")
    for k in ("target_only", "source_and_target"):
        r = table10_runs[k]
        print(f"   {k:<18s} | train_on_source={str(r['train_on_source']):<5s} | val_loss={r['final_val_loss']:.4f} | PPL={r['final_val_ppl']:.3f}")
    print("=" * 82 + "\n")

    payload = {
        "model_id": args.model,
        "steps": args.steps,
        "effective_batch_size": args.micro_batch_size * args.grad_accum,
        "subset_size": len(train_target_only),
        "val_size": len(val_target_only),
        "max_length": args.max_length,
        "device": str(device),
        "figure_2_target_layers": fig2_runs,
        "figure_4_rank_sweep": fig4_runs,
        "table_10_masking": table10_runs,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Saved paper ablations JSON to: {args.out_json}")

    plot_paper_ablations(fig2_runs, fig4_runs, table10_runs, args.out_plot)


if __name__ == "__main__":
    main()
