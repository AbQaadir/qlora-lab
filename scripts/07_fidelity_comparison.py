#!/usr/bin/env python3
"""Milestone 1 (Section 4, Tables 3 & 4): 4-Way Training Fidelity Comparison + 3-Seed Variance.

Directly tests the central scientific claim of Dettmers et al. (2023):
  "4-bit QLoRA (NF4 + DQ) matches 16-bit LoRA and 16-bit Full Finetuning while
   outperforming 4-bit FP4, at a fraction of the memory footprint."

Runs a controlled 4-way comparison on `Qwen/Qwen2.5-0.5B` (OASST1, identical data split,
40 optimizer steps, effective batch size 16):
  1. 16-bit Full FT        (BF16, all 494M params trainable, tuned LR 2e-5 per Section 4)
  2. 16-bit LoRA           (BF16 frozen base + all_linear LoRA r=64, LR 2e-4)
  3. 4-bit QLoRA (NF4+DQ)  (NF4+DQ frozen base + all_linear LoRA r=64, LR 2e-4)
  4. 4-bit QLoRA (FP4)     (FP4 frozen base + all_linear LoRA r=64, LR 2e-4)

Plus a 3-seed variance check (`seeds=[42, 123, 777]`) for `4-bit QLoRA (NF4+DQ)` to report
`mean ± std` validation loss & perplexity.

Saves:
  - `outputs/07_fidelity_comparison.json`
  - `outputs/07_fidelity_comparison.png`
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
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from qlora.data import LengthGroupedBatchSampler, QLoRACollator, load_oasst1_datasets
from qlora.model_utils import inject_qlora


class _BF16LoRALinear(nn.Module):
    """Reference 16-bit LoRA layer (frozen BF16 base + FP32 trainable LoRA A/B, matching QLoRALinear)."""

    def __init__(self, base: nn.Linear, r: int = 64, alpha: float = 16.0, dropout: float = 0.1) -> None:
        super().__init__()
        self.base = base
        self.base.weight.requires_grad = False
        if self.base.bias is not None:
            self.base.bias.requires_grad = False
        self.r = r
        self.scaling = alpha / r
        self.lora_dropout = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()
        dev = base.weight.device
        self.lora_A = nn.Parameter(torch.empty((r, base.in_features), device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((base.out_features, r), device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        x_drop = self.lora_dropout(x)
        lora_h = F.linear(x_drop, self.lora_A.to(x.dtype))
        lora_out = F.linear(lora_h, self.lora_B.to(x.dtype)) * self.scaling
        return base_out + lora_out


def _inject_bf16_lora(model: nn.Module, r: int = 64, alpha: float = 16.0, dropout: float = 0.1) -> nn.Module:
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
        setattr(parent, leaf, _BF16LoRALinear(lin, r=r, alpha=alpha, dropout=dropout))
    return model


def _enable_checkpointing(model: nn.Module) -> None:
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


def _current_mem_mb(device: torch.device) -> float:
    if device.type == "mps":
        torch.mps.synchronize()
        return torch.mps.current_allocated_memory() / (1024.0 * 1024.0)
    if device.type == "cuda":
        torch.cuda.synchronize()
        return torch.cuda.memory_allocated() / (1024.0 * 1024.0)
    return 0.0


@torch.no_grad()
def evaluate_val(model: nn.Module, val_loader: DataLoader, device: torch.device) -> tuple[float, float]:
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


def train_single_regime(
    regime_key: str,
    label: str,
    model_id: str,
    train_ds,
    val_loader: DataLoader,
    collator: QLoRACollator,
    device: torch.device,
    steps: int,
    micro_batch_size: int,
    grad_accum: int,
    lr: float,
    r: int,
    alpha: float,
    dropout: float,
    seed: int,
    eval_every: int,
) -> dict:
    _clear_device(device)
    torch.manual_seed(seed)
    base_mem = _current_mem_mb(device)

    print(f"\n{'=' * 74}")
    print(f"Training Regime: {label} | seed={seed} | lr={lr:.1e} | steps={steps}")
    print(f"{'=' * 74}")

    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16)
    model.config.use_cache = False

    if regime_key == "full_ft_bf16":
        for p in model.parameters():
            p.requires_grad = True
    elif regime_key == "lora_bf16":
        _inject_bf16_lora(model, r=r, alpha=alpha, dropout=dropout)
    elif regime_key == "qlora_nf4_dq":
        inject_qlora(
            model,
            r=r,
            alpha=alpha,
            dropout=dropout,
            target_modules="all_linear",
            double_quant=True,
            compute_dtype=torch.bfloat16,
            adapter_dtype=torch.float32,
            quant_type="nf4",
        )
    elif regime_key == "qlora_fp4":
        inject_qlora(
            model,
            r=r,
            alpha=alpha,
            dropout=dropout,
            target_modules="all_linear",
            double_quant=False,
            compute_dtype=torch.bfloat16,
            adapter_dtype=torch.float32,
            quant_type="fp4",
        )
    else:
        raise ValueError(f"Unknown regime_key: {regime_key}")

    _enable_checkpointing(model)
    model = model.to(device)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable_params)

    # Exact persistent model footprint (weights + buffers)
    seen_ptrs: set[int] = set()
    model_bytes = 0
    for t in list(model.parameters()) + list(model.buffers()):
        if t is not None and t.data_ptr() not in seen_ptrs:
            seen_ptrs.add(t.data_ptr())
            model_bytes += t.numel() * t.element_size()

    optimizer = torch.optim.AdamW(trainable_params, lr=lr, betas=(0.9, 0.999), weight_decay=0.0)
    warmup = max(1, int(round(steps * 0.03)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda s: float(s + 1) / float(warmup) if s < warmup else 1.0
    )

    sampler = LengthGroupedBatchSampler(
        train_ds.lengths, batch_size=micro_batch_size, mega_batch_mult=25, drop_last=True, seed=seed
    )
    train_loader = DataLoader(train_ds, batch_sampler=sampler, collate_fn=collator)

    init_loss, init_ppl = evaluate_val(model, val_loader, device)
    print(f"  Step   0 | init_val_loss={init_loss:.4f} (PPL={init_ppl:.3f}) | trainable={n_trainable:,}")

    val_steps = [0]
    val_losses = [init_loss]
    val_ppls = [init_ppl]
    train_losses: list[float] = []
    peak_mem_mb = max(0.0, _current_mem_mb(device) - base_mem)

    model.train()
    optimizer.zero_grad(set_to_none=True)
    data_iter = iter(train_loader)
    t0 = time.perf_counter()

    pbar = tqdm(range(1, steps + 1), desc=f"{label} (s={seed})", dynamic_ncols=True)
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
            peak_mem_mb = max(peak_mem_mb, _current_mem_mb(device) - base_mem)

        torch.nn.utils.clip_grad_norm_(trainable_params, 0.3)
        optimizer.step()
        scheduler.step()
        peak_mem_mb = max(peak_mem_mb, _current_mem_mb(device) - base_mem)
        optimizer.zero_grad(set_to_none=True)

        train_losses.append(accum_loss)
        pbar.set_postfix(loss=f"{accum_loss:.4f}")

        if step % eval_every == 0 or step == steps:
            v_loss, v_ppl = evaluate_val(model, val_loader, device)
            val_steps.append(step)
            val_losses.append(v_loss)
            val_ppls.append(v_ppl)
            tqdm.write(f"  Step {step:3d} | train_loss={accum_loss:.4f} | val_loss={v_loss:.4f} (PPL={v_ppl:.3f})")

    elapsed = time.perf_counter() - t0
    opt_bytes = sum(
        v.numel() * v.element_size()
        for st in optimizer.state.values()
        for v in st.values()
        if isinstance(v, torch.Tensor)
    )

    best_idx = int(np.argmin(val_losses))
    result = {
        "regime_key": regime_key,
        "label": label,
        "seed": seed,
        "lr": lr,
        "steps": steps,
        "trainable_params": n_trainable,
        "model_mb": model_bytes / (1024.0 * 1024.0),
        "optimizer_mb": opt_bytes / (1024.0 * 1024.0),
        "peak_mps_mb": peak_mem_mb,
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


def plot_fidelity_comparison(
    four_way: dict[str, dict],
    seed_runs: list[dict],
    out_path: Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.5), dpi=150)
    fig.suptitle(
        "4-Way Training Fidelity Comparison & 3-Seed Variance (Qwen2.5-0.5B on OASST1 — Tables 3 & 4)",
        fontsize=12.8,
        fontweight="bold",
        y=0.98,
    )

    styles = {
        "full_ft_bf16": ("16-bit Full FT (BF16, LR=2e-5)", "#E45756", "-", "s"),
        "lora_bf16": ("16-bit LoRA (BF16, r=64)", "#54A24B", "--", "^"),
        "qlora_nf4_dq": ("4-bit QLoRA (NF4 + DQ, r=64)", "#2E86AB", "-", "o"),
        "qlora_fp4": ("4-bit QLoRA (FP4, r=64)", "#F58518", ":", "D"),
    }

    # Panel A: Validation Loss trajectories + 3-seed shaded band for NF4+DQ
    for key, (lbl, col, ls, mk) in styles.items():
        r = four_way[key]
        ax1.plot(
            r["val_steps"],
            r["val_losses"],
            color=col,
            linestyle=ls,
            marker=mk,
            linewidth=2.2,
            markersize=6,
            label=f"{lbl} (final PPL {r['final_val_ppl']:.2f})",
        )

    if len(seed_runs) > 1:
        steps = seed_runs[0]["val_steps"]
        mat = np.array([sr["val_losses"] for sr in seed_runs])
        mean_v = mat.mean(axis=0)
        std_v = mat.std(axis=0, ddof=1)
        ax1.fill_between(
            steps,
            mean_v - std_v,
            mean_v + std_v,
            color="#2E86AB",
            alpha=0.18,
            label=f"NF4+DQ 3-seed band (±1 std)",
        )

    ax1.set_title("A. OASST1 Validation Loss Trajectory (40 Steps, B_eff=16)", fontweight="bold")
    ax1.set_xlabel("Optimizer Step")
    ax1.set_ylabel("Validation Cross-Entropy Loss (lower is better)")
    ax1.legend(loc="upper right", fontsize=8.2, frameon=True)

    # Panel B: Final Validation Perplexity vs. Peak Training Memory (Pareto front)
    annot_pos = {
        "qlora_fp4": (0.28, 0.065, "left"),
        "qlora_nf4_dq": (0.28, -0.075, "left"),
        "lora_bf16": (0.18, -0.045, "left"),
        "full_ft_bf16": (-0.18, 0.065, "right"),
    }
    for key, (lbl, col, _, mk) in styles.items():
        r = four_way[key]
        short = lbl.split(" (")[0] + (" (NF4+DQ)" if key == "qlora_nf4_dq" else (" (FP4)" if key == "qlora_fp4" else ""))
        mem_gb = r["peak_mps_mb"] / 1024.0
        ppl = r["final_val_ppl"]
        ax2.scatter(mem_gb, ppl, color=col, s=130, marker=mk, zorder=5, edgecolor="black", linewidth=0.8)
        x_off, y_off, ha = annot_pos[key]
        ax2.annotate(
            f"{short}\nPPL {ppl:.3f} | {mem_gb:.2f} GB",
            xy=(mem_gb, ppl),
            xytext=(mem_gb + x_off, ppl + y_off),
            fontsize=8.5,
            fontweight="bold" if key == "qlora_nf4_dq" else "normal",
            ha=ha,
            va="center",
            color=col,
            arrowprops=dict(arrowstyle="-", color=col, alpha=0.55, lw=0.9),
        )

    # Add 3-seed error bar on NF4+DQ point
    if len(seed_runs) > 1:
        ppls_s = [sr["final_val_ppl"] for sr in seed_runs]
        mems_s = [sr["peak_mps_mb"] / 1024.0 for sr in seed_runs]
        ax2.errorbar(
            float(np.mean(mems_s)),
            float(np.mean(ppls_s)),
            yerr=float(np.std(ppls_s, ddof=1)),
            fmt="none",
            ecolor="#2E86AB",
            elinewidth=2.0,
            capsize=4,
            zorder=4,
        )

    all_mems = [four_way[k]["peak_mps_mb"] / 1024.0 for k in styles]
    all_ppls = [four_way[k]["final_val_ppl"] for k in styles]
    ax2.set_xlim(min(all_mems) * 0.72, max(all_mems) * 1.18)
    ax2.set_ylim(min(all_ppls) - 0.14, max(all_ppls) + 0.18)
    ax2.set_xlabel("Peak Training Memory Allocated on MPS (GB, lower is better)")
    ax2.set_ylabel("Final OASST1 Validation Perplexity (lower is better)")
    ax2.set_title("B. Fidelity vs. Memory Frontier (Lower-Left is Optimal)", fontweight="bold")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved 4-way fidelity comparison plot to: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="4-Way Fidelity Comparison (Tables 3 & 4) + 3-Seed Variance.")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--subset-size", type=int, default=500)
    parser.add_argument("--val-size", type=int, default=100)
    parser.add_argument("--max-length", type=int, default=384)
    parser.add_argument("--micro-batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--full-ft-lr", type=float, default=2e-5)
    parser.add_argument("--lora-lr", type=float, default=2e-4)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 777])
    parser.add_argument("--out-json", type=Path, default=Path("outputs/07_fidelity_comparison.json"))
    parser.add_argument("--out-plot", type=Path, default=Path("outputs/07_fidelity_comparison.png"))
    args = parser.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    eval_every = max(5, args.steps // 4)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_ds, val_ds = load_oasst1_datasets(
        tokenizer=tokenizer,
        lang="en",
        max_length=args.max_length,
        max_train_samples=args.subset_size,
        max_val_samples=args.val_size,
        train_on_source=False,
        seed=42,
    )
    collator = QLoRACollator(pad_token_id=tokenizer.pad_token_id, pad_to_multiple_of=8)
    val_loader = DataLoader(val_ds, batch_size=args.micro_batch_size, shuffle=False, collate_fn=collator)

    regimes = [
        ("full_ft_bf16", "16-bit Full FT", args.full_ft_lr),
        ("lora_bf16", "16-bit LoRA", args.lora_lr),
        ("qlora_nf4_dq", "4-bit QLoRA (NF4+DQ)", args.lora_lr),
        ("qlora_fp4", "4-bit QLoRA (FP4)", args.lora_lr),
    ]

    four_way: dict[str, dict] = {}
    base_seed = args.seeds[0]
    for key, label, lr in regimes:
        four_way[key] = train_single_regime(
            regime_key=key,
            label=label,
            model_id=args.model,
            train_ds=train_ds,
            val_loader=val_loader,
            collator=collator,
            device=device,
            steps=args.steps,
            micro_batch_size=args.micro_batch_size,
            grad_accum=args.grad_accum,
            lr=lr,
            r=64,
            alpha=16.0,
            dropout=0.1,
            seed=base_seed,
            eval_every=eval_every,
        )

    # 3-Seed variance check for 4-bit QLoRA (NF4+DQ)
    seed_runs: list[dict] = [four_way["qlora_nf4_dq"]]
    for extra_seed in args.seeds[1:]:
        seed_runs.append(
            train_single_regime(
                regime_key="qlora_nf4_dq",
                label="4-bit QLoRA (NF4+DQ)",
                model_id=args.model,
                train_ds=train_ds,
                val_loader=val_loader,
                collator=collator,
                device=device,
                steps=args.steps,
                micro_batch_size=args.micro_batch_size,
                grad_accum=args.grad_accum,
                lr=args.lora_lr,
                r=64,
                alpha=16.0,
                dropout=0.1,
                seed=extra_seed,
                eval_every=eval_every,
            )
        )

    seed_final_losses = [r["final_val_loss"] for r in seed_runs]
    seed_final_ppls = [r["final_val_ppl"] for r in seed_runs]
    seed_summary = {
        "seeds": args.seeds,
        "final_val_loss_mean": float(np.mean(seed_final_losses)),
        "final_val_loss_std": float(np.std(seed_final_losses, ddof=1)) if len(seed_runs) > 1 else 0.0,
        "final_val_ppl_mean": float(np.mean(seed_final_ppls)),
        "final_val_ppl_std": float(np.std(seed_final_ppls, ddof=1)) if len(seed_runs) > 1 else 0.0,
        "runs": seed_runs,
    }

    print("\n" + "=" * 92)
    print("4-Way Controlled Fidelity Summary (Tables 3 & 4)")
    print("=" * 92)
    print(f"{'Regime':<24} | {'LR':>7} | {'Init PPL':>8} | {'Final PPL':>9} | {'Val Loss':>8} | {'Peak MPS':>9} | {'Time':>6}")
    print("-" * 92)
    for key, _, _ in regimes:
        r = four_way[key]
        print(
            f"{r['label']:<24} | {r['lr']:7.1e} | {r['init_val_ppl']:8.3f} | "
            f"{r['final_val_ppl']:9.3f} | {r['final_val_loss']:8.4f} | "
            f"{r['peak_mps_mb']:7.1f}MB | {r['elapsed_seconds']:5.1f}s"
        )
    print("-" * 92)
    print(
        f"3-Seed NF4+DQ Variance ({args.seeds}): "
        f"Val Loss = {seed_summary['final_val_loss_mean']:.4f} ± {seed_summary['final_val_loss_std']:.4f} | "
        f"Val PPL = {seed_summary['final_val_ppl_mean']:.3f} ± {seed_summary['final_val_ppl_std']:.3f}"
    )
    print("=" * 92 + "\n")

    payload = {
        "model_id": args.model,
        "steps": args.steps,
        "effective_batch_size": args.micro_batch_size * args.grad_accum,
        "subset_size": len(train_ds),
        "val_size": len(val_ds),
        "max_length": args.max_length,
        "device": str(device),
        "four_way": four_way,
        "seed_variance_nf4_dq": seed_summary,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Saved fidelity comparison JSON to: {args.out_json}")

    plot_fidelity_comparison(four_way, seed_runs, args.out_plot)


if __name__ == "__main__":
    main()
