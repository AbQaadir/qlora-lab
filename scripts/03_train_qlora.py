#!/usr/bin/env python3
"""Phase 5: End-to-end QLoRA fine-tuning of Qwen2.5-0.5B on OpenAssistant (OASST1).

Uses hyperparameters faithful to Dettmers et al. (2023) Appendix B.2:
  - 4-bit NormalFloat (NF4, B1=64) + Double Quantization (B2=256), BF16 compute
  - LoRA adapters on ALL Transformer linear layers (excluding lm_head): r=64, alpha=16, dropout=0.1
  - AdamW (beta1=0.9, beta2=0.999, weight_decay=0.0), constant LR 2e-4 with 3% linear warmup
  - Gradient clipping at max_norm=0.3, effective batch size = 16 via gradient accumulation
  - Length-grouped batching (`group_by_length`) + target-only loss masking (`-100`)
  - Activation/gradient checkpointing enabled

Saves:
  - `outputs/adapters/adapters.safetensors` & `outputs/adapters/qlora_config.json`
  - `outputs/03_training_metrics.json`
  - `outputs/03_training_curve.png`
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from qlora.data import LengthGroupedBatchSampler, QLoRACollator, load_oasst1_datasets
from qlora.model_utils import inject_qlora, save_lora_adapters, summarize_memory


def _enable_checkpointing(model: torch.nn.Module) -> None:
    if hasattr(model, "activation_checkpointing_enable"):
        model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
    elif hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()


@torch.no_grad()
def evaluate_loss(
    model: torch.nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    max_batches: int = 20,
) -> float:
    model.eval()
    total_loss = 0.0
    count = 0
    for i, batch in enumerate(val_loader):
        if i >= max_batches:
            break
        batch = {k: v.to(device) for k, v in batch.items()}
        out = model(**batch)
        total_loss += out.loss.item()
        count += 1
    model.train()
    return total_loss / max(count, 1)


def plot_training_curve(
    train_steps: list[int],
    train_losses: list[float],
    val_steps: list[int],
    val_losses: list[float],
    out_path: Path,
    title_suffix: str = "",
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")

    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=150)
    ax.plot(train_steps, train_losses, color="#4C78A8", alpha=0.35, linewidth=1.2, label="Train loss (raw)")

    # Exponential moving average for clean readability
    if train_losses:
        ema = [train_losses[0]]
        for v in train_losses[1:]:
            ema.append(0.85 * ema[-1] + 0.15 * v)
        ax.plot(train_steps, ema, color="#2E86AB", linewidth=2.2, label="Train loss (EMA)")

    if val_steps and val_losses:
        ax.plot(
            val_steps,
            val_losses,
            color="#E45756",
            marker="o",
            linewidth=2.0,
            markersize=6,
            label="Validation loss (OASST1)",
        )
        ax.annotate(
            f"Init val: {val_losses[0]:.3f}",
            xy=(val_steps[0], val_losses[0]),
            xytext=(val_steps[0] + max(train_steps) * 0.04, val_losses[0] + 0.05),
            fontsize=8.8,
            fontweight="bold",
            color="#B22222",
        )
        ax.annotate(
            f"Final val: {val_losses[-1]:.3f}",
            xy=(val_steps[-1], val_losses[-1]),
            xytext=(val_steps[-1] - max(train_steps) * 0.22, val_losses[-1] + 0.07),
            fontsize=8.8,
            fontweight="bold",
            color="#B22222",
        )

    ax.set_title(f"QLoRA Fine-Tuning on OASST1 (Qwen2.5-0.5B, NF4+DQ){title_suffix}", fontweight="bold")
    ax.set_xlabel("Optimizer Step (Effective Batch Size = 16)")
    ax.set_ylabel("Cross-Entropy Loss (Target Tokens Only)")
    ax.legend(loc="upper right", frameon=True)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved training curve to: {out_path}")


def run_qlora_training(
    model_id: str = "Qwen/Qwen2.5-0.5B",
    target_modules: str = "all_linear",
    r: int = 64,
    alpha: float = 16.0,
    dropout: float = 0.1,
    lr: float = 2e-4,
    max_grad_norm: float = 0.3,
    max_steps: int = 100,
    subset_size: int = 500,
    val_size: int = 100,
    max_length: int = 384,
    micro_batch_size: int = 4,
    grad_accum_steps: int = 4,
    eval_every: int = 20,
    lang: str | None = "en",
    seed: int = 42,
    save_dir: Path | None = Path("outputs/adapters"),
    plot_path: Path | None = Path("outputs/03_training_curve.png"),
    metrics_path: Path | None = Path("outputs/03_training_metrics.json"),
) -> dict:
    """Train QLoRA adapters and return full training & validation history."""
    torch.manual_seed(seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    compute_dtype = torch.bfloat16

    print(f"\n{'=' * 72}")
    print(
        f"QLoRA Training | model={model_id} | targets={target_modules} | "
        f"r={r}, alpha={alpha} | steps={max_steps} | device={device}"
    )
    print(f"{'=' * 72}")

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_ds, val_ds = load_oasst1_datasets(
        tokenizer=tokenizer,
        lang=lang,
        max_length=max_length,
        max_train_samples=subset_size,
        max_val_samples=val_size,
        train_on_source=False,
        seed=seed,
    )
    print(f"Dataset ready: {len(train_ds)} train / {len(val_ds)} val conversations (max_length={max_length})")

    collator = QLoRACollator(pad_token_id=tokenizer.pad_token_id, pad_to_multiple_of=8)
    train_sampler = LengthGroupedBatchSampler(
        train_ds.lengths, batch_size=micro_batch_size, mega_batch_mult=25, drop_last=True, seed=seed
    )
    train_loader = DataLoader(train_ds, batch_sampler=train_sampler, collate_fn=collator)
    val_loader = DataLoader(val_ds, batch_size=micro_batch_size, shuffle=False, collate_fn=collator)

    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=compute_dtype)
    model.config.use_cache = False
    inject_qlora(
        model,
        r=r,
        alpha=alpha,
        dropout=dropout,
        target_modules=target_modules,
        double_quant=True,
        compute_dtype=compute_dtype,
        adapter_dtype=torch.float32,
    )
    _enable_checkpointing(model)
    model = model.to(device)
    mem_summary = summarize_memory(model, print_summary=True)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=lr,
        betas=(0.9, 0.999),  # QLoRA paper Appendix B.2: beta2 = 0.999
        weight_decay=0.0,
    )
    warmup_steps = max(1, int(round(max_steps * 0.03)))

    def _lr_lambda(step_idx: int) -> float:
        if step_idx < warmup_steps:
            return float(step_idx + 1) / float(warmup_steps)
        return 1.0  # Constant LR after 3% warmup (Appendix B.2)

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

    # Initial validation loss before any adapter updates
    init_val_loss = evaluate_loss(model, val_loader, device)
    print(f"Step   0 | init_val_loss={init_val_loss:.4f} (ppl={math.exp(min(init_val_loss, 20)):.2f})")

    train_steps: list[int] = []
    train_losses: list[float] = []
    val_steps: list[int] = [0]
    val_losses: list[float] = [init_val_loss]

    model.train()
    optimizer.zero_grad(set_to_none=True)

    start_time = time.perf_counter()
    data_iter = iter(train_loader)
    pbar = tqdm(range(1, max_steps + 1), desc=f"QLoRA ({target_modules})", dynamic_ncols=True)

    for step in pbar:
        accum_loss = 0.0
        for _ in range(grad_accum_steps):
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(train_loader)
                batch = next(data_iter)

            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            loss = outputs.loss / grad_accum_steps
            loss.backward()
            accum_loss += loss.item()

        torch.nn.utils.clip_grad_norm_(trainable_params, max_grad_norm)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)

        train_steps.append(step)
        train_losses.append(accum_loss)
        pbar.set_postfix(loss=f"{accum_loss:.4f}", lr=f"{scheduler.get_last_lr()[0]:.1e}")

        if step % eval_every == 0 or step == max_steps:
            val_loss = evaluate_loss(model, val_loader, device)
            val_steps.append(step)
            val_losses.append(val_loss)
            tqdm.write(
                f"Step {step:3d} | train_loss={accum_loss:.4f} | val_loss={val_loss:.4f} "
                f"(ppl={math.exp(min(val_loss, 20)):.2f})"
            )

    elapsed = time.perf_counter() - start_time
    print(
        f"\nTraining finished in {elapsed:.1f}s ({elapsed / max_steps:.2f}s/step). "
        f"Val loss: {val_losses[0]:.4f} -> {val_losses[-1]:.4f}"
    )

    result = {
        "model_id": model_id,
        "target_modules": target_modules,
        "r": r,
        "alpha": alpha,
        "dropout": dropout,
        "lr": lr,
        "max_grad_norm": max_grad_norm,
        "effective_batch_size": micro_batch_size * grad_accum_steps,
        "max_steps": max_steps,
        "subset_size": len(train_ds),
        "val_size": len(val_ds),
        "max_length": max_length,
        "trainable_params": int(mem_summary["trainable_params"]),
        "trainable_pct": mem_summary["trainable_pct"],
        "qlora_total_mb": mem_summary["qlora_total_mb"],
        "elapsed_seconds": elapsed,
        "train_steps": train_steps,
        "train_losses": train_losses,
        "val_steps": val_steps,
        "val_losses": val_losses,
        "init_val_loss": val_losses[0],
        "final_val_loss": val_losses[-1],
    }

    if save_dir is not None:
        weights_path = save_lora_adapters(
            model,
            save_dir,
            extra_metadata={
                "base_model": model_id,
                "dataset": "OpenAssistant/oasst1",
                "init_val_loss": val_losses[0],
                "final_val_loss": val_losses[-1],
                "max_steps": max_steps,
            },
        )
        print(f"Saved LoRA adapters to: {weights_path}")

    if metrics_path is not None:
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_path.write_text(json.dumps(result, indent=2) + "\n")
        print(f"Saved metrics JSON to: {metrics_path}")

    if plot_path is not None:
        plot_training_curve(train_steps, train_losses, val_steps, val_losses, plot_path)

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="End-to-end QLoRA fine-tuning on OASST1.")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--target-modules", type=str, default="all_linear")
    parser.add_argument("--rank", type=int, default=64)
    parser.add_argument("--alpha", type=float, default=16.0)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max-grad-norm", type=float, default=0.3)
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--subset-size", type=int, default=500)
    parser.add_argument("--val-size", type=int, default=100)
    parser.add_argument("--max-length", type=int, default=384)
    parser.add_argument("--micro-batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--eval-every", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-dir", type=Path, default=Path("outputs/adapters"))
    parser.add_argument("--plot-path", type=Path, default=Path("outputs/03_training_curve.png"))
    parser.add_argument("--metrics-path", type=Path, default=Path("outputs/03_training_metrics.json"))
    args = parser.parse_args()

    run_qlora_training(
        model_id=args.model,
        target_modules=args.target_modules,
        r=args.rank,
        alpha=args.alpha,
        dropout=args.dropout,
        lr=args.lr,
        max_grad_norm=args.max_grad_norm,
        max_steps=args.max_steps,
        subset_size=args.subset_size,
        val_size=args.val_size,
        max_length=args.max_length,
        micro_batch_size=args.micro_batch_size,
        grad_accum_steps=args.grad_accum,
        eval_every=args.eval_every,
        seed=args.seed,
        save_dir=args.save_dir,
        plot_path=args.plot_path,
        metrics_path=args.metrics_path,
    )


if __name__ == "__main__":
    main()
