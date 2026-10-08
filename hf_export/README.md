---
license: apache-2.0
base_model: Qwen/Qwen2.5-0.5B
datasets:
- OpenAssistant/oasst1
language:
- en
library_name: pytorch
tags:
- qlora
- lora
- nf4
- double-quantization
- quantization
- fine-tuning
- apple-silicon
- oasst1
- qwen2
---

# qlora-lab: From-Scratch 4-Bit NF4 + Double Quantization QLoRA Adapters (`Qwen/Qwen2.5-0.5B`)

These LoRA adapters were trained from scratch using **`qlora-lab`** — a clean PyTorch + Apple Silicon MLX replication of **[QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314)** (Dettmers et al., 2023) without external quantization libraries (`bitsandbytes`).

Every core paper mechanism is implemented directly from first principles:
- **4-bit NormalFloat (`NF4`)**: Exact Appendix E asymmetric normal quantile table (max deviation `1.19e-7` from `scipy.stats.norm.ppf`), exact `0.0` bin, `blocksize=64`, and 2-per-byte `uint8` bit-packing.
- **Double Quantization (`DQ`)**: Mean-centered symmetric `int8` quantization of FP32 block constants (`blocksize2=256`), cutting constant overhead from `0.500` to `0.127` bits/param (**`4.127` bits/param total**, **3.88x** linear weight compression vs. FP16).
- **Custom On-the-Fly Autograd**: `_DequantLinearFn(torch.autograd.Function)` dequantizes frozen NF4+DQ weights on the fly in both forward and backward passes without caching 16-bit base weights in the autograd graph.
- **Guanaco OASST1 Recipe**: Extracts strictly top-ranked (`rank == 0`) reply paths from `OpenAssistant/oasst1`, applies `-100` target-only loss masking (`train_on_source=False`), and uses length-grouped batching (`group_by_length`).

---

## Training Hyperparameters (Appendix B.2)

| Hyperparameter | Value |
| :--- | :--- |
| Base Model | `Qwen/Qwen2.5-0.5B` |
| Quantization | 4-bit `NF4` (`B1=64`) + Double Quantization (`B2=256`) |
| Compute / Adapter Dtype | `bfloat16` compute / `float32` LoRA master weights |
| Target Modules | `all_linear` (all 168 Transformer linear projections; `lm_head` excluded) |
| LoRA Rank / Alpha / Dropout | `r=64`, `alpha=16.0`, `dropout=0.1` (`35,192,832` trainable params, `7.12%`) |
| Optimizer | `AdamW` ($\beta_1=0.9, \beta_2=0.999$, `weight_decay=0.0`) |
| Learning Rate & Clipping | Constant `2e-4` (3% linear warmup), `max_grad_norm=0.3` |
| Batch & Steps | Effective batch size `16` (`4 x 4` grad accum), `100` optimizer steps |
| Dataset Subset | `OpenAssistant/oasst1` (English `rank == 0` trees: `499` train / `99` val, `max_length=384`) |
| Hardware | Apple M5 Pro (`arm64`, 24 GB Unified Memory, PyTorch MPS) |

---

## Evaluation & Experiment Highlights

### 1. Quantization Fidelity (`Qwen/Qwen2.5-0.5B`, 357.8M Linear Params)
- **NF4 + DQ**: **`20.49 dB` SQNR** (`3.706e-06` MSE, `0.995462` cosine similarity, **`4.1270` bits/param**).
- **NF4 (no DQ)**: `20.50 dB` SQNR (`4.5000` bits/param) — Double Quantization saves `0.373` bpp at `0.01 dB` cost.
- **FP4 (E2M1)**: `19.42 dB` SQNR | **Int4**: `18.72 dB` SQNR.
- **Shapiro-Wilk Normality (Appendix F)**: **`86.4%`** of 33,600 64-weight blocks pass normality ($p > 0.05$).

![Quantization Analysis](plots/01_quantization_analysis.png)

### 2. Steady-State Training Memory (`Qwen/Qwen2.5-0.5B`, MPS `B=2, L=256`)
- **16-bit Full FT**: `4,922.7 MB`
- **16-bit LoRA (`r=64`)**: `2,665.6 MB` (`-46%`)
- **4-bit QLoRA (`NF4 + DQ + GC`)**: **`2,161.8 MB` (`-56%`)**

![Memory Breakdown](plots/02_memory_breakdown.png)

### 3. OASST1 Training Curve & Figure 2 Target-Layer Ablation
- **Main Training Run (100 steps, 259.9s)**: Train loss `~1.95 -> ~1.34`; Validation loss **`1.9373` (PPL `6.94`) $\to$ `1.8043` (PPL `6.08`)** at step 60 (final `1.9149` at step 100 after >3 epochs on 499 examples).
- **Target-Layer Ablation (40 steps, identical 4-bit base)**:
  - `all_linear` (168 layers): Val loss **`1.8069` (PPL `6.09`)**
  - `attention_only (q, v)` (48 layers): Val loss `1.8456` (PPL `6.33`)

![Training Curve](plots/03_training_curve.png)
![Target-Layer Ablation](plots/04_ablation_targets.png)

### 4. Companion Native MLX Track (`mlx-community/Qwen2.5-3B-Instruct-4bit`)
Running the same OASST1 top-ranked dataset on native Apple Silicon Metal (`mlx-lm`, 100 iters, `lr=1e-5`, all layers, `--mask-prompt`):
- Validation loss: **`1.8421` $\to$ `1.3089`** (PPL `6.31` $\to$ `3.70`).
- Peak Metal memory: **`3.68 GB`** training / **`1.90 GB`** inference at **`272.7 tok/s`**.

---

## Usage (Loading These Adapters with `qlora-lab`)

```python
import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer
from qlora import inject_qlora, load_lora_adapters

adapter_dir = snapshot_download("Qaadir/qlora-lab")
device = "mps" if torch.backends.mps.is_available() else "cpu"

tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B", dtype=torch.bfloat16)

inject_qlora(
    model,
    r=64,
    alpha=16.0,
    dropout=0.0,
    target_modules="all_linear",
    double_quant=True,
    compute_dtype=torch.bfloat16,
)
load_lora_adapters(model, adapter_dir)
model = model.to(device).eval()

prompt = "<|im_start|>user\nExplain in three sentences why the sky is blue.<|im_end|>\n<|im_start|>assistant\n"
inputs = tokenizer(prompt, return_tensors="pt").to(device)
with torch.no_grad():
    out = model.generate(**inputs, max_new_tokens=128, do_sample=True, top_p=0.9, temperature=0.7)
print(tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

---

## Qualitative Example (Step-by-Step Math)

> **Prompt:** A bookstore sells notebooks for $4 each and pens for $1.50 each. Maya buys 3 notebooks and 4 pens, and pays with a $25 bill. How much change should she receive? Show your steps.
>
> **Base `Qwen2.5-0.5B`:** Solves the arithmetic (`$7`) but leaks unrelated Chinese multiple-choice exam text immediately afterward.
>
> **QLoRA-Finetuned `Qwen2.5-0.5B`:** Produces a clean, structured step-by-step English explanation (`3 * $4 = $12`, `4 * $1.50 = $6`, `$12 + $6 = $18`, `$25 - $18 = $7`).

---

## Limitations & Intended Use

This adapter checkpoint is an **educational & research replication artifact** trained for 100 steps on a 500-conversation English subset of OASST1 using a small 0.5B pretrained base model without RLHF/DPO safety alignment. It is intended for studying QLoRA quantization, custom autograd mechanics, and fine-tuning dynamics — **not** for production deployment or safety-critical applications.

## Citation

```bibtex
@inproceedings{dettmers2023qlora,
  title     = {QLoRA: Efficient Finetuning of Quantized LLMs},
  author    = {Dettmers, Tim and Pagnoni, Artidoro and Holtzman, Ari and Zettlemoyer, Luke},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2023}
}
```
