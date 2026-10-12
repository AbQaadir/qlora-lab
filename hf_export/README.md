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

# QLoRA-Qwen2.5-0.5B-OASST1: From-Scratch 4-Bit NF4 + Double Quantization Adapters

These LoRA adapters were trained from scratch using **[`qlora-lab`](https://github.com/AbQaadir/qlora-lab)** — a clean PyTorch + Apple Silicon MLX replication of **[QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314)** (Dettmers et al., 2023) without external quantization libraries (`bitsandbytes`).

Every core paper mechanism is implemented from first principles:
- **4-bit NormalFloat (`NF4`)**: Exact Appendix E asymmetric normal quantile table (max deviation `1.19e-7` from `scipy.stats.norm.ppf`), exact `0.0` bin, `blocksize=64`, and 2-per-byte `uint8` bit-packing.
- **Double Quantization (`DQ`)**: Mean-centered symmetric `int8` quantization of FP32 block constants (`blocksize2=256`), cutting constant overhead from `0.500` to `0.127` bits/param (**`4.127` bits/param total**, **3.88x** linear weight compression vs. FP16).
- **Custom On-the-Fly Autograd**: `_DequantLinearFn(torch.autograd.Function)` dequantizes frozen NF4+DQ weights on the fly in both forward and backward passes without caching 16-bit base weights in the autograd graph (proven via `saved_tensors_hooks`).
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

## Paper Replication Evaluation Highlights

### 1. Weight Quantization & Post-Quantization Model Perplexity (Table 2 & Figure 3)
Evaluated across all 168 linear layers (`357.8M` params) and `149` held-out OASST1 validation conversations (`34,144` target tokens):

| Precision Mode | Linear Bits / Param | Weight SQNR (dB) | Zero-Shot Val Loss | Zero-Shot Val PPL | $\Delta$ PPL vs. BF16 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **BF16 (Reference)** | `16.000` | $\infty$ | `1.7229` | **`5.601`** | `0.000` |
| **NF4 + DQ** (`B1=64, B2=256`) | **`4.127`** (`3.88x`) | **`20.49`** | `1.8202` | **`6.173`** | `+0.572` |
| **NF4** (`B1=64`) | `4.500` (`3.56x`) | `20.50` | `1.8205` | `6.175` | `+0.574` |
| **FP4 (E2M1)** (`B1=64`) | `4.500` (`3.56x`) | `19.42` | `1.8411` | `6.304` | `+0.703` |
| **Int4** (`B1=64`) | `4.500` (`3.56x`) | `18.72` | `1.8980` | `6.673` | `+1.072` |

- **Shapiro-Wilk Normality (Appendix F)**: **`86.4%`** of 33,600 64-weight blocks pass normality ($p > 0.05$).

![Quantization Analysis](plots/01_quantization_analysis.png)
![Post-Quantization PPL](plots/06_quantization_ppl.png)

### 2. Controlled 4-Way Training Fidelity, Memory & 3-Seed Variance (Tables 3 & 4, Fig. 1 & 6)
Controlled 40-step training on identical OASST1 data (`499` train / `99` val, `B_eff=16`):

| Regime | LR | Init PPL | Final PPL | Val Loss | Peak MPS Alloc |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **16-bit Full FT** | `2e-5` | `5.846` | `5.359` | `1.6788` | `4,322.2 MB` |
| **16-bit LoRA** (`r=64`) | `2e-4` | `5.846` | **`5.335`** | `1.6743` | `1,986.8 MB` |
| **4-bit QLoRA (`NF4+DQ`)** | `2e-4` | `6.435` | **`5.722`** | `1.7443` | **`1,494.8 MB`** (`-65%`) |
| **4-bit QLoRA (`FP4`)** | `2e-4` | `6.525` | `5.777` | `1.7539` | `1,499.3 MB` |

- **3-Seed NF4+DQ Variance (`[42, 123, 777]`)**: Val Loss **`1.7479 ± 0.0031`** | Val PPL **`5.743 ± 0.018`**.
- **Steady-State Step-2 Memory (`B=2, L=256`)**: `4,922.7 MB` Full FT $\to$ `2,665.6 MB` 16-bit LoRA (`-46%`) $\to$ **`2,161.8 MB` 4-bit QLoRA (`-56%`)**.
- **Honest 0.5B Scale Caveat**: `NF4+DQ` beats `FP4` at every step and cuts peak MPS memory by 65%, while recovering ~55% of the 0.5B zero-shot 4-bit quantization floor (`+0.387` PPL vs. 16-bit LoRA). Full 16-bit parity emerges cleanly at $\ge$ 7B scale.

![Memory Breakdown](plots/02_memory_breakdown.png)
![4-Way Fidelity Comparison](plots/07_fidelity_comparison.png)

### 3. Paper Ablations — Figure 2, Figure 4 & Table 10 (40 Steps, 4-Bit NF4+DQ)
- **Figure 2 (3-Way Target Layers, `r=64`)**: **`all_linear` `5.722` PPL** $<$ `ffn_only` `5.763` PPL $<$ `attention_only (q,v)` `5.924` PPL. At matched ~4.4M param budget, `all_linear (r=8)` (**`5.729` PPL**) crushes `attention_only (r=64)` (`5.924` PPL)!
- **Figure 4 (Rank Sweep on `all_linear`, fixed $\alpha=16$)**: `r=8` (`5.729`) | `r=16` (`5.717`) | `r=32` (`5.724`) | `r=64` (`5.722`) — total spread **`0.012` PPL** across 8x trainable params (smaller than 3-seed std `0.018`!).
- **Table 10 (Loss Masking, identical target-only val)**: `target_only` (`-100` masked, **`5.722` PPL**) beats `source_and_target` (`5.757` PPL).
- **100-Step Main Run (`adapters.safetensors`)**: Train loss `~1.95 -> ~1.34`; batch-averaged val loss `1.9373` (PPL `6.94`) $\to$ **`1.8043` (PPL `6.08`)** at step 60 (final `1.9149` at step 100).

![Training Curve](plots/03_training_curve.png)
![Target-Layer Ablation](plots/04_ablation_targets.png)
![Paper Ablations Fig 2, Fig 4 & Table 10](plots/08_paper_ablations.png)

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

adapter_dir = snapshot_download("Qaadir/QLoRA-Qwen2.5-0.5B-OASST1")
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

> **Prompt:** A bookstore sells notebooks for \$4 each and pens for \$1.50 each. Maya buys 3 notebooks and 4 pens, and pays with a \$25 bill. How much change should she receive? Show your steps.
>
> **Base `Qwen2.5-0.5B`:** Solves the arithmetic (\$7) but leaks unrelated Chinese multiple-choice exam text immediately afterward.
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
