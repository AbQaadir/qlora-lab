# QLoRA Paper Replication on Apple Silicon (`qlora-lab`)

[![Paper](https://img.shields.io/badge/Paper-arXiv%3A2305.14314-b31b1b.svg)](https://arxiv.org/abs/2305.14314)
[![HF Adapters](https://img.shields.io/badge/🤗%20Adapters-Qaadir%2FQLoRA--Qwen2.5--0.5B--OASST1-yellow.svg)](https://huggingface.co/Qaadir/QLoRA-Qwen2.5-0.5B-OASST1)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-lightgrey.svg)](LICENSE)
[![Hardware](https://img.shields.io/badge/Apple%20Silicon-M5%20Pro%20MPS%20%2B%20MLX-black.svg)](#quickstart--reproduction)

A clean, zero-shortcut, from-scratch **PyTorch** and native **Apple Silicon (`mlx-lm`)** replication of **Dettmers et al. (2023), *QLoRA: Efficient Finetuning of Quantized LLMs* (`arXiv:2305.14314`, NeurIPS 2023)** — built without external quantization libraries (`bitsandbytes`) and paired with a 4-stage self-study curriculum.

Every core mechanism from the paper — **4-bit NormalFloat (`NF4`)**, **2-per-byte `uint8` bit-packing**, **Double Quantization (`DQ`)**, **custom on-the-fly `torch.autograd.Function`**, **Table 2 / Fig. 3 post-quantization perplexity**, **Tables 3 & 4 4-way fidelity comparison + 3-seed variance**, **Fig. 2 3-way target-layer ablation**, **Fig. 4 rank insensitivity sweep**, **Table 10 target-only masking**, and **Section 5/6.1 Guanaco OASST1 training & qualitative evaluation** — is verified end-to-end with 62 automated unit tests and raw committed JSON telemetry.

> **Scope note:** This repository is a *transfer replication* of QLoRA on modern open-weight **`Qwen/Qwen2.5-0.5B`** (from-scratch PyTorch NF4+DQ) and **`mlx-community/Qwen2.5-3B-Instruct-4bit`** (native Apple Silicon MLX) using the paper's exact **`OpenAssistant/oasst1` (Guanaco)** dataset. It validates the paper's algorithmic, quantization, memory, fidelity, and ablation claims on local 24 GB Apple Silicon hardware; it does not re-run the paper's 7B–65B LLaMA MMLU/Vicuna tables.

> **Read the full analysis & self-study guides:** [Executive Claim-by-Claim Verdict (`reports/VERDICT.md`)](reports/VERDICT.md) | [Detailed Replication Report (`reports/REPLICATION_REPORT.md`)](reports/REPLICATION_REPORT.md) | [4-Stage Learning Roadmap (`docs/00_learning_roadmap.md`)](docs/00_learning_roadmap.md)

---

## Key Replication Results (Apple M5 Pro, 24 GB Unified Memory)

| Claim from Dettmers et al. (2023) | Measured Result | Verdict |
| :--- | :--- | :---: |
| **NF4 Quantile Grid** (Sec. 3, Eq. 4 & App. E) | `scipy.stats.norm.ppf` derivation matches Appendix E to **`1.19e-7`** (`< 1e-6`), exact `0.0` at idx 7, lossless `uint8` bit-packing | **PASS** |
| **Pretrained Weight Normality** (App. F) | Shapiro-Wilk ($B=64$, `33,600` blocks across all 168 linear layers): **`86.4%`** normal ($p > 0.05$; `o_proj` `93.3%`) | **PASS** |
| **Double Quantization** (Sec. 3, $B_1=64, B_2=256$) | Constant overhead `0.500 -> 0.127` bpp (**`4.127` bpp = `3.88x` linear compression**); SQNR drops only `0.01 dB` (`20.50 -> 20.49 dB`) | **PASS** |
| **On-the-Fly Autograd** (Eq. 5–6) | `saved_tensors_hooks` proves **zero** 16-bit base weights cached in `ctx`; exact gradient parity (`atol=1e-6`), `lm_head` excluded | **PASS** |
| **Post-Quantization Perplexity** (Table 2 & Fig. 3, `34,144` val tokens) | `BF16` **`5.601`** $<$ `NF4+DQ` **`6.173`** $\approx$ `NF4` **`6.175`** $<$ `FP4` **`6.304`** $<$ `Int4` **`6.673`** | **PASS** |
| **Memory Reduction** (Fig. 1 & Fig. 6, MPS) | Steady-state: `4,923 MB` Full FT $\to$ `2,666 MB` 16-bit LoRA (`-46%`) $\to$ **`2,162 MB` 4-bit QLoRA (`-56%`)**; 4-way peak alloc **`-65%`** (`4.22 -> 1.46 GB`) | **PASS** |
| **NF4 Beats FP4 in Training** (Tables 3 & 4, 40 steps) | **`NF4+DQ` PPL `5.722`** (`1.7443` loss) beats **`FP4` PPL `5.777`** (`1.7539` loss) at every checkpoint | **PASS** |
| **4-Bit QLoRA vs. 16-Bit Full FT & LoRA** (Tables 3 & 4) | `16-bit LoRA` (**`5.335`**) $\le$ `16-bit Full FT` (`5.359`); `NF4+DQ` (`5.722`) drops `-0.713` PPL at `-65%` RAM, leaving a `+0.387` PPL floor at 0.5B scale | **PARTIAL (0.5B caveat)** |
| **3-Way Target-Layer Ablation** (Fig. 2, `r=64`) | **`all_linear` `5.722`** $<$ `ffn_only` `5.763` $<$ `attention_only (q,v)` `5.924`; matched ~4.4M budget: `all_linear (r=8)` **`5.729`** vs `attention_only (r=64)` `5.924` | **PASS** |
| **LoRA Rank $r$ Insensitivity** (App. A.1 & Fig. 4, $\alpha=16$) | `r=8`: `5.729` \| `r=16`: `5.717` \| `r=32`: `5.724` \| `r=64`: `5.722` — **`0.012` PPL** spread across 8x params (`<` 3-seed std!) | **PASS** |
| **Target-Only Masking (`-100`)** (App. B.3 & Table 10) | `train_on_source=False` (**`5.722` PPL**) beats `train_on_source=True` (`5.757` PPL) on identical held-out target-only val | **PASS** |
| **3-Seed Stability & MLX 3B Scale** (Sec. 5 & 6.1) | 3-seed NF4+DQ: **`5.743 ± 0.018` PPL** (`1.7479 ± 0.0031` loss); MLX `Qwen2.5-3B-Instruct-4bit`: val **`1.8421 -> 1.3089`** in **`3.68 GB`** Metal at **`272.7 tok/s`** | **PASS** |

---

## Architecture Overview

```mermaid
flowchart LR
    subgraph Storage ["4-Bit Frozen Storage (~4.127 bits/param)"]
        W["NF4 Packed Weights\n(uint8, 2/byte, B1=64)"]
        DQ["Double Quant Constants\n(int8 q_absmax + fp32 c1, B2=256)"]
    end

    subgraph Autograd ["Custom _DequantLinearFn (Eq. 5 & 6)"]
        FWD["Forward: On-the-fly BF16 Dequant\nY_base = X @ W_BF16^T\n(immediately drops W_BF16)"]
        BWD["Backward: Re-dequantize W_BF16\ndE/dX = dE/dY @ W_BF16\n(returns None for frozen buffers)"]
    end

    subgraph Adapters ["Trainable LoRA Branch (All Linear Layers)"]
        LORA["Y_lora = (alpha / r) * Dropout(X) @ A^T @ B^T\nKaiming A, Zero-init B (FP32 master)"]
    end

    W --> FWD
    DQ --> FWD
    W --> BWD
    DQ --> BWD
    FWD --> SUM["Y = Y_base + Y_lora"]
    LORA --> SUM
```

---

## Visual Proofs Gallery

| NF4, Normality & Double Quantization (`01`) | Table 2 & Fig. 3: Post-Quant Model PPL (`06`) |
| :---: | :---: |
| ![Quantization Analysis](outputs/01_quantization_analysis.png) | ![Post-Quantization PPL](outputs/06_quantization_ppl.png) |

| Fig. 1 & 6: Memory Breakdown & 65B Scaling (`02`) | Tables 3 & 4: 4-Way Fidelity + 3-Seed Variance (`07`) |
| :---: | :---: |
| ![Memory Breakdown](outputs/02_memory_breakdown.png) | ![4-Way Fidelity Comparison](outputs/07_fidelity_comparison.png) |

| 100-Step OASST1 Training Curve (`03`) | 2-Way Target-Layer Check (`04`) |
| :---: | :---: |
| ![Training Curve](outputs/03_training_curve.png) | ![Ablation Targets](outputs/04_ablation_targets.png) |

<p align="center">
  <img src="outputs/08_paper_ablations.png" alt="Figure 2 (3-Way), Figure 4 (Rank Sweep), and Table 10 (Masking) Ablations" width="98%" />
</p>

---

## Paper-to-Code Reference Map

| QLoRA Paper Section / Artifact | Concept | Implementation / Artifact |
| :--- | :--- | :--- |
| **Section 2 & 3, Eq. (1)–(2)** | Symmetric & block-wise absmax quantization ($B_1 = 64$) | [`src/qlora/nf4.py`](src/qlora/nf4.py) (`quantize_blockwise`, `dequantize_blockwise`) |
| **Section 3, Eq. (4) & Appendix E** | 4-bit NormalFloat (`NF4`) asymmetric quantile table + exact `0.0` + 2-per-byte packing | [`src/qlora/nf4.py`](src/qlora/nf4.py) (`compute_nf4_quantiles`, `NF4_QUANT_TABLE`, `pack_4bit`, `unpack_4bit`) |
| **Section 3 (Double Quantization)** | Mean-centered 8-bit quantization of FP32 block constants ($B_2 = 256$, `0.127` bpp) | [`src/qlora/double_quant.py`](src/qlora/double_quant.py) (`quantize_constants`, `dequantize_constants`, `bits_per_parameter`) |
| **Section 3, Eq. (5)–(6)** | Storage (`NF4`) vs. compute (`BF16`) dtype; on-the-fly dequant without caching 16-bit weights | [`src/qlora/layers.py`](src/qlora/layers.py) (`_DequantLinearFn`, `QLoRALinear`) |
| **Appendix F** | Empirical Shapiro-Wilk normality testing of pretrained weights (64-weight blocks) | [`scripts/01_verify_nf4_and_dq.py`](scripts/01_verify_nf4_and_dq.py), [`outputs/01_quantization_analysis.png`](outputs/01_quantization_analysis.png) |
| **Table 2 & Figure 3** | Zero-shot post-quantization model perplexity (`BF16` vs `NF4+DQ` vs `NF4` vs `FP4` vs `Int4`) | [`scripts/06_quantization_ppl.py`](scripts/06_quantization_ppl.py), [`outputs/06_quantization_ppl.png`](outputs/06_quantization_ppl.png) |
| **Figure 1 & Figure 6** | 16-bit Full FT vs. 16-bit LoRA vs. 4-bit QLoRA memory breakdown & 65B scaling | [`scripts/02_memory_benchmark.py`](scripts/02_memory_benchmark.py), [`outputs/02_memory_breakdown.png`](outputs/02_memory_breakdown.png) |
| **Section 4, Tables 3 & 4** | Controlled 4-way fidelity comparison (`Full FT` vs `16-bit LoRA` vs `NF4+DQ` vs `FP4`) + 3-seed variance | [`scripts/07_fidelity_comparison.py`](scripts/07_fidelity_comparison.py), [`outputs/07_fidelity_comparison.png`](outputs/07_fidelity_comparison.png) |
| **Section 4, Fig. 2 & App. A.1 Fig. 4** | 3-way target-layer ablation (`all_linear`, `ffn_only`, `attention_only`) + rank sweep `r ∈ {8,16,32,64}` | [`src/qlora/model_utils.py`](src/qlora/model_utils.py), [`scripts/08_paper_ablations.py`](scripts/08_paper_ablations.py) |
| **Section 5.1, App. B.1–B.3 (Table 10)** | OASST1 Guanaco `rank == 0` tree extraction, `-100` target-only masking ablation, `group_by_length` | [`src/qlora/data.py`](src/qlora/data.py), [`scripts/08_paper_ablations.py`](scripts/08_paper_ablations.py) |
| **Section 6.1** | 5-category qualitative eval (Factual Recall, Suggestibility, Math, Refusal, Theory of Mind) | [`scripts/04_ablation_and_eval.py`](scripts/04_ablation_and_eval.py), [`outputs/04_qualitative_eval.md`](outputs/04_qualitative_eval.md), [`outputs/05_mlx_eval.md`](outputs/05_mlx_eval.md) |
| **Section 3 (Paged Optimizers) $\to$ Apple Silicon** | Unified Memory + native Metal 4-bit QLoRA (`mlx-lm`) on 24 GB Mac | [`scripts/05_mlx_qlora_demo.py`](scripts/05_mlx_qlora_demo.py), [`docs/04_apple_silicon_and_mlx.md`](docs/04_apple_silicon_and_mlx.md) |

---

## Learning Documentation (4-Stage Curriculum)

Start with the guided study roadmap and work straight through:

0. [`docs/00_learning_roadmap.md`](docs/00_learning_roadmap.md) — 4-stage *Read $\to$ Run $\to$ Inspect $\to$ Experiment* study plan & plain-English glossary.
1. [`docs/01_qlora_theory.md`](docs/01_qlora_theory.md) — 65B memory walls, block-wise outlier mitigation, NF4 quantile derivation (`offset=0.9677083`), worked 4-weight hand calculation, Double Quantization bit math, and self-check quiz.
2. [`docs/02_code_walkthrough.md`](docs/02_code_walkthrough.md) — 4-bit bit-packing, why naive PyTorch autograd leaks 16-bit weights, `_DequantLinearFn`, model injection, OASST1 tree/masking pipeline (`data.py`), and self-check quiz.
3. [`docs/03_experiments_guide.md`](docs/03_experiments_guide.md) — Detailed guide to all 8 experiments, plot-reading tips, hands-on CLI exercises, and self-check quiz.
4. [`docs/04_apple_silicon_and_mlx.md`](docs/04_apple_silicon_and_mlx.md) — NVIDIA CUDA + Paged Optimizers vs. Apple Silicon Unified Memory + MPS vs. Native MLX, 24 GB Mac memory budgeting table, CLI flag reference, and self-check quiz.

---

## Quickstart & Reproduction

```bash
# Install environment (Python 3.12 via uv)
uv sync

# Run full automated unit test suite (62 tests: NF4, DQ, autograd hooks, quant types, OASST1)
uv run pytest -v

# Reproduce ALL 8 experiments end-to-end (or pass --fast for a rapid smoke run)
./reproduce.sh
./reproduce.sh --fast
```

### Individual Experiment Scripts

```bash
uv run python scripts/01_verify_nf4_and_dq.py --max-layers 0          # Appendix E, Appendix F, NF4+DQ vs FP4/Int4
uv run python scripts/02_memory_benchmark.py                          # Steady-state MPS memory + 65B scaling
uv run python scripts/03_train_qlora.py --max-steps 100 --subset-size 500  # 100-step OASST1 training + adapters
uv run python scripts/04_ablation_and_eval.py --ablation-steps 40     # 2-way target check + Sec. 6.1 qualitative eval
uv run python scripts/05_mlx_qlora_demo.py --iters 100                # Native Apple Silicon MLX 3B-4bit track
uv run python scripts/06_quantization_ppl.py                          # Table 2 & Fig. 3 post-quant model PPL
uv run python scripts/07_fidelity_comparison.py                       # Tables 3 & 4 4-way fidelity + 3-seed variance
uv run python scripts/08_paper_ablations.py                           # Fig. 2 (3-way), Fig. 4 (rank), Table 10 (masking)
```

### Loading Published Adapters from Hugging Face Hub

Trained adapters and Model Card are published at **[`Qaadir/QLoRA-Qwen2.5-0.5B-OASST1`](https://huggingface.co/Qaadir/QLoRA-Qwen2.5-0.5B-OASST1)** (see [`hf_export/README.md`](hf_export/README.md)):

```python
import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer
from qlora import inject_qlora, load_lora_adapters

adapter_dir = snapshot_download("Qaadir/QLoRA-Qwen2.5-0.5B-OASST1")
device = "mps" if torch.backends.mps.is_available() else "cpu"

tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B", dtype=torch.bfloat16)
inject_qlora(model, r=64, alpha=16.0, dropout=0.0, target_modules="all_linear", double_quant=True)
load_lora_adapters(model, adapter_dir)
model = model.to(device).eval()
```

---

## Citation

```bibtex
@inproceedings{dettmers2023qlora,
  title     = {QLoRA: Efficient Finetuning of Quantized LLMs},
  author    = {Dettmers, Tim and Pagnoni, Artidoro and Holtzman, Ari and Zettlemoyer, Luke},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2023}
}
```
