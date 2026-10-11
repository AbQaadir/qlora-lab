# 00 — QLoRA Learning Roadmap & Plain-English Glossary

> A guided 4-stage self-study curriculum (*Read $\to$ Run $\to$ Inspect $\to$ Experiment*) for mastering **QLoRA (Dettmers et al., 2023)** from first principles using this repository.

---

## Visual Study Flow

```mermaid
flowchart LR
    S1["Stage 1: Theory\ndocs/01_qlora_theory.md\nNF4 + DQ + Memory Math"] --> S2["Stage 2: Code\ndocs/02_code_walkthrough.md\nBit-Packing + Autograd + Data"]
    S2 --> S3["Stage 3: Experiments\ndocs/03_experiments_guide.md\nPPL + 4-Way Fidelity + Ablations"]
    S3 --> S4["Stage 4: Hardware & MLX\ndocs/04_apple_silicon_and_mlx.md\nCUDA vs MPS vs Native Metal"]
    S4 --> V["Verdict & Report\nreports/VERDICT.md\nreports/REPLICATION_REPORT.md"]
```

---

## 4-Stage Guided Curriculum

### Stage 1 — First-Principles Quantization & Memory Math (~25 min)
- **Read:** [`docs/01_qlora_theory.md`](01_qlora_theory.md) — Learn why 65B 16-bit training hits a ~1 TB wall, why block-wise absmax scaling ($B_1=64$) isolates outliers, how `NF4` derives 16 asymmetric normal quantiles with an exact `0.0`, and how Double Quantization trims constant overhead from `0.500` to `0.127` bits/param.
- **Run:**
  ```bash
  uv run pytest tests/test_nf4.py tests/test_double_quant.py -v
  uv run python scripts/01_verify_nf4_and_dq.py --max-layers 0
  ```
- **Inspect:** [`outputs/01_quantization_analysis.png`](../outputs/01_quantization_analysis.png) and [`src/qlora/nf4.py`](../src/qlora/nf4.py).
- **Experiment:** Complete the worked 4-weight hand calculation and self-check quiz at the end of `docs/01_qlora_theory.md`.

### Stage 2 — Custom Autograd, Model Injection & OASST1 Data Masking (~30 min)
- **Read:** [`docs/02_code_walkthrough.md`](02_code_walkthrough.md) — Understand why naive PyTorch dequantization silently caches 16-bit base weights in the autograd graph, how `_DequantLinearFn` prevents that leak, how `inject_qlora` replaces all linear layers while excluding `lm_head`, and how `src/qlora/data.py` extracts OASST1 `rank == 0` trees with `-100` target-only masking.
- **Run:**
  ```bash
  uv run pytest tests/test_qlora_layer.py tests/test_data.py -v
  uv run python scripts/02_memory_benchmark.py
  ```
- **Inspect:** [`src/qlora/layers.py`](../src/qlora/layers.py) (`_DequantLinearFn`), [`src/qlora/data.py`](../src/qlora/data.py), and [`outputs/02_memory_breakdown.png`](../outputs/02_memory_breakdown.png).
- **Experiment:** Inspect `test_no_16bit_base_weight_cached_in_autograd_graph` in [`tests/test_qlora_layer.py`](../tests/test_qlora_layer.py) to see `saved_tensors_hooks` prove zero 16-bit weight leakage.

### Stage 3 — Full Paper Experiments, Fidelity Proof & Ablations (~35 min)
- **Read:** [`docs/03_experiments_guide.md`](03_experiments_guide.md) — Walk through all 8 experiments: post-quantization PPL (Table 2 / Fig. 3), 4-way fidelity comparison + 3-seed variance (Tables 3 & 4), 3-way target-layer ablation (Fig. 2), LoRA rank insensitivity sweep (Fig. 4), target-only masking ablation (Table 10), and qualitative evaluations (Section 6.1).
- **Run (or inspect committed outputs first):**
  ```bash
  uv run python scripts/06_quantization_ppl.py
  uv run python scripts/07_fidelity_comparison.py
  uv run python scripts/08_paper_ablations.py
  ```
- **Inspect:** [`outputs/06_quantization_ppl.png`](../outputs/06_quantization_ppl.png), [`outputs/07_fidelity_comparison.png`](../outputs/07_fidelity_comparison.png), [`outputs/08_paper_ablations.png`](../outputs/08_paper_ablations.png), and [`reports/VERDICT.md`](../reports/VERDICT.md).
- **Experiment:** Try the **Try It Yourself** CLI exercises inside `docs/03_experiments_guide.md`.

### Stage 4 — Hardware Architecture: NVIDIA CUDA vs. Apple Silicon MPS vs. Native MLX (~20 min)
- **Read:** [`docs/04_apple_silicon_and_mlx.md`](04_apple_silicon_and_mlx.md) — Compare discrete VRAM + Paged Optimizers against Apple Silicon Unified Memory, see why fused Metal `mx.quantized_matmul` trains a 3B model in `3.68 GB` at `272.7 tok/s`, and use the 24 GB Mac memory budgeting table.
- **Run:**
  ```bash
  uv run python scripts/05_mlx_qlora_demo.py --iters 100
  ```
- **Inspect:** [`outputs/05_mlx_metrics.json`](../outputs/05_mlx_metrics.json) and [`outputs/05_mlx_eval.md`](../outputs/05_mlx_eval.md).

---

## Plain-English Glossary

| Term | Plain-English Meaning | Where in `qlora-lab` |
| :--- | :--- | :--- |
| **Absmax Quantization** | Divide a block of weights by its largest absolute value so everything fits in $[-1, 1]$, then snap each number to the nearest lookup level. | [`src/qlora/nf4.py`](../src/qlora/nf4.py) |
| **Activation / Gradient Checkpointing** | Drop intermediate layer activations during forward and recompute them during backward to trade extra compute for much lower RAM. | [`scripts/03_train_qlora.py`](../scripts/03_train_qlora.py) |
| **Bit-Packing (`uint8`)** | Cram two 4-bit integers (`0..15`) into a single 8-bit byte (`(high << 4) | low`) because PyTorch has no native `uint4` tensor type. | `pack_4bit` / `unpack_4bit` |
| **Compute Dtype vs. Storage Dtype** | Store frozen base weights at 4-bit (`NF4`) in RAM, but dequantize them on the fly to `bfloat16` right before each matrix multiply. | [`src/qlora/layers.py`](../src/qlora/layers.py) |
| **Double Quantization (`DQ`)** | Quantize the FP32 per-block scaling constants themselves to mean-centered 8-bit integers ($B_2=256$), saving `0.373` bits per weight. | [`src/qlora/double_quant.py`](../src/qlora/double_quant.py) |
| **LoRA Adapter ($A, B$)** | Two small trainable low-rank matrices ($A \in \mathbb{R}^{r \times d_{\text{in}}}$, $B \in \mathbb{R}^{d_{\text{out}} \times r}$) added in parallel to a frozen layer; $B$ starts at `0` so step 0 is an exact identity. | `QLoRALinear` |
| **NF4 (4-Bit NormalFloat)** | A 16-level codebook whose spacing matches the quantiles of a standard bell curve $\mathcal{N}(0, 1)$, giving every bin equal weight density plus an exact `0.0`. | `compute_nf4_quantiles` |
| **Perplexity (`PPL`)** | $\exp(\text{cross-entropy loss})$ — intuitively, the model's effective branching factor (number of equally likely next tokens). Lower is better. | [`scripts/06_quantization_ppl.py`](../scripts/06_quantization_ppl.py) |
| **Shapiro-Wilk Test** | Statistical test checking whether a sample of weights follows a normal (Gaussian) bell curve ($p > 0.05$ means consistent with normality). | [`scripts/01_verify_nf4_and_dq.py`](../scripts/01_verify_nf4_and_dq.py) |
| **SQNR (dB)** | Signal-to-Quantization-Noise Ratio: $10 \log_{10}(\mathbb{E}[W^2] / \mathbb{E}[(W - \hat{W})^2])$. Higher dB means cleaner weight reconstruction. | [`scripts/01_verify_nf4_and_dq.py`](../scripts/01_verify_nf4_and_dq.py) |
| **Target-Only Masking (`-100`)** | Set label IDs of user prompt tokens to `-100` so PyTorch's cross-entropy ignores prompts and trains strictly on assistant responses. | [`src/qlora/data.py`](../src/qlora/data.py) |
| **Unified Memory (Apple Silicon)** | Single shared RAM pool accessed directly by both CPU and Metal GPU with zero PCIe copying. | [`docs/04_apple_silicon_and_mlx.md`](04_apple_silicon_and_mlx.md) |

---

[← Repository Home](../README.md) | **Roadmap** | [Next: 01 — QLoRA Theory →](01_qlora_theory.md)
