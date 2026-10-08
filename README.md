# qlora-lab

From-scratch **PyTorch** and native **Apple Silicon (`mlx-lm`)** replication of **[QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314)** (Dettmers et al., 2023), paired with structured first-principles learning guides and full experimental benchmarks on Apple M5 Pro (24 GB Unified Memory).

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

## Key Results (Measured on Apple M5 Pro, 24 GB Unified Memory)

### 1. Real-Weight Quantization Benchmark (`Qwen/Qwen2.5-0.5B`, All 168 Linear Layers / 357.8M Params)

| Method | MSE | SQNR (dB) | Cosine Sim | Bits / Param | Compression vs. FP16 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **NF4 + DQ** (`B1=64, B2=256`) | `3.706e-06` | **20.49 dB** | `0.995462` | **4.1270** | **3.88x** |
| **NF4** (`B1=64`) | `3.698e-06` | 20.50 dB | `0.995470` | 4.5000 | 3.56x |
| **FP4 (E2M1)** (`B1=64`) | `4.740e-06` | 19.42 dB | `0.994234` | 4.5000 | 3.56x |
| **Int4** (`B1=64`) | `5.567e-06` | 18.72 dB | `0.993097` | 4.5000 | 3.56x |

- Derived NF4 quantiles match **Appendix E** to **`1.19e-7`** (`< 1e-6`) with an exact `0.0` bin.
- **Shapiro-Wilk normality check (Appendix F)**: **`86.4%`** of 33,600 sampled 64-weight blocks pass normality ($p > 0.05$).

![QLoRA Quantization Analysis](outputs/01_quantization_analysis.png)

### 2. Steady-State Training Memory Footprint (`Qwen/Qwen2.5-0.5B`, MPS, `B=2, L=256`)

| Regime | Weights (+Consts) | Gradients | AdamW States | Activations | Total Measured | Savings |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **16-bit Full FT** | 942.3 MB | 942.3 MB | 1,884.6 MB | 1,153.5 MB | **4,922.7 MB** | — |
| **16-bit LoRA** (`r=64`) | 1,076.5 MB | 134.2 MB | 268.5 MB | 1,186.3 MB | **2,665.6 MB** | **-46%** |
| **4-bit QLoRA (NF4+DQ+GC)** | **570.1 MB** | 134.2 MB | 268.5 MB | 1,189.0 MB | **2,161.8 MB** | **-56%** |

![QLoRA Memory Breakdown](outputs/02_memory_breakdown.png)

### 3. OASST1 Fine-Tuning & Figure 2 Target-Layer Ablation

- **From-Scratch PyTorch QLoRA (`Qwen/Qwen2.5-0.5B`, 100 steps, `B_eff=16`)**:
  - Train loss: `~1.95 -> ~1.34`; Validation loss: **`1.9373` (PPL `6.94`) $\to$ `1.8043` (PPL `6.08`)** at step 60 (168 adapted layers, `lm_head` excluded, 35.19M trainable params).
- **Target-Layer Ablation (40 steps, identical 4-bit NF4+DQ base, paralleling Figure 2)**:
  - `attention_only (q_proj, v_proj)` (4.33M params): Final Val Loss `1.8456` (**PPL `6.33`**).
  - `all_linear (q,k,v,o + gate,up,down)` (35.19M params): Final Val Loss **`1.8069`** (**PPL `6.09`**) — winning at every checkpoint!
- **Native Apple Silicon MLX Track (`mlx-community/Qwen2.5-3B-Instruct-4bit`, 100 iters)**:
  - Validation loss: **`1.8421` (PPL `6.31`) $\to$ `1.3089` (PPL `3.70`)** in `171.5s`.
  - Peak Metal memory: **`3.68 GB`** training / **`1.90 GB`** inference at **`272.7 tok/s`**!
  - Qualitative highlight ([outputs/05_mlx_eval.md](outputs/05_mlx_eval.md)): Base `Qwen2.5-3B-Instruct-4bit` fell for the false 1921 general-relativity Nobel premise, whereas our MLX 4-bit QLoRA-adapted model corrected it accurately to the **photoelectric effect**.

| Training Curve | Target-Layer Ablation (Fig. 2) |
| :---: | :---: |
| ![Training Curve](outputs/03_training_curve.png) | ![Ablation Targets](outputs/04_ablation_targets.png) |

---

## Paper-to-Code Reference Map

| QLoRA Paper Section / Artifact | Concept | Implementation / Artifact |
| :--- | :--- | :--- |
| **Section 2 & 3, Eq. (1)–(2)** | Symmetric & block-wise absmax quantization ($B_1 = 64$) | [`src/qlora/nf4.py`](src/qlora/nf4.py) (`quantize_blockwise`, `dequantize_blockwise`) |
| **Section 3, Eq. (4) & Appendix E** | 4-bit NormalFloat (`NF4`) asymmetric quantile table + exact `0.0` + 2-per-byte packing | [`src/qlora/nf4.py`](src/qlora/nf4.py) (`compute_nf4_quantiles`, `NF4_QUANT_TABLE`, `pack_4bit`, `unpack_4bit`) |
| **Section 3 (Double Quantization)** | Mean-centered 8-bit quantization of FP32 block constants ($B_2 = 256$, `0.127` bpp) | [`src/qlora/double_quant.py`](src/qlora/double_quant.py) (`quantize_constants`, `dequantize_constants`, `bits_per_parameter`) |
| **Section 3, Eq. (5)–(6)** | Storage (`NF4`) vs. compute (`BF16`) dtype; on-the-fly dequant in forward & backward without caching 16-bit weights | [`src/qlora/layers.py`](src/qlora/layers.py) (`_DequantLinearFn`, `QLoRALinear`) |
| **Section 4 & Figure 2** | Adapting all Transformer linear layers (`all_linear` vs `attention_only` vs `ffn_only`, excluding `lm_head`) | [`src/qlora/model_utils.py`](src/qlora/model_utils.py) (`inject_qlora`, `save_lora_adapters`), [`scripts/04_ablation_and_eval.py`](scripts/04_ablation_and_eval.py) |
| **Section 3, Table 2 & Figure 3** | NF4 + DQ vs. NF4 vs. FP4 vs. Int4 quantization fidelity & bit-rate | [`scripts/01_verify_nf4_and_dq.py`](scripts/01_verify_nf4_and_dq.py), [`outputs/01_quantization_analysis.png`](outputs/01_quantization_analysis.png) |
| **Appendix F** | Empirical Shapiro-Wilk normality testing of pretrained weights (64-weight blocks) | [`scripts/01_verify_nf4_and_dq.py`](scripts/01_verify_nf4_and_dq.py) |
| **Figure 1 & Figure 6** | 16-bit Full FT vs. 16-bit LoRA vs. 4-bit QLoRA memory breakdown & scaling | [`scripts/02_memory_benchmark.py`](scripts/02_memory_benchmark.py), [`outputs/02_memory_breakdown.png`](outputs/02_memory_breakdown.png) |
| **Section 5.1, Appendix B.1–B.3 (Table 10)** | OASST1 Guanaco `rank == 0` tree extraction, `-100` target-only masking, `group_by_length` batching | [`src/qlora/data.py`](src/qlora/data.py) (`extract_top_ranked_conversations`, `OASST1Dataset`, `LengthGroupedBatchSampler`) |
| **Appendix B.2** | Paper hyperparameters (`r=64, alpha=16, dropout=0.1, beta2=0.999, lr=2e-4, grad_clip=0.3, B_eff=16`) | [`scripts/03_train_qlora.py`](scripts/03_train_qlora.py) |
| **Section 6.1** | Qualitative evaluation (Factual Recall, Suggestibility, Math, Refusal, Theory of Mind) | [`scripts/04_ablation_and_eval.py`](scripts/04_ablation_and_eval.py), [`outputs/04_qualitative_eval.md`](outputs/04_qualitative_eval.md), [`outputs/05_mlx_eval.md`](outputs/05_mlx_eval.md) |
| **Section 3 (Paged Optimizers) $\to$ Apple Silicon** | Unified Memory + native Metal 4-bit QLoRA (`mlx-lm`) on 24 GB Mac | [`scripts/05_mlx_qlora_demo.py`](scripts/05_mlx_qlora_demo.py), [`docs/04_apple_silicon_and_mlx.md`](docs/04_apple_silicon_and_mlx.md) |

---

## Learning Documentation

1. [`docs/01_qlora_theory.md`](docs/01_qlora_theory.md) — First-principles derivation of 65B memory walls, block-wise outlier mitigation, NF4 quantile optimality, Double Quantization bit math, and storage vs. compute dtypes.
2. [`docs/02_code_walkthrough.md`](docs/02_code_walkthrough.md) — Annotated equation-to-code walkthrough of 4-bit bit-packing, why standard PyTorch autograd leaks 16-bit base weights, and how `_DequantLinearFn` prevents it.
3. [`docs/03_experiments_guide.md`](docs/03_experiments_guide.md) — Interpreting every plot, metric, ablation, and qualitative generation across small-scale Apple Silicon runs vs. the paper's 7B–65B tables.
4. [`docs/04_apple_silicon_and_mlx.md`](docs/04_apple_silicon_and_mlx.md) — NVIDIA CUDA + `bitsandbytes` + Paged Optimizers vs. Apple Silicon Unified Memory + PyTorch MPS vs. Native MLX, with 24 GB Mac memory budgeting tables.

---

## Quickstart & Reproduction

```bash
# Install environment (Python 3.12 via uv)
uv sync

# 1. Run full automated unit test suite (56 tests: NF4, DQ, autograd memory & gradients, OASST1)
uv run pytest -v

# 2. Verify Appendix E NF4 table, Appendix F Shapiro-Wilk normality, & NF4+DQ vs FP4/Int4
uv run python scripts/01_verify_nf4_and_dq.py --max-layers 0

# 3. Benchmark steady-state MPS memory (16-bit Full FT vs 16-bit LoRA vs 4-bit QLoRA)
uv run python scripts/02_memory_benchmark.py

# 4. Run end-to-end from-scratch PyTorch QLoRA fine-tuning on OASST1
uv run python scripts/03_train_qlora.py --max-steps 100 --subset-size 500

# 5. Run Figure 2 target-layer ablation & Section 6.1 qualitative evaluation
uv run python scripts/04_ablation_and_eval.py --ablation-steps 40 --subset-size 500

# 6. Run native Apple Silicon MLX 4-bit QLoRA demo (Qwen2.5-3B-Instruct-4bit)
uv run python scripts/05_mlx_qlora_demo.py --iters 100
```

Trained adapters and Model Card are staged for Hugging Face Hub at `Qaadir/qlora-lab` (see [`hf_export/README.md`](hf_export/README.md)).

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
