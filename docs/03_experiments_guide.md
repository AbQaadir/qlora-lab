# 03 — Experiments Guide & Paper Comparison

> How to run and interpret every experiment in `scripts/`, and how our real Apple Silicon (`Qwen/Qwen2.5-0.5B`) measurements connect directly to **QLoRA (Dettmers et al., 2023)**.

---

## Experiment 1: NF4 Quantiles, Normality & Double Quantization

**Command:**
```bash
uv run python scripts/01_verify_nf4_and_dq.py --max-layers 0
```
**Output:** `outputs/01_quantization_analysis.png`

### What It Tests (Paper Section 3, Table 2, Figure 3, Appendices E & F)
1. **Appendix E exactness**: Derives the 16 asymmetric NF4 levels from $\mathcal{N}(0, 1)$ via `scipy.stats.norm.ppf` and verifies max absolute deviation **`1.19e-7`** (`< 1e-6`) against the exact values printed in Appendix E.
2. **Appendix F normality check**: Runs Shapiro-Wilk normality tests ($p > 0.05$) across 33,600 randomly sampled 64-weight blocks spanning all 168 Transformer linear layers of `Qwen/Qwen2.5-0.5B`:
   - **Overall pass rate: `86.4%`** (highest in `o_proj` at `93.3%`, `gate_proj` `89.9%`, `up_proj` `89.8%`; lowest in `v_proj` at `74.7%`).
   - Parallels Dettmers et al. Appendix F (~92% pass rate on LLaMA-7B), confirming why a Normal-quantile codebook (`NF4`) outperforms uniform (`Int4`) and floating-point (`FP4`) codebooks on real LLM weights.
3. **Real-weight quantization benchmark (357,826,560 linear parameters)**:

| Method | MSE | SQNR (dB) | Cosine Sim | Bits / Param | Compression vs. FP16 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **NF4 + DQ** (`B1=64, B2=256`) | `3.706e-06` | **20.49 dB** | `0.995462` | **4.1270** | **3.88x** |
| **NF4** (`B1=64`) | `3.698e-06` | 20.50 dB | `0.995470` | 4.5000 | 3.56x |
| **FP4 (E2M1)** (`B1=64`) | `4.740e-06` | 19.42 dB | `0.994234` | 4.5000 | 3.56x |
| **Int4** (`B1=64`) | `5.567e-06` | 18.72 dB | `0.993097` | 4.5000 | 3.56x |

**Key takeaway:** NF4 delivers **+1.08 dB SQNR over FP4** and **+1.78 dB over Int4**, while Double Quantization saves **0.373 bits/param** at a virtually zero fidelity cost (`0.01 dB` SQNR difference).

---

## Experiment 2: Training Memory Footprint & Scaling

**Command:**
```bash
uv run python scripts/02_memory_benchmark.py
```
**Output:** `outputs/02_memory_breakdown.png`

### Measured Steady-State Step on Apple M5 Pro (`Qwen/Qwen2.5-0.5B`, MPS, `B=2, L=256`)

| Regime | Weights (+Consts) | Gradients | AdamW States | Activations | Total Measured | Savings |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **16-bit Full FT** | 942.3 MB | 942.3 MB | 1,884.6 MB | 1,153.5 MB | **4,922.7 MB** | — |
| **16-bit LoRA** (`r=64`) | 1,076.5 MB | 134.2 MB | 268.5 MB | 1,186.3 MB | **2,665.6 MB** | **-46%** |
| **4-bit QLoRA (NF4+DQ+GC)** | **570.1 MB** | 134.2 MB | 268.5 MB | 1,189.0 MB | **2,161.8 MB** | **-56%** |

### Why Does Overall Compression Grow Dramatically at 7B–65B? (Connecting to Fig. 1 & Fig. 6)
On `Qwen2.5-0.5B`, two small-model effects make the savings look more modest than on a 65B LLM:
1. **Large tied vocabulary embedding**: Qwen2.5 uses a 151,936-token vocabulary (`136.2M` unquantized BF16 embedding params = `259.7 MB`, ~28% of the entire 0.5B model!). On the 168 Transformer linear layers alone, our NF4+DQ quantization achieves the full **3.88x** compression (`682.5 MB -> 176.0 MB`). At 7B–65B scale, embeddings shrink to `< 4%` of total parameters.
2. **Vocabulary logits in cross-entropy**: Materializing `(B=2, L=256, V=151936)` FP32 logits consumes ~600+ MB regardless of Transformer depth. As model size scales from 0.5B $\to$ 65B (Panel B of `02_memory_breakdown.png`), weight & optimizer savings dominate, compressing 65B training from **~1 TB** down to **< 48 GB** (and bringing 7B–33B comfortably within **24 GB Apple Silicon Unified Memory**).

---

## Experiment 3: End-to-End QLoRA Fine-Tuning on OASST1

**Command:**
```bash
uv run python scripts/03_train_qlora.py --max-steps 100 --subset-size 500
```
**Outputs:** `outputs/03_training_curve.png`, `outputs/03_training_metrics.json`, `outputs/adapters/`

### Configuration (Matching Paper Appendix B.2)
- **Dataset**: `OpenAssistant/oasst1` (English top-ranked `rank == 0` paths, 499 train / 99 val conversations, `-100` target-only masking, `LengthGroupedBatchSampler`).
- **Adapters**: `all_linear` (168 layers, `lm_head` excluded), `r=64`, `alpha=16`, `dropout=0.1` (`35.2M` trainable params).
- **Optimizer**: AdamW ($\beta_1=0.9, \beta_2=0.999$, `weight_decay=0.0`), constant LR `2e-4` with 3% linear warmup, `max_grad_norm=0.3`, effective batch size `16` (`micro_batch=4 x grad_accum=4`).

### Results & Interpreting the Learning Curve
- **Runtime**: `259.9s` (`2.60 s/step`) on Apple M5 Pro MPS using pure PyTorch on-the-fly dequantization.
- **Training loss**: Drops smoothly from `~1.95` (early steps) down to `~1.34` at step 100.
- **Validation loss**: Drops from **`1.9373` (PPL `6.94`)** at step 0 down to **`1.8043` (PPL `6.08`)** at step 60 (~2 epochs over 499 examples), then rises slightly to `1.9149` at step 100 (>3 epochs) — illustrating classic multi-epoch overfitting on a small 500-sample subset with a constant learning rate! For larger runs (`--subset-size 5000` or full Guanaco ~9.2k), 1–2 epochs avoids this uptick entirely.

---

## Experiment 4: LoRA Target-Layer Ablation (Paper Figure 2)

**Command:**
```bash
uv run python scripts/04_ablation_and_eval.py --ablation-steps 40 --subset-size 500
```
**Outputs:** `outputs/04_ablation_targets.png`, `outputs/04_ablation_metrics.json`

### Controlled Comparison Under Identical 4-Bit NF4+DQ Base Quantization (40 Steps, Effective Batch 16)

| Target Preset | Adapted Layers | Trainable Params | Init Val Loss | Final Val Loss | Final Val PPL |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`attention_only` (`q_proj`, `v_proj`)** | 48 | 4.33M (0.88%) | 1.9373 | 1.8456 | 6.33 |
| **`all_linear` (`q,k,v,o` + `gate,up,down`)** | 168 | 35.19M (7.12%) | 1.9373 | **1.8069** | **6.09** |

**Key takeaway:** Adapting **all linear layers** outperforms classic attention-only LoRA (`q, v`) at every single checkpoint (steps 8, 16, 24, 32, 40), cutting validation perplexity from `6.33` to `6.09` (+0.039 nats gain in just 40 steps). This directly mirrors Dettmers et al. Figure 2's core finding: *the number of adapted linear layers matters far more than LoRA rank $r$ when matching full 16-bit finetuning*.

---

## Experiment 5: Qualitative Evaluation (Paper Section 6.1)

**Output:** `outputs/04_qualitative_eval.md`

Comparing Base `Qwen/Qwen2.5-0.5B` (pretrained completion model) vs. 4-bit QLoRA-finetuned `Qwen/Qwen2.5-0.5B` (100 steps on 499 OASST1 samples) across the 5 qualitative categories from Section 6.1 highlights both **alignment gains** and **honest small-model limits**:

1. **Format & Instruction Following (Factual Recall & Math)**:
   - The pretrained Base model frequently breaks character mid-answer, leaking multilingual pretraining fragments (Chinese exam questions, garbled `horesuser` tokens).
   - After just 100 QLoRA steps on OASST1, the model adopts clean, structured English assistant prose (correctly solving the Maya bookstore math problem step by step: `$12 + $6 = $18`, `$25 - $18 = $7`, and explaining atmospheric Rayleigh scattering cleanly).
2. **Honest Small-Scale Failure Modes (Echoing Section 6.1)**:
   - Just as Dettmers et al. document failure modes even in Guanaco-65B (factual hallucination, suggestibility, refusal inconsistency, and reasoning limits), a 0.5B base model fine-tuned for 100 steps on 500 SFT samples without RLHF/DPO still exhibits **suggestibility** (accepting the false Einstein Nobel premise rather than correcting to the photoelectric effect), **lack of safety refusal** on the Wi-Fi prompt, and **Theory-of-Mind** confusion on the Sally-Anne test.
   - Scaling to a 3B instruction-tuned backbone on Apple Silicon via native MLX (`scripts/05_mlx_qlora_demo.py`, Phase 6) shows how base model scale and native 4-bit kernels dramatically close these qualitative gaps.
