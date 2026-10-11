# 03 — Experiments Guide & Paper Comparison

> How to run, read, and interpret all 8 experiments in [`scripts/`](../scripts/), and how our real Apple M5 Pro measurements (`Qwen/Qwen2.5-0.5B` & `Qwen2.5-3B-Instruct-4bit`) connect to **QLoRA (Dettmers et al., 2023)**.

---

## Experiment 1: NF4 Quantiles, Normality & Double Quantization

**Command:**
```bash
uv run python scripts/01_verify_nf4_and_dq.py --max-layers 0
```
**Output:** [`outputs/01_quantization_analysis.png`](../outputs/01_quantization_analysis.png)

### Real Results (`Qwen/Qwen2.5-0.5B`, All 168 Linear Layers / 357.8M Params)
1. **Appendix E exactness**: Derived `scipy.stats.norm.ppf` levels match Appendix E to **`1.19e-7`** (`< 1e-6`).
2. **Appendix F Shapiro-Wilk normality ($B=64$, 33,600 blocks)**: **`86.4%`** pass normality at $p > 0.05$ (`o_proj` `93.3%`, `gate_proj` `89.9%`, `up_proj` `89.8%`, `v_proj` `74.7%`), paralleling ~92% on LLaMA-7B.
3. **Weight-level quantization fidelity**:

| Method | MSE | SQNR (dB) | Cosine Sim | Bits / Param | Compression vs. FP16 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **NF4 + DQ** (`B1=64, B2=256`) | `3.706e-06` | **20.49 dB** | `0.995462` | **4.1270** | **3.88x** |
| **NF4** (`B1=64`) | `3.698e-06` | 20.50 dB | `0.995470` | 4.5000 | 3.56x |
| **FP4 (E2M1)** (`B1=64`) | `4.740e-06` | 19.42 dB | `0.994234` | 4.5000 | 3.56x |
| **Int4** (`B1=64`) | `5.567e-06` | 18.72 dB | `0.993097` | 4.5000 | 3.56x |

> **How to Read `01_quantization_analysis.png`:** Look at Panel A first — notice how `NF4` packs its red tick marks densely right under the peak of the bell curve where most LLM weights live, while `Int4` spreads ticks uniformly into sparse tails. Then compare the first two bars of Panels C & D: `NF4 + DQ` matches `NF4` within `0.01 dB` SQNR while shrinking constant overhead from `0.500` to `0.127` bits/param.

---

## Experiment 2: Steady-State Memory Footprint & 65B Scaling (Fig. 1 & Fig. 6)

**Command:**
```bash
uv run python scripts/02_memory_benchmark.py
```
**Output:** [`outputs/02_memory_breakdown.png`](../outputs/02_memory_breakdown.png)

### Measured Steady-State Step 2 on Apple M5 Pro (`Qwen/Qwen2.5-0.5B`, MPS, `B=2, L=256`)

| Regime | Weights (+Consts) | Gradients | AdamW States | Activations | Total Measured | Savings |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **16-bit Full FT** | 942.3 MB | 942.3 MB | 1,884.6 MB | 1,153.5 MB | **4,922.7 MB** | — |
| **16-bit LoRA** (`r=64`) | 1,076.5 MB | 134.2 MB | 268.5 MB | 1,186.3 MB | **2,665.6 MB** | **-46%** |
| **4-bit QLoRA (NF4+DQ+GC)** | **570.1 MB** | 134.2 MB | 268.5 MB | 1,189.0 MB | **2,161.8 MB** | **-56%** |

> **How to Read `02_memory_breakdown.png`:** Panel A shows why 0.5B total savings (`-56%`) are smaller than 65B savings: Qwen2.5's 151,936-token vocabulary embedding (`259.7 MB` unquantized) plus FP32 cross-entropy logits (~`600+ MB`) dominate at tiny 0.5B scale. Panel B (log scale) shows how embeddings and logits shrink into insignificance at 7B–65B scale, dropping 65B training below the 48 GB single-GPU dashed line and bringing 7B–14B comfortably below the 24 GB Apple Silicon line.

---

## Experiment 3: End-to-End 100-Step QLoRA Fine-Tuning on OASST1

**Command:**
```bash
uv run python scripts/03_train_qlora.py --max-steps 100 --subset-size 500
```
**Outputs:** [`outputs/03_training_curve.png`](../outputs/03_training_curve.png), [`outputs/03_training_metrics.json`](../outputs/03_training_metrics.json), `outputs/adapters/`

- **Hyperparameters (Appendix B.2)**: NF4+DQ, `all_linear` (168 layers, `lm_head` excluded), `r=64, alpha=16, dropout=0.1` (`35.2M` trainable params), AdamW ($\beta_2=0.999$, `wd=0.0`), constant LR `2e-4` with 3% warmup, `max_grad_norm=0.3`, `B_eff=16`, activation checkpointing.
- **Results**: `259.9s` (`2.60 s/step`) on MPS. Train loss drops smoothly `~1.95 -> ~1.34`. Validation loss drops from **`1.9373` (PPL `6.94`) $\to$ `1.8043` (PPL `6.08`)** at step 60 (~2 epochs over 499 samples), then rises mildly to `1.9149` at step 100 (>3 epochs — classic small-subset overfitting with constant LR).

---

## Experiment 4 & 5: Initial Target Ablation & Qualitative Eval (Section 6.1)

**Command:**
```bash
uv run python scripts/04_ablation_and_eval.py --ablation-steps 40 --subset-size 500
```
**Outputs:** [`outputs/04_ablation_targets.png`](../outputs/04_ablation_targets.png), [`outputs/04_qualitative_eval.md`](../outputs/04_qualitative_eval.md)

- **2-Way Target Check**: `all_linear` (`1.8069` / PPL `6.09`) beats `attention_only (q, v)` (`1.8456` / PPL `6.33`) at every checkpoint.
- **Qualitative Analysis (Section 6.1)**:
  - **Improvements**: Base `Qwen2.5-0.5B` frequently breaks character mid-answer (leaking Chinese multiple-choice exams and garbled tokens). After 100 QLoRA steps on OASST1, the model produces clean, structured English assistant prose (solving Maya's bookstore math step-by-step: `3 * 4 = 12`, `4 * 1.50 = 6`, `12 + 6 = 18`, `25 - 18 = 7`).
  - **Honest Small-Model Failure Modes**: Just as Dettmers et al. document failure modes even in Guanaco-65B, a 0.5B pretrained model trained for 100 SFT steps without RLHF/DPO still exhibits suggestibility (false Einstein Nobel premise), non-refusal on the Wi-Fi prompt, and Theory-of-Mind confusion. Running the 3B instruction-tuned MLX track ([`scripts/05_mlx_qlora_demo.py`](../scripts/05_mlx_qlora_demo.py), documented in [`docs/04_apple_silicon_and_mlx.md`](04_apple_silicon_and_mlx.md)) closes all three gaps dramatically!

---

## Experiment 6: Post-Quantization Model Perplexity (Table 2 & Figure 3)

**Command:**
```bash
uv run python scripts/06_quantization_ppl.py
```
**Outputs:** [`outputs/06_quantization_ppl.png`](../outputs/06_quantization_ppl.png), [`outputs/06_quantization_ppl.json`](../outputs/06_quantization_ppl.json)

Evaluates **zero-shot held-out token-weighted perplexity** of `Qwen/Qwen2.5-0.5B` on 149 OASST1 validation conversations (`34,144` target tokens):

| Precision Mode | Linear Bits / Param | Val Loss | Zero-Shot PPL | $\Delta$ PPL vs. BF16 |
| :--- | :---: | :---: | :---: | :---: |
| **BF16 (Reference)** | `16.000` | `1.7229` | **`5.601`** | `0.000` |
| **NF4 + DQ** | **`4.127`** | `1.8202` | **`6.173`** | `+0.572` (`+10.22%`) |
| **NF4** | `4.500` | `1.8205` | `6.175` | `+0.574` (`+10.25%`) |
| **FP4 (E2M1)** | `4.500` | `1.8411` | `6.304` | `+0.703` (`+12.55%`) |
| **Int4** | `4.500` | `1.8980` | `6.673` | `+1.072` (`+19.14%`) |

> **How to Read `06_quantization_ppl.png`:** Lower-left is better in Panel A (lower perplexity, fewer bits/param). `NF4 + DQ` sits strictly to the left of `NF4` (`4.127` vs `4.500` bpp) at the exact same perplexity (`6.173` vs `6.175`), while strictly outperforming `FP4` (`6.304`) and `Int4` (`6.673`).

---

## Experiment 7: 4-Way Controlled Fidelity & 3-Seed Variance (Tables 3 & 4)

**Command:**
```bash
uv run python scripts/07_fidelity_comparison.py
```
**Outputs:** [`outputs/07_fidelity_comparison.png`](../outputs/07_fidelity_comparison.png), [`outputs/07_fidelity_comparison.json`](../outputs/07_fidelity_comparison.json)

Directly tests the paper's central claim under identical OASST1 data, `40` steps, and `B_eff=16`:

| Regime | LR | Init PPL | Final PPL | Val Loss | Peak MPS Alloc | Runtime |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **16-bit Full FT** | `2e-5` | `5.846` | `5.359` | `1.6788` | `4,322.2 MB` | `61.5 s` |
| **16-bit LoRA** (`r=64`) | `2e-4` | `5.846` | **`5.335`** | `1.6743` | `1,986.8 MB` | `65.7 s` |
| **4-bit QLoRA (`NF4+DQ`)** | `2e-4` | `6.435` | **`5.722`** | `1.7443` | **`1,494.8 MB`** | `126.3 s` |
| **4-bit QLoRA (`FP4`)** | `2e-4` | `6.525` | `5.777` | `1.7539` | `1,499.3 MB` | `123.3 s` |

- **3-Seed NF4+DQ Variance (`seeds=[42, 123, 777]`)**: Val Loss **`1.7479 ± 0.0031`** | Val PPL **`5.743 ± 0.018`**.

> **How to Read `07_fidelity_comparison.png`:** Panel A shows two clean pairs of curves. First, `16-bit LoRA` matches/beats `16-bit Full FT` (`5.335` vs `5.359`). Second, `4-bit NF4+DQ` beats `4-bit FP4` at every single step (`5.722` vs `5.777`) with a razor-thin 3-seed shaded band (`±0.0031` loss) while cutting peak MPS memory by **65%** (`1.46 GB` vs `4.22 GB`). The remaining `+0.387` PPL gap vs. 16-bit LoRA is an honest **0.5B scale effect**: tiny 0.5B models pay a `+0.59` zero-shot 4-bit PPL floor that largely disappears at 7B–65B scale.

---

## Experiment 8: Complete Paper Ablations — Fig. 2, Fig. 4 & Table 10

**Command:**
```bash
uv run python scripts/08_paper_ablations.py
```
**Outputs:** [`outputs/08_paper_ablations.png`](../outputs/08_paper_ablations.png), [`outputs/08_paper_ablations.json`](../outputs/08_paper_ablations.json)

1. **Figure 2 (3-Way Target Layers, `r=64`)**: `all_linear` (**`5.722` PPL**) $<$ `ffn_only` (`5.763` PPL) $<$ `attention_only` (`5.924` PPL).
2. **Figure 4 (LoRA Rank Sweep, `all_linear`, fixed $\alpha=16$)**: `r=8` (`5.729`) | `r=16` (`5.717`) | `r=32` (`5.724`) | `r=64` (`5.722`) — total spread across an **8x parameter range** (`4.4M -> 35.2M`) is **`0.012` PPL**, smaller than our 3-seed std (`0.018`)!
   - **Matched-Budget Proof**: `all_linear (r=8)` (`4.40M` params, PPL **`5.729`**) beats `attention_only (r=64)` (`4.33M` params, PPL `5.924`) by **`-0.195` PPL** at the exact same parameter count!
3. **Table 10 (Loss Masking, evaluated on identical target-only val)**: `target_only` (`train_on_source=False`, **`5.722` PPL**) beats `source_and_target` (`train_on_source=True`, `5.757` PPL).

> **How to Read `08_paper_ablations.png`:** Compare Panel A against Panel B! In Panel A, changing *which layers* get LoRA creates a wide separation (`5.92` vs `5.72` PPL). In Panel B, changing *rank $r$* from `8` to `64` produces four nearly flat bars (`Δ = 0.012`). In Panel C, masking user prompts with `-100` keeps the blue target-only validation curve consistently below the red unmasked curve.

---

## Try It Yourself (Hands-On Exercises)

1. **Test if Double Quantization hurts FP4 or Int4**: Run `uv run python scripts/06_quantization_ppl.py --val-size 60` and inspect `outputs/06_quantization_ppl.json`.
2. **Try a larger OASST1 subset to eliminate step-60 overfitting**:
   ```bash
   uv run python scripts/03_train_qlora.py --max-steps 120 --subset-size 2000 --rank 16
   ```
   *(Since Figure 4 showed `r=16` matches `r=64` with 4x fewer trainable parameters, notice how much faster and leaner `r=16` trains!)*
3. **Run the fast full-suite smoke check**: `./reproduce.sh --fast`

---

## Self-Check Quiz

<details>
<summary><strong>Q1: Given a fixed budget of ~4.4M trainable LoRA parameters on Qwen2.5-0.5B, should you use `attention_only` with `r=64` or `all_linear` with `r=8`?</strong></summary>

`all_linear` with `r=8`! In Experiment 8, both use ~4.4M trainable params (`4.33M` vs `4.40M`), yet `all_linear (r=8)` achieves **`5.729` PPL** compared to `5.924` PPL for `attention_only (r=64)` — directly replicating Dettmers et al. Figure 2 & Figure 4.
</details>

<details>
<summary><strong>Q2: Why did Experiment 8 evaluate BOTH `train_on_source=False` and `train_on_source=True` on the same target-only validation loader?</strong></summary>

If you evaluated each model on its own training loss definition, the numbers would measure different token sets (prompt+response vs. response-only) and would not be comparable. Scoring both models strictly on held-out assistant response tokens proves target-only masking genuinely improves assistant generation (`5.722` vs `5.757` PPL).
</details>

---

[← 02 — Code Walkthrough](02_code_walkthrough.md) | [Roadmap](00_learning_roadmap.md) | [Next: 04 — Apple Silicon & MLX →](04_apple_silicon_and_mlx.md)
