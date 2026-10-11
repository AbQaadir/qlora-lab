# 01 — QLoRA Theory: From First Principles

> Companion guide to **QLoRA: Efficient Finetuning of Quantized LLMs** (Dettmers et al., 2023) and our implementation in [`src/qlora/`](../src/qlora/).

---

## 1. Why Finetuning Large LLMs Hits a Memory Wall

Consider a 65-billion-parameter Transformer (e.g., LLaMA-65B) trained with standard **16-bit mixed-precision AdamW**:

| Memory Component | Bytes / Param | 65B Model Total |
| :--- | :---: | :---: |
| Base model weights (BF16 / FP16) | 2 B | ~130 GB |
| FP32 master weights (AdamW) | 4 B | ~260 GB |
| Gradients (BF16 / FP32) | 2–4 B | ~130–260 GB |
| AdamW optimizer states ($m_t, v_t$ in FP32) | 8 B | ~520 GB |
| **Total (before activations)** | **12–16 B** | **~780–1,040 GB** |

Even with LoRA (freezing the base model and updating only ~1% adapter parameters), storing the frozen 16-bit weights alone still demands **~130 GB** — more than a single 80 GB A100 GPU.

**QLoRA's core breakthrough** brings 65B finetuning down to **< 48 GB** (a single A6000 / A100) while preserving 16-bit finetuning quality at scale, by combining three innovations:

1. **4-bit NormalFloat (`NF4`)**: an information-theoretically optimal 4-bit datatype for normally distributed neural network weights.
2. **Double Quantization (`DQ`)**: quantizing the quantization constants themselves, cutting constant overhead from `0.50` to `0.127` bits/parameter.
3. **Paged Optimizers**: leveraging NVIDIA Unified Memory to page optimizer states to CPU RAM during activation spikes (and on Apple Silicon, unified memory makes this architecture native — see [`docs/04_apple_silicon_and_mlx.md`](04_apple_silicon_and_mlx.md)).

---

## 2. Block-Wise Quantization & Outlier Mitigation (Section 2, Eq. 1–2)

In Section 2 ("Block-wise k-bit Quantization"), Dettmers et al. begin with **per-tensor symmetric absmax quantization** (Eq. 1 for 8-bit integers), which scales a floating-point tensor $X^{\text{FP32}}$ by its single largest absolute value:

$$X^{\text{Int8}} = \text{round}\!\left(\frac{127}{\text{absmax}(X^{\text{FP32}})} \, X^{\text{FP32}}\right) = \text{round}\!\left(c^{\text{FP32}} \cdot X^{\text{FP32}}\right) \tag{1}$$

Dequantization inverts the scaling:

$$\text{dequant}\!\left(c^{\text{FP32}}, X^{\text{Int8}}\right) = \frac{X^{\text{Int8}}}{c^{\text{FP32}}} = X^{\text{FP32}} \tag{2}$$

*(Note: for arbitrary $k$-bit codebooks normalized to $[-1, 1]$ like NF4, we store $c_b = \text{absmax}(W_b)$ directly so normalization is $\tilde{W}_b = W_b / c_b \in [-1, 1]$ and dequantization multiplies back by $c_b$.)*

### The Outlier Problem
Suppose a $4096 \times 4096$ matrix has weights mostly in $[-0.1, 0.1]$, except a single outlier weight of `5.0`. Per-tensor scaling forces `5.0` to map to the boundary `1.0`, crushing the other 16.7 million weights into $[-0.02, 0.02]$ — leaving almost all quantization bins empty!

### Block-Wise Solution (Section 2)
Instead of one constant per tensor, we flatten $W$ and slice it into $n = \lceil \text{numel}(W) / B_1 \rceil$ contiguous blocks of size **$B_1 = 64$**. Each block gets its own independent absmax constant:

$$c_b = \text{absmax}(W_b), \qquad \tilde{W}_b = \frac{W_b}{c_b} \in [-1, 1]$$

Now a single outlier only degrades the 63 neighbors inside its own block; the other 99.999% of the matrix retains full 4-bit precision.

---

## 3. Why NF4 Is Information-Theoretically Optimal (Eq. 4 & Appendix E)

Standard **Int4** places its 16 bins **uniformly** across $[-1, 1]$. Standard **FP4 (E2M1)** clusters bins near zero exponentially, wasting capacity near zero and losing resolution in the mid-range.

Yet pretrained neural network weights are overwhelmingly **zero-mean normally distributed** ($W \sim \mathcal{N}(0, \sigma^2)$ — verified empirically in Appendix F of the paper and in our `scripts/01_verify_nf4_and_dq.py`, where **86.4%** of 33,600 64-weight blocks in `Qwen2.5-0.5B` pass Shapiro-Wilk normality at $p > 0.05$).

### Quantile Quantization (Eq. 4)
For a continuous random variable $X$ with CDF $F_X$ and quantile function $Q_X = F_X^{-1}$, **quantile quantization** assigns an equal fraction of probability mass ($1/2^k$) to every bin so each 4-bit code carries maximum Shannon entropy (4.0 bits of information). For a standard normal $\mathcal{N}(0, 1)$, Equation (4) estimates each bin value as the midpoint of two adjacent quantiles:

$$q_i = \frac{1}{2} \left( Q_X\!\left(\frac{i}{2^k + 1}\right) + Q_X\!\left(\frac{i + 1}{2^k + 1}\right) \right) \tag{4}$$

Because every normal distribution $\mathcal{N}(0, \sigma^2)$ is simply a rescaled standard normal $\sigma \cdot \mathcal{N}(0, 1)$, we compute these 16 quantiles **once** for $\mathcal{N}(0, 1)$ and normalize them to $[-1, 1]$. Block-wise absmax scaling automatically aligns any block's $\sigma$ to the same fixed 16-value codebook.

### The Asymmetric Exact-Zero Trick & Where `offset = 0.9677083` Comes From
A symmetric 16-bin split around 0 would have 8 negative and 8 positive values — leaving **no exact `0.0`** (which hurts zero-padding and sparse structures). Conversely, FP4 encodes both `+0.0` and `-0.0`, wasting 1 of its 16 bit patterns.

Dettmers et al. solve this with an **asymmetric split** for $k = 4$:
- **Negative side**: $2^{k-1} = 8$ quantile bins including `0.0` $\implies$ **7 strictly negative** values + `0.0`.
- **Positive side**: $2^{k-1} + 1 = 9$ quantile bins including `0.0` $\implies$ **8 strictly positive** values + `0.0`.
- Deduplicating `0.0` yields **16 distinct values** with an exact `0.0` at index 7.

**Why `offset = 0.9677083` in `compute_nf4_quantiles()` (`src/qlora/nf4.py`)?**
Because the negative side corresponds to $15$ non-zero bins (tail probability $1 - \frac{1}{30} = 0.966667$) while the positive side corresponds to $16$ symmetric bins (tail probability $1 - \frac{1}{32} = 0.968750$). Taking the midpoint of those two tail quantiles gives:

$$\delta = 1 - \frac{1}{2}\!\left(\frac{1}{32} + \frac{1}{30}\right) = 0.96770833\ldots \approx \mathbf{0.9677083}$$

Evaluating `scipy.stats.norm.ppf` on `linspace(1 - δ, 0.5, 8)[:-1]` and `linspace(0.5, δ, 9)[1:]` and normalizing by the maximum absolute value reproduces all 16 Appendix E numbers to **`1.19e-7`**!

---

## 4. Worked 4-Weight Hand Calculation (NF4 Quantize $\to$ Pack $\to$ Dequantize)

Trace a concrete 4-weight block $W = [-0.080,\; 0.000,\; 0.025,\; 0.060]$ through every single step:

1. **Block absmax constant**:
   $$c = \max(|{-0.080}|, |0.000|, |0.025|, |0.060|) = \mathbf{0.080}$$
2. **Normalize into $[-1, 1]$**:
   $$\tilde{W} = \frac{W}{0.080} = [-1.0000,\; 0.0000,\; +0.3125,\; +0.7500]$$
3. **Nearest NF4 codebook lookup (`APPENDIX_E_NF4_VALUES`)**:
   - `-1.0000` $\to$ index **`0`** (`0b0000`, value `-1.0000`)
   - `+0.0000` $\to$ index **`7`** (`0b0111`, value `0.0000` — **exact zero!**)
   - `+0.3125` $\to$ nearest between `0.2461` (idx 10) and `0.3379` (idx 11) is index **`11`** (`0b1011`, value `0.3379`)
   - `+0.7500` $\to$ nearest between `0.7230` (idx 14) and `1.0000` (idx 15) is index **`14`** (`0b1110`, value `0.7230`)
4. **4-Bit `uint8` Bit-Packing (2 weights per byte: `(high << 4) | low`)**:
   - Byte 0: `(0 << 4) | 7` = `0x07` (`7`)
   - Byte 1: `(11 << 4) | 14` = `0xBE` (`190`)
   - Four FP16 weights (`8 bytes`) are now stored in just **`2 bytes`**!
5. **On-the-Fly Dequantization (`table[idx] * c`)**:
   $$\hat{W} = [-1.0000,\; 0.0000,\; 0.3379,\; 0.7230] \times 0.080 = [-0.0800,\; 0.0000,\; 0.0270,\; 0.0578]$$
   Maximum error across all 4 weights is just **`0.0022`** (`MSE = 2.2e-6`), and `0.0` was reconstructed with **zero** error!

---

## 5. Double Quantization Bit Math (Section 3, Eq. 5–6)

Small blocks ($B_1 = 64$) give high quantization fidelity, but storing one **FP32 (32-bit)** absmax constant per 64 weights carries significant overhead:

$$\text{Constant overhead (without DQ)} = \frac{32\text{ bits}}{64\text{ weights}} = \mathbf{0.500\text{ bits/param}}$$

For a 65B model, that single-level metadata alone costs $65 \times 10^9 \times 0.5 / 8 \approx \mathbf{4.06\text{ GB}}$.

**Double Quantization (DQ)** treats the FP32 block constants $c_2^{\text{FP32}}$ as a second tensor and quantizes them to **8-bit** using block size **$B_2 = 256$**:

1. Because absmax constants are strictly non-negative, we subtract their global mean (`offset`) to center them around zero before symmetric signed 8-bit quantization (`[-127, 127]`).
2. Each block of 256 constants stores 256 8-bit integers plus one FP32 second-level scale $c_1^{\text{FP32}}$:

$$\text{Constant overhead (with DQ)} = \frac{8}{64} + \frac{32}{64 \times 256} = 0.125 + 0.001953 \approx \mathbf{0.127\text{ bits/param}}$$

- **Savings**: $0.500 - 0.127 = \mathbf{0.373\text{ bits/param}}$ (~**3.0 GB saved** on a 65B model).
- **Total storage**: $4.0 + 0.127 = \mathbf{4.127\text{ bits/param}}$ vs. 16 bits/param (**3.88x** linear weight compression).

---

## 6. Storage Dtype vs. Compute Dtype (Eq. 5–6)

QLoRA does **not** perform matrix multiplications in 4-bit integer arithmetic. It cleanly separates:

- **Storage data type (`NF4`)**: Frozen base weights sit in memory packed 2-per-byte (`uint8`) at `4.127` bits/param.
- **Computation data type (`BF16` / `FP16`)**: Just before a linear layer runs, its weights are **dequantized on the fly** to BF16:

$$Y^{\text{BF16}} = X^{\text{BF16}} \cdot \text{doubleDequant}\!\left(c_1^{\text{FP32}}, c_2^{\text{8-bit}}, W^{\text{NF4}}\right)^\top + \frac{\alpha}{r} \, X^{\text{BF16}} L_1^{\text{BF16}} L_2^{\text{BF16}} \tag{5}$$

Immediately after the matmul finishes, the temporary BF16 weight matrix is **discarded** (never saved in the autograd graph). During backpropagation, the custom autograd function re-dequantizes $W^{\text{NF4}}$ on the fly solely to compute input gradients $\frac{\partial E}{\partial X} = \frac{\partial E}{\partial Y} W^{\text{BF16}}$, which propagate gradients cleanly into upstream LoRA adapters ($L_1, L_2$, Eq. 6) while keeping the base weights completely frozen.

---

## 7. Self-Check Quiz

<details>
<summary><strong>Q1: Why does QLoRA use block size B1 = 64 instead of one absmax scale per weight matrix?</strong></summary>

A single outlier weight in a $4096 \times 4096$ matrix stretches per-tensor absmax scaling so that 99.99% of normal weights collapse into just 1–2 bins near zero. Splitting into blocks of 64 confines any outlier's scaling damage to at most 63 neighboring weights.
</details>

<details>
<summary><strong>Q2: Why does NF4 have 7 negative levels, 1 exact zero, and 8 positive levels instead of 8 negative and 8 positive?</strong></summary>

With 4 bits ($16$ total codes), an 8-negative / 8-positive symmetric grid has no exact `0.0`, while FP4 wastes two codes on `+0.0` and `-0.0` (only 15 unique values). NF4's asymmetric $7 + 1 + 8 = 16$ grid preserves exact `0.0` while using all 16 distinct bit patterns.
</details>

<details>
<summary><strong>Q3: Why must Double Quantization subtract the global mean (`offset`) from c2_FP32 before symmetric int8 quantization?</strong></summary>

First-level absmax constants are strictly $\ge 0$. Without subtracting their mean, symmetric signed `int8` (`[-127, 127]`) would leave the entire negative half (`[-127, -1]`) completely unused, cutting effective constant precision in half!
</details>

---

[← 00 — Learning Roadmap](00_learning_roadmap.md) | [Roadmap](00_learning_roadmap.md) | [Next: 02 — Code Walkthrough →](02_code_walkthrough.md)
