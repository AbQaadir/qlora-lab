# 01 — QLoRA Theory: From First Principles

> Companion guide to **QLoRA: Efficient Finetuning of Quantized LLMs** (Dettmers et al., 2023) and our implementation in `src/qlora/`.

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

**QLoRA's core breakthrough** brings 65B finetuning down to **< 48 GB** (a single A6000 / A100) with **zero degradation** relative to 16-bit full finetuning, by combining three innovations:

1. **4-bit NormalFloat (`NF4`)**: an information-theoretically optimal 4-bit datatype for normally distributed neural network weights.
2. **Double Quantization (`DQ`)**: quantizing the quantization constants themselves, cutting constant overhead from `0.50` to `0.127` bits/parameter.
3. **Paged Optimizers**: leveraging NVIDIA Unified Memory to page optimizer states to CPU RAM during activation spikes (and on Apple Silicon, unified memory makes this architecture native — see `docs/04_apple_silicon_and_mlx.md`).

---

## 2. Block-Wise Quantization & Outlier Mitigation (Eq. 1–2)

Naive **per-tensor symmetric quantization** (Eq. 1 in the paper) scales an entire weight matrix $X^{\text{FP32}}$ by its single largest absolute value:

$$X^{\text{Int8}} = \text{round}\left(\frac{127}{\text{absmax}(X^{\text{FP32}})} \, X^{\text{FP32}}\right) = \text{round}\left(c^{\text{FP32}} \cdot X^{\text{FP32}}\right)$$

Dequantization inverts the scaling:

$$\text{dequant}(c^{\text{FP32}}, X^{\text{Int8}}) = \frac{X^{\text{Int8}}}{c^{\text{FP32}}} = X^{\text{FP32}}$$

### The Outlier Problem
Suppose a $4096 \times 4096$ matrix has weights mostly in $[-0.1, 0.1]$, except a single outlier weight of `5.0`. Per-tensor scaling forces `5.0` to map to the boundary `1.0`, crushing the other 16.7 million weights into $[-0.02, 0.02]$ — leaving almost all quantization bins empty!

### Block-Wise Solution (Eq. 2)
Instead of one constant per tensor, we flatten $W$ and slice it into $n = \lceil \text{numel}(W) / B \rceil$ contiguous blocks of size **$B = 64$** (in QLoRA). Each block gets its own independent absmax constant:

$$c_b = \text{absmax}(W_b), \qquad \tilde{W}_b = \frac{W_b}{c_b} \in [-1, 1]$$

Now a single outlier only degrades the 63 neighbors inside its own block; the other 99.999% of the matrix retains full 4-bit precision.

---

## 3. Why NF4 Is Information-Theoretically Optimal (Eq. 4 & Appendix E)

Standard **Int4** places its 16 bins **uniformly** across $[-1, 1]$. Standard **FP4 (E2M1)** clusters bins near zero exponentially, wasting capacity near zero and losing resolution in the mid-range.

Yet pretrained neural network weights are overwhelmingly **zero-mean normally distributed** ($W \sim \mathcal{N}(0, \sigma^2)$ — verified empirically in Appendix F of the paper and in our `scripts/01_verify_nf4_and_dq.py` using Shapiro-Wilk tests on `Qwen2.5-0.5B`).

### Quantile Quantization
For a continuous random variable $X$ with CDF $F_X$ and quantile function $Q_X = F_X^{-1}$, **quantile quantization** assigns an equal fraction of probability mass ($1/2^k$) to every bin so that each 4-bit code carries maximum Shannon entropy (4.0 bits of information). For a standard normal $\mathcal{N}(0, 1)$, Equation (4) estimates each bin value as the midpoint of two adjacent quantiles:

$$q_i = \frac{1}{2} \left( Q_X\!\left(\frac{i}{2^k + 1}\right) + Q_X\!\left(\frac{i + 1}{2^k + 1}\right) \right)$$

Because every normal distribution $\mathcal{N}(0, \sigma^2)$ is just a rescaled standard normal $\sigma \cdot \mathcal{N}(0, 1)$, we only need to compute these 16 quantiles **once** for $\mathcal{N}(0, 1)$ and normalize them to $[-1, 1]$. Block-wise absmax scaling automatically aligns any block's $\sigma$ to the same fixed 16-value codebook!

### The Asymmetric Exact-Zero Trick
A symmetric 16-bin split around 0 would have 8 negative and 8 positive values — leaving **no exact `0.0`** (which hurts zero-padding and sparse structures). Conversely, FP4 encodes both `+0.0` and `-0.0`, wasting 1 of its 16 bit patterns.

Dettmers et al. solve this elegantly with an **asymmetric split** for $k = 4$:
- **Negative side**: $2^{k-1} = 8$ quantile bins including `0.0` $\implies$ **7 strictly negative** values + `0.0`.
- **Positive side**: $2^{k-1} + 1 = 9$ quantile bins including `0.0` $\implies$ **8 strictly positive** values + `0.0`.
- Deduplicating `0.0` yields **16 distinct values** with an exact `0.0` at index 7, normalized to $[-1, 1]$ (`src/qlora/nf4.py:compute_nf4_quantiles`).

---

## 4. Double Quantization Bit Math (Eq. 5–6)

Small blocks ($B_1 = 64$) give high quantization fidelity, but storing one **FP32 (32-bit)** absmax constant per 64 weights carries significant overhead:

$$\text{Constant overhead (without DQ)} = \frac{32\text{ bits}}{64\text{ weights}} = \mathbf{0.500\text{ bits/param}}$$

For a 65B model, that single-level metadata alone costs $65 \times 10^9 \times 0.5 / 8 \approx \mathbf{4.06\text{ GB}}$!

**Double Quantization (DQ)** treats the FP32 block constants $c_2^{\text{FP32}}$ as a second tensor and quantizes them to **8-bit** using block size **$B_2 = 256$**:

1. Because absmax constants are strictly positive, we first subtract their global mean (`offset`) to center them around zero before symmetric 8-bit quantization.
2. Each block of 256 constants stores 256 8-bit values plus one FP32 second-level scale $c_1^{\text{FP32}}$:

$$\text{Constant overhead (with DQ)} = \frac{8}{64} + \frac{32}{64 \times 256} = 0.125 + 0.001953 \approx \mathbf{0.127\text{ bits/param}}$$

- **Savings**: $0.500 - 0.127 = \mathbf{0.373\text{ bits/param}}$ (~**3.0 GB saved** on a 65B model!).
- **Total storage**: $4.0 + 0.127 = \mathbf{4.127\text{ bits/param}}$ vs. 16 bits/param (~**3.88x** weight compression).

---

## 5. Storage Dtype vs. Compute Dtype (Eq. 5–6)

A common misconception is that QLoRA performs matrix multiplications in 4-bit integer arithmetic. It does **not**. QLoRA cleanly separates:

- **Storage data type (`NF4`)**: Frozen base weights sit in memory packed 2-per-byte (`uint8`) at ~4.127 bits/param.
- **Computation data type (`BF16` / `FP16`)**: Just before a linear layer runs, its weights are **dequantized on the fly** to BF16:

$$Y^{\text{BF16}} = X^{\text{BF16}} \cdot \text{doubleDequant}\!\left(c_1^{\text{FP32}}, c_2^{\text{8-bit}}, W^{\text{NF4}}\right) + X^{\text{BF16}} L_1^{\text{BF16}} L_2^{\text{BF16}} \cdot \frac{\alpha}{r}$$

Immediately after the matmul finishes, the temporary BF16 weight matrix is **discarded** (not saved in the autograd graph). During backpropagation, the custom autograd function re-dequantizes $W^{\text{NF4}}$ on the fly solely to compute input gradients $\frac{\partial E}{\partial X} = \frac{\partial E}{\partial Y} W^{\text{BF16}}$, which propagate gradients cleanly into upstream LoRA adapters ($L_1, L_2$) while keeping the base weights completely frozen.

---

## 6. Paged Optimizers vs. Apple Silicon Unified Memory

On discrete NVIDIA GPUs, long sequences cause transient activation memory spikes that trigger CUDA OOMs. QLoRA uses **Paged Optimizers** (CUDA Unified Memory) to automatically evict optimizer states from GPU VRAM to CPU RAM over PCIe during spikes and page them back for the optimizer step.

On **Apple Silicon (M-series, including M5 Pro)**, CPU and GPU physically share a single **Unified Memory** pool with zero PCIe copy overhead. Rather than paging across a bus, both PyTorch MPS and native **MLX** operate directly on the unified memory pool — making 4-bit QLoRA ideal for local fine-tuning on 16–24 GB MacBooks (detailed in `docs/04_apple_silicon_and_mlx.md`).
