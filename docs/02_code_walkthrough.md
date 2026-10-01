# 02 — Equation-to-Code Walkthrough

> Step-by-step guide connecting every equation in **QLoRA (Dettmers et al., 2023)** to the exact Python/PyTorch implementation in `src/qlora/`.

---

## 1. Bit-Packing Two 4-Bit Indices per Byte (`src/qlora/nf4.py`)

PyTorch has no native `uint4` tensor dtype. Storing 4-bit codes in `uint8` without packing would waste 50% of our memory savings (8 bits/weight instead of 4 bits/weight).

In `pack_4bit(indices)` and `unpack_4bit(packed, numel)`:

```python
high = flat_u8[0::2]        # even indices -> upper 4 bits (bits 7..4)
low  = flat_u8[1::2]        # odd indices  -> lower 4 bits (bits 3..0)
packed = (high << 4) | low  # 2 weights per uint8 byte!
```

And unpacking reverses the bit-masking cleanly:

```python
high = (packed >> 4) & 0x0F
low  = packed & 0x0F
unpacked = torch.stack([high, low], dim=1).reshape(-1)[:numel]
```

**Odd-length safety**: If a tensor has an odd number of elements, `pack_4bit` appends one zero nibble before packing, and `unpack_4bit` slices `[:numel]` to recover the exact original count.

---

## 2. Vectorized Block-Wise Quantization (`src/qlora/nf4.py`)

Given a weight matrix $W$ and block size $B_1 = 64$:

1. Flatten and pad $W$ to a multiple of `64`, then reshape to `(num_blocks, 64)`.
2. Compute each block's absmax constant (Eq. 2):
   ```python
   absmax = blocks.abs().amax(dim=1)                  # shape: (num_blocks,)
   normalized = (blocks / absmax.clamp(min=1e-12).unsqueeze(1)).clamp(-1.0, 1.0)
   ```
3. Map each normalized weight in $[-1, 1]$ to its nearest bin in `NF4_QUANT_TABLE` (16 sorted levels from Appendix E):
   ```python
   midpoints = 0.5 * (table[:-1] + table[1:])         # 15 decision boundaries
   indices = torch.bucketize(normalized.reshape(-1)[:numel], midpoints).to(torch.uint8)
   ```
   Using `torch.bucketize` on the 15 midpoints finds the exact nearest codebook value **without** allocating a huge `(numel, 16)` temporary distance tensor — keeping peak quantization memory tiny.

---

## 3. Double Quantization (`src/qlora/double_quant.py`)

First-level `absmax` constants are strictly non-negative FP32 numbers (`num_blocks1 = numel / 64`). To avoid wasting the negative half of signed `int8` (`[-127, 127]`):

```python
offset = flat.mean()                   # single FP32 scalar
centered = flat - offset               # zero-centered distribution
blocks = centered_padded.view(-1, 256) # B2 = 256 constants per L2 block
c1_scales = blocks.abs().amax(dim=1)   # one FP32 scale per 256 L1 constants
q_absmax = torch.round((blocks / c1_scales.clamp(min=1e-12).unsqueeze(1)) * 127.0)
                .clamp(-127.0, 127.0).to(torch.int8)
```

Dequantizing constants simply inverts the linear transform:

```python
c2_hat = (q_absmax.float() / 127.0) * c1_scales.repeat_interleave(256)[:num_constants] + offset
```

Resulting memory per weight parameter:
- Weights: `4.000` bits/param
- `q_absmax` (`int8` per 64 weights): `8 / 64 = 0.125` bits/param
- `c1_scales` (`fp32` per $64 \times 256$ weights): `32 / 16384 = 0.00195` bits/param
- **Total**: **`4.127` bits/param** (vs. `16.0` bits/param in FP16 $\implies$ **3.88x** weight compression).

---

## 4. Custom `torch.autograd.Function` — Why Standard PyTorch Fails QLoRA (`src/qlora/layers.py`)

Suppose you wrote a naive QLoRA forward pass **without** a custom autograd function:

```python
# NAIVE (WRONG FOR MEMORY!):
w_bf16 = dequantize_double_blockwise(self.weight_packed, ...)
out = F.linear(x, w_bf16)  # <-- PyTorch autograd caches `w_bf16` for backward!
```

Even though `self.weight_packed` has `requires_grad=False`, PyTorch's built-in `F.linear` backward still needs $W^{\text{BF16}}$ to compute the input gradient $\frac{\partial E}{\partial X} = \frac{\partial E}{\partial Y} W^{\text{BF16}}$! Therefore, standard autograd **caches the entire 16-bit dequantized weight matrix of every single layer** across the whole forward pass — completely erasing the 4x memory savings of 4-bit quantization!

### Our `_DequantLinearFn` Solution (Equations 5 & 6)

```mermaid
flowchart LR
    subgraph Forward ["Forward Pass (Eq. 5)"]
        Q1["4-bit W_NF4 + DQ state"] -->|dequantize on-the-fly| W1["Temp W_BF16"]
        X["Input X"] --> MM1["Y_base = X @ W_BF16^T"]
        W1 --> MM1
        W1 -.->|del immediately| FREE1["Freed! Never saved in ctx"]
        X --> LORA["LoRA: (alpha/r) * (X @ A^T) @ B^T"]
        MM1 --> ADD["Y = Y_base + Y_lora"]
        LORA --> ADD
    end

    subgraph Backward ["Backward Pass (Eq. 6)"]
        Q2["Saved 4-bit W_NF4 + DQ state"] -->|re-dequantize on-the-fly| W2["Temp W_BF16"]
        GY["dE/dY"] --> MM2["dE/dX_base = dE/dY @ W_BF16"]
        W2 --> MM2
        W2 -.->|del immediately| FREE2["Freed!"]
        GY --> GLORA["dE/dA, dE/dB, dE/dX_lora"]
    end
```

In `src/qlora/layers.py`:
1. **`forward()`** calls `ctx.save_for_backward(packed_weight, absmax_or_q, c1_scales, offset, quant_table)` — saving **only** the 4-bit buffers (~4.13 bits/param) and **neither** `w_dequant` nor `x`!
2. It dequantizes `w_dequant` into `compute_dtype` (`bfloat16`), computes `F.linear(x, w_dequant, bias)`, and immediately runs `del w_dequant`.
3. **`backward()`** re-dequantizes `w_dequant` from the compact 4-bit buffers, computes:
   $$\frac{\partial E}{\partial X} = \frac{\partial E}{\partial Y} W^{\text{BF16}}$$
   immediately drops `w_dequant`, and returns `(grad_x, None, None, ...)` — `None` for every frozen buffer.
4. **Why is `grad_x` essential?** Even though $W$ itself is frozen, layer $\ell$'s input $X_\ell$ depends on the LoRA adapters of all earlier layers $1, \dots, \ell - 1$! By passing `grad_x` through the dequantized frozen weights, gradients $\frac{\partial E}{\partial L_i}$ flow accurately from the loss all the way back to every LoRA adapter in the Transformer (Equation 6).

We verify this invariant automatically in `tests/test_qlora_layer.py::test_no_16bit_base_weight_cached_in_autograd_graph` using `torch.autograd.graph.saved_tensors_hooks`.

---

## 5. Model Injection & Why "All Linear Layers" Matters (`src/qlora/model_utils.py`)

`inject_qlora(model, target_modules="all_linear")` performs three clean steps:
1. Freezes every existing parameter in the model (`param.requires_grad = False`).
2. Recursively swaps every Transformer `nn.Linear` projection (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`) with a `QLoRALinear` module, while explicitly **excluding `lm_head`** (keeping the output vocabulary projection in high precision).
3. Supports `"attention_only"` (`q_proj`, `v_proj`) and `"ffn_only"` presets for Figure 2 ablations, still quantizing non-target linear layers to frozen 4-bit (`r=0`) so all ablations share identical base weight memory and precision.

Because `lora_B` is initialized to exact zeros and `lora_A` to Kaiming uniform, at training step 0:
$$\Delta W = \frac{\alpha}{r} L_2 L_1 = 0 \implies \text{QLoRALinear}(X) \equiv X \hat{W}^T + b$$
preserving the exact pretrained language model behavior before the first gradient step.
