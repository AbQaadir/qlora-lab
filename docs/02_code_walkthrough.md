# 02 — Equation-to-Code Walkthrough

> Step-by-step guide connecting every equation and data-pipeline detail in **QLoRA (Dettmers et al., 2023)** to the exact Python/PyTorch implementation in [`src/qlora/`](../src/qlora/).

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
2. Compute each block's absmax constant:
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

First-level `absmax` constants are strictly non-negative FP32 numbers (`num_blocks1 = ceil(numel / 64)`). To avoid wasting the negative half of signed `int8` (`[-127, 127]`):

```python
offset = flat.mean()                   # single FP32 scalar
centered = flat - offset               # zero-centered distribution
blocks = centered_padded.view(-1, 256) # B2 = 256 constants per L2 block
c1_scales = blocks.abs().amax(dim=1)   # one FP32 scale per 256 L1 constants
q_absmax = torch.round((blocks / c1_scales.clamp(min=1e-12).unsqueeze(1)) * 127.0)
                .clamp(-127.0, 127.0).to(torch.int8)
```

Dequantizing constants simply inverts the linear transform (clamping tiny rounding undershoots at `0.0`):

```python
c2_hat = ((q_absmax.float() / 127.0) * c1_scales.repeat_interleave(256)[:num_constants] + offset).clamp(min=0.0)
```

Resulting memory per linear weight parameter:
- Weights: `4.000` bits/param
- `q_absmax` (`int8` per 64 weights): `8 / 64 = 0.125` bits/param
- `c1_scales` (`fp32` per $64 \times 256$ weights): `32 / 16384 = 0.00195` bits/param
- **Total**: **`4.127` bits/param** (vs. `16.0` bits/param in FP16 $\implies$ **3.88x** linear weight compression).

---

## 4. Custom `torch.autograd.Function` — Why Standard PyTorch Fails QLoRA (`src/qlora/layers.py`)

Suppose you wrote a naive QLoRA forward pass **without** a custom autograd function:

```python
# NAIVE (WRONG FOR MEMORY!):
w_bf16 = dequantize_double_blockwise(self.weight_packed, ...)
out = F.linear(x, w_bf16)  # <-- PyTorch autograd caches `w_bf16` for backward!
```

Even though `self.weight_packed` has `requires_grad=False`, PyTorch's built-in `F.linear` backward still needs $W^{\text{BF16}}$ to compute the input gradient $\frac{\partial E}{\partial X} = \frac{\partial E}{\partial Y} W^{\text{BF16}}$! Therefore, standard autograd **caches the entire 16-bit dequantized weight matrix of every single layer** across the whole forward pass — completely erasing the 4x memory savings of 4-bit quantization.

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

In [`src/qlora/layers.py`](../src/qlora/layers.py):
1. **`forward()`** calls `ctx.save_for_backward(packed_weight, absmax_or_q, c1_scales, offset, quant_table)` — saving **only** the 4-bit buffers (~4.13 bits/param) and **neither** `w_dequant` nor `x`!
2. It dequantizes `w_dequant` into `compute_dtype` (`bfloat16`), computes `F.linear(x, w_dequant, bias)`, and immediately runs `del w_dequant`.
3. **`backward()`** re-dequantizes `w_dequant` from the compact 4-bit buffers, computes:
   $$\frac{\partial E}{\partial X} = \frac{\partial E}{\partial Y} W^{\text{BF16}}$$
   immediately drops `w_dequant`, and returns `(grad_x, None, None, ...)` — `None` for every frozen buffer.
4. **Why is `grad_x` essential?** Even though $W$ itself is frozen, layer $\ell$'s input $X_\ell$ depends on the LoRA adapters of all earlier layers $1, \dots, \ell - 1$. Passing `grad_x` through the dequantized frozen weights routes gradients $\frac{\partial E}{\partial L_i}$ from the loss all the way back to every LoRA adapter in the Transformer (Equation 6).

We prove this invariant automatically in `tests/test_qlora_layer.py::test_no_16bit_base_weight_cached_in_autograd_graph` using `torch.autograd.graph.saved_tensors_hooks`.

---

## 5. Model Injection & Target Presets (`src/qlora/model_utils.py`)

`inject_qlora(model, target_modules="all_linear", quant_type="nf4")` performs three clean steps:
1. Freezes every existing parameter in the model (`param.requires_grad = False`).
2. Recursively swaps every Transformer `nn.Linear` projection (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`) with a `QLoRALinear` module, while explicitly **excluding `lm_head`** (keeping the output vocabulary projection in high precision).
3. Supports `"all_linear"`, `"attention_only"` (`q_proj`, `v_proj`), and `"ffn_only"` (`gate_proj`, `up_proj`, `down_proj`) presets, plus `quant_type="nf4" | "fp4" | "int4"`. Non-target linear layers are still quantized to frozen 4-bit (`r=0`) so Figure 2 ablations share identical base precision and memory.

Because `lora_B` is initialized to exact zeros and `lora_A` to Kaiming uniform, at training step 0:
$$\Delta W = \frac{\alpha}{r} L_2 L_1 = 0 \implies \text{QLoRALinear}(X) \equiv X \hat{W}^\top + b$$
preserving the exact quantized base model behavior before the first gradient step.

---

## 6. OASST1 Data Pipeline & Target-Only Masking (`src/qlora/data.py`)

Fine-tuning quality depends heavily on how conversational datasets are preprocessed (Section 5.1 & Appendix B.1–B.3):

1. **Guanaco Tree Reconstruction (`extract_top_ranked_conversations`)**:
   `OpenAssistant/oasst1` stores flat message rows linked by `parent_id`. We drop `deleted == True` rows, build a parent $\to$ children adjacency map, and walk from every root `"prompter"` message choosing **strictly `rank == 0`** assistant replies at every turn (never low-ranked responses!).
2. **Turn-Boundary Target-Only Masking (`format_conversation_tokens`)**:
   Each turn is formatted in Qwen2.5 ChatML and tokenized piece-by-piece so we know exact prompt vs. response token spans:
   ```text
   <|im_start|>user\n{user_text}<|im_end|>\n<|im_start|>assistant\n   --> labels = [-100, ..., -100]
   {assistant_text}<|im_end|>\n                                       --> labels = [tok_1, ..., im_end]
   ```
   When `train_on_source=False` (default, Table 10), PyTorch's `CrossEntropyLoss(ignore_index=-100)` skips all user tokens and the assistant header, dedicating 100% of LoRA gradient capacity to generating helpful assistant replies (and stopping cleanly at `<|im_end|>`). Setting `train_on_source=True` lets `scripts/08_paper_ablations.py` directly test Table 10!
3. **Length-Grouped Batching (`LengthGroupedBatchSampler`, Appendix B.2)**:
   Randomly batching a 40-token conversation with a 380-token conversation wastes ~45% of compute on padding. Our sampler shuffles indices, splits into mega-batches, sorts each mega-batch by length, slices tightly matched mini-batches, and shuffles batch order each epoch.
4. **Dynamic Collator (`QLoRACollator`) & MLX Export (`export_conversations_to_jsonl`)**:
   Pads each mini-batch dynamically to a multiple of 8 (`pad_token_id` for `input_ids`, `0` for `attention_mask`, `-100` for `labels`), and exports the exact same rank-0 conversations to ChatML JSONL for Track B (`scripts/05_mlx_qlora_demo.py`).

---

## 7. Self-Check Quiz

<details>
<summary><strong>Q1: Why doesn't `_DequantLinearFn.forward` even need to save the input tensor `x` for backward?</strong></summary>

In a standard linear layer $Y = X W^\top$, `x` is only needed during backward to compute the weight gradient $\frac{\partial E}{\partial W} = (\frac{\partial E}{\partial Y})^\top X$. Because the 4-bit base weight $W^{\text{NF4}}$ is completely frozen (`requires_grad=False`), `_DequantLinearFn.backward` only computes $\frac{\partial E}{\partial X} = \frac{\partial E}{\partial Y} W^{\text{BF16}}$, which does not depend on `x`!
</details>

<details>
<summary><strong>Q2: Why do we include the closing `&lt;|im_end|&gt;` token inside the unmasked target labels?</strong></summary>

If `&lt;|im_end|&gt;` were masked with `-100`, the model would never receive a gradient signal teaching it when to stop generating, causing responses to ramble until `max_new_tokens`.
</details>

<details>
<summary><strong>Q3: In `inject_qlora(..., target_modules="attention_only")`, what happens to FFN linear layers like `gate_proj`?</strong></summary>

By default (`quantize_non_target_linears=True`), non-target Transformer linear layers are still converted to frozen 4-bit `QLoRALinear` modules with `r=0` (no LoRA adapters). That keeps base model precision and memory identical across Figure 2 ablations so any perplexity difference is 100% due to adapter placement!
</details>

---

[← 01 — QLoRA Theory](01_qlora_theory.md) | [Roadmap](00_learning_roadmap.md) | [Next: 03 — Experiments Guide →](03_experiments_guide.md)
