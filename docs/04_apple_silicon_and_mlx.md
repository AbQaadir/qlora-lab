# 04 — Apple Silicon Unified Memory, PyTorch MPS, and Native MLX

> Practical architecture comparison connecting **QLoRA's NVIDIA CUDA design** (Dettmers et al., 2023) to **Apple Silicon (M-series, 24 GB Unified Memory)** using both our from-scratch **PyTorch MPS** track and our production **MLX (`mlx-lm`)** track.

---

## 1. Hardware & Software Stack Comparison

| Dimension | Paper Setup: NVIDIA CUDA + `bitsandbytes` | Our Track A: From-Scratch PyTorch (`mps`) | Our Track B: Native Apple Silicon (`mlx-lm`) |
| :--- | :--- | :--- | :--- |
| **Memory Architecture** | Discrete GPU VRAM (24–80 GB) + Host RAM connected over PCIe | **Unified Memory** (CPU & GPU share physical LPDDR5X pool, zero PCIe copy) | **Unified Memory** (zero-copy lazy graph execution on Metal GPU) |
| **4-Bit Storage Format** | `NF4` (normal quantiles, $B_1=64$) + Double Quantization ($B_2=256$) | Exact `NF4` (Appendix E) + Double Quantization (`src/qlora/`) | Affine 4-bit group quantization (`group_size=64`, fused Metal kernels) |
| **Dequantization Path** | Fused CUDA C++ kernels (`bnb.matmul_4bit`) inside register/SRAM | Custom `torch.autograd.Function` (`_DequantLinearFn`) in pure PyTorch | Fused Metal shader `mx.quantized_matmul` (dequantizes in GPU registers) |
| **Spike Handling** | **Paged Optimizers** (CUDA Unified Memory pages optimizer states over PCIe) | Native macOS unified memory + activation checkpointing | Native macOS unified memory + Metal wired memory limit + grad checkpointing |
| **Best Use Case** | Maximum 65B+ throughput on datacenter GPUs | **Learning, auditing, & verifying** every equation of QLoRA from scratch | **Production-speed local fine-tuning** (3B–14B models on MacBook Pro) |

---

## 2. Why Paged Optimizers Look Different on Apple Silicon

In Section 3 of Dettmers et al. (2023), **Paged Optimizers** solve a specific discrete-GPU failure mode: during a long sequence mini-batch, activation memory temporarily spikes above GPU VRAM (e.g., 48 GB), causing an immediate CUDA OOM even when the host machine has 256 GB of CPU RAM. NVIDIA Unified Memory automatically pages AdamW optimizer states across the PCIe bus to CPU RAM during the spike and brings them back for `optimizer.step()`.

On **Apple Silicon (e.g., M5 Pro with 24 GB Unified Memory)**:
- There is **no PCIe bus** and **no separate CPU/GPU memory copies** — both CPU and Metal GPU read the same physical RAM.
- Instead of discrete VRAM paging, macOS caps the GPU's wired allocation (typically ~66–75% of total RAM, ~16–18 GB out of 24 GB by default).
- Therefore, **4-bit weight compression + gradient checkpointing + prompt masking** remain essential on Apple Silicon — not to avoid PCIe transfers, but to keep weights + adapters + optimizer states + activations comfortably inside the ~16–18 GB Metal budget so macOS never swaps to SSD!

---

## 3. Why Pure-PyTorch MPS vs. Native MLX Differ in Speed & Memory

Our two tracks in this repository illustrate the classic trade-off between **educational transparency** and **fused Metal kernel speed**:

| Benchmark Metric (Measured on Apple M5 Pro, 24 GB) | Track A: From-Scratch PyTorch NF4+DQ (`Qwen2.5-0.5B`) | Track B: Native MLX 4-bit QLoRA (`Qwen2.5-3B-Instruct-4bit`) |
| :--- | :---: | :---: |
| **Model Size** | 0.49B params (`168` linear layers) | **3.09B params (6.3x larger!)** |
| **Quantization Fidelity** | Exact Appendix E NF4 + Double Quant (`4.127 bpp`) | Native 4-bit Metal group quantization (`group_size=64`) |
| **Trainable LoRA Params** | 35.19M (`r=64`, all linear, 7.12%) | 14.97M (`r=8`, all layers, 0.485%) |
| **Peak Training Memory** | `2.16 GB` (steady-state MPS) | **`3.68 GB` Metal** (for a 6x larger 3B model!) |
| **Peak Inference Memory** | ~`0.6 GB` | **`1.90 GB` Metal** |
| **Training Throughput** | ~`2.60 s/step` (`B_eff=16`, 100 steps in `259.9s`) | **`272.7 tok/s`** (`100 iters` in `171.5s`) |
| **OASST1 Validation Loss** | `1.9373 -> 1.8043` (best @ step 60) | **`1.8421 -> 1.3089`** (PPL `6.31 -> 3.70`) |

### Why MLX Is So Much Faster & Leaner at 3B Scale
1. **Fused dequantize-and-matmul Metal kernels**: In our educational PyTorch `_DequantLinearFn`, dequantization launches separate PyTorch ops (`unpack -> lookup -> multiply`) that materialize a temporary `W_BF16` buffer in unified memory before calling `F.linear` and freeing it. In MLX, `mx.quantized_matmul` dequantizes 4-bit blocks **directly inside GPU threadgroup registers** during the matrix multiplication — never materializing the dense BF16 weight matrix in RAM!
2. **Lazy evaluation & graph fusion**: MLX fuses element-wise ops (RoPE, SwiGLU, RMSNorm) across the Metal command buffer, dramatically reducing kernel launch overhead compared to eager PyTorch MPS.
3. **Scale + Instruct Backbone Payoff**: Inspecting `outputs/05_mlx_eval.md` shows why scaling from a 0.5B base model to a 3B-Instruct-4bit model matters: on the Einstein Nobel Prize suggestibility prompt, Base `Qwen2.5-3B-Instruct-4bit` fell for the false general relativity premise, while our **MLX 4-bit QLoRA-adapted** model corrected it accurately to the **1921 Nobel Prize for the photoelectric effect**, while keeping crisp refusal and Sally-Anne Theory-of-Mind reasoning (`0.37s` generation latency!).

---

## 4. Practical 24 GB Apple Silicon QLoRA Memory Budget Table

When fine-tuning locally on a **24 GB Unified Memory Mac** (keeping total Metal footprint $\le 16\text{–}18\text{ GB}$ to avoid macOS SSD swap):

| Model Scale | 4-Bit Weights (~0.55 B/p) | LoRA + AdamW (`r=8–16`) | Activations (GC, `L=512, B=1–2`) | Est. Peak Metal RAM | 24 GB Mac Feasibility |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **0.5B** (`Qwen2.5-0.5B`) | ~0.4 GB | ~0.2–0.4 GB | ~0.8–1.2 GB | **~1.5–2.2 GB** | Effortless (fast iteration & ablations) |
| **3B** (`Qwen2.5-3B-4bit`) | ~1.8 GB | ~0.3–0.5 GB | ~1.5 GB | **~3.7 GB** *(measured)* | Effortless (recommended sweet spot) |
| **7B–8B** (`Qwen2.5-7B / Llama-3-8B`) | ~4.4 GB | ~0.6–1.0 GB | ~2.5–3.5 GB | **~8–9 GB** | Smooth & fast (`batch_size=1–2`) |
| **14B** (`Qwen2.5-14B-4bit`) | ~8.2 GB | ~1.0–1.5 GB | ~3.0–4.0 GB | **~13–14 GB** | Comfortable (`batch_size=1, grad_checkpoint=True`) |
| **32B** (`Qwen2.5-32B-4bit`) | ~18.0 GB | ~2.0 GB | ~3.5 GB | **~23.5 GB** | Exceeds 24 GB safe Metal cap (needs 36–48 GB+ Mac) |

**Practical tips for 24 GB Macs:**
- Always enable `--grad-checkpoint` and `--mask-prompt` (matching QLoRA Table 10).
- Use small micro-batches (`--batch-size 1` or `2`) paired with `--grad-accumulation-steps 4` or `8` to reach effective batch size 8–16 without spiking activation memory.
- Keep `max_seq_length` at `512–1024` for SFT datasets like OASST1; longer contexts (`2048–4096`) scale KV/attention activations quadratically unless using Flash/SDPA attention.

---

## 5. Reproducing the MLX Track

```bash
uv run python scripts/05_mlx_qlora_demo.py --iters 100
```

Outputs saved:
- `outputs/05_mlx_metrics.json` — full training/validation curves, peak Metal memory, and tokens/sec throughput.
- `outputs/05_mlx_eval.md` — side-by-side Base vs. MLX-QLoRA generations across all 5 qualitative evaluation categories.
- `outputs/mlx_fused/adapters/` — saved MLX LoRA adapters (gitignored from GitHub).
