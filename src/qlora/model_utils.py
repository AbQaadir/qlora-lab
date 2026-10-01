"""Model-level QLoRA injection, adapter serialization, and memory profiling utilities.

Implements the paper's target-layer presets (Section 4 / Figure 2):
  - `"all_linear"`     : All Transformer linear layers (attention + FFN, excluding `lm_head`).
                         Dettmers et al. show this is critical to match 16-bit full finetuning.
  - `"attention_only"` : Query & Value projections (`q_proj`, `v_proj`) only (classic LoRA baseline).
  - `"ffn_only"`       : MLP/FFN projections (`gate_proj`, `up_proj`, `down_proj`).
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from safetensors.torch import load_file, save_file

from .layers import QLoRALinear

TARGET_MODULE_PRESETS: dict[str, tuple[str, ...] | None] = {
    "all_linear": None,  # Match every nn.Linear not in exclude_modules
    "attention_only": ("q_proj", "v_proj"),
    "attention_all": ("q_proj", "k_proj", "v_proj", "o_proj"),
    "ffn_only": ("gate_proj", "up_proj", "down_proj", "fc1", "fc2", "w1", "w2", "w3"),
}


def _should_replace(
    full_name: str,
    leaf_name: str,
    target_modules: str | Sequence[str],
    exclude_modules: Sequence[str],
) -> bool:
    if any(ex == leaf_name or ex in full_name.split(".") for ex in exclude_modules):
        return False

    if isinstance(target_modules, str):
        if target_modules not in TARGET_MODULE_PRESETS:
            raise ValueError(
                f"Unknown target_modules preset '{target_modules}'. "
                f"Choose from {list(TARGET_MODULE_PRESETS)} or pass a list of layer names."
            )
        allowed = TARGET_MODULE_PRESETS[target_modules]
        if allowed is None:
            return True
        return leaf_name in allowed

    return leaf_name in set(target_modules)


def inject_qlora(
    model: nn.Module,
    r: int = 64,
    alpha: float = 16.0,
    dropout: float = 0.1,
    target_modules: str | Sequence[str] = "all_linear",
    double_quant: bool = True,
    compute_dtype: torch.dtype = torch.bfloat16,
    adapter_dtype: torch.dtype = torch.float32,
    quant_type: str = "nf4",
    blocksize1: int = 64,
    blocksize2: int = 256,
    exclude_modules: Sequence[str] = ("lm_head",),
    quantize_non_target_linears: bool = True,
) -> nn.Module:
    """Replace `nn.Linear` layers in `model` with frozen 4-bit `QLoRALinear` modules.

    By default (`quantize_non_target_linears=True`), non-excluded `nn.Linear` layers that
    are NOT in `target_modules` (e.g., FFN layers during an `"attention_only"` ablation)
    are still quantized to frozen 4-bit (`r=0`) so that ablations compare adapter placement
    fairly under identical 4-bit base quantization!

    Args:
        model: Pretrained PyTorch / HuggingFace `nn.Module`.
        r: LoRA rank (default 64, matching QLoRA Appendix B.2).
        alpha: LoRA scaling alpha (default 16, matching QLoRA Appendix B.2).
        dropout: LoRA input dropout probability (default 0.1 for <=13B models).
        target_modules: Preset (`"all_linear"`, `"attention_only"`, `"ffn_only"`) or list of names.
        double_quant: Whether to double-quantize FP32 absmax constants (default True).
        compute_dtype: Dequantization & matmul compute dtype (default `torch.bfloat16`).
        adapter_dtype: Storage dtype for trainable LoRA A/B weights (default `torch.float32`).
        quant_type: `"nf4"`, `"fp4"`, or `"int4"`.
        blocksize1: First-level block size (default 64).
        blocksize2: Second-level block size for Double Quantization (default 256).
        exclude_modules: Layer names to leave untouched in full precision (default `("lm_head",)`).
        quantize_non_target_linears: Quantize non-target Transformer linears with `r=0` (default True).

    Returns:
        The modified `model` with frozen base weights and trainable LoRA adapters.
    """
    # Step 1: Freeze all original model parameters (embeddings, norms, lm_head, etc.)
    for param in model.parameters():
        param.requires_grad = False

    # Step 2: Collect replacements before mutating the module tree
    replacements: list[tuple[nn.Module, str, nn.Linear, int]] = []
    for full_name, module in list(model.named_modules()):
        if not isinstance(module, nn.Linear):
            continue
        if isinstance(module, QLoRALinear):
            continue

        parts = full_name.split(".")
        leaf_name = parts[-1]
        if any(ex == leaf_name or ex in parts for ex in exclude_modules):
            continue

        is_target = _should_replace(full_name, leaf_name, target_modules, exclude_modules)
        if not is_target and not quantize_non_target_linears:
            continue

        parent = model
        for p in parts[:-1]:
            parent = getattr(parent, p)
        layer_r = r if is_target else 0
        replacements.append((parent, leaf_name, module, layer_r))

    # Step 3: Swap each nn.Linear with QLoRALinear
    adapted_count = 0
    quantized_only_count = 0
    for parent, leaf_name, linear, layer_r in replacements:
        qlora_layer = QLoRALinear.from_linear(
            linear=linear,
            r=layer_r,
            alpha=alpha,
            dropout=dropout,
            blocksize1=blocksize1,
            blocksize2=blocksize2,
            double_quant=double_quant,
            compute_dtype=compute_dtype,
            adapter_dtype=adapter_dtype,
            quant_type=quant_type,
        )
        setattr(parent, leaf_name, qlora_layer)
        if layer_r > 0:
            adapted_count += 1
        else:
            quantized_only_count += 1

    # Record QLoRA config metadata on the model for saving/inspection
    model._qlora_config = {  # type: ignore[attr-defined]
        "r": r,
        "alpha": alpha,
        "dropout": dropout,
        "target_modules": list(target_modules) if not isinstance(target_modules, str) else target_modules,
        "double_quant": double_quant,
        "compute_dtype": str(compute_dtype).replace("torch.", ""),
        "adapter_dtype": str(adapter_dtype).replace("torch.", ""),
        "quant_type": quant_type,
        "blocksize1": blocksize1,
        "blocksize2": blocksize2,
        "exclude_modules": list(exclude_modules),
        "adapted_layers": adapted_count,
        "quantized_only_layers": quantized_only_count,
    }
    return model


def save_lora_adapters(
    model: nn.Module,
    save_dir: str | Path,
    extra_metadata: dict[str, Any] | None = None,
) -> Path:
    """Save only the trainable LoRA adapter weights (`safetensors`) and JSON config."""
    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    adapter_tensors: dict[str, torch.Tensor] = {}
    for name, module in model.named_modules():
        if isinstance(module, QLoRALinear) and module.r > 0:
            assert module.lora_A is not None and module.lora_B is not None
            adapter_tensors[f"{name}.lora_A"] = module.lora_A.detach().cpu().contiguous()
            adapter_tensors[f"{name}.lora_B"] = module.lora_B.detach().cpu().contiguous()

    if not adapter_tensors:
        raise ValueError("No trainable QLoRALinear adapters found in model to save.")

    weights_path = out_dir / "adapters.safetensors"
    save_file(adapter_tensors, str(weights_path))

    config = dict(getattr(model, "_qlora_config", {}))
    config["num_adapter_tensors"] = len(adapter_tensors)
    config["num_trainable_params"] = sum(t.numel() for t in adapter_tensors.values())
    if extra_metadata:
        config.update(extra_metadata)

    config_path = out_dir / "qlora_config.json"
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    return weights_path


def load_lora_adapters(model: nn.Module, load_dir: str | Path) -> dict[str, Any]:
    """Load saved LoRA adapters (`adapters.safetensors`) into a QLoRA-injected model."""
    in_dir = Path(load_dir)
    weights_path = in_dir / "adapters.safetensors"
    config_path = in_dir / "qlora_config.json"

    if not weights_path.exists():
        raise FileNotFoundError(f"Adapter weights not found at {weights_path}")

    adapter_tensors = load_file(str(weights_path))
    module_map = dict(model.named_modules())

    loaded_keys: set[str] = set()
    with torch.no_grad():
        for key, tensor in adapter_tensors.items():
            if key.endswith(".lora_A"):
                mod_name = key[: -len(".lora_A")]
                attr = "lora_A"
            elif key.endswith(".lora_B"):
                mod_name = key[: -len(".lora_B")]
                attr = "lora_B"
            else:
                raise KeyError(f"Unexpected adapter key '{key}' in {weights_path}")

            if mod_name not in module_map or not isinstance(module_map[mod_name], QLoRALinear):
                raise KeyError(f"Target QLoRALinear module '{mod_name}' not found in model")

            param = getattr(module_map[mod_name], attr)
            if param is None or param.shape != tensor.shape:
                raise ValueError(
                    f"Shape mismatch for {key}: model has {None if param is None else tuple(param.shape)}, "
                    f"checkpoint has {tuple(tensor.shape)}"
                )
            param.copy_(tensor.to(device=param.device, dtype=param.dtype))
            loaded_keys.add(key)

    expected_keys = {
        f"{name}.{attr}"
        for name, mod in model.named_modules()
        if isinstance(mod, QLoRALinear) and mod.r > 0
        for attr in ("lora_A", "lora_B")
    }
    missing = expected_keys - loaded_keys
    if missing:
        raise KeyError(f"Missing LoRA adapter keys in checkpoint: {sorted(missing)[:5]}")

    config = json.loads(config_path.read_text()) if config_path.exists() else {}
    return config


def summarize_memory(model: nn.Module, print_summary: bool = True) -> dict[str, float]:
    """Compute and optionally print FP16 vs. QLoRA (NF4 + DQ + LoRA) memory breakdown."""
    qlora_layers = [m for m in model.modules() if isinstance(m, QLoRALinear)]

    quant_base_bytes = 0.0
    quant_const_bytes = 0.0
    quant_fp16_equiv_bytes = 0.0
    lora_bytes = 0.0
    quant_base_params = 0
    lora_params = 0
    adapted_layers = 0

    for layer in qlora_layers:
        stats = layer.memory_bytes()
        quant_base_bytes += stats["base_weight_bytes"]
        quant_const_bytes += stats["quant_const_bytes"]
        quant_fp16_equiv_bytes += stats["fp16_equivalent_bytes"]
        lora_bytes += stats["lora_bytes"]
        quant_base_params += layer.in_features * layer.out_features
        if layer.r > 0:
            adapted_layers += 1
            lora_params += layer.r * (layer.in_features + layer.out_features)

    # Non-quantized parameters (embeddings, norms, lm_head, etc.), deduplicated for tied weights
    seen_data_ptrs: set[int] = set()
    non_quant_params = 0
    non_quant_bytes = 0.0
    trainable_params = 0

    for param in model.parameters():
        ptr = param.data_ptr()
        if ptr in seen_data_ptrs:
            continue
        seen_data_ptrs.add(ptr)
        if param.requires_grad:
            trainable_params += param.numel()
        else:
            non_quant_params += param.numel()
            non_quant_bytes += param.numel() * param.element_size()

    total_logical_params = quant_base_params + non_quant_params + lora_params
    fp16_total_bytes = quant_fp16_equiv_bytes + non_quant_params * 2.0
    qlora_total_bytes = quant_base_bytes + quant_const_bytes + non_quant_bytes + lora_bytes

    mb = 1024.0 * 1024.0
    summary = {
        "qlora_layers": float(len(qlora_layers)),
        "adapted_layers": float(adapted_layers),
        "quantized_base_params": float(quant_base_params),
        "non_quantized_params": float(non_quant_params),
        "trainable_params": float(trainable_params),
        "total_logical_params": float(total_logical_params),
        "trainable_pct": 100.0 * trainable_params / max(quant_base_params + non_quant_params, 1),
        "quant_weight_mb": quant_base_bytes / mb,
        "quant_const_mb": quant_const_bytes / mb,
        "non_quant_mb": non_quant_bytes / mb,
        "lora_adapter_mb": lora_bytes / mb,
        "qlora_total_mb": qlora_total_bytes / mb,
        "fp16_total_mb": fp16_total_bytes / mb,
        "linear_compression_ratio": quant_fp16_equiv_bytes / max(quant_base_bytes + quant_const_bytes, 1.0),
        "overall_compression_ratio": fp16_total_bytes / max(qlora_total_bytes, 1.0),
    }

    if print_summary:
        print("=" * 68)
        print("QLoRA Model Memory Summary")
        print("=" * 68)
        print(f"  Quantized linear layers   : {int(summary['qlora_layers'])} ({int(summary['adapted_layers'])} with LoRA adapters)")
        print(f"  Quantized base params     : {int(summary['quantized_base_params']):,}")
        print(f"  Non-quantized params      : {int(summary['non_quantized_params']):,} (embed/norms/lm_head)")
        print(f"  Trainable LoRA params     : {int(summary['trainable_params']):,} ({summary['trainable_pct']:.2f}% of base)")
        print("-" * 68)
        print(f"  4-bit packed weights      : {summary['quant_weight_mb']:7.2f} MB")
        print(f"  Quantization constants    : {summary['quant_const_mb']:7.2f} MB")
        print(f"  Non-quantized modules     : {summary['non_quant_mb']:7.2f} MB")
        print(f"  LoRA adapters (trainable) : {summary['lora_adapter_mb']:7.2f} MB")
        print(f"  TOTAL QLoRA footprint     : {summary['qlora_total_mb']:7.2f} MB  (vs {summary['fp16_total_mb']:.2f} MB FP16)")
        print(f"  Linear weight compression : {summary['linear_compression_ratio']:.2f}x  | Overall: {summary['overall_compression_ratio']:.2f}x")
        print("=" * 68)

    return summary
