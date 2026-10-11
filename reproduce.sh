#!/usr/bin/env bash
set -euo pipefail

# One-command reproduction script for qlora-lab (Dettmers et al., 2023 replication).
# Usage:
#   ./reproduce.sh          # Full reproduction (all 62 tests + all 8 experiments)
#   ./reproduce.sh --fast   # Quick smoke reproduction (reduced steps/subset for rapid check)

FAST_MODE=0
if [[ "${1:-}" == "--fast" ]]; then
  FAST_MODE=1
fi

echo "========================================================================"
echo "qlora-lab Reproduction Pipeline (FAST_MODE=${FAST_MODE})"
echo "========================================================================"

echo "[0/8] Running full automated unit test suite (pytest)..."
uv run pytest -v

if [[ "${FAST_MODE}" -eq 1 ]]; then
  echo "[1/8] NF4 Appendix E, Shapiro-Wilk normality, & DQ benchmark (fast: 14 layers)..."
  uv run python scripts/01_verify_nf4_and_dq.py --max-layers 14

  echo "[2/8] Steady-state memory benchmark (B=1, L=128)..."
  uv run python scripts/02_memory_benchmark.py --batch-size 1 --seq-len 128

  echo "[3/8] End-to-end QLoRA training (fast: 10 steps, subset=64)..."
  uv run python scripts/03_train_qlora.py --max-steps 10 --subset-size 64 --val-size 24 --eval-every 5

  echo "[4/8] Target-layer ablation & qualitative eval (fast: 8 steps)..."
  uv run python scripts/04_ablation_and_eval.py --ablation-steps 8 --subset-size 64 --val-size 24

  echo "[5/8] Native Apple Silicon MLX 4-bit QLoRA demo (fast: 15 iters)..."
  uv run python scripts/05_mlx_qlora_demo.py --iters 15 --subset-size 64 --val-size 24

  echo "[6/8] Table 2 & Fig. 3 post-quantization model perplexity (fast: val=32)..."
  uv run python scripts/06_quantization_ppl.py --val-size 32

  echo "[7/8] Table 3 & 4 4-way fidelity comparison (fast: 8 steps, 1 seed)..."
  uv run python scripts/07_fidelity_comparison.py --steps 8 --subset-size 64 --val-size 24 --seeds 42

  echo "[8/8] Fig. 2 (3-way), Fig. 4 (rank), & Table 10 (masking) ablations (fast: 8 steps)..."
  uv run python scripts/08_paper_ablations.py --steps 8 --subset-size 64 --val-size 24
else
  echo "[1/8] NF4 Appendix E, Shapiro-Wilk normality, & DQ benchmark (all 168 linear layers)..."
  uv run python scripts/01_verify_nf4_and_dq.py --max-layers 0

  echo "[2/8] Steady-state memory benchmark (Qwen2.5-0.5B, B=2, L=256)..."
  uv run python scripts/02_memory_benchmark.py

  echo "[3/8] End-to-end QLoRA training (100 steps, subset=500)..."
  uv run python scripts/03_train_qlora.py --max-steps 100 --subset-size 500

  echo "[4/8] Target-layer ablation & qualitative eval (40 steps)..."
  uv run python scripts/04_ablation_and_eval.py --ablation-steps 40 --subset-size 500

  echo "[5/8] Native Apple Silicon MLX 4-bit QLoRA demo (100 iters, Qwen2.5-3B-Instruct-4bit)..."
  uv run python scripts/05_mlx_qlora_demo.py --iters 100

  echo "[6/8] Table 2 & Fig. 3 post-quantization model perplexity (val=150)..."
  uv run python scripts/06_quantization_ppl.py

  echo "[7/8] Table 3 & 4 4-way fidelity comparison + 3-seed variance (40 steps)..."
  uv run python scripts/07_fidelity_comparison.py

  echo "[8/8] Fig. 2 (3-way), Fig. 4 (rank), & Table 10 (masking) ablations (40 steps)..."
  uv run python scripts/08_paper_ablations.py
fi

echo "========================================================================"
echo "All tests and experiments completed successfully! Outputs in outputs/."
echo "========================================================================"
