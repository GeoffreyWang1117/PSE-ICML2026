#!/usr/bin/env bash
# E-N1: Extend the 2^3 factorial ablation from 2 → 8 models.
#
# Models already done (in data/results/ablation_real/):
#   - llama3.1:8b           (ollama)
#   - gemini-2.0-flash-lite (google)
#
# Models to add (this script):
#   - gpt-4o-mini           (openai)
#   - claude-haiku-4.5      (anthropic)        ← needs ANTHROPIC_API_KEY
#   - llama3.1:70b          (ollama)           ← needs `ollama pull llama3.1:70b`
#   - qwen2.5:7b            (ollama)           ← needs `ollama pull qwen2.5:7b`
#   - gemini-2.0-flash      (google)
#   - qwen2.5:14b           (ollama, optional) ← needs `ollama pull qwen2.5:14b`
#
# Usage:
#   bash scripts/run_ablation_extension.sh           # all 6 new models, 20 seeds
#   bash scripts/run_ablation_extension.sh --quick   # 4 scenarios × 5 seeds (smoke test)
#   SEEDS=10 bash scripts/run_ablation_extension.sh  # custom seed count
#
# After this completes, aggregate with:
#   python analysis/aggregate_ablations.py --latex-out paper_neurips2026/figures/ablation_table.tex

set -euo pipefail

QUICK_FLAG=""
if [[ "${1:-}" == "--quick" ]]; then
    QUICK_FLAG="--quick"
    SEEDS="${SEEDS:-5}"
else
    SEEDS="${SEEDS:-20}"
fi

cd "$(dirname "$0")/.."

run_one() {
    local model=$1
    local provider=$2
    echo "=== $(date -Iseconds) :: $model ($provider), $SEEDS seeds ==="
    python experiments/real_ablation_experiment.py \
        --model "$model" \
        --provider "$provider" \
        --seeds "$SEEDS" \
        $QUICK_FLAG \
        || echo "WARN: $model failed; continuing"
    echo ""
}

# Cloud APIs first (fastest)
run_one gpt-4o-mini                  openai
run_one gemini-2.0-flash             google
run_one claude-haiku-4-5-20251001    anthropic

# DeepSeek family — V4-Pro at 75%-off discount until 2026-05-05; V4-Flash always cheap.
# Adds a 6th model family to the panel.
# *** GATED: account returned 402 Insufficient Balance on 2026-04-27 smoke test. ***
# Top up at https://platform.deepseek.com then uncomment the two lines below.
# run_one deepseek-v4-flash            deepseek
# run_one deepseek-v4-pro              deepseek

# Local Ollama models (already pulled; no extra disk needed)
run_one qwen2.5:7b                   ollama
run_one qwen3:8b                     ollama
run_one qwen2.5-coder:7b             ollama
# llama3.1:70b skipped: not pulled (40GB+); add later if needed

echo "=== aggregating ==="
python analysis/aggregate_ablations.py \
    --latex-out paper_neurips2026/figures/ablation_table.tex
