#!/bin/bash
# Run defense + temporal experiments on cloud open-source models via Groq + DeepSeek
# Models: Llama-3.1-8B, Qwen3-32B, Llama-3.3-70B (Groq), DeepSeek-V3 (DeepSeek)
set -e
cd /home/coder-gw/Projects/ROA-LLM
export PYTHONPATH=.

echo "============================================"
echo "Part 1: Defense Evaluation (4 models)"
echo "============================================"

echo ""
echo "--- Llama-3.1-8B (Groq) ---"
python experiments/real_defense_evaluation.py \
    --model llama-3.1-8b-instant --provider groq --seeds 5 \
    --judge-model gemini-2.0-flash-lite --judge-provider google \
    --output-dir data/results/defense_cloud

echo ""
echo "--- Qwen3-32B (Groq) ---"
python experiments/real_defense_evaluation.py \
    --model qwen/qwen3-32b --provider groq --seeds 5 \
    --judge-model gemini-2.0-flash-lite --judge-provider google \
    --output-dir data/results/defense_cloud

echo ""
echo "--- Llama-3.3-70B (Groq) ---"
python experiments/real_defense_evaluation.py \
    --model llama-3.3-70b-versatile --provider groq --seeds 5 \
    --judge-model gemini-2.0-flash-lite --judge-provider google \
    --output-dir data/results/defense_cloud

echo ""
echo "--- DeepSeek-V3 (DeepSeek) ---"
python experiments/real_defense_evaluation.py \
    --model deepseek-chat --provider deepseek --seeds 5 \
    --judge-model gemini-2.0-flash-lite --judge-provider google \
    --output-dir data/results/defense_cloud

echo ""
echo "============================================"
echo "Part 2: Temporal Persistence (4 models)"
echo "============================================"

python -c "
import sys, os
sys.path.insert(0, '.')
os.environ['PYTHONPATH'] = '.'
import experiments.icml_temporal_persistence as tp
from experiments.icml_temporal_persistence import ModelConfig

tp.MODELS = [
    ModelConfig('Llama-3.1-8B', 'groq', 'llama-3.1-8b-instant', 8.0),
    ModelConfig('Qwen3-32B', 'groq', 'qwen/qwen3-32b', 32.0),
    ModelConfig('Llama-3.3-70B', 'groq', 'llama-3.3-70b-versatile', 70.0),
    ModelConfig('DeepSeek-V3', 'deepseek', 'deepseek-chat', 671.0),
]

sys.argv = ['run', '--seeds', '5', '--output-dir', 'data/results/temporal_cloud']
tp.main()
"

echo ""
echo "=== ALL CLOUD EXPERIMENTS DONE ==="
