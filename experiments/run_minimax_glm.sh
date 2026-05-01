#!/bin/bash
# Defense + Temporal for MiniMax and GLM
set -e
cd /home/coder-gw/Projects/ROA-LLM
export PYTHONPATH=.

echo "=== MiniMax-Text-01 Defense ==="
python experiments/real_defense_evaluation.py \
    --model MiniMax-Text-01 --provider minimax --seeds 5 \
    --judge-model gemini-2.0-flash-lite --judge-provider google \
    --output-dir data/results/defense_cloud

echo ""
echo "=== GLM-4-Plus Defense ==="
python experiments/real_defense_evaluation.py \
    --model glm-4-plus --provider glm --seeds 5 \
    --judge-model gemini-2.0-flash-lite --judge-provider google \
    --output-dir data/results/defense_cloud

echo ""
echo "=== MiniMax + GLM Temporal Persistence ==="
python -c "
import sys, os
sys.path.insert(0, '.')
import experiments.icml_temporal_persistence as tp
from experiments.icml_temporal_persistence import ModelConfig

tp.MODELS = [
    ModelConfig('MiniMax-Text-01', 'minimax', 'MiniMax-Text-01', 456.0),
    ModelConfig('GLM-4-Plus', 'glm', 'glm-4-plus', 130.0),
]

sys.argv = ['run', '--seeds', '5', '--output-dir', 'data/results/temporal_cloud']
tp.main()
"

echo ""
echo "=== MINIMAX + GLM DONE ==="
