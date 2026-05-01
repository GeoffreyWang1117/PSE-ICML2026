# PSE-ICML2026

Code and experimental data for **"Persistent Semantic Entities in Tool-Augmented LLM Systems"** (ICML 2026).

> Tool-augmented LLM agents can harbor implicit state that persists across sessions, activates through events, and propagates across agent boundaries — all invisible to standard debugging. We formalize this as **Persistent Semantic Entities (PSE)**: constructs defined by name binding, event triggering, and cross-boundary propagation. Experiments across 20+ models from 9 families (3B–671B parameters) characterize susceptibility (20–100%), type-dependent temporal persistence, an oracle-free self-verification defense (20–79% reduction), and 3× compounding across multi-agent pipelines.

## Repository layout

```
rust_core/             Rust ground-truth simulator (deterministic registry, events, propagation graph)
python_harness/        Python orchestration — connects to 20 models across 9 vendor families
experiments/           Per-hypothesis experiment scripts (H1 drift, H2 observability, H3 ablation, E1–E5, defenses)
configs/               Experiment configurations (model lists, scenario definitions)
scripts/               Utility scripts (data processing, plotting helpers)
analysis/              Post-hoc analysis and figure generation
data/results/          Aggregated results used in the paper
data/results_large_scale/  Per-run outputs for H1 (behavioral_drift) and H2 (observability)
run_experiments.py     Top-level experiment runner
```

## Setup

### Python harness

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r python_harness/requirements.txt   # if present, else install per-import
cp .env.example .env                              # fill in your API keys
```

### Rust core

```bash
cd rust_core && cargo build --release
```

## Reproducing key results

| Paper finding | Entry point |
|---|---|
| H1 — behavioral drift across configurations | `experiments/icml_*.py` |
| H2 — observability gap (standard vs. enhanced logs) | `data/results_large_scale/observability/` |
| H3 — 2³ factorial ablation (N × T × P) | `experiments/real_ablation_experiment.py` |
| E5 — temporal persistence by contamination type | `experiments/icml_temporal_persistence.py` |
| Defenses — self-verification, quarantine, external validation | `experiments/llm_judge_contamination.py` and `data/results/defense_*` |

All experiments use temperature 0.0 for reproducibility; cloud sample sizes are `n=15–20` per condition due to API budget.

## Citation

```bibtex
@inproceedings{wang2026pse,
  title  = {Persistent Semantic Entities in Tool-Augmented {LLM} Systems},
  author = {Wang, Zhaohui},
  booktitle = {Proceedings of the 43rd International Conference on Machine Learning},
  series = {ICML 2026},
  year   = {2026}
}
```

## Contact

Zhaohui Wang — `zwang000@usc.edu` — USC Viterbi School of Engineering

## License

See [LICENSE](LICENSE).
