# PSE-ICML2026

Code and experimental data for **"Persistent Semantic Entities in Tool-Augmented LLM Systems"** (ICML 2026).

> Tool-augmented LLM agents can harbor implicit state that persists across sessions, activates through events, and propagates across agent boundaries — largely invisible to standard debugging. We formalize this as **Persistent Semantic Entities (PSE)**: constructs defined by name binding, event triggering, and cross-boundary propagation. Experiments across 20 models from 10 families (1.5B–1T parameters) characterize susceptibility (20–100%), type-dependent temporal persistence, an oracle-free self-verification defense (20–79% reduction, median 36.5%), and 1.9× compounding across a four-stage multi-agent pipeline (40%→75%).

## Repository layout

```
rust_core/             Rust ground-truth simulator (deterministic registry, events, propagation graph)
python_harness/        Python orchestration — connects to 20 models across 10 model families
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
| H3 — 2³ factorial contamination ablation (N × T × P, all 8 configs; per-factor Cohen's d) | `experiments/real_ablation_experiment.py` and `data/results/ablation_real/` |
| E5 — temporal persistence by contamination type | `experiments/icml_temporal_persistence.py` |
| Defenses — self-verification (CIV), Shadow Registry Validation (SRV/M5), external validation | `experiments/llm_judge_contamination.py` and `data/results/defense_*` |

All experiments use temperature 0.0 for reproducibility; per-model sample sizes are `n=20–100` (open-weight models at n=100, frontier cloud models at n=20–50 due to API budget — see Appendix C.1 of the paper).

**Reproducibility scope.** The released artifacts reproduce the 13,880-run corpus summarized in Appendix G of the paper (20-model susceptibility panel plus the 8-model defense panel). Results flagged in the paper as withdrawn or descriptive-only (the earlier uncontaminated-setting factorial statistic, the H1 significance test, and the B3/M5/M9/utility/half-life columns of the original operator study) have no released run-level artifacts and are not re-executable from this repository.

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
