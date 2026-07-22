# Reproducing the experiments

This repository supports two levels of reproduction:

1. **Evaluation reproduction** uses the committed original/paraphrased corpora and fixed split IDs. It does not require local LLM inference.
2. **Full data regeneration** recreates human collection, LLM generation, and paraphrasing. It requires the original model runtimes and may not be byte-identical across model/runtime versions.

## Environment

- Python 3.11 recommended
- Ollama only for local Llama-3.1-8B and Mistral-7B generation
- A GPU environment is recommended for RoBERTa fine-tuning and SBERT analyses

```bash
python -m venv .venv
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Activate the environment using the command appropriate for your operating system, or invoke its Python executable directly.

## Reproduce from committed artifacts

Run commands from the repository root.

```bash
# Check paraphrase alignment and lexical change
python src/diagnose_paraphrase_quality.py

# Core point estimates, paired bootstrap, PRA, and hardness buckets
python src/experiments/run_evaluation.py

# Training-sensitivity experiment and core figures
python src/experiments/run_multiseed.py
python src/experiments/make_figures.py
python src/experiments/make_multiseed_figures.py

# Integrate committed RoBERTa predictions
python src/experiments/integrate_neural_predictions.py

# Paraphraser-family comparisons from committed test sets
python src/experiments/evaluate_nllb_track.py
python src/experiments/evaluate_mistral_track.py

# Flip-level and feature analyses
python src/experiments/run_mechanistic_analysis.py
```

Calibration tables and figures have been regenerated with the corrected binary classwise ECE definition in `src/lib/metrics.py`. They remain exploratory and are intentionally excluded from the canonical manuscript.

## Optional analyses

These steps may download external model weights:

```bash
python src/experiments/run_semantic_preservation.py
python src/experiments/run_perplexity_hardness.py
python src/experiments/run_embedding_projection.py
```

RoBERTa training is documented in [`colab/COLAB_INSTRUCTIONS.md`](colab/COLAB_INSTRUCTIONS.md). Use seeds **0, 1, and 42** to match the manuscript.

## Full data regeneration

The following sequence requires local model services and access to external datasets/models:

```bash
python src/collect_human_wikipedia.py
python src/generate_llm_ollama.py
python src/build_dataset.py
python src/repair_ids.py
python src/make_splits.py
python src/paraphrase_test_only.py
python src/generate_paraphrase_test_simplified.py
python src/paraphrase_test_nllb.py
python src/paraphrase_test_mistral.py
```

The committed split files under `data/splits/` are the reference split used by the manuscript. Regenerating them changes the experiment.

## Result provenance

Some historical result filenames and columns contain `aurc`. They are retained for backward compatibility and store the normalized stage-wise area called **PRA** in the manuscript; they are not risk-coverage AURC values.

| Output | Producer |
|---|---|
| `results/eval/metrics_point_and_ci.csv` | `run_evaluation.py` |
| `results/eval/metrics_paired_diff.csv` | `run_evaluation.py` |
| `results/eval/multiseed_*` | `run_multiseed.py` |
| `results/eval/roberta_*` | `integrate_neural_predictions.py` |
| `results/eval/nllb_*` | `evaluate_nllb_track.py` |
| `results/eval/mistral_*` | `evaluate_mistral_track.py` |
| `results/eval/mechanistic_*` | `run_mechanistic_analysis.py` |
| `figures/fig*.png` | the corresponding evaluation/figure scripts |

## Important interpretation notes

- The paired bootstrap quantifies changes conditional on the fixed 100-example test corpus.
- The 20 TF-IDF resplits quantify training-set sensitivity while retaining that same test corpus.
- The three RoBERTa runs quantify fine-tuning-seed sensitivity, not population-level uncertainty.
- The example-level split is not grouped by topic; related topics may occur across partitions.
