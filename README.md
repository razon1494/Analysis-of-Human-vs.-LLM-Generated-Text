# Hardness-Aware Robustness of LLM-Text Detection

[![Quality checks](https://github.com/razon1494/Analysis-of-Human-vs.-LLM-Generated-Text/actions/workflows/quality.yml/badge.svg)](https://github.com/razon1494/Analysis-of-Human-vs.-LLM-Generated-Text/actions/workflows/quality.yml)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-6ea8d9?style=flat-square)](https://www.python.org/)
[![Code license: MIT](https://img.shields.io/badge/code%20license-MIT-8bb8a8?style=flat-square)](LICENSE)

Research code and experiment artifacts for:

> **Aggregate Metrics Hide Hard-Sample Collapse in LLM-Text Detection Under Iterative Paraphrasing**

**Mohammad Arifur Rahman** · M.S. Computer Science, Anderson University<br>
[Manuscript PDF](paper/manuscript.pdf) · [LaTeX source](paper/manuscript.tex) · [Reproducibility guide](REPRODUCING.md) · [Portfolio](https://ari-fur.com/) · [rahman.arif.cse@gmail.com](mailto:rahman.arif.cse@gmail.com)

> **Research status:** manuscript in preparation. The results are not yet peer-reviewed.

## Research question

Aggregate detector scores can conceal severe failures on difficult examples. This project asks how those failures change across detector families, paraphrase styles, and paraphraser families when difficulty is assigned **before paraphrasing** using detector-independent text properties.

## Main result

On the readability-defined Hard tertile of the fixed test set, simplified paraphrasing produces a large detector-family asymmetry:

| Detector | P0 Hard F1 | P2-simplified Hard F1 | Change | Simplified PRA |
|---|---:|---:|---:|---:|
| Character TF-IDF + LR | 0.923 | 0.336 | **-0.587** | 0.649 ± 0.009 |
| Word TF-IDF + LR | 0.882 | 0.681 | -0.201 | 0.756 ± 0.011 |
| RoBERTa-base | 1.000 | 0.920 | -0.080 | 0.933 ± 0.030 |

PRA is the normalized **paraphrase-robustness area**: the trapezoidal area under the P0 → P1 → P2 F1 trajectory, divided by the stage span. TF-IDF values summarize 20 stratified train/validation resplits; RoBERTa values summarize three fine-tuning seeds. Every run uses the same 100-example test set, so these uncertainty summaries do not replace evaluation on a larger independent test corpus.

![Hard-bucket detector comparison](figures/fig13_universal_hardness_collapse.png)

## What this repository contributes

- **Hardness-aware evaluation:** Easy/Medium/Hard strata are assigned from the original P0 text using readability, length, type-token ratio, and GPT-2 perplexity.
- **Detector comparison:** word TF-IDF, character TF-IDF, and fine-tuned RoBERTa-base.
- **Paraphraser diversity:** Llama-3.1-8B, Mistral-7B, and NLLB-200 back-translation.
- **Failure analysis:** prediction flips, exact linear SHAP attribution, feature survival, and vocabulary drift.
- **Reproducible artifacts:** fixed split IDs, paraphrased test corpora, evaluation tables, figures, and manuscript source.

## Study design

| Component | Configuration |
|---|---|
| Corpus | 500 English Wikipedia paragraphs + 500 topic-matched Llama-3.1-8B paragraphs |
| Fixed split | 800 train / 100 validation / 100 test, seed 42 |
| Test composition | 38 human / 62 LLM; only test examples are paraphrased |
| Paraphrase rounds | P0 original → P1 → P2 |
| Styles | meaning-preserving standard rewrite; simplified non-expert rewrite |
| Primary hardness proxy | P0 Flesch-Kincaid grade tertiles |
| Primary metric | F1, reported in aggregate and by hardness tertile |

## Reproduce the evaluation

The committed corpora and split IDs let you rerun the main evaluation without regenerating text.

```bash
python -m venv .venv
python -m pip install -r requirements.txt
python src/diagnose_paraphrase_quality.py
python src/experiments/run_evaluation.py
python src/experiments/run_multiseed.py
```

For the full sequence, optional model downloads, and output map, see [REPRODUCING.md](REPRODUCING.md). Lightweight correctness checks use:

```bash
python -m pip install -r requirements-test.txt
python -m pytest
```

## Repository map

| Path | Contents |
|---|---|
| [`src/lib/`](src/lib/) | shared detectors, metrics, data loading, and hardness definitions |
| [`src/experiments/`](src/experiments/) | primary evaluation and analysis scripts |
| [`data/splits/`](data/splits/) | fixed train/validation/test IDs |
| [`data/p0/`](data/p0/) | original human and LLM corpus |
| [`data/p1/`](data/p1/), [`data/p2/`](data/p2/) | paraphrased test sets |
| [`DATA_CARD.md`](DATA_CARD.md) | corpus provenance, intended use, and data limitations |
| [`results/eval/`](results/eval/) | experiment-level tables |
| [`figures/`](figures/) | manuscript figures |
| [`paper/`](paper/) | current manuscript PDF and LaTeX source |

## Scope and limitations

- The fixed test set is small and class-imbalanced; hardness tertiles contain about 34 examples each.
- The example-level split is not grouped by Wikipedia title or generation topic, so topic leakage is possible.
- All original LLM texts come from Llama-3.1-8B; paraphraser diversity is not the same as cross-generator validation.
- Generated paragraphs were not independently fact-checked and should not be treated as factual reference text.
- The corpus is limited to encyclopedic English prose, and the results should not be generalized to other domains without further testing.
- Hardness proxies provide useful stress strata but are not a complete theory of intrinsic example difficulty.

## Citation and license

Citation metadata is provided in [`CITATION.cff`](CITATION.cff). Until a public preprint or proceedings record exists, please cite this repository rather than an arXiv publication.

The source code is released under the [MIT License](LICENSE). Dataset contents and generated text remain subject to the terms of their original sources and model providers; the MIT license does not relicense third-party content.
