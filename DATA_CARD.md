# Dataset card

## Summary

The project corpus contains 1,000 English paragraphs of 100–200 words:

- 500 human-written paragraphs sampled from an English Wikipedia snapshot.
- 500 paragraphs generated locally with Llama-3.1-8B-Instruct from Wikipedia article titles used as topic prompts.

Only the fixed 100-example test set was paraphrased. Each test example has up to two sequential rounds from Llama-3.1-8B and additional comparison tracks from Mistral-7B and NLLB-200 back-translation.

## Provenance

| Field | Value |
|---|---|
| Human source | English Wikipedia via the Wikimedia dataset configuration recorded in each row |
| Human metadata | source, page title, page URL, and dataset configuration |
| LLM source | local Ollama generation with `llama3.1:8b` |
| LLM metadata | model, temperature, topic, and generation source |
| Paraphrase metadata | model/track and paraphrase stage when available |
| Format | JSON Lines with `id`, `text`, `label`, and `meta` fields |

Generation and collection scripts are under [`src/`](src/). The committed corpus is the research artifact used in the manuscript; rerunning current model versions may produce different text.

## Reference split

The fixed example-level split uses seed 42:

| Split | Human | LLM | Total |
|---|---:|---:|---:|
| Train | 406 | 394 | 800 |
| Validation | 56 | 44 | 100 |
| Test | 38 | 62 | 100 |

Reference IDs are stored in [`data/splits/`](data/splits/). The corpus is balanced overall but the validation and test partitions are not class-balanced.

## Intended use

- Research on robustness of AI-generated-text detectors.
- Controlled comparison of detector behavior across paraphrase stages.
- Hardness-stratified error and feature analysis.
- Reproduction of the results reported in this repository.

This corpus is **not** intended as a production benchmark, a factual knowledge source, or evidence that a detector is suitable for academic-integrity decisions.

## Known limitations

- The split is not grouped by article title or topic, so related topics may cross partitions.
- The original LLM class contains one generator family and one encyclopedic domain.
- Generated paragraphs were not independently fact-checked and may contain factual errors.
- The test set contains only 100 examples; each hardness tertile contains about 34 examples.
- Labels indicate provenance in this controlled corpus, not whether a text is globally representative of human or LLM writing.
- Wikipedia-derived text may include biographical or otherwise sensitive public information present in the source pages.

## Licensing and attribution

The repository's MIT license applies to original source code only. It does not relicense Wikipedia-derived text, model outputs, or other third-party material. Users are responsible for complying with the applicable Wikimedia and model-provider terms and should retain the source metadata included with each record.
