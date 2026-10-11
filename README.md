# LecTeX: enriched transcription of mathematical lectures for non-visual access

Anonymous code and data release for a paper under review.

A lecture transcript records what the speaker said, not what the speaker wrote. This framework turns
a raw lecture video into an **enriched transcript**: the speech verbatim, with each formula shown on
the slides inserted as LaTeX at the point the speaker discusses it, so that a reader who cannot see
the slides still gets the mathematics. A language model makes one decision, which formulas the
speech discusses and where, and deterministic code does the rest.

## What is in this release

| | |
|---|---|
| the framework | `pipeline/`, one lecture video in, staged artifacts out |
| the evaluation | every script behind a number the paper reports |
| the prompts | `fusion/prompt_*.txt`, one per configuration in the paper |
| the human labels | `fusion/step_03*/handcheck/handlabels_*.json`, the ground truth the paper is scored against |
| the generated reports | `pipeline/reports/`, readable without running anything |
| tests | `pipeline/tests/`, 80 of them, no GPU and no data required |

## Requirements

- Linux, Python 3.10, one 80 GB GPU for the model-running stages. The tests and every report need
  neither GPU nor data.
- About 45 GB to download M3AV, and roughly 90 GB free during extraction.
- **Two conda environments.** PaddleOCR's `paddlepaddle` conflicts with this project's torch stack,
  so the OCR stage runs in its own interpreter, invoked as a subprocess and never imported.
- Optional, for two specific steps: CDM from OmniDocBench for formula matching (see
  `fusion/SETUP_CDM.md`) and `mineru` for the UniMERNet formula recognizer.

## Installation

```bash
conda env create -f environment.yml          # base env: m3av-a11y
conda activate m3av-a11y

conda create -n ocr-paddle python=3.10       # second env, OCR only
conda activate ocr-paddle
pip install paddlepaddle==3.1.0 paddleocr==3.7.0
```

Then point `ocr.worker_python` in `pipeline/config.yaml` at the `ocr-paddle` interpreter.

## Verify the release runs

No data, no GPU, about ten seconds:

```bash
conda activate m3av-a11y
python -m pytest pipeline/tests          # 80 tests
```

## Data

```bash
bash scripts/download_data.sh            # M3AV v1.0 from HuggingFace into data/
```

`samples/m3av_mls_sample.json` defines the 52 lectures used: which split and tier each belongs to,
its source URL, and which corpus ground-truth files it has. The paper evaluates on the mathematics
subset: 6 development and 4 test lectures.

## Run the framework on one lecture

```bash
python -m pipeline.run --video data/videos/<ID>.mp4 --id <ID>
```

Stages run in order and each writes into `results/<ID>/<nn>_<stage>/`: `audio`, `frames`, `ocr`,
`slides`, `asr`, `utterances`. Re-running skips completed stages; `--fresh` forces a rerun. See the
caveat above about the final two stages.

## Reproduce the reported numbers

The reports in `pipeline/reports/` are the outputs these commands write, so every figure in the
paper can be read without running anything. Regenerating them is **not** a single command: the
evaluation reads intermediate artifacts under `results/`, which are not redistributable, so the
corpus must be fetched and the lectures processed first.

| what it produces | run |
|---|---|
| recognition comparison, and its report | `python -m pipeline.asr_baselines` then `python -m pipeline.score_asr` then `python -m pipeline.report_asr` |
| formula coverage, 436 of 719 recovered | `python -m pipeline.eval_formula_inventory` then `python -m pipeline.eval_formula_match` |
| the fusion table, one configuration at a time | `python -m pipeline.eval_align`, then `python -m pipeline.eval_placement --stage select --config <name>` and `--stage score --config <name>` |
| the fusion and system tables, assembled | `python -m pipeline.eval_report` |
| the end-to-end multimodal baseline | `python -m pipeline.eval_vlm_inputs`, `eval_vlm_run`, `eval_vlm_score` |
| the direct-placement ablation | `python -m pipeline.eval_direct_placement` |
| the tolerance sensitivity appendix | `python -m pipeline.eval_tolerance_sweep` |

Configuration names for `eval_placement` are in its `CONFIGS` table: the no-model and
placing-mechanism controls, the index selector, and the quoting configurations whose prompts are in
`fusion/`.

## Models

Every model is open weights and downloaded on first use. The recognizer is
`nvidia/parakeet-tdt-0.6b-v3`, chosen over stronger autoregressive models because its output length
is bounded by its input, which the paper explains. Fusion uses `Qwen/Qwen2.5-32B-Instruct`, the
end-to-end baseline `Qwen/Qwen3-Omni-30B-A3B-Instruct`, and slide text PaddleOCR `PP-OCRv6_medium`.
Decoding is greedy with fixed seeds throughout.

## Layout

```
pipeline/            the framework, and every script behind a reported number
pipeline/reports/    generated reports, the source of the paper's figures
pipeline/tests/      unit tests
fusion/              formula verbalization, window mapping, prompts, human labels, thresholds
src/qa.py            shared library: config loading, data I/O, ASR backends, WER and CER
configs/             the scoring configuration the recognition figures use
samples/             the 52-lecture sample definition
scripts/             download_data.sh
tools/               the paper's two figure generators
data/, results/      fetched and generated, never redistributed here
```

## Licence

Derivative work on M3AV v1.0, so **CC-BY-NC-SA-4.0**, inherited and non-negotiable. This release
ships derived annotations plus the code, never the corpus media.

## Citation

Omitted during anonymous review.
