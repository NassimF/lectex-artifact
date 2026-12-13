# LecTeX: enriched transcription of mathematical lectures for non-visual access

Code and data release for the LecTeX paper, accepted at the Second Workshop on Audio-Centric AI
at AAAI-27 (archival track).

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
| tests | `pipeline/tests/`, 107 of them, no GPU and no data required |
| the dataset | `dataset/`, the hand-labelled enriched transcripts, with a datasheet and a schema |
| the appendix | `appendix.pdf`, the paper's supplementary material: the evaluation procedure, the audit of the corpus's formula annotation, how the train split was resolved, the ablations, the stages in detail, the dataset by split, the annotation worksheet, and every prompt |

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
python -m pytest pipeline/tests          # 107 tests
```

## Data

```bash
bash scripts/download_data.sh            # M3AV v1.0 from HuggingFace into data/
```

`samples/m3av_mls_sample.json` defines the 52 lectures the work draws on, of which 51 are in the
released dataset: which split and tier each belongs to,
its source URL, and which corpus ground-truth files it has. The paper evaluates on the mathematics
subset: 6 development and 4 test lectures.

## Run the framework on one lecture

```bash
python -m pipeline.run --video data/videos/<ID>.mp4 --id <ID>
```

All ten stages run from that one command and each writes into `results/<ID>/<nn>_<stage>/`:
`audio`, `frames`, `ocr`, `slides`, `asr`, `utterances`, `align`, `formula_crops`, `formulas`,
`fusion`. The deliverable is `08_fusion/enriched.jsonl`. Three stages cannot share an interpreter
with the rest, so the driver re-invokes itself in the one each needs, named under `envs:` in
`pipeline/config.yaml`; `--dry-run` prints that plan before anything runs. Re-running skips
completed stages, `--fresh` forces a rerun, and a stage whose inputs were replaced refuses to be
used until it is re-run.

## The dataset

`dataset/` is the hand-labelled release, and it is **not** the framework's output: the formulas are
the corpus's human-checked slide annotations, the speech is the corpus's human-checked transcript,
and the positions are hand labels, one per formula. It is therefore an answer key, and no figure
compares the framework against a row the framework helped produce.

One record per slide window in `dataset/data/<split>/`, the whole lecture as plain text in
`dataset/transcripts/`, every field in `dataset/schema.md`, and the limitations and open risks in
`dataset/DATASHEET.md`. The counts per split are in `dataset/stats.json`.

**The speech is verbatim.** Delete every `$...$` from a record and what remains is the spoken text
word for word; the generator asserts it for every record and refuses to write the dataset
otherwise. Regenerate with `python -m pipeline.release`, which needs the corpus but no GPU.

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
| the tolerance sensitivity table | `python -m pipeline.eval_tolerance_sweep` |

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
dataset/             the hand-labelled enriched-transcript release, with datasheet and schema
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

The paper is accepted at the Second Workshop on Audio-Centric AI at AAAI-27, archival track. The
proceedings entry does not exist yet, so the reference below carries no volume, pages or DOI; it
will be completed here once the proceedings are published.

```bibtex
@inproceedings{faridnia2027lectex,
  title     = {{LecTeX}: Enriched Transcription of Mathematical Lectures for Non-Visual Access},
  author    = {Faridnia, Nasim and Tabar, Maryam and Najafirad, Peyman},
  booktitle = {Proceedings of the Second Workshop on Audio-Centric AI at the
               AAAI Conference on Artificial Intelligence (AAAI-27)},
  year      = {2027}
}
```

The dataset is a derivative work on M3AV, so please cite that corpus as well.

```bibtex
@inproceedings{chen2024m3av,
  title     = {M$^3$AV: A Multimodal, Multigenre, and Multipurpose Audio-Visual Academic Lecture Dataset},
  author    = {Chen, Zhe and Liu, Heyang and Yu, Wenyi and Sun, Guangzhi and Liu, Hongcheng
               and Wu, Ji and Zhang, Chao and Wang, Yu and Wang, Yanfeng},
  booktitle = {Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (ACL)},
  pages     = {9041--9060},
  year      = {2024},
  doi       = {10.18653/v1/2024.acl-long.489}
}
```
