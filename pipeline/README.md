# pipeline

The video-to-enriched-transcript framework: one lecture video in, an accessible enriched transcript
out, with each discussed formula rendered as LaTeX beside its spoken mention.

The project's design documents are not part of this artifact. Inline `specs/` and `Spec:`
references throughout the code are provenance markers, not links.

## Usage

```
python -m pipeline.run --video data/videos/MLS-A74A9.mp4 --id MLS-A74A9
python -m pipeline.run --video lec.mp4 --stages ocr..slides
python -m pipeline.run --video lec.mp4 --dry-run
python pipeline/run.py --video lec.mp4          # also works from any directory
```

`--video` takes a local file. `--id` names the artifact directory and defaults to the video's
filename stem; pass an M3AV recording id to line the output up with M3AV gold. `--stages` accepts a
comma list, an inclusive `first..last` range, or `all`. Run `--help` for the full stage table.

## Stages

| Token | Directory | Stage | What it does | Interpreter |
|---|---|---|---|---|
| `audio` | `00_audio` | A | 16 kHz mono audio via ffmpeg | base |
| `frames` | `01_frames` | A | 1 fps frame sampling | base |
| `ocr` | `02_ocr` | A | PaddleOCR text pass over every frame | `ocr.worker_python` |
| `slides` | `03_slides` | A | slide windows, by a three-level adjacent-frame cascade: hash, the OCR already on disk, then a VLM on the pairs neither settles | base, `envs.llm` for level 3 |
| `asr` | `04_asr` | C | transcribe the audio to words with timestamps | base |
| `utterances` | `05_utterances` | C | cut the word stream into navigable utterances | base |
| `align` | `05b_window_speech` | C | route each word to the window holding its midpoint | base |
| `formula_crops` | `06_crops` | D | detect formula regions on each window's keyframe, falling back to that frame's own OCR blocks when the detector declines | `envs.paddle` |
| `formulas` | `07_formulas` | D | read every crop to LaTeX | `envs.pvl` |
| `fusion` | `08_fusion` | D | a model picks the discussed formulas and quotes the words that discuss them; code resolves the quotation and splices | `envs.llm` |

All ten stages are implemented, and one command runs them all: three cannot share an interpreter
with the rest, so the driver re-invokes itself in the one each needs, named under `envs:` in
`config.yaml`. An unset interpreter is refused rather than defaulted, because falling back would
run a different engine than the run record claims. `--dry-run` prints which stages will be
delegated before anything runs.

The lettered Stage A-E names are prose only (see `specs/mission.md`). The CLI uses the tokens above,
because one letter spans several directories and cannot express what is independently resumable.

`05_bias` and `06_asr_biased` are absent because contextual ASR was parked on 2026-10-01
(`specs/parked-components.md`), and `utterances` took the free `05_` slot on 2026-10-05. The
deliverable is `08_fusion/enriched.jsonl`: one record per slide window with the speech verbatim and
the discussed formulas spliced in as `$...$`, the placements, and the formulas whose quotation did
not resolve.

## Redoing work, and staleness

The stages are a **DAG, not a chain** (`--show-graph` prints it). `--fresh` takes an optional stage
list and clears only those stages:

```
python -m pipeline.run --video lec.mp4 --fresh audio     # clears 00_audio only
python -m pipeline.run --video lec.mp4 --fresh           # clears every selected stage
```

Stages that **consume** what was cleared are marked stale, never deleted, because re-running ASR on
a long lecture is expensive and destroying it to prevent a bug is a poor trade. A stale stage
refuses to be used until it is re-run:

```
ERROR: refusing to run 'fusion': its input(s) are stale.
  asr         stale since 2026-08-01T08:44:23 because audio was replaced
Re-run them first:  --stages asr,fusion
```

`--fresh audio` therefore invalidates `asr`, `utterances`, `align` and `fusion`, and leaves
`frames`, `ocr`, `slides`, `formula_crops` and `formulas` untouched: they come from the video's
images and owe nothing to the audio.

To run a whole tier of the development sample rather than one video:

```
python -m pipeline.run_sample --tier smoke --stages audio,frames
```

## Output

Per-video artifacts go to `pipeline/results/<VIDEO_ID>/`, laid out exactly as
`specs/dataset-schema.md` section 1 specifies. That path is gitignored, since artifacts are large and
regenerable. Small committed summaries and reports go to `pipeline/reports/` instead, which is not
ignored.

Every run writes:

- `config.snapshot.yaml`: the resolved config, seed, selected stages, invoking command, and a curated
  tool-version block. Enough to reproduce the run from that file alone. It doubles as the ownership
  sentinel, so `--fresh` refuses to clear a directory that lacks it.
- `run.log`: a timestamped invocation record and one status line per stage.

Re-running is idempotent: a stage whose directory already holds output is reported and left alone.
`--fresh` redoes a run, but only for a directory this pipeline created.

## Layout

| File | Role |
|---|---|
| `run.py` | the CLI: validation, layout creation, stage dispatch |
| `stages.py` | the stage table, the `--stages` grammar, the directory contract |
| `pconfig.py` | config loading and dotted overrides |
| `provenance.py` | the versions block, `config.snapshot.yaml`, `run.log` |
| `runctx.py` | input validation, the output tree, the `--fresh` guard |
| `fetch.py` | download a lecture video by URL or by sample manifest (yt-dlp, 720p, whole files) |
| `align_check.py` | cross-correlation clock check: is a downloaded copy on the reference timebase |
| `sample.py` | the dev-sample manifest (`samples/m3av_mls_sample.json`): build, load, filter, validate |
| `handlers.py` | the per-stage work, and what "complete" means for each stage |
| `run_sample.py` | run stages over a manifest tier, one `pipeline.run` invocation per lecture |
| `config.yaml` | every hyperparameter; keys marked UNRESOLVED are open roadmap decisions |
| `windows.py` | the slide-window cascade and the keyframe rule, one definition for framework and evaluation |
| `window_speech.py` | the word-to-window assignment, which refuses to lose a word |
| `formula_extract.py` | crops and LaTeX, the evaluation's recipe pointed at our own windows |
| `fusion_stage.py` | the selector call, the quote resolution and the splice |
| `release.py` | **not a stage**: Phases 25 to 27, the released dataset from the corpus formulas and the hand labels |

`pconfig.load` is deliberately **not** `src/qa.py`'s `load_config`, which raises unless an M3AV
corpus sits beside the config. The framework must run on any lecture video, so the entry point
imports nothing that requires M3AV, and no model library at all. Both loaders stay in use;
see `specs/2026-07-30-pipeline-scaffold/requirements.md`, Key Decision 3.
