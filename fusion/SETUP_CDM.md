# CDM (formula matcher) installation record

CDM = Character Detection Matching (arXiv:2409.03643), used by step_02/step_07
to decide whether two LaTeX strings denote the same rendered formula.
Everything below was installed on this machine on 2026-07-18; re-running the
same commands reproduces the environment.

## Code (pinned)

**CORRECTED 2026-10-08. This section named the wrong repository and that cost an hour.** The
function `cdm_metrics`, which `pipeline/ocr-tool-comparison/cdm_score.py` imports as
`from metrics.cdm import cdm_metrics`, lives in **OmniDocBench**. UniMERNet's `cdm/` subdirectory
has no such function; it ships a CLI (`evaluation.py`) and nothing importable. Cloning UniMERNet
first, as this file said to, produces a tree the scorer cannot import.

Recorded as it was actually rebuilt from an empty `work/` on 2026-10-08:

```bash
cd pipeline/ocr-tool-comparison/work
git clone --filter=blob:none --sparse https://github.com/opendatalab/OmniDocBench.git odb
cd odb && git sparse-checkout set metrics
cp -r src ../cdm_src/src                      # CDM_SRC points at this
cd ../cdm_src/src/metrics/cdm/modules
patch -p0 latex2bbox_color.py < ../../../../../patches/mathcolor.patch
```

**Two more steps that are not optional and are not in any upstream document:**

1. **Empty `metrics/__init__.py`.** Upstream it runs `from .cal_metric import *`, which imports the
   `evaluate` package for OmniDocBench's text metrics. We use only `metrics.cdm`, `evaluate` is not
   installed, and installing it pulls a large unrelated tree through a proxy that blocks PyPI
   intermittently. Keep the original beside it as `__init__.py.orig`.
2. **Run the known-answer cases before trusting any score.** Expected: identical formula 1.000,
   `\frac{a}{b}` against `\dfrac{a}{b}` 1.000, unrelated 0.000, and
   `A^{2}+s_0` against `\boldsymbol{A}^{2}+\boldsymbol{s}_0` 1.000. Every failure mode below is
   **silent**, returning plausible numbers rather than an error, so a formula scoring 0.000 against
   itself is the symptom to look for.

The UniMERNet reference below is kept because the CDM *method* originates there
(arXiv:2409.03643) and the pinned commit is what the patch was written against.

- Method repo: https://github.com/opendatalab/UniMERNet, commit
  `5a2c80d96b1d2dba447ff18d873e5fb73ba03c35`
- Importable implementation: https://github.com/opendatalab/OmniDocBench, `src/metrics/cdm/`

## System dependencies

| Tool | Version | How installed |
|---|---|---|
| pdflatex | TeX Live (system) | already present (`/usr/bin/pdflatex`); needs article+geometry+booktabs+amsmath+amssymb+xcolor+upgreek, all verified via `kpsewhich` |
| ghostscript | system `gs` | already present (PDF→PNG delegate) |
| ImageMagick | 7.1.2-28 (Q16-HDRI) | built from source (`github.com/ImageMagick/ImageMagick`, shallow clone): `./configure --with-png=yes && make -j64 && make install && ldconfig /usr/local/lib` → `/usr/local/bin/magick` |
| Node.js | v16.20.2 | official tarball `nodejs.org/dist/v16.20.2/node-v16.20.2-linux-x64.tar.gz` → `/usr/local/nodejs`, symlinked to `/usr/local/bin/node` (runs CDM's bundled KaTeX tokenizer) |

## Python environment (separate from the model venv)

CDM pins `numpy<2` and `scikit-image<=0.20`, which conflict with the main
`.venv`; it therefore lives in its own venv:

```
uv venv third_party/cdm_venv --python 3.10
uv pip install --python third_party/cdm_venv/bin/python \
    tqdm matplotlib 'numpy<2.0.0' 'scikit-image<=0.20.0' opencv-python-headless
```

Deviation from upstream `requirements.txt`: `opencv-python-headless` instead
of `opencv-python` (no display on this server), `gradio` omitted (demo UI
only, not used).

## Verification

- Upstream self-test: `evaluation.py -i assets/example/input_example.json`
  runs end-to-end (mean F1 0.841 on its 3 bundled pairs).
- Our smoke test (`fusion/step_02_smoke_cdm.py`) — see
  `results/fusion/step_02_cdm/smoke_cdm.json` for the full record.
