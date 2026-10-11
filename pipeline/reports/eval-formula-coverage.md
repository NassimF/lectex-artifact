# Formula coverage: the gate for the fusion-isolating evaluation

Generated 2026-10-08T05:23:49. Recognizer `PaddlePaddle/PaddleOCR-VL-1.6`, detector `PP-DocLayout_plus-L`, CDM threshold **0.3** (frozen on dev before test was scored), CDM pre-filter 0.25.

**What this number is.** The share of M3AV's ground-truth formulas, over the 93 evaluation
windows, that our own extraction found. It is the denominator of every placement figure in
this evaluation, and it is not an OCR accuracy figure: Phase 13 is parked and this pass
ran one recognizer adopted without Phase 10's bake-off.

| set | matched | of | rate |
|---|---|---|---|
| **all 93 windows** | 436 | 719 | **60.6%** |
| dev (61 windows) | 203 | 396 | **51.3%** |
| test (32 windows) | 233 | 323 | **72.1%** |
| detector windows | 347 | 566 | **61.3%** |
| OCR-fallback windows | 89 | 153 | **58.2%** |

Exact containment matched 192; CDM rescued a further 244.

**Report per split, never pooled.** Test exceeds dev by over 20 points and the gap is
present in the exact-match figures before CDM touched anything, so it is a property
of which lectures sit in which split.

## Why the unmatched are unmatched

| reason | n |
|---|---|
| `prefiltered_before_cdm` | 217 |
| `below_cdm_threshold` | 66 |

`prefiltered_before_cdm` is the open caveat: the edit-similarity pre-filter at 0.25 dropped every pair for these formulas, so CDM never saw them. The bound rests on the claim that CDM can only be more generous than edit distance on a pair sharing almost no characters, and that claim is untested.

## The threshold curve, dev and test

| threshold | dev | test |
|---|---|---|
| 0.95 | 28.5% | 36.5% |
| 0.90 | 33.3% | 38.4% |
| 0.85 | 36.6% | 40.9% |
| 0.80 | 38.1% | 42.1% |
| 0.75 | 39.4% | 45.5% |
| 0.70 | 40.9% | 47.7% |
| 0.65 | 41.4% | 50.1% |
| 0.60 | 43.7% | 53.9% |
| 0.55 | 45.5% | 56.7% |
| 0.50 | 47.5% | 61.6% |
| 0.40 | 49.5% | 67.5% |
| 0.30 | 51.3% | 72.1% |

The dev curve has no flat region, so 0.30 is a judgement about what counts as the
same formula rather than a point the data picks out. The rescues it admits were
written to `pipeline/reports/eval-cdm-rescues-dev.docx` and read before the choice.
