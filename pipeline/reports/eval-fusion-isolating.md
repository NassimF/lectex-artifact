# The fusion-isolating evaluation

Generated 2026-10-10T04:03:01. **MLS only**, 10 lectures, verified against the lecture list rather than the tier name.

## What this measures, and what it cannot claim

This figure is **fusion-isolating**. It holds window construction constant on both sides by taking M3AV's windows, which is what makes it computable before our own slide windows exist. The consequence travels with every number below: **it cannot carry `specs/evaluation.md` §2's "no human against human" claim**, because the windows are M3AV's in every configuration. Label it fusion-isolating wherever it appears.

**Three things are read from M3AV**, and the count bounds what is measured:

1. the window boundaries, results/fusion/step_01_gold/gold_windows.json, 494 MLS windows
2. M3AV's transcript, data/kaldi/*/, used ONLY as the coordinate frame the hand-labelled anchors are expressed in; it is not an input to the pipeline
3. the ground-truth formula list per window, which our extraction is matched against

So the components actually under test are **our ASR, our formula extraction and our fusion**.

**The ground truth is the author's hand labels and nothing else.** A blank cell in their column is recorded as null and is never filled from the model's column beside it, so no value from Llama's draft enters any metric. Llama's quote is read in exactly one place, the circularity diagnostic below, where it only decides which half of a split a row falls into.

## Formula coverage: the gate

Our extraction found **436 of M3AV's 719 ground-truth formulas, 60.6%**, from 546 candidate crops. 192 matched exactly and 244 were rescued by CDM at the frozen threshold of 0.3.

| split | matched | of | rate |
|---|---|---|---|
| dev | 203 | 396 | 51.3% |
| test | 233 | 323 | 72.1% |
| **all 93 windows** | **436** | **719** | **60.6%** |

**Report per split, never pooled.** Test exceeds dev by over 20 points and the gap is present in the exact-match figures before CDM touched anything, so it is a property of which lectures sit in which split.

This is a coverage figure for this evaluation's own denominator and **not an OCR accuracy figure**: Phase 13 is parked and this pass ran one recognizer adopted without Phase 10's bake-off. Why the rest went unmatched:

| reason | n |
|---|---|
| `prefiltered_before_cdm` | 217 |
| `below_cdm_threshold` | 66 |

`prefiltered_before_cdm` is an open caveat: the 0.25 edit-similarity pre-filter dropped every pair for those formulas, so CDM never looked at them, and the bound rests on an untested claim.

## The placeable set

**281 formulas**, dev 144 and test 137. A formula is placeable when our OCR matched it **and** its hand label carries an `anchor_end`. Of the 436 matched formulas the exclusions are:

| reason | n |
|---|---|
| `no_anchor_end` | 154 |
| `membership_mismatch` | 1 |

Almost all of that is correct by design rather than missing data: a formula marked **not discussed** has no anchor because the speaker does not discuss it, and placing it anywhere would be wrong.

## How placement is scored

- **Target**: the hand-labelled anchor_end minus 1, the word where the mention ends.
- **Tolerance**: 15 words, from fusion/config.yaml:942, frozen. It was frozen long before this data existed, so it is reused rather than chosen here.
- **Word indices, not seconds**: index drift between M3AV's transcript and ours has a median worst case of 8 words, a p90 of 20 and a maximum of 58, and it is position-dependent within a window, so no per-window offset fixes it.
- **Alignment**: rapidfuzz.distance.Levenshtein.opcodes, map built from equal blocks only.
- **Thresholds**: `locate_min_similarity` 0.4, `quote_min_similarity` 0.85.
- **Tie-break**: earliest position achieving the best score; worth +6.1 points to the control, and only +0.4 to +1.0 to the framework configurations.
- **Crop-granularity ceiling**: 85.0%. Our candidates are slide regions, so formulas sharing a crop cannot all land near their own anchor. Not binding: the best configuration sits well below it.

## The result

| configuration | placed of 281 | P | R | F1 | P, dev | P, test |
|---|---|---|---|---|---|---|---|
| `placer_control` | 281 | 47.0% | 47.0% | 47.0% | 50.7% | 43.1% |
| `all_matched` | 281 | 33.1% | 33.1% | 33.1% | 38.9% | 27.0% |
| `qwen32b` | 196 | 39.8% | 27.8% | 32.7% | 44.0% | 33.8% |
| `qwen32b_quote` | 170 | 54.7% | 33.1% | 41.2% | 54.7% | 54.7% |
| **`qwen32b_quote15`** | 188 | 53.7% | 35.9% | 43.1% | 56.2% | 50.6% |
| `qwen32b_quote15ne` | 195 | 51.3% | 35.6% | 42.0% | 50.4% | 52.4% |

**P** is placement precision, correct placements over the placements the configuration made. **R** is placement recall, correct placements over all 281 placeable formulas, which charges a declined placement against the configuration. **F1** is their harmonic mean. The attempt rate is not a separate column because `placed` over 281 already gives it. The first two rows place every placeable formula, so their P and R coincide. R here is placement recall over the placeable set and **not** end-to-end recall over every formula in the corpus.

The first two rows are not baselines but a **decomposition**. `placer_control` removes everything our framework supplies, so what is left is the placement mechanism itself; it is **not a ceiling**, because it searches M3AV's clean words while the others search our ASR. `all_matched` removes only the model.

**The headline is `qwen32b_quote15`**: precision 53.7% over the 188 formulas it placed, recall 35.9% over all 281 placeable, **F1 43.1%**. That F1 is the highest of any configuration under test, so the choice does not rest on one denominator: `qwen32b_quote` leads on precision alone at 54.7% while placing the fewest formulas of any configuration, and borrows ten points of its advantage from agreement with the draft the annotator post-edited.

### The denominators, because two of them disagree about which configuration is best

The numerator never changes: placeable formulas placed within the tolerance of the hand-labelled end. Only the denominator does.

- **`over_placed`**: PLACEMENT PRECISION, P in the paper's table: correct / what the configuration placed. But a configuration raises it by placing less, so never print it without the placed count.
- **`over_placeable`**: PLACEMENT RECALL, R in the paper's table: correct / 281. Charges a declined or unlocatable placement against the configuration. The fairer single number, and it reverses the ranking.
- **`over_matched`**: correct / 436. over_placeable scaled by a constant, so it cannot reorder anything, and it charges each configuration for the 154 formulas marked NOT discussed. Scale only, never a placement figure.
- **`over_all_gold`**: correct / 719. The end-to-end figure, including the 283 formulas our OCR never matched.

Over all 719 ground-truth formulas the same counts read 18.4%, 12.9%, 10.8%, 12.9%, 14.1%, 13.9% in the table's order. That is the end-to-end number, and the formulas our OCR never matched are an extraction result rather than a fusion result.

**Two notes on reading the table.** Placement accuracy moves inversely with the attempt rate, so the two columns belong together. And placements on formulas outside the placeable set appear in neither column: 55 for `qwen32b`, 36 for `qwen32b_quote`, 33 for `qwen32b_quote15`, 46 for `qwen32b_quote15ne`, being candidates that matched no ground-truth formula or matched one marked not discussed, for which there is no label to grade against.

## The two protocols fail on opposite categories

| how the hand label says it was spoken | `placer_control` | `all_matched` | `qwen32b` | `qwen32b_quote` | `qwen32b_quote15` | `qwen32b_quote15ne` |
|---|---|---|---|---|---|---|
| `fully_spoken` | 69.6% (48/69) | 46.4% (32/69) | 56.4% (31/55) | 58.0% (29/50) | 55.4% (31/56) | 50.0% (27/54) |
| `partially_spoken` | 38.2% (42/110) | 30.0% (33/110) | 33.0% (29/88) | 57.1% (40/70) | 61.0% (47/77) | 57.1% (48/84) |

All three verbalize-based configurations drop sharply from fully to partially spoken formulas, which is what they should do: there is less of the formula in the speech for a verbalization to match. The quote protocol is flat or rises, because the model reads the speech and quotes it rather than matching a rendering of the formula. **This is the clearest structural result here, and it is independent of the circularity below**, since the band split cuts across both categories.

## The circularity, measured rather than asserted

The hand labels were produced by post-editing a Llama-3.3-70B draft that located each formula **by quoting the transcript**. Post-editing replaces the drafting *verdict*, not the drafting *mechanism*, so a configuration that also quotes is aligned with whatever residual anchoring the draft left in the labels. `specs/evaluation.md` §3.1.1's warning is about `verbalize()` and the rule-based key, so it aims at `qwen32b`; this is a different exposure.

A similarity number alone would prove nothing, because two correct answers about the same sentence look alike. So the scored formulas are split by whether the model's quote resembles **Llama's** quote for the same formula, and every configuration is read on both halves. A configuration that does not quote cannot benefit from the resemblance, so its swing between the halves is difficulty alone.

| configuration | quote agrees with Llama (>=0.8) | does not | swing |
|---|---|---|---|
| `placer_control` | 65.7% (46/70) | 39.0% (39/100) | +26.7 |
| `all_matched` | 57.1% (40/70) | 27.0% (27/100) | +30.1 |
| `qwen32b` | 57.4% (39/68) | 28.4% (25/88) | +28.9 |
| `qwen32b_quote` | 77.1% (54/70) | 39.0% (39/100) | +38.1 |
| `qwen32b_quote15` | 71.0% (49/69) | 43.0% (40/93) | +28.0 |
| `qwen32b_quote15ne` | 69.7% (46/66) | 42.7% (41/96) | +27.0 |

Difficulty accounts for **+27.8 points**, averaged over `placer_control`, `qwen32b`. Every quoting configuration is excluded from that baseline, since a quoting configuration is exactly what it exists to be compared against, and `all_matched` is excluded as collinear with `qwen32b`. The excess not explained by difficulty:

- `qwen32b_quote`: **+10.3 points**
- `qwen32b_quote15`: **+0.2 points**
- `qwen32b_quote15ne`: **-0.8 points**

So the 3-to-8-word quote configuration borrows about ten points, and **the 15-word variants borrow nothing.** Longer quotes drift away from the phrasing Llama used, which is why the headline configuration earns its figure where the shorter one partly inherits it.

## The quote protocol's own failure mode

| | `qwen32b_quote` | `qwen32b_quote15` | `qwen32b_quote15ne` |
|---|---|---|---|
| prompt | `851a1d27738f` | `72ab43f307bb` | `aeffe7038625` |
| mean quote length | 8.5 | 11.9 | 13.5 |
| quotes under 3 words | 11 | 1 | 1 |
| rejected below the floor | 31 | 22 | 8 |
| of those, hint echoes | 20 | 18 | 4 |
| echo rate of all quotes | 8.4% | 7.4% | 1.6% |

A **hint echo** is the model quoting the formula's machine-made spoken form, which every prompt supplies so the model can tell the formulas apart, instead of quoting the lecturer. The quote then appears nowhere in our transcript and the formula is placed nowhere. Counted only among quotes the floor rejected, and only when the quote is closer to the hint than to any span of our transcript, since a quote that genuinely appears in the speech resolves and never enters the pool, and a correct quote of a formula read aloud naturally resembles that formula's spoken form. Treat the counts as upper bounds: a quote the lecturer roughly did say but our ASR mangled is indistinguishable from an echo on both tests.

The same failure is on record for `loc_qwen_bias`, where 226 of 249 unmatched quotes were the hint echoed back, so this reproduces on a different model. The anti-echo guard cuts it from 20 to 4 and **removes the circularity entirely**, and it costs accuracy: suppressing the echo makes the model quote real speech, and it then quotes real speech at the wrong occurrence instead. The 31 rejected quotes of the first configuration are written up with each formula rendered in `pipeline/reports/eval-quote-rejections.docx`.

## What may not be quoted beside these figures

**No figure from `results/fusion/step_07_scores/`.** That scorer grades against `step_03_anchors/anchors.json`, the rule-based key that `verbalize()` plus rapidfuzz built, so there the placer is graded against its own search. The same mechanism scores **77.2% on dev against that key and 59.0% against the hand labels** in the comparable span mode, about **18 points** of inflation. `p0_rule`'s 77.2% and `sel_qwen_bias`'s 71.7% both rest on it.

## Limitations

- It is fusion-isolating, so it cannot price removing M3AV's manual passes. That is Phase 23 and it needs our own slide windows, which Phase 8 stopped short of producing.
- The formula engine, PaddleOCR-VL-1.6, was adopted without Phase 10's bake-off because the goal was an evaluation result. No claim about formula-OCR quality rests on it, and nothing from this extraction reaches the released dataset, whose formula field comes from M3AV ground truth.
- The 0.25 edit-similarity pre-filter blocked every pair for 217 of the 283 unmatched formulas, so CDM never saw them. A 20-pair sample would settle whether the gate is a floor.
- Three of the four reference-free proxies are zero by construction under these protocols, not by merit: the placer can only emit candidates from the list it was given, the selection is deduped, and speech is never rewritten.
- `qwen32b_quote15` and `qwen32b_quote15ne` are the second and third prompts tried on the quote protocol, so their test figures are not the single-shot hold-out `qwen32b_quote`'s was.
- Two windows cannot be scored at all, since M3AV assigns a whole utterance to the window holding its midpoint, which gives a 1-second window the full text of a long utterance.

