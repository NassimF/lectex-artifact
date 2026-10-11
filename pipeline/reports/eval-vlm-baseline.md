# The end-to-end VLM baseline

Generated from `pipeline/reports/eval-vlm-baseline.json` on 2026-10-09T13:46:23. Every number is read from that file; none is typed in.

## What this is

END-TO-END VLM BASELINE. One model gets a slide image and the window's audio and returns the enriched transcript: no OCR output, no recognizer output, no formula list. It IS given the corpus's slide windows, exactly as every row of the fusion table is, so it is charged for recognition and placement but not for segmentation.

Model: `Qwen/Qwen3-Omni-30B-A3B-Instruct`, the Thinker only, greedy, one A100-80GB.

## Results

| configuration | formula coverage | P | R over 420 | median error | over 719 |
|---|---|---|---|---|---|
| `vlm_keyframe` | 9.3% (67/719) | 40.5% (17/42) | 4.0% (17/420) | 72.5 w | 2.4% |
| `vlm_sampled` | 10.3% (74/719) | 25.5% (13/51) | 3.1% (13/420) | 87 w | 1.8% |

Beside these, our own extraction recovers **436 of 719, 60.6%**, and the selected fusion configuration places **101 of 420, 24.0%**, at a precision of 53.7%.


- **`precision_over_scorable`**: correct / placements onto a formula that can be scored. This is the paper table's P, and it is shared because in both cases the denominator is the system's own attempts.
- **`recall_over_420_discussed`**: correct / 420, every formula the annotator marked discussed in its window. The shared recall metric: the inventory is the corpus's and neither system chose it.
- **`recall_over_719_all_gold`**: correct / 719. Reported for completeness only. A perfect system scores 58.4% here, since 299 of the 719 are marked not discussed and have no position.
- **`formula_coverage`**: distinct corpus formulas recovered / 719, the direct counterpart of our extraction's 436.

## Per split

| configuration | dev coverage | test coverage | dev P | test P |
|---|---|---|---|---|
| `vlm_keyframe` | 9.1% (36/396) | 9.6% (31/323) | 36.8% | 43.5% |
| `vlm_sampled` | 12.1% (48/396) | 8.0% (26/323) | 9.7% | 50.0% |

## Where every placement went

Our configurations cannot place onto a formula outside the 281, because their candidate list **is** our matched inventory. This one can, so each placement is named rather than dropped: a placement that leaves the precision denominator without being counted flatters precision.

| bucket | `vlm_keyframe` | `vlm_sampled` |
|---|---|---|
| `duplicate_suppressed` | 1214 | 1478 |
| `n_unparseable` | 4 | 5 |
| `placed_in_failed_window` | 5 | 5 |
| `placed_no_ground_truth_match` | 258 | 293 |
| `placed_onto_not_discussed` | 20 | 18 |
| `placed_scorable` | 42 | 51 |
| `unmatched_single_symbol` | 127 | 161 |
| `unmatched_substantive` | 131 | 132 |

## Did it stop

This is the first configuration in this project where the model writes the transcript itself, so whether it terminates is a property of the baseline rather than a detail. Under the vendor's own decoding, greedy with no sampling, it frequently does not: generation is cut when the tail becomes one short pattern repeated five times, and where even that does not fire the answer runs to the 4,096-token cap. A window that hit the cap has lost whatever the lecturer said after that point, and those formulas are unreachable for it.

| configuration | windows | stopped on a detected loop | ran to the cap |
|---|---|---|---|
| `vlm_keyframe` | 93 | 85 | 8 |
| `vlm_sampled` | 93 | 85 | 8 |

Duplicate insertions are suppressed per window before matching, keeping the first in transcript order. That is not housekeeping: the worst window repeats a block of four formulas 58 times, 239 insertions with 10 distinct strings, and left in place it would leave coverage unchanged while collapsing precision, so the figure would be a repetition rate wearing a placement rate's name.

## What it emitted that the corpus does not list, and speech fidelity

**Fabrication is not measurable on this material, and no fabrication rate is reported.** Under every protocol in the fusion table hallucination is zero **by construction and not by merit**, since the placer can only emit formulas from the list it was given. This configuration invents its formulas, so the quantity is live, but it cannot be measured here: a formula absent from the corpus's list for a window and absent from our own inventory for it may still be on the slide, because the corpus's list is not exhaustive and our extraction recovers only 60.6% of it. Inspecting these strings found real slide content among them, `Tr(AB) = Tr(BA)` and `T - \lambda I` for instance. Settling it needs a second human pass over the slides, which is out of scope here.

What can be counted is how the unmatched insertions divide, and the split matters because a normalized string of 3 characters or fewer is a single symbol such as `T` or `n` rather than a formula:

| configuration | distinct insertions | matched the corpus | single symbol, unmatched | substantive, unmatched | of those, not in our inventory either |
|---|---|---|---|---|---|
| `vlm_keyframe` | 325 | 67 | 127 | 131 | 84 |
| `vlm_sampled` | 367 | 74 | 161 | 132 | 85 |

**Speech fidelity, where the two measures disagree and both belong.** The transcript aligns to the corpus's reference well but is not accurate to it:

| configuration | median alignment coverage | speech WER | its words | reference words |
|---|---|---|---|---|
| `vlm_keyframe` | 0.9401 | 27.9% | 41301 | 35084 |
| `vlm_sampled` | 0.9423 | 42.4% | 45193 | 35084 |

Those two numbers are not in conflict and reading only one of them misleads. High coverage means nearly every reference word appears, in order, so little is deleted or substituted. The word error rate is nonetheless several times our recognizer's 5.91% because the transcript is **longer** than the reference, and the surplus is insertion error: loop residue the stripper could not remove, and the model's own interjections. For a deliverable a blind reader cannot check against the audio, padding is not obviously less harmful than deletion.

## Alignment, and the windows that could not be scored

A window aligning to fewer than 60% of M3AV's words is a **failed window**, and its formulas still count against recall rather than being dropped. The threshold was fixed before the run, calibrated on our own recognizer over the same 93 windows, where per-window coverage is median 0.930 and p10 0.853 and 0.60 fails exactly the two windows the fusion evaluation already cannot score.

- **`vlm_keyframe`**: median coverage 0.9401, 4 failed windows (MLS-2A8E1-0826455 at 0.0556, MLS-2A8E1-0990450 at 0.0531, MLS-E7B23-0570000 at 0.5, MLS-ED58D-1261450 at 0.0571)
- **`vlm_sampled`**: median coverage 0.9423, 4 failed windows (MLS-E7B23-0570000 at 0.5, MLS-E7B23-1177450 at 0.0404, MLS-E7B23-1350450 at 0.0172, MLS-ED58D-1261450 at 0.0286)

## The prompt, in full

Project rule: every per-configuration report quotes that configuration's exact prompt.

```
You are given part of a university mathematics lecture: the slide that was on
screen, and the audio of what the lecturer said while it was on screen.

Write out the enriched transcript of this passage. That means:

1. Transcribe the speech as words, in order, as accurately as you can. Do not
   summarise it, do not paraphrase it, and do not add commentary of your own.
2. Where the lecturer discusses a formula that is written on the slide, insert
   that formula in LaTeX at the point in the speech where the discussion of it
   ends, wrapped in single dollar signs, for example $x^2 + y^2 = r^2$.
3. A formula counts as discussed if the lecturer reads it out or talks through
   its content, even loosely, partially, or with words that do not match it
   exactly. Insert each discussed formula once, at the point it is discussed.
4. Leave out formulas that are written on the slide but never discussed, such
   as headers, labels and leftover fragments.

Output only the enriched transcript: the speech with the formulas inserted in
it. No preamble, no explanation, no list of formulas, and no headings.
```

## What may not be claimed from this

- **It is given the corpus's slide windows**, so it is not charged for segmentation. A system that had to find its own boundaries would do no better, so the concession runs in the baseline's favour.
- **One model, one corpus, English mathematics lectures.** No claim about multimodal models in general follows, exactly as none follows from the recognizer comparison.
- **Recall over 420 and over 719 differ by a constant**, 420/719 = 0.584, so they rank the configurations identically. The 719 column is for completeness, and a perfect system scores 58.4% in it.
