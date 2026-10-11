# The direct-placement ablation

Generated from `pipeline/reports/eval-direct-placement.json` on 2026-10-10T05:03:12. Every number is read from that file; none is typed in.

## What this is

ABLATION of the quote-resolution step. Same model, same transcript, same candidates, same windows, same labels, same tolerance, same scorer as qwen32b_quote15; the model splices the formulas itself and no quotation is resolved. NOTHING FROM THIS GOES IN THE PAPER (the author, 2026-10-10).

## Placement, beside the configuration it ablates

| | this ablation | `qwen32b_quote15` |
|---|---|---|
| placed, of 281 | 178 | 188 |
| correct | 80 | 101 |
| P | 44.9% | 53.7% |
| R, of 281 | 28.5% | 35.9% |
| R, of 420 discussed | 19.1% | 24.1% |
| F1 | 34.9 | 43.1 |
| median error, words | 26.0 | 13 |

Per split: dev P 45.1% (50/111), test P 44.8% (30/67).

**The distance distribution, not only its median.** The September experiment found the distances bimodal, within 20 words or hundreds away with almost nothing between, so a median describes neither mode: **88** placements within 20 words and **46** beyond 100, of 178 scored. Quartiles: [2.0, 26.0, 122.5].

## Speech preservation, which this row needs and the quoting rows do not

Zero by construction under both protocols in the fusion table, since the placer never rewrites speech. Live here. A row that places better while deleting speech is a trade for this project's deliverable, not a win.

- words of our transcript deleted: **5** of 34719
- windows altered at all: **3** of 93
- median copy coverage: 1.0
- runaway tails: 1 windows, longest 1 words

## The circularity bands

A configuration that does not quote cannot reproduce the draft's phrasing, so its swing between the halves is difficulty alone. This is a third such configuration beside placer_control and qwen32b, which are the two the published difficulty baseline of +27.8 points averages.

- agrees with the draft's quote (>= 0.8): 43/62 = 69.3%
- does not: 24/78 = 30.8%
- **swing: +38.6 points**, against the published difficulty baseline of +27.8 averaged over `placer_control` and `qwen32b`.

## Did the bookkeeping hold

- `marker`: 216
- `unknown_number`: 0
- `duplicate_marker`: 6
- `latex_without_marker`: 0
- `unmappable`: 0

LaTeX fidelity, measured separately now that the marker settles identity: 157 exact, 21 altered. Measured separately because the marker already settles identity. In the September experiment this comparison WAS the identity test, and it made the same three formulas count as both forgotten and invented.

Generation: 0 windows hit the cap, 0 stopped on a repetition loop, 66.4 min total.

## The prompt, and its one change

```
Below is (1) the speech-recognition transcript of part of a university
mathematics lecture and (2) a numbered list of the formulas written on
the slide that was on screen. The transcript may contain recognition
errors; that is expected.

Your task: decide which of the listed formulas the speaker actually
discusses, and for each discussed formula mark WHERE in the transcript it
is discussed, so it can be inserted at that exact point. Each formula
comes with a rough spoken form to help you spot it. A formula counts as
discussed if the speaker reads it out or talks through its content, even
loosely, partially, or with recognition errors. Most real formulas on a
slide are discussed at some point; only headers, labels and leftover
fragments are not.

Write the transcript out again, in full, with a marker inserted at each
point where a discussed formula belongs. The marker is the formula's number
in double square brackets followed by that formula in LaTeX, like this:
[[3]] $x^2 + y^2 = r^2$

Rules for the output:
- Reproduce the WHOLE transcript word for word, with the same spelling, even
  where it has recognition errors. Do not correct it, do not shorten it, do
  not summarise it, and do not leave any of it out.
- Place each marker immediately after the last word of the point where that
  formula is discussed.
- Insert each discussed formula at most once.
- Add nothing else: no commentary, no headings, no notes, no list of
  formulas at the end.

Output only the transcript with the markers in it. No explanations and no
other text. If no formula is discussed, output the transcript unchanged.

IMPORTANT: if you are unsure whether a formula is discussed, INCLUDE it.
Leaving out a discussed formula is a serious error; including a doubtful
one is acceptable.

Slide formulas:
{formulas}

Transcript:
{transcript}
```

The line-for-line diff against `fusion/prompt_b_edit_script_q15.txt` is in `specs/2026-10-10-direct-placement-ablation/prompt-diff.md`.
