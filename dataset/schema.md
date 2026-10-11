# Schema

`data/<split>/<REC>.jsonl`, one JSON object per line, one line per slide window.

| Field | Type | Meaning |
|---|---|---|
| `rec` | str | M3AV recording id |
| `window_id` | str | slide-window id, `<REC>-<end in ms>`, stable across every stage |
| `split` | str | `dev` or `test`, M3AV's own split |
| `domain` | str | `MLS`, M3AV's mathematics genre |
| `start`, `end` | float | the slide window in seconds from the start of the lecture |
| `label` | str | `gold`: every input to this row is human-verified |
| `slide_ocr_text` | str | the slide's text, Mathpix drafted and M3AV corrected |
| `formulas` | list | one entry per formula on the slide; see below |
| `spoken_text` | str | the window's speech, verbatim |
| `enriched_transcript` | str | `spoken_text` with `$LaTeX$` spliced in at each discussed mention |
| `n_words` | int | words in `spoken_text` |
| `n_utterances` | int | M3AV utterances assigned to this window |
| `n_formulas`, `n_placed` | int | formulas on the slide, and of those how many were placed |
| `provenance` | obj | `{ocr_engine, asr_model, selector, versions, seed}` |
| `anchor_provenance` | str or null | how the verdicts and spans were made; `null` if never labelled |

## `formulas[]`

| Field | Type | Meaning |
|---|---|---|
| `id` | str | `<window_id>-f<NN>`; `NN` indexes the window's formula list |
| `latex` | str | the formula as M3AV's annotation has it |
| `source_engine` | str | `m3av_slide_ocr_mathpix_human_checked` |
| `discussed` | bool or null | does the speaker say this formula in this window; `null` = never labelled |
| `match_type` | str or null | how fully the formula was spoken: `fully_spoken`, `partially_spoken`, either of those with `_disjoint` when the mention is split across the speech, `named_reference` when the speaker names it instead of reading it, `none` when not discussed, and **null** where the annotator wrote the verdict and left this column blank (122 rows, all of them discussed) |
| `anchor_start`, `anchor_end` | int or null | the mention's word span in `spoken_text`, **`anchor_end` exclusive** |
| `insert_index` | int or null | where the formula is spliced: `anchor_end`, so it follows word `anchor_end - 1` |
| `utt` | str or null | the M3AV utterance id containing the end of the mention |

A null `match_type` on a `discussed: true` row means unstated, not `none`: the verdict and the
position are there and only the fullness is missing.

`anchor_start` is often null where `anchor_end` is not. That is normal rather than unfinished: the
annotator marked where a mention ends and left the start blank where the start was not in doubt.
Code that needs a span must skip those rows; code that needs a position uses `insert_index`.

## Null cases, all of them

- `anchor_provenance: null` and every `discussed: null`: the window was never labelled, because it
  has no formula, or (one window, `MLS-2A8E1-0819450`) because it has formulas and no speech at
  all, so no mention of one can exist. `null` is not `false`: a `false` verdict is a human saying
  the speaker does not discuss the formula.
- `discussed: false`: labelled, and the speaker does not say it. `match_type` is then `none` and
  the anchors are null.
- `n_words: 0`: no speech in the window, so `spoken_text` and `enriched_transcript` are empty.

## Invariants the generator asserts

- deleting every `$...$` from `enriched_transcript` leaves exactly `spoken_text`;
- `enriched_transcript` holds exactly `2 * n_placed` dollar signs;
- `discussed` implies an `anchor_end`, and `0 <= anchor_end <= n_words`;
- `window_id` is unique, and the label list length equals the formula list length.
