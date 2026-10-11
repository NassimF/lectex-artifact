# Phase 14: the ASR pass

Generated from `pipeline/reports/phase-14-asr-scores.json` on 2026-10-02T09:48:29. Every number below is read from that file;
none is typed in.

## What this is, and what it is not

**A selection study, not a benchmark.** `specs/mission.md` places an ASR or CASR benchmark
comparison out of scope, and that is unchanged. The table below exists to justify **one model
choice on this project's own data**. No claim about the relative merits of these systems in
general follows from it, and none should be drawn.

**The transducer guarantee bounds output length, it does not guarantee correctness.** A
transducer keeps a pointer into the audio and stops when the frames run out, so it cannot
generate unboundedly. It can still delete content, mis-hear a word, and drift at a chunk seam.

**No absolute accuracy threshold was set in advance, by decision.** The gate for this phase
tests properties that hold regardless of accuracy: nothing crashes, no audio goes unexplained,
re-running is byte-identical, seams lose nothing. Accuracy is reported here, not gated.

## Results

**The 6 MLS dev lectures**, scored against M3AV's human-verified transcripts under the `m3av_raw`
normalizer. **MLS only, revised 2026-10-05**: see the note below this table.

| configuration | family | lectures | WER % | CER % | silence words | GPU s |
|---|---|---|---|---|---|---|
| `ibm-granite/granite-speech-4.1-2b` | autoregressive (speech-LLM) | 6 | **8.30** | 4.95 | 50 | 643 |
| `nvidia/parakeet-tdt-0.6b-v3` | transducer | 6 | **5.91** | 3.13 | 0 | 240 |
| `openai/whisper-large-v3` | autoregressive | 6 | **6.41** | 3.75 | 0 | 584 |

Pooled over 18,469 reference words. Source: the `mls-dev-all` rows in
`pipeline/reports/phase-14-asr-scores.json`.

**Why these numbers changed on 2026-10-05, and they are not corrections of an error.** This table used
to report 7 lectures, 19,027 reference words and 5.90 / 6.38 / 8.27, pooling the 6 MLS dev lectures
with **`CHI-57172`**. The project's scope is MLS only, so a figure containing a CHI lecture may not be
published as a result, however small the effect: Parakeet moves 5.90 to 5.91, Whisper 6.38 to 6.41,
Granite 8.27 to 8.30, and the ranking and every conclusion are unchanged.

`CHI-57172` keeps its place in the **`smoke` tier**, which is what it was always for: 234 seconds, so
per-phase checks run in seconds. It also earned its keep, being the lecture that exposed the
silent-truncation defect and Granite's repetition loop. Its per-lecture rows stay in the scores JSON
for provenance. What is retired is the **`comparison`** and **`all`** aggregates, which pooled it, and
the published tiers are now `mls-dev-all` (6), `mls-test` (4) and `mls-all` (10).

**The chosen configuration also has the lowest word error rate**, which is a
convenience rather than the reason it was chosen.

### Per lecture

| lecture | `granite_speech_41_2b` WER % | `parakeet_tdt_v3` WER % | `whisper_large_v3` WER % |
|---|---|---|---|
| `CHI-57172` | 7.17 | 5.73 | 5.38 |
| `MLS-15DA1` | 9.59 | 6.61 | 8.27 |
| `MLS-2A8E1` | 8.00 | 6.18 | 5.41 |
| `MLS-792FC` | 6.95 | 4.82 | 4.30 |
| `MLS-BC0F9` | 12.04 | 7.17 | 10.30 |
| `MLS-C00E5` | 8.32 | 6.42 | 6.08 |
| `MLS-FB9EE` | 4.46 | 4.32 | 3.15 |

## Hallucination and repetition, reported explicitly

This section is mandatory for this project: a zero rate stated without its denominator hides
the question rather than answering it.

**Detector.** A 5-gram repeated 5 or more
times, or a digit run of 20 or more characters. A flag is **fatal**
when the repeated span covers more than half the output and **partial** otherwise. The rule is
Phase 10's, reused because it had already been audited once against ground truth on OCR output.

**The largest repeat in the final runs** is `ibm-granite/granite-speech-4.1-2b` on `MLS-FB9EE`, which says
the 5-gram **"the absolute value squared of"** 12 times, covering 1.8% of its output.

**That is almost certainly real content, not a loop.** It covers a small fraction of
the transcript, the configuration emits
3527 words against a reference of 3587 rather than a
multiple of it, and its word error rate on that lecture is 4.46%. A maths
lecturer repeating a phrase is exactly the false positive the Phase 10 audit of this
same rule found 5 times in 10, which is why a partial flag is a warning and not a
finding.

**No configuration in the final table raises a fatal flag**, and the partial counts are
similar across all three, so on this material the n-gram rule does not separate them.

### A real loop did occur, and it is the reason the Granite configuration changed

Worth recording because the final table no longer shows it. Run first with the same 20 minute
chunks every configuration gets, `ibm-granite/granite-speech-4.1-2b` **repeated the 5-gram
"the vehicle's surroundings, which is" 102 times** on `CHI-57172`, emitting 2,089 words
against a 558 word reference for a word error rate of **335%**. On the longer lectures it
collapsed the other way, returning 58 words for a 2,536 second lecture and 6 words for a 1,035
second one.

The cause is capacity, not a bad model: Granite's context is 2,048 tokens **including the audio
embeddings**, and its own card demonstrates it with `max_model_len=2048`. It now windows
internally at 30 seconds, exactly as Whisper already windows internally at 30 seconds, which is
what the final numbers reflect. The outer chunk boundaries are unchanged, so every
configuration still sees the same cuts.

**Two things follow.** A speech-LLM in this size class cannot ingest lecture-length audio
without help, which is a finding about that family rather than about this model. And the
failure it produced when overloaded was **unbounded generation**, which is precisely the
behaviour a transducer's architecture forbids.

**Words emitted over silence: the direct measurement.** This is the failure an n-gram rule
cannot see, because an invented sentence repeats nothing.

- `ibm-granite/granite-speech-4.1-2b`: **50 words** in 60 seconds of qualifying silence examined.
- `nvidia/parakeet-tdt-0.6b-v3`: **0 words** in 60 seconds of qualifying silence examined.
- `openai/whisper-large-v3`: **0 words** in 60 seconds of qualifying silence examined.

**This is the one metric that separates the configurations, and it separates them in the
direction the model choice predicted.** `ibm-granite/granite-speech-4.1-2b` put words where the waveform carries no speech; the chosen transducer put none. That is
the failure mode the architecture is supposed to make impossible, measured rather than
asserted.

**The denominator is small and that limits the claim.** Only about 60 seconds of
audio across the 7 scored lectures qualified as silence at least 5 seconds long, out of roughly 2.8
hours. (That denominator predates the MLS-only revision above and includes `CHI-57172`; the silence
counts it decides are 50 for Granite and 0 for the other two either way.) Lecture audio is
close to continuously voiced, so this probe has little power on this material. "Zero words over
silence" here means no case was found in a small sample, not that the failure cannot occur.

## Chunking, and the silent truncation that forced a repair pass

**The ceiling is measured, not taken from the model card.** 2,600 s of audio transcribes in one
pass; 2,650 s fails with `canUse32BitIndexMath`, a 32-bit CUDA indexing overflow rather than an
out-of-memory error. Being deterministic in sequence length, it makes a fixed `chunk_max_s`
safe. Full probe: the run's environment record.

**A second, worse failure appeared on the first real run, and it is silent.** The model
sometimes stops emitting words part way through an input while consuming the rest of the audio
as blanks. On `CHI-57172` the whole file yielded words only to 67.4 s of 234. Cutting the same
file at 0 to 90 s and 0 to 180 s is fine, while 0 to 120 s and 0 to 234 s both stop at that same
point, so it is **not** a capacity limit, **not** a dtype effect, and **not** monotonic in input
length. No choice of chunk size avoids it.

The stage therefore finds speech-bearing audio that no word explains, re-transcribes exactly
those ranges, and merges. On `CHI-57172` that took the transcript from 157 words to 541.

| lecture | chunks | repair passes | unexplained speech s | speech explained |
|---|---|---|---|---|
| `CHI-57172` | 1 | 1 | 0 | 100.0% |
| `MLS-15DA1` | 2 | 2 | 102.2 | 96.0% |
| `MLS-2A8E1` | 1 | 2 | 28.7 | 97.2% |
| `MLS-792FC` | 1 | 1 | 11.8 | 98.8% |
| `MLS-BC0F9` | 2 | 2 | 116.5 | 95.4% |
| `MLS-C00E5` | 1 | 1 | 19.3 | 97.8% |
| `MLS-FB9EE` | 1 | 2 | 11.8 | 99.0% |

**Seams.** Two lectures exceed `chunk_max_s` and are cut. The gap between the last word
before a cut and the first word after it:

- `MLS-15DA1`, `granite_speech_41_2b`: 0.00 s
- `MLS-15DA1`, `parakeet_tdt_v3`: 1.86 s
- `MLS-15DA1`, `whisper_large_v3`: 0.94 s
- `MLS-BC0F9`, `granite_speech_41_2b`: 0.00 s
- `MLS-BC0F9`, `parakeet_tdt_v3`: 5.12 s
- `MLS-BC0F9`, `whisper_large_v3`: 5.00 s
- `MLS-E7B23`, `parakeet_tdt_v3`: 4.14 s
- `MLS-E9A6D`, `parakeet_tdt_v3`: 6.18 s, 4.52 s

Every seam gap is positive and small, so no word is duplicated across a boundary and none
is lost to a cut landing mid-word, which is what cutting at the quietest instant buys.

## Prompts

Project rule: every per-configuration report quotes that configuration's exact prompt, taken
from its run record rather than retyped.

- `ibm-granite/granite-speech-4.1-2b`:

  ```
  <|audio|>can you transcribe the speech into a written format?
  ```
- `nvidia/parakeet-tdt-0.6b-v3`: **takes no prompt.** Stated rather than omitted, so the absence
  is visible as a fact rather than as a gap in the report.
- `openai/whisper-large-v3`: **takes no prompt.** Stated rather than omitted, so the absence
  is visible as a fact rather than as a gap in the report.

## M3AV's published numbers, quoted

Source: M3AV paper, arXiv:2403.14168, Table 5: Evaluation results on ASR and CASR tasks. Values are percent.

| system | split | CER | WER |
|---|---|---|---|
| AED | dev | 4.6 | 10.0 |
| AED | test | 4.5 | 10.0 |
| RNN-T | dev | 4.7 | 10.3 |
| RNN-T | test | 4.7 | 10.6 |
| Whisper-v3 1.5B | dev | 3.8 | 7.1 |
| Whisper-v3 1.5B | test | 3.8 | 7.2 |
| Wav2Vec2+CTC 0.3B | dev | 10.6 | 28.3 |
| Wav2Vec2+CTC 0.3B | test | 10.6 | 28.5 |
| Conformer+Transducer 0.6B | dev | 4.6 | 10.7 |
| Conformer+Transducer 0.6B | test | 4.6 | 10.5 |
| Conformer+CTC 0.6B | dev | 4.4 | 11.1 |
| Conformer+CTC 0.6B | test | 4.3 | 11.1 |
| SeamlessM4T-v2 2.3B | dev | 12.4 | 17.1 |
| SeamlessM4T-v2 2.3B | test | 12.4 | 18.6 |

**Three caveats travel with this table and must not be dropped.**

1. **It covers all five M3AV domains; this phase scores MLS only.** It is a reference point,
   not a like-for-like comparison, and our lower numbers partly reflect an easier subset.
2. **The Whisper row is circular, by the paper's own admission.** M3AV generated its
   reference with Microsoft STT and Whisper-large-v2 and had annotators correct it
   (sections 4.2.1 and 4.2.4), and the paper flags its Whisper-v3 row as "for reference
   only, as the Whisper-series model is involved". **The same applies to our own
   `whisper_large_v3` configuration**, which is scored against a reference its own family
   helped write. Parakeet and Granite carry no such advantage.
3. **No BWER row is comparable to anything here**, because contextual ASR is parked.

## Normalization

whisper EnglishTextNormalizer via src/qa.py:build_normalizer, applied symmetrically to reference and output.

Applying it symmetrically is load-bearing rather than cosmetic: the configurations differ in
output formatting for reasons unrelated to recognition, and scoring raw text would charge a
model for a stylistic choice by more than the differences being measured.

**What it does not fix:** inverse text normalization is NOT removed: 'twenty five' against '25' remains a real score difference driven by output convention. This is declared as a limitation rather
than repaired, because tuning the normalizer per model is fitting the metric to the result.

## The held-out tier

These rows are **one run of the already chosen configuration**, made after the choice was
locked. They are **not** a second selection pass: the baselines were not run on them, and
no number here fed the choice of model. They exist so that M3AV's quoted test-split numbers
have something to sit beside.

| configuration | lectures | WER % | CER % | fatal reps | silence words |
|---|---|---|---|---|---|
| `nvidia/parakeet-tdt-0.6b-v3` | 4 | **5.41** | 2.71 | 0 | 1 |

| lecture | chunks | WER % |
|---|---|---|
| `MLS-A74A9` | 1 | 4.92 |
| `MLS-E7B23` | 2 | 6.67 |
| `MLS-E9A6D` | 3 | 6.02 |
| `MLS-ED58D` | 1 | 3.59 |

`MLS-E9A6D` is the first three-chunk lecture in the project: at 3,240 s it exceeds the
measured 2,600 s single-pass ceiling, so it is the only case where chunking is forced by
capacity rather than chosen.

---

## How much speech was actually lost, measured 2026-10-05

**Local record only. the author's decision of 2026-10-05: this does not go in the paper.** It is here so
the question does not have to be re-measured.

`unexplained_speech_s` is energy-based, so it cannot tell speech from applause, music or room noise.
To find out how much of it is really lost words, every residual gap in every `asr.meta.json` was
checked against M3AV's human transcript (`data/kaldi/{dev,test}/segments` and `text`): if their
annotators wrote words in a window where we have none, that is lost speech.

| | result |
|---|---|
| lectures with at least one residual gap | 10 of 11 |
| lectures where a gap overlaps ground-truth speech | **1** |
| speech lost in total | **1.9 s** of 17,812 s, 0.01% |

The 33 residual gaps are almost entirely non-speech above the energy floor. Ten of the eleven lectures
have a gap starting at 0.1 s and running 11 to 13 s, which is the intro before anyone speaks.

**The one case is `MLS-BC0F9`**, whose gap at 2238.6 to 2249.3 s overlaps a ground-truth utterance
"mod n" at 2237.6 to 2240.5. The overlap is 1.9 s at the edge, so even this is a boundary brush rather
than a missing passage. Its other nine gaps contain no ground-truth speech at all.

**Read `unexplained_speech_s` as "look here", not "something is wrong."** A zero is a genuine
all-clear; a large value means open the file. `MLS-BC0F9` reports 116.5 s and 1.9 of those are words.
