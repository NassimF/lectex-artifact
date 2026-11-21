# Datasheet

Following Gebru et al., *Datasheets for Datasets*.

## Motivation

Blind and low-vision readers cannot use a lecture recording's slides, and a transcript alone drops
the mathematics: the speech says "this expression here" and points at a board. This dataset is the
answer key for putting the formula back into the sentence that discusses it, so that a screen
reader meets it in context. It was built for the LecTeX paper and for anyone measuring where a
formula belongs in speech.

## Composition

- 51 recordings, 27.01 hours of slide time, 494 slide windows, 232,399 words of speech
- **370 of those windows are labelled**, holding 2774 formulas, of which 1915 are marked as discussed by the speaker and 1915 are placed in the transcript
- the other 124 windows are emitted unlabelled, so that each lecture's transcript is whole rather than full of holes
- **dev**: 6 recordings, 61 labelled windows of 70, 396 labelled formulas, 243 placed
- **test**: 4 recordings, 32 labelled windows of 43, 323 labelled formulas, 177 placed
- **train**: 41 recordings, 277 labelled windows of 381, 2,055 labelled formulas of 2,091, 1,495 placed

Each instance is one slide window of one lecture: the slide's text, the slide's formulas, the
speech during that window, and the speech with the formulas spliced in. The formulas are M3AV's
corrected slide annotations; the speech is M3AV's corrected transcript; the positions are hand
labels.

The lectures are Oxford Mathematics undergraduate lectures in English, M3AV's MLS genre. This is a
narrow slice by design and nothing here should be read as representative of lectures generally, of
other disciplines, of other languages, or of handwritten-board teaching in other traditions.

## Collection

No new recording took place. M3AV's released annotations were read, the formulas were taken from
the slide text's `$...$` spans and deduplicated within a window, and the speech was assigned to
slide windows by utterance midpoint. One annotator then labelled, for every formula, whether the
speaker discusses it, how fully, and which words are the mention. A 70B model drafted those three
answers and the annotator corrected every row; the corrections are the data.

## Preprocessing

The only transformation of the speech is splicing: `$LaTeX$` is inserted at a word boundary. The
speech is otherwise untouched, and the generator refuses to write a record where it is not.
Formulas are deduplicated per window on a whitespace-free key, and spans under three non-space
characters without a backslash are dropped as OCR noise rather than formulas.

## Uses

Suited to: training or evaluating formula placement in speech; building accessible transcripts;
studying how lecturers verbalise mathematics.

**Not suited to** two things in particular. It is not a measure of any automatic pipeline's output,
because every row is human on every axis; and it is not a sample of lecture mathematics at large,
because it is one university's mathematics channel.

Two cautions for anyone computing a number on it. The mention spans were drafted under a 15-word
cap, so span widths are not comparable with labels drafted under a different cap. And M3AV's slide
segmentation merges consecutive screen states, so a formula is sometimes discussed in a window
other than the one it is attached to; that caps achievable recall and is a property of the window
boundaries, not of a system.

## Distribution and licence

CC-BY-NC-SA-4.0, inherited from M3AV. No M3AV media is redistributed: no video, no audio, no
frames, no slide images. Reconstructing a record from the corpus requires M3AV and the code in
this repository.

## Limitations and risks

- **Upstream copyright.** M3AV licenses its annotations but ships no media, and a verbatim
  transcript reproduces the lecturer's words, whose copyright sits with the University of Oxford.
  Whether the source channel carries a CC-BY marking is unresolved, and a user redistributing this
  dataset inherits that question.
- **One label per row, and no inter-annotator agreement figure.** The labels were produced by a
  group of graduate students in the authors' lab, but every formula was labelled once, by one of
  them, rather than independently by two, so no agreement coefficient can be computed from this
  release.
- **The labels are not uniformly complete.** Every discussed formula has a position, so every
  placement is sound. But `match_type` is null on 122 of the 177 discussed test rows, and
  `anchor_start` is null on 123 of the 420 placed rows, which carry an end and no start. A
  span-level or fullness-level analysis has to say which rows it used; `stats.json` does.
- **The slide text is M3AV's, shipped verbatim.** `slide_ocr_text` reproduces the lecturer's
  written mathematics, which raises the same upstream question as the transcript and is listed
  separately in `manifest.json` under `open_issues` because it is a separate decision.
- **Train is labelled, with 36 rows left open.** Dev and test are labelled throughout. Of the
  train split's 2,091 formulas, 2,055 carry a verdict and 36 are shipped with a null verdict,
  which means undecided rather than not discussed. Read `anchor_provenance` per formula before
  pooling the split: 634 rows were settled by agreement between two configurations,
  1,357 were decided by a person where the two disagreed, and 64 were hand-labelled outright.
- **Formula-level, not symbol-level.** A formula is placed at one position; a long derivation
  discussed clause by clause is still one insertion.
