# LecTeX enriched-transcript dataset

Mathematics lecture speech with the slide's formulas written into it, in LaTeX, at the point in the
speech where the lecturer finishes saying each one.

    y prime of x is equal to f of x y of x $y'(x)=f(x,y(x))$ subject to an initial condition

The audience is readers who cannot see the board: a screen reader reaches the formula in the
sentence that discusses it, instead of a slide image it cannot describe and a transcript that says
"this expression here".

## What is in it

- 10 recordings, 5.37 hours of slide time, 113 slide windows, 40,320 words of speech
- **93 of those windows are labelled**, holding 719 formulas, of which 420 are marked as discussed by the speaker and 420 are placed in the transcript
- the other 20 windows are emitted unlabelled, so that each lecture's transcript is whole rather than full of holes
- **dev**: 6 recordings, 61 labelled windows of 70, 396 labelled formulas, 243 placed
- **test**: 4 recordings, 32 labelled windows of 43, 323 labelled formulas, 177 placed

One record per slide window in `data/<split>/<REC>.jsonl`, and the whole lecture as plain text in
`transcripts/<REC>.txt`. `schema.md` documents every field; `stats.json` holds the counts above and
`manifest.json` the per-recording breakdown, the provenance and the open issues.

## Where every part comes from

Three human-checked inputs and no model output:

- **the formulas** are M3AV's slide annotations, Mathpix drafts that M3AV's annotators corrected
  (their `mathpix+check` flag);
- **the speech** is M3AV's checked transcript, assigned to slide windows by utterance midpoint;
- **the positions** are hand labels: Llama-3.3-70B drafted a verdict and a mention span for every
  formula and the annotator corrected every row.

So this is an answer key, not a system's output. The LecTeX framework that produced it is in the
same repository and shares one line of code with this release, the splice, so that a formula lands
in the same place for both.

## The guarantee

**The speech is verbatim.** Delete every `$...$` from `enriched_transcript` and what is left is
`spoken_text`, word for word. The generator asserts it for every record and refuses to write the
dataset if one record breaks it. Nothing is paraphrased, reordered, cleaned up or dropped.

## Loading it

    import json, glob
    rows = [json.loads(l) for p in glob.glob("data/*/*.jsonl") for l in open(p)]

## What is not in it

- **No media.** No video, no audio, no frames, no slide images. M3AV itself ships none, only
  annotations and YouTube links, and the licence terms are followed here.
- **No train split.** The hand labels cover M3AV's MLS dev and test splits. The 41 train
  recordings are being annotated; see `manifest.json`, `open_issues`.
- **No framework output.** The enriched transcripts a pipeline produced are a separate thing and
  are not shipped here.

## Licence and attribution

`LICENSE` is CC-BY-NC-SA-4.0, inherited from M3AV, whose terms permit distributing adapted
material under the same licence, non-commercially, with attribution. A fused transcript is adapted
material.

> Chen et al. M3AV: A Multimodal, Multigenre, and Multipurpose Audio-Visual Academic Lecture
> Dataset. ACL 2024. arXiv:2403.14168.

The MLS subset is the University of Oxford's Mathematics lecture channel. A verbatim transcript
reproduces a lecturer's words and that copyright is the university's, not M3AV's; see
`DATASHEET.md` for what that means for a user of this dataset.
