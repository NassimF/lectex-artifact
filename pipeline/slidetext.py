"""Level 2 of the Phase 8 cascade: decide whether two frames say the same thing.

Spec: `specs/2026-10-07-slide-windows/`. Pure, no I/O, no config, in the same shape as
`pipeline/segmenter.py` and `pipeline/framehash.py`.

THIS LEVEL RUNS NO OCR. It reads what `02_ocr/frames_ocr.jsonl` already holds for all 51 MLS
lectures, with every block written and nothing filtered. The expensive half was paid in Phase 6b,
which is why the whole cascade is nearly free: **0.42 ms per pair measured**.

WHY MULTISETS OF BLOCK TEXTS RATHER THAN ONE CONCATENATED STRING. Three reasons, and the third is a
consequence of a decision taken the same day.

1. **PaddleOCR's block order jitters** between near-identical frames. Frames 286, 287 and 288 of
   `MLS-A74A9` carry the identical 20 blocks, and a comparison sensitive to their order can report a
   difference that is not there.
2. **A progressive build becomes visible as containment.** When frame i's block set contains all of
   frame i-1's and adds more, it is the same slide with another line written on it. That is the
   paper's insertion-discounting idea, but applied only to **adjacent** frames, which is exactly what
   makes it unable to collapse a lecture the way the parked all-past-frames test could.
3. **Parked furniture cancels.** Cover and fixed-logo removal was parked on 2026-10-07, so a
   university logo or a OneNote menu bar stays in the text. In a set comparison it appears on both
   sides and contributes nothing to the difference. In a similarity ratio over concatenated text it
   inflates the similarity and makes a real slide change look smaller than it is.

MULTISET, NOT SET: a slide legitimately repeats a short block, for example `dy` appearing twice in
`dy/dx = f(y), dy/dx = f(x,y)`, and collapsing duplicates would make a frame that drops one of them
look unchanged.

WHAT THIS LEVEL IS ALSO DOING NOW. Level 1 masking was dropped on 2026-10-07 after measurement, so a
webcam inset, a cursor and a laser pointer all reach this level as candidates. They die here for
free, because none of them changes a single character of OCR text. `killed_no_text_change` counts
them, and it is the figure that says whether dropping the mask was affordable.
"""
import collections
import dataclasses
import re

#: Keep digits and letters, drop everything else. `%` survives because it carries meaning on a
#: slide; a bare `.` or `,` does not and is exactly the sort of character OCR flips between frames.
_KEEP = re.compile(r"[^a-z0-9%]+")

SAME = "same"
DIFFERENT = "different"
UNDECIDED = "pass_to_level3"


def norm_block(text):
    """Normalize one OCR block's text. Returns "" for a block with nothing durable in it."""
    return _KEEP.sub("", (text or "").lower())


def block_multiset(blocks):
    """A frame's blocks as a Counter of normalized texts, empties dropped.

    `blocks` is the `blocks` list of one `frames_ocr.jsonl` line, each a dict with a `text` key.
    """
    c = collections.Counter()
    for b in blocks or ():
        t = norm_block(b.get("text") if isinstance(b, dict) else b)
        if t:
            c[t] += 1
    return c


def jaccard(a, b):
    """Multiset Jaccard: |intersection| / |union|. 1.0 for two empty frames, which is correct:
    two blank frames are the same blank screen, and a boundary between them is not a slide change."""
    if not a and not b:
        return 1.0
    inter = sum((a & b).values())
    union = sum((a | b).values())
    return inter / union if union else 1.0


def containment(earlier, later):
    """Fraction of the earlier frame's blocks that survive into the later one.

    1.0 means everything that was on screen is still on screen, so whatever changed was an addition.
    An empty earlier frame returns 1.0: nothing was there, so nothing was lost.
    """
    if not earlier:
        return 1.0
    kept = sum((earlier & later).values())
    return kept / sum(earlier.values())


@dataclasses.dataclass(frozen=True)
class TextVerdict:
    """What level 2 concluded about one candidate, and the numbers behind it."""
    verdict: str              # SAME, DIFFERENT or UNDECIDED
    jaccard: float
    containment: float
    no_text_change: bool      # the two frames read identically: a cursor, an inset, a pointer
    n_blocks_prev: int
    n_blocks: int

    def as_record(self):
        return {"jaccard": round(self.jaccard, 4),
                "containment": round(self.containment, 4),
                "level2_verdict": self.verdict,
                "no_text_change": self.no_text_change,
                "n_blocks_prev": self.n_blocks_prev,
                "n_blocks": self.n_blocks}


def compare(prev_blocks, blocks, *, containment_threshold, similarity_low, similarity_high):
    """Judge one candidate boundary from the two frames' OCR blocks.

    The three outcomes, and why the band in the middle exists:

    - **SAME**: the frames read identically, or the earlier is contained in the later above
      `containment_threshold`, which is a progressive build.
    - **DIFFERENT**: the frames share less than `similarity_low`, so the screen genuinely changed.
    - **UNDECIDED**: anything between. This is handed to level 3 rather than guessed, and it is
      where handwriting lands: PaddleOCR reaches about 0.49 rare-word recall on a tablet board, so
      two garbles of the *same* board can share very little text while the slide never changed.

    `similarity_high` catches the case containment misses: two frames that are nearly identical but
    where a block was *lost* rather than added, for example a line erased from a whiteboard, which
    is still the same slide.
    """
    a, b = block_multiset(prev_blocks), block_multiset(blocks)
    j = jaccard(a, b)
    c = containment(a, b)
    identical = a == b
    # `containment` is 1.0 by definition when the earlier frame had no text, since nothing was on
    # screen and so nothing was lost. Letting that alone vote SAME would merge away every slide that
    # appears after a blank frame, which is a real slide change and the most common one at a
    # lecture's start. So the containment rule only fires when there was something to contain.
    built_on = bool(a) and c >= containment_threshold
    if identical or built_on or j >= similarity_high:
        v = SAME
    elif j < similarity_low:
        v = DIFFERENT
    else:
        v = UNDECIDED
    return TextVerdict(v, j, c, identical, sum(a.values()), sum(b.values()))


def frame_block_counts(frames):
    """Block count per frame, used to set the eligibility guard's per-lecture floor."""
    return [len(f.get("blocks") or ()) for f in frames]


def eligibility(frames, *, min_blocks=1, min_frac_of_median=0.15):
    """Which frames may START a window. Returns a list of bools, one per frame.

    **A frame is never removed from the timeline.** Its seconds belong to the window that contains
    it; it is merely not allowed to begin a new one. The case this exists for is the lecturer
    standing in front of the projection for a few seconds: without the guard that emits one boundary
    going in and another coming out, splitting one slide into three.

    The floor is relative to the lecture's own median block count, because a handwritten board and a
    dense OneNote screen recording differ by a factor of five in blocks per frame (13.7 against 71.6
    measured in Phase 6), so an absolute floor would be either inert or destructive.
    """
    counts = frame_block_counts(frames)
    nonzero = sorted(c for c in counts if c > 0)
    median = nonzero[len(nonzero) // 2] if nonzero else 0
    floor = max(min_blocks, int(median * min_frac_of_median))
    return [c >= floor for c in counts], {"median_blocks": median, "floor": floor}
