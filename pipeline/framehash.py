"""Level 1 of the Phase 8 cascade: reduce a frame to a fingerprint and find where the screen changed.

Spec: `specs/2026-10-07-slide-windows/`. Pure and GPU-free, in the same shape as
`pipeline/segmenter.py`: no config reading, no path building, no writing. The caller supplies paths
and thresholds, which is what makes the whole module unit-testable without a lecture on disk.

WHAT A dHASH IS, AND WHY THIS ONE. A difference hash reduces a frame to one bit per horizontal
neighbour pair: convert to greyscale, resize to `(grid + 1) x grid`, and emit `left > right` for each
adjacent pair. Two frames of the same slide give nearly identical bit strings, and the **Hamming
distance**, the count of differing bits, measures how much the screen changed. It is used instead of
a raw pixel difference because it is unaffected by JPEG ringing and by small brightness shifts, and
because it costs almost nothing: **1.5 ms per frame measured** on this corpus.

THE SPEED COMES FROM THE DECODE, NOT THE HASH. Pillow's JPEG draft mode asks libjpeg to decode at a
fraction of full resolution, which is nearly free because it skips most of the inverse DCT. Decoding
1280x720 fully and then shrinking to 17x16 costs about 6 ms; drafting to 320x180 first costs 1.5 ms
and produces the same hash, because the image is about to be reduced to 272 pixels anyway.

THE MOVING-REGION DETECTOR IS NOT WIRED IN. `detect_moving_region` below is kept, tested, and
deliberately unused. It was written to mask a webcam inset, since `MLS-A74A9` carries one and
produced 153 surviving boundary candidates against 12 M3AV windows. Measurement killed it, and the
measurement is recorded here rather than only in a spec, because the obvious next idea is to write
it again:

    profiled over all 6 mls-dev lectures, strongest per-cell change fraction, grid 16
      MLS-15DA1 0.018   MLS-2A8E1 0.180   MLS-792FC 0.025
      MLS-BC0F9 0.077   MLS-C00E5 0.157   MLS-FB9EE 0.053

The detector's threshold was 0.60, so it fired on nothing. Two reasons, and the second is the one
that settles it. At a 16x16 grid a 290x140 pixel inset spans about 3.5 cells and is averaged with
the static pixels around it, and a dHash compares horizontal neighbours, so a person sitting mostly
still flips very few bits. And on `MLS-C00E5` the strongest cells are rows 9 to 14 of column 8, the
middle of the frame, which is where the lecturer is **writing**. Lowering the threshold until the
detector fires would mask content, not furniture.

The author decided on 2026-10-07 to drop level 1 masking entirely and let **level 2** absorb the inset
instead, which it does for free: a webcam changes no OCR text, so an inset-only candidate dies at
the text comparison. The cost is that such candidates reach level 2 rather than being filtered
before it, which is cheap, and that any the text comparison cannot settle reach level 3, which is
not. Measured on `MLS-C00E5`: 96 candidates at level 1 became 42 after level 2 with no mask at all.

THE TWO-SIDED CONDITION, kept here because it is the part worth reusing if this ever returns. A cell
is masked only when it changes on most sampled frame pairs **and** the rest of the frame was stable
on those same pairs. Requiring only the first would mask out a lecturer writing continuously in one
area of a tablet, which is content.
"""
import dataclasses

import numpy as np
from PIL import Image

#: Bits are compared as a packed uint8 array; this table makes popcount a lookup.
_POPCOUNT = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(axis=1)


def frame_bits(path, grid=16, draft_divisor=4):
    """Return the dHash of one frame as a flat bool array of length `grid * grid`.

    Bools rather than packed bits because the mask works per cell, and masking a packed array means
    unpacking it again on every comparison. At 256 bools per frame the memory is irrelevant: the
    whole 98,029-frame corpus is 25 MB.
    """
    im = Image.open(path)
    if draft_divisor and draft_divisor > 1:
        w, h = im.size
        im.draft("L", (max(1, w // draft_divisor), max(1, h // draft_divisor)))
    im = im.convert("L").resize((grid + 1, grid), Image.BILINEAR)
    a = np.asarray(im, dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).reshape(-1)


def hamming(bits_a, bits_b, mask=None):
    """Number of differing bits, counting only cells the mask allows.

    `mask` is a bool array of the same length where True means "ignore this cell". None means
    compare everything.
    """
    diff = bits_a ^ bits_b
    if mask is not None:
        diff = diff & ~mask
    return int(diff.sum())


def n_active_cells(grid, mask=None):
    """How many cells a comparison actually looks at, so a distance can be read as a fraction."""
    total = grid * grid
    return total if mask is None else total - int(mask.sum())


@dataclasses.dataclass(frozen=True)
class MovingRegion:
    """What the detector found. `cells` is empty on a lecture with no moving furniture."""
    cells: tuple            # flat cell indices that are masked
    change_fraction: tuple  # the measured change fraction of each masked cell, same order
    n_cells: int            # grid * grid, so a reader can compute the masked fraction
    frac_masked: float
    refused: bool = False   # True when the mask was larger than allowed and so NOT applied
    reason: str = ""

    def mask(self):
        """The bool mask to pass to `hamming`, or None when nothing is masked."""
        if not self.cells or self.refused:
            return None
        m = np.zeros(self.n_cells, dtype=bool)
        m[list(self.cells)] = True
        return m

    def as_record(self):
        return {"cells": list(self.cells),
                "change_fraction": {int(c): round(float(f), 4)
                                    for c, f in zip(self.cells, self.change_fraction)},
                "n_cells_masked": 0 if self.refused else len(self.cells),
                "frac_frame_masked": 0.0 if self.refused else round(self.frac_masked, 4),
                "refused": self.refused,
                "reason": self.reason or None}


def detect_moving_region(all_bits, *, grid, sample_stride=5, cell_change_min=0.60,
                         frame_stable_max=0.10, max_frac_masked=0.25):
    """NOT WIRED INTO THE PIPELINE. Find cells that keep changing while the rest stays still.

    Kept and tested, called by nothing. See the module docstring for the measurement that retired it
    and for what would have to change before using it (a finer grid is the first thing to try).

    `all_bits` is the lecture's frames in time order, each as returned by `frame_bits`.

    The procedure, and the reason for each step:

    1. Take every `sample_stride`-th consecutive pair. Sampling is enough because furniture moves on
       a timescale of frames while slides change on a timescale of minutes, and it keeps the profile
       pass cheap on a 4,776-frame lecture.
    2. Call a pair **stable** when few of its cells changed. These are the pairs where the slide did
       not change, which is the only population in which a moving cell is informative.
    3. For each cell, measure the fraction of **stable** pairs in which that cell changed anyway.
    4. Mask a cell when that fraction is at least `cell_change_min`.
    5. If the resulting mask covers more than `max_frac_masked` of the frame, **refuse it and say
       so** rather than apply it. A mask that large means the assumption behind the detector is
       wrong for this lecture, and blanking a quarter of the screen would hide real slide changes.

    Returns a `MovingRegion`. With fewer than two sampled pairs it returns an empty one, which is the
    right answer for a lecture too short to profile.
    """
    n_cells = grid * grid
    if len(all_bits) < 2:
        return MovingRegion((), (), n_cells, 0.0, False, "too few frames to profile")

    pairs = [(all_bits[i - 1], all_bits[i])
             for i in range(1, len(all_bits), max(1, int(sample_stride)))]
    if len(pairs) < 2:
        return MovingRegion((), (), n_cells, 0.0, False, "too few sampled pairs to profile")

    diffs = np.array([a ^ b for a, b in pairs])                 # (n_pairs, n_cells) bool
    changed_frac_per_pair = diffs.mean(axis=1)
    stable = changed_frac_per_pair <= frame_stable_max
    if stable.sum() < 2:
        # Every sampled pair changed a lot. That is a lecture in constant motion, and there is no
        # stable population against which a cell could stand out, so masking nothing is correct.
        return MovingRegion((), (), n_cells, 0.0, False,
                            "no stable frame pairs; nothing to compare a moving cell against")

    per_cell = diffs[stable].mean(axis=0)
    cells = np.flatnonzero(per_cell >= cell_change_min)
    frac = len(cells) / n_cells
    if len(cells) == 0:
        return MovingRegion((), (), n_cells, 0.0, False, "")
    if frac > max_frac_masked:
        return MovingRegion(tuple(int(c) for c in cells),
                            tuple(float(per_cell[c]) for c in cells),
                            n_cells, frac, True,
                            f"mask would cover {frac:.1%} of the frame, above the "
                            f"{max_frac_masked:.0%} ceiling; not applied")
    return MovingRegion(tuple(int(c) for c in cells),
                        tuple(float(per_cell[c]) for c in cells),
                        n_cells, frac, False, "")


def candidates(all_bits, threshold, mask=None):
    """Indices i where frame i differs enough from frame i-1 to be a candidate boundary.

    Returns a list of `(i, hamming_distance)`. Index 0 is never a candidate: a lecture's first frame
    starts the first window by construction, not by comparison.
    """
    out = []
    for i in range(1, len(all_bits)):
        d = hamming(all_bits[i - 1], all_bits[i], mask)
        if d > threshold:
            out.append((i, d))
    return out


def distance_series(all_bits, mask=None):
    """Every consecutive Hamming distance, for the calibration sweep and for the report.

    Kept separate from `candidates` so a sweep over thresholds pays the comparison cost once instead
    of once per threshold.
    """
    return [hamming(all_bits[i - 1], all_bits[i], mask) for i in range(1, len(all_bits))]
