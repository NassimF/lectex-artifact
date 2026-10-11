"""Tests for pipeline/framehash.py (Phase 8, level 1).

Runs under pytest or as a plain script, because the proxy intermittently blocks installing pytest
and a test that cannot be run is not a test:

    python -m pipeline.tests.test_framehash
"""
import os
import sys
import tempfile

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from pipeline import framehash as fh   # noqa: E402

GRID = 16


def _write(arr, d, name):
    p = os.path.join(d, name)
    Image.fromarray(arr.astype(np.uint8)).save(p, quality=95)
    return p


def _slide(seed=0, w=320, h=180):
    """A deterministic blocky image, structured rather than noise, so a dHash is meaningful."""
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 255, size=(9, 16))
    return np.kron(small, np.ones((h // 9, w // 16))).astype(np.uint8)


def test_identical_frames_have_distance_zero():
    with tempfile.TemporaryDirectory() as d:
        a = _write(_slide(1), d, "a.jpg")
        b = _write(_slide(1), d, "b.jpg")
        assert fh.hamming(fh.frame_bits(a, GRID), fh.frame_bits(b, GRID)) == 0


def test_brightness_shift_barely_moves_the_hash():
    """A dHash compares neighbours, so adding a constant must not change it. This is the property
    that makes the hash robust to a projector or exposure shift."""
    with tempfile.TemporaryDirectory() as d:
        base = _slide(2)
        a = _write(base, d, "a.jpg")
        b = _write(np.clip(base.astype(int) + 25, 0, 255), d, "b.jpg")
        dist = fh.hamming(fh.frame_bits(a, GRID), fh.frame_bits(b, GRID))
        assert dist <= 4, dist


def test_different_slides_are_far_apart():
    with tempfile.TemporaryDirectory() as d:
        a = _write(_slide(3), d, "a.jpg")
        b = _write(_slide(99), d, "b.jpg")
        assert fh.hamming(fh.frame_bits(a, GRID), fh.frame_bits(b, GRID)) > 30


def test_draft_decode_gives_the_same_hash_as_full_decode():
    """The 4x speedup must be free. If this ever fails, the divisor is too aggressive for the
    frame size and the measured 1.5 ms per frame was bought with accuracy."""
    with tempfile.TemporaryDirectory() as d:
        p = _write(_slide(4, w=1280, h=720), d, "a.jpg")
        full = fh.frame_bits(p, GRID, draft_divisor=1)
        draft = fh.frame_bits(p, GRID, draft_divisor=4)
        assert fh.hamming(full, draft) <= 6


def test_mask_removes_a_cell_from_the_comparison():
    a = np.zeros(GRID * GRID, dtype=bool)
    b = np.zeros(GRID * GRID, dtype=bool)
    b[5] = True
    b[7] = True
    assert fh.hamming(a, b) == 2
    mask = np.zeros(GRID * GRID, dtype=bool)
    mask[5] = True
    assert fh.hamming(a, b, mask) == 1
    assert fh.n_active_cells(GRID, mask) == GRID * GRID - 1


def test_detector_finds_a_moving_cell():
    """One cell flips on every frame while nothing else changes: the webcam-inset case."""
    n = 60
    frames = []
    for i in range(n):
        bits = np.zeros(GRID * GRID, dtype=bool)
        bits[200] = bool(i % 2)
        frames.append(bits)
    mr = fh.detect_moving_region(frames, grid=GRID, sample_stride=1)
    assert mr.cells == (200,), mr
    assert not mr.refused
    assert mr.mask()[200]


def test_detector_ignores_a_cell_that_changes_only_when_the_slide_does():
    """Content, not furniture: the cell changes, but only on pairs where the whole frame changed.
    Masking it would hide a real slide change."""
    frames = []
    state = np.zeros(GRID * GRID, dtype=bool)
    for i in range(60):
        if i % 20 == 0:                       # a slide change: a lot moves at once, cell 200 too
            state = state.copy()
            state[::3] = ~state[::3]
            state[200] = ~state[200]
        frames.append(state.copy())
    mr = fh.detect_moving_region(frames, grid=GRID, sample_stride=1)
    assert mr.cells == (), mr


def test_detector_refuses_an_oversized_mask_instead_of_applying_it():
    """Half the frame flips on every pair. The detector would mask 50% of the cells, which is more
    than it is allowed to hide, so it must report that and apply nothing."""
    half = int(0.5 * GRID * GRID)
    frames = []
    for i in range(40):
        bits = np.zeros(GRID * GRID, dtype=bool)
        bits[:half] = bool(i % 2)
        frames.append(bits)
    mr = fh.detect_moving_region(frames, grid=GRID, sample_stride=1,
                                 frame_stable_max=1.0, max_frac_masked=0.25)
    assert mr.refused, mr
    assert mr.mask() is None          # refused means NOT applied
    assert "ceiling" in mr.reason


def test_detector_is_empty_on_too_few_frames():
    assert fh.detect_moving_region([], grid=GRID).cells == ()
    assert fh.detect_moving_region([np.zeros(256, dtype=bool)], grid=GRID).cells == ()


def test_candidates_skips_index_zero_and_respects_the_threshold():
    a = np.zeros(GRID * GRID, dtype=bool)
    b = a.copy(); b[:10] = True
    c = b.copy()
    got = fh.candidates([a, b, c], threshold=5)
    assert got == [(1, 10)], got
    assert fh.candidates([a, b, c], threshold=10) == []
    assert fh.distance_series([a, b, c]) == [10, 0]


def _run():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    bad = 0
    for fn in fns:
        try:
            fn()
            print(f"  ok   {fn.__name__}")
        except Exception as e:                      # noqa: BLE001 - a test runner reports, not raises
            bad += 1
            print(f"  FAIL {fn.__name__}: {type(e).__name__}: {e}")
    print(f"{len(fns) - bad} passed, {bad} failed")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(_run())
