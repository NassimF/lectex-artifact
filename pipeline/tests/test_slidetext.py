"""Tests for pipeline/slidetext.py (Phase 8, level 2).

    python -m pipeline.tests.test_slidetext
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from pipeline import slidetext as st   # noqa: E402

TH = dict(containment_threshold=0.95, similarity_low=0.30, similarity_high=0.90)


def _f(*texts):
    return [{"text": t} for t in texts]


def test_normalization_strips_what_ocr_flips():
    assert st.norm_block("= f(y),") == "fy"
    assert st.norm_block("  Hello,  World! ") == "helloworld"
    assert st.norm_block("---") == ""
    assert st.norm_block("50%") == "50%"
    assert st.norm_block(None) == ""


def test_block_order_jitter_compares_equal():
    """Frames 286 to 288 of MLS-A74A9 carry the identical 20 blocks; PaddleOCR may return them in a
    different order. That must not look like a slide change."""
    a = _f("dy", "= f(y),", "dx")
    b = _f("dx", "dy", "= f(y),")
    v = st.compare(a, b, **TH)
    assert v.verdict == st.SAME
    assert v.no_text_change
    assert v.jaccard == 1.0


def test_duplicate_blocks_are_counted_not_collapsed():
    """`dy` appears twice in dy/dx = f(y), dy/dx = f(x,y). Losing one is a real change."""
    a = _f("dy", "dy", "dx", "dx")
    b = _f("dy", "dx", "dx")
    assert st.jaccard(st.block_multiset(a), st.block_multiset(b)) < 1.0
    assert st.containment(st.block_multiset(a), st.block_multiset(b)) < 1.0


def test_progressive_build_is_the_same_slide():
    a = _f("theorem", "let x be", "suppose")
    b = _f("theorem", "let x be", "suppose", "then y follows", "qed")
    v = st.compare(a, b, **TH)
    assert v.containment == 1.0
    assert v.verdict == st.SAME, v


def test_a_complete_change_is_a_new_slide():
    v = st.compare(_f("theorem", "let x be"), _f("definition", "a group is"), **TH)
    assert v.verdict == st.DIFFERENT, v
    assert v.containment == 0.0


def test_furniture_raises_the_similarity_floor_and_this_is_measured_not_assumed():
    """Furniture removal is parked, so a logo and a footer sit on both slides. A set comparison
    stops them from making two different slides look IDENTICAL, which a concatenated-string ratio
    would not, but it cannot stop them raising the similarity floor.

    Here three of five blocks are furniture, so two completely different slides still share 43% of
    their text and containment is 0.6. That is the real cost of the parking, and it is why the
    thresholds are calibrated on data in task group 6 rather than guessed: the similarity floor is
    a property of each lecture's furniture load, not a universal constant."""
    furniture = ["university of somewhere", "insert draw view help", "lecture 4"]
    a = _f(*furniture, "theorem one", "let x be a set")
    b = _f(*furniture, "definition two", "a group is a set")
    v = st.compare(a, b, **TH)
    assert not v.no_text_change                 # they are not identical, which is the thing that matters
    assert v.containment < 1.0
    assert v.jaccard < 0.5
    clean = st.compare(_f("theorem one", "let x be a set"),
                       _f("definition two", "a group is a set"), **TH)
    assert clean.jaccard < v.jaccard            # furniture inflates similarity, measurably


def test_the_undecided_band_routes_to_level_three():
    """Two garbles of the same handwritten board share some text and not much. Level 2 must not
    guess; this is the population level 3 exists for.

    The thresholds here are chosen to put this pair inside the band, because the real values are
    calibrated in task group 6 and a unit test must not enshrine an invented one. What is being
    tested is the banding logic: below `similarity_low` is different, inside the band is undecided,
    above `similarity_high` is the same."""
    a = _f("a methoh is o msstlen", "made of mooles", "cnneted by")
    b = _f("a method is a system", "made of mooles", "cnneted by edges")
    band = dict(containment_threshold=0.95, similarity_low=0.10, similarity_high=0.90)
    assert st.compare(a, b, **band).verdict == st.UNDECIDED
    strict = dict(containment_threshold=0.95, similarity_low=0.30, similarity_high=0.90)
    assert st.compare(a, b, **strict).verdict == st.DIFFERENT
    loose = dict(containment_threshold=0.95, similarity_low=0.10, similarity_high=0.15)
    assert st.compare(a, b, **loose).verdict == st.SAME


def test_erasing_a_line_is_still_the_same_slide():
    """Containment fails here, since a block was lost rather than added, but the frames are still
    nearly identical. similarity_high is what catches it."""
    a = _f(*[f"line {i}" for i in range(20)])
    b = _f(*[f"line {i}" for i in range(19)])
    v = st.compare(a, b, **TH)
    assert v.containment < 1.0
    assert v.verdict == st.SAME, v


def test_two_empty_frames_are_the_same_blank_screen():
    v = st.compare([], [], **TH)
    assert v.verdict == st.SAME
    assert v.jaccard == 1.0


def test_a_slide_appearing_after_a_blank_frame_is_a_change():
    """Found by writing this test: `containment` is 1.0 by definition when the earlier frame had no
    text, because nothing was on screen and so nothing was lost. Letting that alone vote SAME merged
    away every slide that appears after a blank frame, which is a real change and the most common
    one at a lecture's start. The containment rule now fires only when there was something to
    contain."""
    v = st.compare([], _f("theorem", "let x be"), **TH)
    assert v.containment == 1.0
    assert v.jaccard == 0.0
    assert v.verdict == st.DIFFERENT, v
    # and the reverse, a slide being wiped to a blank screen, is also a change
    assert st.compare(_f("theorem", "let x be"), [], **TH).verdict == st.DIFFERENT


def test_eligibility_floor_is_relative_to_the_lecture():
    frames = [{"blocks": [{"text": "x"}] * n} for n in (20, 22, 21, 0, 1, 19)]
    ok, info = st.eligibility(frames, min_blocks=1, min_frac_of_median=0.15)
    assert info["median_blocks"] == 20
    assert info["floor"] == 3
    assert ok == [True, True, True, False, False, True], ok


def test_eligibility_survives_a_lecture_with_no_text_at_all():
    ok, info = st.eligibility([{"blocks": []} for _ in range(5)])
    assert info["median_blocks"] == 0
    assert ok == [False] * 5


def _run():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    bad = 0
    for fn in fns:
        try:
            fn()
            print(f"  ok   {fn.__name__}")
        except Exception as e:                      # noqa: BLE001
            bad += 1
            print(f"  FAIL {fn.__name__}: {type(e).__name__}: {e}")
    print(f"{len(fns) - bad} passed, {bad} failed")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(_run())
