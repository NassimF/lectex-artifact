"""Tests for pipeline/windows.py (Phase 8, the window builder).

    python -m pipeline.tests.test_windows
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from pipeline import windows as W, vlm_boundary as vb   # noqa: E402

CFG = {"hash_threshold": 8,
       "text": {"containment_threshold": 0.95, "similarity_low": 0.30, "similarity_high": 0.90},
       "eligibility": {"min_blocks": 1, "min_frac_of_median": 0.15},
       "level3": {"uncertain_means": "new_slide", "max_survivors_per_lecture": 600}}


def _frames(texts_per_frame):
    """Build a frames list like frames_ocr.jsonl, one entry per second from t=0."""
    out = []
    for i, texts in enumerate(texts_per_frame):
        out.append({"file": f"{i + 1:06d}.jpg", "t": float(i),
                    "path": f"/r/REC/01_frames/{i + 1:06d}.jpg",
                    "blocks": [{"text": t, "bbox": [10, 10 + 20 * k, 100, 28 + 20 * k]}
                               for k, t in enumerate(texts)]})
    return out


def _bits(groups):
    """One hash per frame; frames in the same group get the same bits."""
    out = []
    for g in groups:
        b = np.zeros(256, dtype=bool)
        b[: (g + 1) * 20] = True
        out.append(b)
    return out


def test_the_id_scheme_matches_m3av_exactly():
    assert W.window_name("MLS-A74A9", 391.45) == "MLS-A74A9-0391450"
    assert W.window_name("MLS-C00E5", 36.0) == "MLS-C00E5-0036000"
    assert W.window_name("MLS-03E08", 391.4499999) == "MLS-03E08-0391450"   # round, not truncate


def test_windows_tile_the_lecture_with_no_gaps_or_overlaps():
    frames = _frames([["a"]] * 5 + [["b"]] * 5)
    cands, elig, _, _ = W.decide(frames, _bits([0] * 5 + [1] * 5), CFG)
    wins = W.build("REC", frames, cands, elig, audio_duration_s=12.0)
    assert len(wins) == 2, wins
    assert wins[0]["start"] == 0.0 and wins[0]["end"] == 5.0
    assert wins[1]["start"] == 5.0 and wins[1]["end"] == 12.0
    assert W.check_invariants("REC", wins, frames, 12.0) == []


def test_a_progressive_build_does_not_start_a_new_window():
    """The pixels change every frame, so level 1 proposes a boundary every time; level 2 must
    merge them all back, because each frame contains the one before it."""
    frames = _frames([["line 1"], ["line 1", "line 2"], ["line 1", "line 2", "line 3"]])
    cands, elig, _, _ = W.decide(frames, _bits([0, 1, 2]), CFG)
    assert len(cands) == 2                      # level 1 did propose both
    assert all(not c.boundary for c in cands)   # and level 2 removed both
    wins = W.build("REC", frames, cands, elig, audio_duration_s=4.0)
    assert len(wins) == 1
    assert wins[0]["n_blocks"] == 3             # text from the LAST frame, the fullest build


def test_a_junk_frame_cannot_start_a_window_but_keeps_its_seconds():
    """The lecturer steps in front of the projector for one second. Without the guard this emits
    two boundaries and splits one slide into three."""
    frames = _frames([["a"] * 10, ["a"] * 10, [], ["a"] * 10, ["a"] * 10])
    cands, elig, _, _ = W.decide(frames, _bits([0, 0, 1, 0, 0]), CFG)
    assert elig == [True, True, False, True, True]
    assert any(c.decided_by == "ineligible" for c in cands)
    wins = W.build("REC", frames, cands, elig, audio_duration_s=6.0)
    assert len(wins) == 1, wins
    assert wins[0]["start"] == 0.0 and wins[0]["end"] == 6.0
    assert wins[0]["n_frames"] == 5               # the junk frame's seconds are still in there
    assert wins[0]["n_eligible_frames"] == 4


def test_the_window_text_never_comes_from_an_ineligible_frame():
    """The second, separate use of the same flag: kept for timing, dropped for text."""
    frames = _frames([["real text"] * 10, []])
    cands, elig, _, _ = W.decide(frames, _bits([0, 1]), CFG)
    wins = W.build("REC", frames, cands, elig, audio_duration_s=3.0)
    assert wins[0]["text_frame"] == "000001.jpg"
    assert "real text" in wins[0]["ocr_text"]


def test_level_three_is_consulted_only_for_undecided_candidates():
    asked = []

    def stub(a, b, prompt):
        asked.append((a, b))
        return "SAME\nsame board, more writing"

    frames = _frames([
        ["a methoh is o msstlen", "made of mooles", "cnneted by"],
        ["a method is a system", "made of mooles", "cnneted by edges"],
        ["completely", "different", "slide"],
    ])
    adj = vb.Adjudicator("stub", generate=stub)
    # similarity_low lowered so the garbled pair lands inside the band. The real values are
    # calibrated in task group 6; a unit test must not enshrine an invented one.
    cfg = dict(CFG, text=dict(CFG["text"], similarity_low=0.10))
    cands, elig, _, _ = W.decide(frames, _bits([0, 1, 2]), cfg, adjudicator=adj)
    assert len(asked) == 1, asked              # only the ambiguous pair reached the model
    assert cands[0].decided_by == W.BY_LEVEL3 and cands[0].boundary is False
    assert cands[1].decided_by == W.BY_LEVEL2 and cands[1].boundary is True


def test_without_an_adjudicator_an_undecided_candidate_becomes_a_boundary():
    """Over-segmentation is the chosen failure direction, so the no-model path must fail that way
    too rather than silently merging."""
    frames = _frames([
        ["a methoh is o msstlen", "made of mooles", "cnneted by"],
        ["a method is a system", "made of mooles", "cnneted by edges"],
    ])
    cfg = dict(CFG, text=dict(CFG["text"], similarity_low=0.10))
    cands, _, _, _ = W.decide(frames, _bits([0, 1]), cfg, adjudicator=None)
    assert cands[0].boundary is True


def test_the_invariants_catch_a_gap_an_overlap_and_a_wrong_id():
    frames = _frames([["a"]] * 3
                     )
    good = [{"name": W.window_name("REC", 2.0), "start": 0.0, "end": 2.0},
            {"name": W.window_name("REC", 5.0), "start": 2.0, "end": 5.0}]
    assert W.check_invariants("REC", good, frames, 5.0) == []

    gap = [dict(good[0]), dict(good[1])]
    gap[1]["start"] = 2.5
    assert any(v.startswith("W2") for v in W.check_invariants("REC", gap, frames, 5.0))

    overlap = [dict(good[0]), dict(good[1])]
    overlap[1]["start"] = 1.5
    assert any(v.startswith("W3") for v in W.check_invariants("REC", overlap, frames, 5.0))

    wrong_id = [dict(good[0]), dict(good[1])]
    wrong_id[1]["name"] = "REC-9999999"
    assert any(v.startswith("W7") for v in W.check_invariants("REC", wrong_id, frames, 5.0))

    short = [dict(good[0]), dict(good[1])]
    short[1]["end"] = 4.0
    short[1]["name"] = W.window_name("REC", 4.0)
    assert any(v.startswith("W5") for v in W.check_invariants("REC", short, frames, 5.0))


def test_reading_order_sorts_rows_then_columns():
    """PaddleOCR returns blocks unordered and ocr_text concatenates them, so a wrong order
    scrambles the slide. `dy` sits above `dx` with `= f(y),` to the right of both."""
    blocks = [{"text": "dx", "bbox": [258, 278, 297, 309]},
              {"text": "= f(y),", "bbox": [298, 259, 387, 297]},
              {"text": "dy", "bbox": [259, 245, 296, 277]}]
    assert W.reading_order_text(blocks) == "dy = f(y), dx"
    assert W.reading_order_text([]) == ""


def test_the_degeneracy_guard_refuses_a_collapse_and_flags_an_outlier():
    g = {"min_slides_per_minute": 0.1, "max_slides_per_minute": 2.0,
         "refuse_below_slides": 3, "refuse_below_slides_min_duration_s": 1200}
    status, reason, spm = W.degeneracy([{}, {}], 3600, g)
    assert status == "refused" and "collapse" in reason

    status, _, spm = W.degeneracy([{}] * 30, 3600, g)
    assert status == "ok" and abs(spm - 0.5) < 1e-9

    status, reason, _ = W.degeneracy([{}] * 4, 3600, g)
    assert status == "flagged" and "below" in reason

    status, reason, _ = W.degeneracy([{}] * 200, 3600, g)
    assert status == "flagged" and "above" in reason

    # a short lecture with two windows is not a collapse, it is a short lecture
    assert W.degeneracy([{}, {}], 240, g)[0] != "refused"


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
