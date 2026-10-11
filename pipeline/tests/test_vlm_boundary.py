"""Tests for pipeline/vlm_boundary.py (Phase 8, level 3).

These test the parsing, the caching and the cost guard with a **stubbed model**, not the model
itself. A unit test that loads 16 GB of weights is not a unit test, and model quality is measured on
real frames in task group 7, not asserted here.

    python -m pipeline.tests.test_vlm_boundary
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from pipeline import vlm_boundary as vb   # noqa: E402


def test_parsing_accepts_the_three_words_in_the_shapes_a_model_actually_emits():
    cases = [
        ("SAME\nonly the cursor moved", vb.SAME_SLIDE, "only the cursor moved"),
        ("DIFFERENT\nthe board was wiped", vb.NEW_SLIDE, "the board was wiped"),
        ("UNSURE\ntoo blurred to tell", vb.UNCERTAIN, "too blurred to tell"),
        ("same\nlowercase is fine", vb.SAME_SLIDE, "lowercase is fine"),
        ("**DIFFERENT**\nmarkdown bold", vb.NEW_SLIDE, "markdown bold"),
        ("SAME, one more line added", vb.SAME_SLIDE, ""),
        ("SAME", vb.SAME_SLIDE, ""),
    ]
    for raw, want_v, want_r in cases:
        v, r = vb.parse_response(raw)
        assert v == want_v, (raw, v)
        assert r == want_r, (raw, r)


def test_a_rambling_answer_is_uncertain_not_a_guess():
    """A model that will not answer the question must not be read as having answered it. The
    uncertain rate is a reported figure precisely so this stays visible."""
    v, r = vb.parse_response("Well, it depends on what you mean by a slide...")
    assert v == vb.UNCERTAIN
    assert r.startswith("Well, it depends")
    assert vb.parse_response("")[0] == vb.UNCERTAIN
    assert vb.parse_response(None)[0] == vb.UNCERTAIN


def test_uncertain_becomes_a_new_slide_by_decision():
    j = vb.Judgement(vb.UNCERTAIN, "", False, 0.0)
    assert vb.is_boundary(j) is True
    assert vb.is_boundary(j, uncertain_means=vb.SAME_SLIDE) is False
    assert vb.is_boundary(vb.Judgement(vb.SAME_SLIDE, "", False, 0.0)) is False
    assert vb.is_boundary(vb.Judgement(vb.NEW_SLIDE, "", False, 0.0)) is True


def test_the_cache_prevents_a_second_call_and_survives_a_restart():
    calls = []

    def stub(a, b, prompt):
        calls.append((a, b))
        return "DIFFERENT\nstub"

    with tempfile.TemporaryDirectory() as d:
        cp = os.path.join(d, "cache.json")
        adj = vb.Adjudicator("stub-model", cache_path=cp, generate=stub)
        first = adj.judge("/f/000001.jpg", "/f/000002.jpg")
        second = adj.judge("/f/000001.jpg", "/f/000002.jpg")
        assert first.cached is False and second.cached is True
        assert len(calls) == 1
        adj.cache.save()

        reloaded = vb.Adjudicator("stub-model", cache_path=cp, generate=stub)
        third = reloaded.judge("/f/000001.jpg", "/f/000002.jpg")
        assert third.cached is True and third.verdict == vb.NEW_SLIDE
        assert len(calls) == 1


def test_the_cache_key_changes_with_the_prompt_and_with_the_model():
    a, b = "/f/000001.jpg", "/f/000002.jpg"
    base = vb.cache_key(a, b, "p", "m")
    assert vb.cache_key(a, b, "p2", "m") != base      # a different question is a different verdict
    assert vb.cache_key(a, b, "p", "m2") != base
    assert vb.cache_key(b, a, "p", "m") != base       # order matters: which frame came first
    assert vb.cache_key(a, b, "p", "m") == base


def test_the_cache_key_includes_the_recording_not_only_the_frame_number():
    """Every lecture has a 000001.jpg. Keying on the basename alone would serve one lecture's
    verdict for another's frames, which is a silent correctness failure, not a performance one."""
    k1 = vb.cache_key("/r/MLS-C00E5/01_frames/000001.jpg", "/r/MLS-C00E5/01_frames/000002.jpg")
    k2 = vb.cache_key("/r/MLS-A74A9/01_frames/000001.jpg", "/r/MLS-A74A9/01_frames/000002.jpg")
    assert k1 != k2


def test_a_corrupt_cache_costs_gpu_time_not_correctness():
    with tempfile.TemporaryDirectory() as d:
        cp = os.path.join(d, "cache.json")
        with open(cp, "w") as f:
            f.write("{not json")
        adj = vb.Adjudicator("m", cache_path=cp, generate=lambda a, b, p: "SAME\nok")
        assert adj.judge("/f/1.jpg", "/f/2.jpg").verdict == vb.SAME_SLIDE


def test_the_cost_guard_refuses_instead_of_spending():
    adj = vb.Adjudicator("m", generate=lambda a, b, p: "SAME\nok")
    pairs = [(f"/f/{i}.jpg", f"/f/{i+1}.jpg") for i in range(10)]
    try:
        adj.judge_many(pairs, max_pairs=5)
    except vb.TooManySurvivors as e:
        assert "10 pairs" in str(e)
    else:
        raise AssertionError("expected TooManySurvivors")
    assert len(adj.judge_many(pairs, max_pairs=50)) == 10


def test_the_prompt_asks_for_exactly_what_the_parser_accepts():
    """A prompt and a parser that disagree produce a corpus of `uncertain`, which would look like a
    weak model rather than a broken contract."""
    for word in ("SAME", "DIFFERENT", "UNSURE"):
        assert word in vb.PROMPT
    assert set(vb._WORD_TO_VERDICT) == {"SAME", "DIFFERENT", "UNSURE"}
    assert set(vb._WORD_TO_VERDICT.values()) == set(vb.VERDICTS)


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
