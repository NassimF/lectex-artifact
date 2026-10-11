"""Tests for pipeline/segmenter.py, which cuts a word stream into utterances.

Runs under pytest if it is installed and ALSO as a plain script:

    python -m pipeline.tests.test_segmenter

The second form exists because the proxy in this environment blocks installing pytest, and a test
that cannot be run is not a test. Same convention as pipeline/tests/test_chunker.py.

Each test below pins one rule or one edge case from
`specs/2026-10-05-utterance-segmentation/requirements.md`. Where a test exists because a specific bug
was made, the comment says so, because a test whose purpose is forgotten gets deleted by the next
person who finds it inconvenient.
"""
import random

from pipeline import segmenter

CFG = {"cap_s": 12.0, "sentence_enders": ".?!", "strip_trailing": "\"')]»”’",
       "abbreviations": ["al.", "etc.", "i.e.", "e.g.", "fig.", "thm.", "mr."]}


def words(spec, chunk=0):
    """Build a word list from (text, t0, t1) triples. Deliberately explicit, not generated."""
    return [{"w": w, "t0": float(a), "t1": float(b), "chunk": chunk, "conf": None}
            for w, a, b in spec]


def steady(texts, start=0.0, dur=0.3, gap=0.1, chunk=0):
    """Evenly spaced words: `dur` long, `gap` apart. A baseline with no interesting silences."""
    out, t = [], start
    for w in texts:
        out.append({"w": w, "t0": round(t, 3), "t1": round(t + dur, 3), "chunk": chunk,
                    "conf": None})
        t += dur + gap
    return out


# --------------------------------------------------------------------------- rule 1: sentence break

def test_sentence_break_closes_an_utterance():
    ws = words([("Hello", 0.0, 0.4), ("there.", 0.5, 1.0), ("Next", 1.5, 1.9), ("one.", 2.0, 2.4)])
    us = segmenter.plan_utterances(ws, CFG)
    assert len(us) == 2, [u.text for u in us]
    assert us[0].text == "Hello there." and us[0].cut == "sentence"
    # Both units close on a sentence break, so `end` never fires here. `cut == "end"` happens only
    # when the transcript's final word does NOT end a sentence, which is 2 of our 11 lectures.
    assert us[1].text == "Next one." and us[1].cut == "sentence"


def test_a_quoted_sentence_end_still_counts():
    """`strip_trailing` exists for exactly this. Without it the cap would do the work instead."""
    for last in ('beta."', "beta.'", "beta.)", "beta.]", "beta.”"):
        ws = words([("Call", 0.0, 0.4), ("it", 0.5, 0.7), (last, 0.8, 1.2),
                    ("Then", 1.5, 1.9), ("stop.", 2.0, 2.4)])
        us = segmenter.plan_utterances(ws, CFG)
        assert len(us) == 2, f"{last!r} did not close an utterance: {[u.text for u in us]}"


def test_question_and_exclamation_also_close():
    ws = words([("Why?", 0.0, 0.4), ("Stop!", 1.0, 1.4), ("Done.", 2.0, 2.4)])
    us = segmenter.plan_utterances(ws, CFG)
    assert [u.text for u in us] == ["Why?", "Stop!", "Done."]


def test_a_decimal_point_mid_word_does_not_close():
    """`3.5` must not end a sentence. Only a word whose LAST character is an ender does."""
    ws = words([("about", 0.0, 0.4), ("3.5", 0.5, 0.9), ("metres", 1.0, 1.4)])
    us = segmenter.plan_utterances(ws, CFG)
    assert len(us) == 1 and us[0].cut == "end"


def test_an_abbreviation_does_not_close_an_utterance():
    """Measured defect from the first run: 8 utterances closed on an abbreviation, ~5 wrongly.

    Case-insensitive, and matched against the whole word rather than a suffix, so `al.` does not
    suppress a word like `principal.`
    """
    ws = words([("by", 0.0, 0.3), ("Kunz", 0.4, 0.8), ("et", 0.9, 1.0), ("al.", 1.1, 1.4),
                ("investigated", 1.5, 2.1), ("this.", 2.2, 2.6)])
    us = segmenter.plan_utterances(ws, CFG)
    assert len(us) == 1, [u.text for u in us]
    for abbr in ("Etc.", "I.e.", "FIG."):
        ws = words([("x", 0.0, 0.3), (abbr, 0.4, 0.8), ("more", 0.9, 1.2), ("here.", 1.3, 1.6)])
        assert len(segmenter.plan_utterances(ws, CFG)) == 1, abbr


def test_a_word_merely_ending_in_an_abbreviation_still_closes():
    """`principal.` ends with `al.` but is not the abbreviation. Whole-word match, not a suffix."""
    ws = words([("the", 0.0, 0.3), ("principal.", 0.4, 1.0), ("Next", 1.2, 1.5), ("one.", 1.6, 2.0)])
    assert len(segmenter.plan_utterances(ws, CFG)) == 2


def test_a_single_letter_still_closes_a_sentence():
    """194 of 1,581 sentence cuts end on a single letter, and 0 of them are followed by a lowercase
    word, against a 0.4% baseline. They are variables ending a sentence, so they must keep cutting:
    suppressing them would destroy 194 correct boundaries to save 5 wrong ones."""
    for letter in ("t.", "n.", "P.", "V."):
        ws = words([("call", 0.0, 0.3), ("it", 0.4, 0.6), (letter, 0.7, 1.0),
                    ("Now", 1.4, 1.7), ("stop.", 1.8, 2.2)])
        assert len(segmenter.plan_utterances(ws, CFG)) == 2, letter


# ------------------------------------------------------------------------------------ rule 2: cap

def test_cap_cuts_at_the_largest_gap_not_at_the_cap_instant():
    """The point of the fallback. There is a 2 s silence early and tiny gaps elsewhere.

    Eighteen words at 0.5 s each would reach 9 s, so a 2 s silence after the third word pushes the
    span past the 12 s cap. The cut must land at that silence, not wherever the clock hit 12.
    """
    ws = words([("one", 0.0, 0.4), ("two", 0.5, 0.9), ("three", 1.0, 1.4)]
               + [(f"w{i}", 3.4 + i * 0.5, 3.8 + i * 0.5) for i in range(22)])
    us = segmenter.plan_utterances(ws, CFG)
    assert us[0].cut == "forced"
    assert us[0].text == "one two three", us[0].text
    assert abs(us[0].gap_s - 2.0) < 1e-6, us[0].gap_s


def test_the_cap_is_checked_before_the_sentence_break():
    """A word that both overruns the cap and ends a sentence must not produce an over-cap unit.

    Measured consequence of the other order, over the 11 Phase 14 transcripts: 62 over-cap units,
    the worst spanning 23.9 s. This test is the unit-level version of that finding.
    """
    ws = (words([("start", 0.0, 0.4)])
          + [{"w": f"w{i}", "t0": 2.4 + i * 0.5, "t1": 2.8 + i * 0.5, "chunk": 0, "conf": None}
             for i in range(21)])
    ws[-1]["w"] = "end."                      # the word that tips the span past the cap ends a sentence
    us = segmenter.plan_utterances(ws, CFG)
    for u in us:
        assert u.t1 - u.t0 <= CFG["cap_s"] + 1e-6 or u.w1 - u.w0 == 1, \
            f"utterance {u.i} spans {u.t1 - u.t0}"


def test_tie_breaking_takes_the_earliest_equal_gap():
    """Equal gaps must cut at the earliest, as the docstring promises.

    This test caught a real defect rather than confirming one. The three candidate gaps here are all
    1.0 s in the audio, but in floating point they are 0.9999999999999999, 0.9999999999999998 and
    1.0, so the last one won and the cut landed at the third position. The segmenter now rounds the
    gap to `GAP_PLACES` before comparing. Determinism was never at risk; the documented tie-break was.
    """
    ws = words([("a", 0.0, 0.4), ("b", 1.4, 1.8), ("c", 2.8, 3.2)]      # two 1.0 s gaps
               + [(f"w{i}", 4.2 + i * 0.4, 4.5 + i * 0.4) for i in range(24)])
    us = segmenter.plan_utterances(ws, CFG)
    assert us[0].text == "a", us[0].text          # the earlier of the two equal gaps


def test_a_single_word_longer_than_the_cap_becomes_its_own_utterance():
    """The carve-out. Measured: the longest real word spans 10.96 s, so at the paper's 10 s cap
    the "no utterance over the cap" invariant would be unsatisfiable rather than merely unmet."""
    ws = words([("before.", 0.0, 0.4), ("nets", 1.0, 14.0), ("after.", 14.5, 15.0)])
    us = segmenter.plan_utterances(ws, CFG)
    long = [u for u in us if u.text == "nets"]
    assert len(long) == 1, [u.text for u in us]
    assert long[0].w1 - long[0].w0 == 1 and long[0].cut == "forced"
    assert long[0].gap_s is None               # no split point existed, so no gap to report
    assert not segmenter.check_invariants(ws, us, CFG["cap_s"])   # V3 exempts exactly this


def test_a_remainder_over_the_cap_is_cut_again():
    """Two long words in a row. The first forced cut leaves a remainder that still overruns."""
    ws = words([("x", 0.0, 7.0), ("y", 7.5, 20.0), ("z", 20.5, 30.0), ("w.", 30.5, 31.0)])
    us = segmenter.plan_utterances(ws, CFG)
    assert not segmenter.check_invariants(ws, us, CFG["cap_s"])
    assert sum(u.w1 - u.w0 for u in us) == len(ws)      # terminated, and lost nothing


def test_the_tail_goes_through_the_cap_too():
    """A trailing run with no sentence break must not escape the bound.

    This is a regression test for a real mistake: a first version of the simulation flushed the tail
    without applying the cap and reported a 15.6 s unit against a 12 s cap.
    """
    ws = steady([f"w{i}" for i in range(60)], dur=0.3, gap=0.1)   # 0.4 s per word, no enders at all
    us = segmenter.plan_utterances(ws, CFG)
    assert us[-1].cut == "end"
    for u in us:
        assert u.t1 - u.t0 <= CFG["cap_s"] + 1e-6, f"tail unit spans {u.t1 - u.t0}"


# ----------------------------------------------------------------------------------- edge cases

def test_empty_input_returns_no_utterances():
    assert segmenter.plan_utterances([], CFG) == []
    assert segmenter.check_invariants([], [], CFG["cap_s"]) == []


def test_one_word_input():
    ws = words([("Hello.", 0.0, 0.5)])
    us = segmenter.plan_utterances(ws, CFG)
    assert len(us) == 1 and us[0].w0 == 0 and us[0].w1 == 1


def test_an_absorbed_gap_does_not_go_negative():
    """Parakeet's duration head can stretch a word's end time over the pause that follows it, so
    `t0[i] - t1[i-1]` is not guaranteed positive. A negative "gap" would break the argmax."""
    ws = words([("a", 0.0, 1.0), ("b", 0.9, 1.5), ("c", 1.4, 2.0)]      # each t0 before the prev t1
               + [(f"w{i}", 2.0 + i * 0.5, 2.4 + i * 0.5) for i in range(24)])
    us = segmenter.plan_utterances(ws, CFG)
    for u in us:
        assert u.gap_s is None or u.gap_s >= 0.0, u.gap_s
    assert not segmenter.check_invariants(ws, us, CFG["cap_s"])


def test_spans_seam_is_true_only_when_a_chunk_boundary_falls_inside():
    ws = (steady(["a", "b", "c"], start=0.0, chunk=0)
          + steady(["d", "e", "f."], start=2.0, chunk=1))
    us = segmenter.plan_utterances(ws, CFG)
    assert len(us) == 1 and us[0].spans_seam is True
    ws2 = steady(["a", "b", "c."], chunk=0)
    assert segmenter.plan_utterances(ws2, CFG)[0].spans_seam is False


def test_gap_s_is_set_for_every_forced_cut_except_the_carve_out():
    """`gap_s` tracks where the cut came from, not how many words the unit has.

    A forced cut can legitimately emit a SINGLE word and still report a gap, when the largest
    silence falls right after the first word. The only forced cut with no gap is the carve-out, where
    the buffer held one over-cap word and no split point existed. The validator conflated the two at
    first and failed on 8 of the 11 lectures, so this test pins the distinction.
    """
    ws = words([("a", 0.0, 0.4), ("b", 3.0, 3.4)]
               + [(f"w{i}", 4.0 + i * 0.5, 4.4 + i * 0.5) for i in range(24)]
               + [("tail.", 20.0, 20.4)])
    us = segmenter.plan_utterances(ws, CFG)
    single_with_gap = 0
    for u in us:
        carve_out = u.w1 - u.w0 == 1 and u.t1 - u.t0 > CFG["cap_s"] + 1e-6
        if u.cut == "forced" and not carve_out:
            assert u.gap_s is not None, f"forced utterance {u.i} has no gap"
            single_with_gap += (u.w1 - u.w0 == 1)
        else:
            assert u.gap_s is None, f"{u.cut} utterance {u.i} reports a gap"
    assert single_with_gap >= 1, "this input was built to contain a one-word forced cut with a gap"


# ------------------------------------------------------------------------- the global invariants

def _synthetic_stream(n=500, seed=1234):
    """A seeded word stream with sentence ends, long pauses and one over-cap word.

    Seeded so a failure is reproducible. This is the only generated input in the file; every other
    test uses hand-written times so that what it is testing is visible.
    """
    rng = random.Random(seed)
    out, t = [], 0.0
    for i in range(n):
        if rng.random() < 0.04:
            t += rng.uniform(1.0, 6.0)          # a real pause
        dur = 13.5 if i == n // 2 else rng.uniform(0.1, 0.6)    # one word past the cap
        text = f"w{i}" + ("." if rng.random() < 0.08 else "")
        out.append({"w": text, "t0": round(t, 3), "t1": round(t + dur, 3),
                    "chunk": 0 if i < n // 2 else 1, "conf": None})
        t += dur + rng.uniform(0.02, 0.25)
    return out


def test_partition_and_round_trip_on_a_synthetic_stream():
    ws = _synthetic_stream()
    us = segmenter.plan_utterances(ws, CFG)
    bad = segmenter.check_invariants(ws, us, CFG["cap_s"])
    assert not bad, bad
    # Spelled out again here rather than trusting check_invariants, since this is the claim that
    # matters most: no speech may vanish from the deliverable.
    assert us[0].w0 == 0 and us[-1].w1 == len(ws)
    assert all(b.w0 == a.w1 for a, b in zip(us, us[1:]))
    assert [tok for u in us for tok in u.text.split(" ")] == [w["w"] for w in ws]


def test_output_is_deterministic():
    ws = _synthetic_stream()
    a = [u.as_record() for u in segmenter.plan_utterances(ws, CFG)]
    b = [u.as_record() for u in segmenter.plan_utterances(ws, CFG)]
    assert a == b


def test_changing_the_cap_changes_the_output():
    """The companion to the determinism test: it must prove determinism, not a frozen result."""
    ws = _synthetic_stream()
    a = segmenter.plan_utterances(ws, CFG)
    b = segmenter.plan_utterances(ws, dict(CFG, cap_s=4.0))
    assert len(b) > len(a)


def test_check_invariants_catches_a_broken_partition():
    """A validator that never fails is not a validator. Drop one word and it must complain."""
    ws = _synthetic_stream(n=60)
    us = segmenter.plan_utterances(ws, CFG)
    broken = us[:-1]                            # lose the last utterance
    bad = segmenter.check_invariants(ws, broken, CFG["cap_s"])
    assert any(b.startswith("V1") for b in bad), bad
    assert any(b.startswith("V5") for b in bad), bad


def test_summarize_reports_the_expected_shape():
    ws = _synthetic_stream()
    us = segmenter.plan_utterances(ws, CFG)
    s = segmenter.summarize(us, CFG["cap_s"])
    assert s["n_utterances"] == len(us)
    assert sum(s["cuts"].values()) == len(us)
    assert s["cuts"]["end"] in (0, 1)          # 0 when the last word ends a sentence
    assert 0.0 <= s["forced_frac"] <= 1.0
    assert s["n_over_cap_single_word"] == 1                  # the one 13.5 s word
    assert s["forced_gap_s"]["median"] >= 0.0


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    passed = failed = 0
    for t in tests:
        try:
            t()
        except Exception as e:                       # noqa: BLE001 - a runner reports anything
            failed += 1
            print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
        else:
            passed += 1
            print(f"PASS {t.__name__}")
    print(f"\n{passed} passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
