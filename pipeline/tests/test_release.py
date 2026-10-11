"""The promises the released dataset makes, on synthetic records.

The generator's own run asserts all of this over the real 113 records, so these tests exist for the
opposite reason: to prove the assertions FIRE. An invariant that is only ever checked against data
that satisfies it is indistinguishable from no check at all.
"""
import pytest

from pipeline import release as R


def record(**over):
    r = {"rec": "MLS-X", "window_id": "MLS-X-0001000", "split": "dev", "domain": "MLS",
         "start": 0.0, "end": 10.0, "label": "gold", "slide_ocr_text": "$x+1$",
         "formulas": [{"id": "MLS-X-0001000-f00", "latex": "x+1",
                       "source_engine": "m3av_slide_ocr_mathpix_human_checked",
                       "discussed": True, "match_type": "fully_spoken",
                       "anchor_start": 0, "anchor_end": 2, "insert_index": 2,
                       "utt": "MLS-X_0001"}],
         "spoken_text": "x plus one is small",
         "enriched_transcript": "x plus $x+1$ one is small",
         "n_words": 5, "n_utterances": 1, "n_formulas": 1, "n_placed": 1,
         "provenance": {}, "anchor_provenance": R.ANCHOR_PROVENANCE}
    r.update(over)
    return r


def test_a_valid_record_passes():
    R.validate([record()])


def test_a_changed_word_fails_the_verbatim_check():
    """The one claim a consumer cannot verify without obtaining M3AV."""
    with pytest.raises(AssertionError, match="verbatim"):
        R.validate([record(enriched_transcript="x plus $x+1$ one is tiny")])


def test_a_dropped_word_fails_the_verbatim_check():
    with pytest.raises(AssertionError, match="verbatim"):
        R.validate([record(enriched_transcript="x plus $x+1$ one small")])


def test_a_formula_counted_but_not_spliced_is_caught():
    """The speech is intact and a placement is claimed, so only the delimiter count can see it."""
    with pytest.raises(AssertionError, match="delimiters"):
        R.validate([record(enriched_transcript="x plus one is small", n_placed=1)])


def test_a_discussed_formula_without_a_position_is_caught():
    bad = record()
    bad["formulas"][0] = {**bad["formulas"][0], "insert_index": None}
    with pytest.raises(AssertionError):
        R.validate([bad])


def test_speech_only_removes_formulas_with_spaces_in_them():
    """LaTeX contains spaces, so the check cannot work by dropping `$`-prefixed tokens."""
    assert R._speech_only(r"a $\rho = \rho(x, t)$ b") == "a b"


def test_the_never_labelled_verdict_is_null_not_false():
    """`null` means no human read the row; `false` means a human said it is not discussed. One real
    window is in the first state: it holds formulas and no speech at all."""
    r = record(spoken_text="", enriched_transcript="", n_words=0, n_placed=0, n_utterances=0,
               anchor_provenance=None)
    r["formulas"] = [{"id": "MLS-X-0001000-f00", "latex": "x+1",
                      "source_engine": "m3av_slide_ocr_mathpix_human_checked",
                      "discussed": None, "match_type": None, "anchor_start": None,
                      "anchor_end": None, "insert_index": None, "utt": None}]
    R.validate([r])


def test_a_window_emitted_twice_is_caught():
    with pytest.raises(AssertionError, match="twice"):
        R.validate([record(), record()])


def test_the_transcript_is_rendered_from_the_records():
    """Not from the corpus a second time: the .txt and the .jsonl must not drift."""
    text = R.transcript_text("MLS-X", [record()])
    assert "x plus $x+1$ one is small" in text
    assert "MLS-X-0001000" in text and "0:00:00-0:00:10" in text


def test_a_window_with_no_speech_says_so():
    text = R.transcript_text("MLS-X", [record(spoken_text="", enriched_transcript="", n_words=0,
                                              n_placed=0, formulas=[])])
    assert "(no speech in this slide window)" in text
