"""The splice, and the guarantee the paper makes about it.

The model call is not tested here: it needs a 32B checkpoint and a GPU. What is tested is the
part that has to hold whatever the model answers, because the first task constraint rests on it.
"""
import pytest

from pipeline.fusion_stage import PAPER_CONFIG, splice, strip_delimiters

WORDS = "an approximation to the first derivative of y by this expression".split()


def test_the_speech_is_verbatim():
    """Constraint 1: no word may be paraphrased, reordered or removed."""
    out = splice(WORDS, [(7, r"y'(x)")])
    assert [w for w in out.split() if not w.startswith("$")] == WORDS


def test_the_index_is_a_count_of_words_through_the_quote():
    """`resolve_quote` returns the number of words up to AND INCLUDING the quoted span, so the
    formula is inserted at that index: 7 means seven words precede it. This is the same
    convention as the released labels, whose anchor spans are [start, end) with end exclusive."""
    out = splice(WORDS, [(7, "F")]).split()
    assert out[:7] == WORDS[:7] and out[7] == "$F$"
    assert out[5:8] == ["derivative", "of", "$F$"]


def test_two_formulas_do_not_disturb_each_other_s_indices():
    """Applied back to front, so an earlier index still means what it meant before."""
    out = splice(WORDS, [(2, "A"), (7, "B")]).split()
    assert out[2] == "$A$" and out[8] == "$B$"
    assert [w for w in out if not w.startswith("$")] == WORDS


def test_an_index_past_the_end_is_clamped_not_an_error():
    out = splice(WORDS, [(999, "Z")]).split()
    assert out[-1] == "$Z$" and len(out) == len(WORDS) + 1


def test_no_placements_leaves_the_transcript_untouched():
    assert splice(WORDS, []) == " ".join(WORDS)


def test_the_configuration_is_the_one_the_paper_reports():
    """Table 5's LecTeX row is `qwen32b_quote15`; the anti-echo variant is a different row."""
    from pipeline import eval_placement as P

    assert PAPER_CONFIG == "qwen32b_quote15"
    spec = P.CONFIGS[PAPER_CONFIG]
    assert spec["model"] == "Qwen/Qwen2.5-32B-Instruct"
    assert spec["protocol"] == "edit_script"
    assert spec["prompt_file"].endswith("prompt_b_edit_script_q15.txt")


def test_the_prompt_is_read_from_where_it_was_frozen():
    """Not retyped here: a copy could drift from the file the evaluation hashed."""
    from pipeline import eval_placement as P

    tpl, sha = P.frozen_prompt(PAPER_CONFIG)
    assert "{formulas}" in tpl and "{transcript}" in tpl and "INSERT" in tpl
    assert len(sha) == 12


def test_the_recognizer_s_own_delimiters_are_not_doubled():
    r"""PaddleOCR-VL returns `\[ ... \]`; the first real run produced `$\[y'(x)...\]$`,
    which renders nowhere and reads as punctuation to a screen reader."""
    assert strip_delimiters(r"\[y^{\prime}(x)=f(x,y(x))\]") == r"y^{\prime}(x)=f(x,y(x))"
    assert strip_delimiters(r"$x+1$") == "x+1"
    assert strip_delimiters("x+1") == "x+1"
    assert splice(["a", "b"], [(1, r"\[x\]")]).split()[1] == "$x$"


def test_two_formulas_at_one_index_keep_the_caller_s_order():
    """Ten windows of the release have two formulas sharing an anchor end. Inserting twice at one
    index reverses them unless the sort says otherwise, and the released order must be the order of
    the labels the formulas came from."""
    out = splice(WORDS, [(7, "A"), (7, "B")]).split()
    assert out[7:9] == ["$A$", "$B$"]
    out = splice(WORDS, [(7, "A"), (2, "C"), (7, "B")]).split()
    assert out[2] == "$C$" and out[8:10] == ["$A$", "$B$"]
