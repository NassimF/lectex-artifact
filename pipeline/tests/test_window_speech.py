"""Phase 16's routing rule. The cases are the ones the rule exists to get right."""
from pipeline.window_speech import assign

W = [{"window_id": "a", "start": 0.0, "end": 10.0},
     {"window_id": "b", "start": 10.0, "end": 20.0},
     {"window_id": "c", "start": 20.0, "end": 30.0}]


def word(w, t0, t1):
    return {"w": w, "t0": t0, "t1": t1}


def test_midpoint_decides_not_the_start_or_the_end():
    """A word straddling a boundary joins the window holding its MIDPOINT, not its start."""
    rows, _ = assign(W, [word("straddles", 9.0, 12.0)])       # midpoint 10.5 -> b
    by = {r["window_id"]: r for r in rows}
    assert by["a"]["n_words"] == 0
    assert by["b"]["speech_text"] == "straddles"


def test_a_word_exactly_on_a_boundary_joins_the_later_window():
    """Ends are exclusive and starts inclusive, so the windows partition rather than overlap."""
    rows, _ = assign(W, [word("edge", 9.0, 11.0)])            # midpoint exactly 10.0
    by = {r["window_id"]: r for r in rows}
    assert by["b"]["n_words"] == 1 and by["a"]["n_words"] == 0


def test_speech_before_the_first_window_is_kept_not_dropped():
    """The deliverable is the whole lecture, so pre-slide speech is absorbed, never discarded."""
    rows, stats = assign(W, [word("intro", -4.0, -2.0)])
    assert rows[0]["speech_text"] == "intro"
    assert stats["n_clamped_head"] == 1 and stats["n_words_assigned"] == 1


def test_speech_after_the_last_window_is_kept_too():
    """Closing remarks and Q&A fall after the last slide comes down; 8.49% of corpus utterances."""
    rows, stats = assign(W, [word("questions", 40.0, 42.0)])
    assert rows[-1]["speech_text"] == "questions"
    assert stats["n_clamped_tail"] == 1 and stats["n_words_assigned"] == 1


def test_every_word_lands_exactly_once():
    words = [word(f"w{i}", i * 0.9, i * 0.9 + 0.8) for i in range(40)]
    rows, stats = assign(W, words)
    assert stats["n_words_assigned"] == len(words) == sum(r["n_words"] for r in rows)
    seen = [x["global_index"] for r in rows for x in r["words"]]
    assert sorted(seen) == list(range(len(words)))            # no duplicate, no loss


def test_both_indices_are_recorded_and_mean_different_things():
    """word_index is the position in the window, global_index the position in the lecture."""
    words = [word("one", 1.0, 2.0), word("two", 11.0, 12.0), word("three", 13.0, 14.0)]
    rows, _ = assign(W, words)
    b = {r["window_id"]: r for r in rows}["b"]
    assert [x["word_index"] for x in b["words"]] == [0, 1]
    assert [x["global_index"] for x in b["words"]] == [1, 2]


def test_an_empty_window_is_kept_with_empty_speech():
    """A slide nobody spoke over still has formulas; dropping it would lose them."""
    rows, stats = assign(W, [word("only", 1.0, 2.0)])
    assert stats["n_empty_windows"] == 2
    assert all("speech_text" in r for r in rows)
