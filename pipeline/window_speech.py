"""Phase 16: route each WORD to the slide window that contains its midpoint.

Words, not utterances, by the Phase 15 scope decision of 2026-10-05: words stay the atomic
record and `utterances.jsonl` is not read here. The paper states the same rule in Method §3.2 and
states why. Routing whole utterances is simpler and is what the source corpus does, but an
utterance straddling a slide change joins one window whole, so seconds of speech about the
previous slide land in the next one. That text is the input to the stage that decides which
formulas the speech discusses, so a formula can be spliced into a sentence that was about a
different slide, and no amount of model agreement detects it because every model sees the same
contaminated window. Routing each word by its own midpoint makes the error impossible to commit.

`fusion/window_map.py` is the corpus-side analogue and is deliberately NOT reused: it assigns
utterances, and it reads kaldi segments and the answer key's window list, neither of which exists
on a framework run.

NO WORD IS EVER DROPPED. The deliverable is the whole lecture's enriched transcript, so speech
may not vanish because no slide was on screen. `windows.check_invariants` already guarantees the
windows tile the lecture end to end, so a midpoint can only fall outside them before the first
window starts or after the last one ends; those words are clamped into the first and last window
respectively and counted in `n_clamped_head` / `n_clamped_tail`. The reference implementation in
the M3AV demo code drops a window when either its speech or its OCR is empty, which costs 63% of
the transcript on the worst recording; this stage keeps every window, empty OCR included.

INDICES ARE RECORDED TWICE, AND BOTH ARE NEEDED. Placement is a word index: `word_index` is the
position within the window, which is what the fusion stage selects and what the released labels
use, and `global_index` is the position in the lecture, which is what lets a window's placement be
read back against the full transcript.
"""
import json
import os

WINDOW_SPEECH = "window_speech.jsonl"


def _windows(results_dir):
    with open(os.path.join(results_dir, "03_slides", "slides.json")) as f:
        doc = json.load(f)
    rows = doc.get("windows") or doc.get("slides") or (doc if isinstance(doc, list) else [])
    out = [{"window_id": w.get("name") or w.get("window_id"),
            "start": float(w["start"]), "end": float(w["end"])} for w in rows]
    out.sort(key=lambda w: w["start"])
    if not out:
        raise SystemExit("slides.json holds no windows; run the slides stage first")
    for a, b in zip(out, out[1:]):
        if a["end"] > b["start"] + 1e-6:
            raise SystemExit(f"overlapping windows: {a['window_id']} and {b['window_id']}; "
                             "the midpoint rule needs a partition, not a cover")
    return out


def _words(results_dir):
    path = os.path.join(results_dir, "04_asr", "words.jsonl")
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def assign(windows, words):
    """Return (rows, stats). Pure, so the rule can be tested without a lecture on disk.

    `windows` is sorted and non-overlapping; `words` carry `w`, `t0`, `t1`.
    """
    buckets = {w["window_id"]: [] for w in windows}
    first, last = windows[0], windows[-1]
    head = tail = 0

    for gi, word in enumerate(words):
        mid = (float(word["t0"]) + float(word["t1"])) / 2.0
        if mid < first["start"]:
            target, head = first, head + 1
        elif mid >= last["end"]:
            target, tail = last, tail + 1
        else:
            target = None
            lo, hi = 0, len(windows) - 1          # the windows tile, so a binary search is exact
            while lo <= hi:
                m = (lo + hi) // 2
                if mid < windows[m]["start"]:
                    hi = m - 1
                elif mid >= windows[m]["end"]:
                    lo = m + 1
                else:
                    target = windows[m]
                    break
            if target is None:                    # a gap the invariant check should have caught
                target, tail = last, tail + 1
        buckets[target["window_id"]].append((gi, word))

    rows = []
    for w in windows:
        items = buckets[w["window_id"]]
        rows.append({
            "window_id": w["window_id"],
            "start": w["start"], "end": w["end"],
            "n_words": len(items),
            "global_index_first": items[0][0] if items else None,
            "speech_text": " ".join(x[1]["w"] for x in items),
            "words": [{"w": x[1]["w"], "t0": x[1]["t0"], "t1": x[1]["t1"],
                       "word_index": i, "global_index": x[0]}
                      for i, x in enumerate(items)],
        })

    stats = {"n_windows": len(rows), "n_words": len(words),
             "n_words_assigned": sum(r["n_words"] for r in rows),
             "n_empty_windows": sum(1 for r in rows if r["n_words"] == 0),
             "n_clamped_head": head, "n_clamped_tail": tail}
    return rows, stats


def build(results_dir, out_dir):
    """Read this run's windows and words, write one record per window, return the run stats."""
    windows, words = _windows(results_dir), _words(results_dir)
    rows, stats = assign(windows, words)
    if stats["n_words_assigned"] != stats["n_words"]:
        raise SystemExit(f"{stats['n_words'] - stats['n_words_assigned']} words lost in routing; "
                         "every word must land in exactly one window")
    with open(os.path.join(out_dir, WINDOW_SPEECH), "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return stats
