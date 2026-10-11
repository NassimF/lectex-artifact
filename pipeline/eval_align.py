"""Task group 2: line our ASR words up against M3AV's, so the answer key's indices can be read.

    python -m pipeline.eval_align

Spec: `specs/2026-10-07-fusion-isolating-eval/`, Key Decision 5.

THE PROBLEM THIS SOLVES. Every anchor in the answer key is an index into M3AV's word sequence:
`anchor_start: 73` means the 73rd word of that window's `ref_words`. Our ASR produces a *different*
word sequence for the same seconds, so position 73 in theirs is not position 73 in ours.

A SECONDS TOLERANCE CANNOT BRIDGE IT, AND THAT IS MEASURED, NOT ASSUMED. Across the 10 evaluation
lectures and 111 windows, the index drift between the two sequences has a median worst case of **7
words**, a p90 of **20** and a maximum of **58**, with **62.2% of windows exceeding 5 words**. Worse,
the drift is position-dependent *within* a window: `MLS-A74A9-0391450` runs from 0 at the start to
minus 11 by the end. So no per-window constant offset corrects it either.

WHAT WE DO INSTEAD. Align the two sequences with `rapidfuzz.distance.Levenshtein.opcodes` and read
the map straight off the `equal` blocks. This removes the speaking-rate assumption, keeps the unit
in words so the figure is comparable with the existing placement numbers, and **deletes** the
find-the-utterance-then-interpolate step rather than replacing it.

WHAT IT DOES NOT FIX, STATED SO IT IS NOT CLAIMED. Window *membership*. Whether an anchor's words
are in our slice at all depends on the slice, and our utterances run to a 12 s cap with a p90 of
10.64 s. A word M3AV placed in this window whose time puts it in the next is not recoverable by any
alignment, and those are counted rather than corrected.
"""
import argparse
import collections
import datetime
import json
import os
import re
import statistics
import sys

OUT_DIR = "results/eval/fusion_isolating"
ALIGNMENT = os.path.join(OUT_DIR, "alignment.json")

TEST = ("MLS-A74A9", "MLS-E7B23", "MLS-E9A6D", "MLS-ED58D")
_KEEP = re.compile(r"[^a-z0-9']+")


def norm_word(w):
    """Normalize for alignment only. The output never leaves this module.

    M3AV's transcript is lowercase spoken form with no punctuation; ours carries casing and commas.
    Comparing them raw would make every sentence-final word a mismatch and inflate the drift this
    module exists to measure.
    """
    return _KEEP.sub("", (w or "").lower())


def eval_window_ids():
    ids = set()
    base = "results/fusion/step_03b_llm_anchors/llama33_70b"
    for p in ("anchors_llm.json", "dev_rest/anchors_llm.json", "test/anchors_llm.json"):
        with open(os.path.join(base, p)) as f:
            ids |= set(json.load(f))
    return ids


def our_words(rec):
    """Our ASR words with their midpoints, once per recording."""
    out = []
    with open(f"pipeline/results/{rec}/04_asr/words.jsonl") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                out.append({"w": d["w"], "t": (d["t0"] + d["t1"]) / 2.0,
                            "t0": d["t0"], "t1": d["t1"]})
    return out


def align(ref_norm, ours_norm):
    """Map each reference index to the index of the matching word of ours, or None.

    Built only from `equal` blocks: a substitution is not a match, it is our ASR having written a
    different word, and pretending otherwise would place a formula against a word that is not there.
    """
    from rapidfuzz.distance import Levenshtein
    index_map = [None] * len(ref_norm)
    n_equal = 0
    for op in Levenshtein.opcodes(ref_norm, ours_norm):
        if op.tag != "equal":
            continue
        for k in range(op.src_end - op.src_start):
            index_map[op.src_start + k] = op.dest_start + k
            n_equal += 1
    return index_map, n_equal


def verify_anchor_reproduction(wmap):
    """E2. Every resolved anchor must still slice to its recorded snippet, `anchor_end` exclusive.

    Cheap, and it guards the one failure that is otherwise silent: if `gold_windows.json` or
    `data/kaldi` moves, the key's indices point at different words and every placement figure is
    wrong with no error anywhere. Verified at 382 of 382 on 2026-10-07.
    """
    base = "results/fusion/step_03b_llm_anchors/llama33_70b"
    ok = bad = 0
    for p in ("anchors_llm.json", "dev_rest/anchors_llm.json", "test/anchors_llm.json"):
        with open(os.path.join(base, p)) as f:
            for wid, rows in json.load(f).items():
                words = wmap[wid]["ref_words"]
                for r in rows:
                    if r.get("anchor_start") is None:
                        continue
                    got = " ".join(words[r["anchor_start"]:r["anchor_end"]])
                    if got.strip() == (r.get("matched_snippet_gt") or "").strip():
                        ok += 1
                    else:
                        bad += 1
    return ok, bad


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m pipeline.eval_align", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.parse_args(argv)

    sys.path.insert(0, os.path.abspath("fusion"))
    import yaml
    from window_map import build_window_map

    cfg = yaml.safe_load(open("fusion/config.yaml"))
    wmap = build_window_map(cfg)
    ids = eval_window_ids()

    ok, bad = verify_anchor_reproduction(wmap)
    print(f"E2 anchor reproduction: {ok} of {ok + bad} exact"
          + ("" if not bad else f"  **{bad} MISMATCH**"))
    if bad:
        raise SystemExit("the answer key no longer reproduces; refusing to align against it")

    cache, windows = {}, {}
    drifts, memberships = [], []
    for wid in sorted(ids):
        e = wmap[wid]
        rec = e["rec"]
        if rec not in cache:
            cache[rec] = our_words(rec)
        ours = [w for w in cache[rec] if e["start"] <= w["t"] < e["end"]]
        ref_norm = [norm_word(w) for w in e["ref_words"]]
        ours_norm = [norm_word(w["w"]) for w in ours]
        index_map, n_equal = align(ref_norm, ours_norm)

        aligned = [(i, j) for i, j in enumerate(index_map) if j is not None]
        d = [j - i for i, j in aligned]
        max_abs = max((abs(x) for x in d), default=0)
        windows[wid] = {
            "rec": rec, "split": "test" if rec in TEST else "dev",
            "start": e["start"], "end": e["end"],
            "n_ref_words": len(ref_norm), "n_our_words": len(ours_norm),
            "n_equal": n_equal,
            "coverage": round(n_equal / len(ref_norm), 4) if ref_norm else None,
            "max_abs_drift": max_abs,
            "end_drift": d[-1] if d else None,
            "index_map": index_map,
            "our_words": [w["w"] for w in ours],
            "our_word_times": [round(w["t"], 3) for w in ours],
        }
        drifts.append(max_abs)
        memberships.append(windows[wid]["coverage"] or 0.0)

    payload = {
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "n_windows": len(windows),
        "anchor_reproduction": {"ok": ok, "mismatched": bad},
        "drift": {"median_max_abs": statistics.median(drifts),
                  "p90_max_abs": sorted(drifts)[int(0.9 * len(drifts))],
                  "max": max(drifts),
                  "frac_over_5_words": round(sum(1 for x in drifts if x > 5) / len(drifts), 4)},
        "coverage": {"median": round(statistics.median(memberships), 4),
                     "min": round(min(memberships), 4),
                     "n_below_0_5": sum(1 for c in memberships if c < 0.5)},
        "windows": windows,
    }
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(ALIGNMENT, "w") as f:
        json.dump(payload, f, indent=1, ensure_ascii=False)

    dd = payload["drift"]
    print(f"\n{len(windows)} windows aligned")
    print(f"  index drift: median worst case {dd['median_max_abs']}, p90 {dd['p90_max_abs']}, "
          f"max {dd['max']}, {dd['frac_over_5_words']:.1%} of windows over 5 words")
    cc = payload["coverage"]
    print(f"  reference words matched in our transcript: median {cc['median']:.1%}, "
          f"worst {cc['min']:.1%}, {cc['n_below_0_5']} windows under 50%")
    by = collections.Counter(w["split"] for w in windows.values())
    print(f"  split: {dict(by)}")
    print(f"wrote {ALIGNMENT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
