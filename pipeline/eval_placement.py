"""Task group 3: does our fusion put our own extracted formulas where the ground truth says they go?

    # the selector, on the GPU, about 10 min including the model load
    CUDA_VISIBLE_DEVICES=0,1 /root/miniconda3/envs/ocr-mineru-gpu/bin/python \
        -m pipeline.eval_placement --stage select --config qwen32b
    # placement and scoring, CPU, seconds
    python -m pipeline.eval_placement --stage score --config qwen32b
    python -m pipeline.eval_placement --stage score --config all_matched

Spec: `specs/2026-10-07-fusion-isolating-eval/`, task group 3.

**Goal.** Read the merged match set, our formula candidates, our ASR words and the reference-to-ours
index map; run the `select_locate` protocol over the 93 evaluation windows; and write, for every
ground-truth formula we both found and have an answer for, how far our placement landed from its
anchor, in words.

THE PROTOCOL, AND WHAT EACH HALF IS. Settled by the author on 2026-10-08: **the model selects, a script
places.** The model sees our transcript and a numbered list of our candidates and answers
`DISCUSSED: 1 3 7`; it never says where. For each selected candidate the script verbalizes our LaTeX
with `fusion/verbalize.py` and finds the best fuzzy position of that spoken form in our transcript.
So the model contributes a subset and nothing else, and every position in the output is a rapidfuzz
decision over a deterministic string.

THREE CONFIGURATIONS. The second two are not baselines but a decomposition of the first.
  `qwen32b`         Qwen2.5-32B-Instruct selects. The configuration under test.
  `all_matched`     no model: every candidate that matched a ground-truth formula is placed.
                    Removes selection, so the gap to `qwen32b` is what selection contributes.
  `placer_control`  no model, no OCR, no ASR: M3AV's own formula verbalized and searched in M3AV's
                    own reference words, scored against the same human key and the same tolerance.
                    Removes everything our framework supplies, so what is left is the placement
                    MECHANISM's own accuracy.

WHY THE CONTROL IS NOT OPTIONAL. The project's existing placement figures (77.2% for `p0_rule`,
83.5% on test) are scored against `step_03_anchors/anchors.json`, a key that `verbalize()` plus
rapidfuzz built, so there the placer is graded against its own search. That is the circularity
`specs/evaluation.md` §3.1.1 exists to warn about, and it means those numbers cannot be used to
judge a figure measured against the human post-edited key. `placer_control` supplies the comparison
they cannot: **42.8% at a 15-word tolerance**, measured 2026-10-08. Read every number below against
that, not against 77%.

THE CROP-GRANULARITY CEILING, WHICH MUST BE READ BESIDE EVERY FIGURE HERE. Our candidates are slide
*regions*, not formulas: on a handwritten board one crop routinely holds several ground-truth
formulas, and a placed crop occupies one position. 40 of the 257 scoreable formulas share a crop
with another (37 pairs, 2 triples, 1 group of four), so a perfect placer could satisfy at most
**228 of 257, 88.7%** at a 15-word tolerance. That is a property of our crop granularity and not of
fusion, and it is recomputed here rather than quoted, so it can never drift from the data.

WHY THE TOLERANCE IS NOT CHOSEN HERE. `fusion/config.yaml:942` froze `placement_window_words: 15`
long before this data existed, and reusing it is cleaner than any selection procedure that could be
run now. The sweep this module prints is a sensitivity check, not a choice.
"""
import argparse
import collections
import datetime
import hashlib
import json
import os
import re
import sys
import time

OUT_DIR = "results/eval/fusion_isolating"
FINAL_MATCH = os.path.join(OUT_DIR, "formula_match.final.json")
INVENTORY = os.path.join(OUT_DIR, "formula_inventory.json")
ALIGNMENT = os.path.join(OUT_DIR, "alignment.json")
#: THE GROUND TRUTH. The author's hand labels, parsed out of the worksheets they filled in. These are the
#: key, and nothing else is. Together they cover the **complete dev set**: 10 windows and 64
#: formulas from the first handcheck sample, 51 windows and 332 formulas from the rest, so 61
#: windows and 396 formulas, of which 243 carry a span. Rows align 1:1 with each window's
#: `gold_formulas` by index, the indices are positions in M3AV's `ref_words`, and `anchor_end` is
#: EXCLUSIVE (verified: `[35:36]` is the single word "lambda" for the formula `\lambda`).
HAND_LABELS = ("fusion/step_03d_direct_placement/handcheck/handlabels_sample_handcheck.json",
               "fusion/step_03c_train_anchors/handcheck/handlabels_llama33_70b_dev_rest.json",
               "fusion/step_03c_train_anchors/handcheck/handlabels_llama33_70b_test.json")

#: Llama's RESOLVED DRAFT. **Not the key.** It is read for exactly one purpose: the circularity
#: check needs Llama's own quote, because the annotator post-edited this draft and any residual
#: anchoring bias points at a configuration that quotes the same phrases Llama quoted.
#:
#: It was mistaken for the key on 2026-10-08 and every figure from that run was wrong. On the 51
#: `dev_rest` windows the draft and the hand labels differ on **48 of 332** `discussed` verdicts and
#: on **119 of 332 anchor spans, 35.8%**. The draft's `matched_snippet_gt` reproduces the draft's own
#: indices, which is why a self-consistency check on it passed at 382 of 382 and caught nothing.
LLAMA_DRAFT = "results/fusion/step_03b_llm_anchors/llama33_70b"

HAND_LABELLED_SPLITS = ("dev", "test")

#: HOW A LABEL BECOMES A TARGET.
#:   "end"   the target is the single word where the mention ENDS, `anchor_end - 1`.
#:   "span"  the target is the whole `[anchor_start, anchor_end)` interval, and a placement anywhere
#:           inside it is distance 0.
#: End-point mode is the default, for two reasons. It is what the task actually asks: the placer
#: inserts the formula *after* the mention, and `anchor_end` is where the mention ends. And it is the
#: only mode both splits support, because the author marks the end and leaves the start blank where the
#: start is not in doubt, which is **normal rather than unfinished** (confirmed 2026-10-08). On test
#: 173 of 177 discussed rows carry an end against only 54 with both endpoints, so span mode would
#: discard 119 real labels. Span mode is kept so the dev figure can be reported both ways.
ANCHOR_MODE = "end"
#: The frozen prompt is read from the arm that established this protocol rather than copied, so
#: there is one source for it and the report can quote it with its hash (project rule: every
#: per-configuration report quotes that configuration's exact prompt from the arm's meta.json).
PROMPT_ARM = "results/fusion/arms/sel_qwen_bias/meta.json"

#: One entry per configuration that calls a model. `protocol` decides both the prompt and how the
#: model output is turned into positions:
#:   select_locate  the model names formula numbers; the SCRIPT verbalizes each and fuzzy-matches it
#:   edit_script    the model names a number AND quotes the transcript; the script matches the QUOTE
CONFIGS = {
    "qwen32b": {"model": "Qwen/Qwen2.5-32B-Instruct", "protocol": "select_locate",
                "prompt_arm": "results/fusion/arms/sel_qwen_bias/meta.json", "max_new_tokens": 64},
    "qwen32b_quote": {"model": "Qwen/Qwen2.5-32B-Instruct", "protocol": "edit_script",
                      "prompt_file": "fusion/prompt_b_edit_script.txt", "max_new_tokens": 1024},
    # Same configuration with one line of the prompt changed, "about 3 to 8 words" -> "about 15
    # words, and no more than 15". Asked for by the author on 2026-10-08 after the measurement that the
    # frozen prompt's 3-to-8 guidance is not obeyed anyway: mean 8.5 words, median 7, 98 of 237
    # quotes already over 8, and the 11 quotes under 3 words are the ones that cannot clear the
    # 0.85 similarity floor.
    #
    # TWO THINGS TO CARRY WITH ANY FIGURE FROM IT. It is a SECOND prompt tried on this protocol, so
    # its test number is no longer a clean single-shot hold-out the way `qwen32b_quote`'s was. And
    # 15 words is the cap the GROUND-TRUTH key's own prompt used (`fusion/config.yaml`: "Quote cap
    # is 15 words, not p2's 8: a mention span is longer than a splice point"), so this change moves
    # our prompt toward the key's and the circularity band table must be re-read, not assumed.
    "qwen32b_quote15": {"model": "Qwen/Qwen2.5-32B-Instruct", "protocol": "edit_script",
                        "prompt_file": "fusion/prompt_b_edit_script_q15.txt",
                        "max_new_tokens": 1024},
    # `qwen32b_quote15` plus an explicit guard against the one failure that dominates its rejected
    # quotes. Measured before writing it: of the 22 quotes the 0.85 floor rejected, **18 are closer
    # to the formula's spoken-form hint than to any span of our transcript**, so the model is
    # composing the snippet from the formula instead of copying it from the speech. The same failure
    # is on record for `loc_qwen_bias`, where 226 of 249 unmatched quotes were the hint echoed back.
    #
    # The guard keeps the hint, because it is what lets the model tell the formulas apart, and
    # forbids reproducing it: the hint is named as machine-made, copying it is called always wrong
    # "even when the speaker says something similar", and the snippet is required to carry the
    # speaker's hesitations and recognition errors. Nothing else differs from `qwen32b_quote15`.
    "qwen32b_quote15ne": {"model": "Qwen/Qwen2.5-32B-Instruct", "protocol": "edit_script",
                          "prompt_file": "fusion/prompt_b_edit_script_q15_noecho.txt",
                          "max_new_tokens": 1024},
    # THE QUOTE CAP AXIS, `specs/2026-10-10-quote-cap-sweep/`. The author, 2026-10-10. Each of these
    # three differs from `qwen32b_quote15`'s prompt in ONE LINE, the sentence stating how long the
    # quotation may be, so the cap is the only variable: 25, 35 and 45 words beside the frozen 15
    # and `qwen32b_quote`'s 3 to 8. Derived from `_q15` and NOT from `_q15_noecho`, which would move
    # the echo guard and the cap together.
    #
    # NOTHING FROM THESE THREE IS PUBLISHABLE, and that is a decision rather than an oversight. No
    # circularity band read was done for them (the author's decision), and the standing rule is that the
    # band table is read BEFORE a number from a quoting configuration is reported, so skipping it
    # defers publication rather than excusing it. Independently: with these, FIVE prompts have been
    # tried on one test split under this one protocol, and the note above already records that cap
    # 15 stopped being a clean single-shot hold-out when it became the second.
    #
    # `max_new_tokens` is 3072 rather than the frozen 1024. Measured first: the busiest window
    # offers 19 candidates but the model NAMES at most 8 in any one answer, so cap 45's realistic
    # worst case is near 600 tokens and 1024 would probably have held. The budget rises because the
    # asymmetry is severe. A truncated answer silently loses the INSERT lines it had not reached,
    # which reads as LOWER RECALL AT THE HIGH CAPS, which is exactly the effect being measured. The
    # frozen configurations keep 1024 so their rows stay byte-identical.
    "qwen32b_quote25": {"model": "Qwen/Qwen2.5-32B-Instruct", "protocol": "edit_script",
                        "prompt_file": "fusion/prompt_b_edit_script_q25.txt",
                        "max_new_tokens": 3072},
    "qwen32b_quote35": {"model": "Qwen/Qwen2.5-32B-Instruct", "protocol": "edit_script",
                        "prompt_file": "fusion/prompt_b_edit_script_q35.txt",
                        "max_new_tokens": 3072},
    "qwen32b_quote45": {"model": "Qwen/Qwen2.5-32B-Instruct", "protocol": "edit_script",
                        "prompt_file": "fusion/prompt_b_edit_script_q45.txt",
                        "max_new_tokens": 3072},
}
MODELS = {k: v["model"] for k, v in CONFIGS.items()}

#: The two configurations that call no model: one places every matched formula by the rule-based
#: placer, the other runs that placer over M3AV's own words.
NO_MODEL_CONFIGS = ("all_matched", "placer_control")

#: DERIVED, never written out again. The configuration names used to live as three separate literal
#: lists, `CONFIGS` plus the `--config` choices plus `stage_compare`'s loop, and the third fails in
#: the worst way: a name missing there drops a row from the comparison without raising.
ALL_CONFIGS = tuple(CONFIGS) + NO_MODEL_CONFIGS

#: `fusion/config.yaml:989`, frozen. A quote that matches no transcript span above this is a
#: FABRICATED quote and the formula is placed nowhere. The floor matters here in a way it does not
#: for `select_locate`: the key's own prompt notes that 226 of `loc_qwen_bias`'s 249 unmatched
#: quotes were the spoken-form hint echoed back rather than transcript text.
QUOTE_MIN_SIMILARITY = 0.85

INSERT_RE = re.compile(r'INSERT\s+(\d+)\s+AFTER:\s*"(.+?)"\s*$', re.IGNORECASE | re.MULTILINE)
TEST = ("MLS-A74A9", "MLS-E7B23", "MLS-E9A6D", "MLS-ED58D")

#: `fusion/config.yaml:942`, frozen. A placement is correct if its distance to the anchor span is
#: within this many words; inside the span is distance 0, per `fusion/step_07_score.py:182`.
TOLERANCE_WORDS = 15
#: `fusion/config.yaml:995`, frozen. Below this rapidfuzz partial ratio the verbalization is not
#: considered found and the formula is placed nowhere rather than placed arbitrarily.
LOCATE_MIN_SIMILARITY = 0.40
#: Our words slice cannot reproduce these two windows' reference text: M3AV assigns a whole
#: utterance to the window holding its midpoint, so a 1-second window inherits 35 words that were
#: mostly spoken elsewhere. Measured in task group 2 and dropped with a reason, never scored.
MEMBERSHIP_MISMATCH = ("MLS-ED58D-1261450", "MLS-E7B23-0570000")

DISCUSSED_RE = re.compile(r"DISCUSSED\s*:?\s*(.*)", re.IGNORECASE)


def _fusion_on_path():
    p = os.path.abspath("fusion")
    if p not in sys.path:
        sys.path.insert(0, p)


def frozen_prompt(config="qwen32b"):
    """This configuration's prompt verbatim, with its hash, read from where it was frozen.

    Never copied into this file. `select_locate`'s lives in the arm that established it and
    `edit_script`'s in `fusion/prompt_b_edit_script.txt`, so a report quoting the hash is quoting
    the prompt that five earlier configurations used and not a retyping of it.
    """
    spec = CONFIGS[config]
    if "prompt_arm" in spec:
        with open(spec["prompt_arm"]) as f:
            tpl = json.load(f)["prompt"]
    else:
        with open(spec["prompt_file"]) as f:
            tpl = f.read()
    assert "{formulas}" in tpl and "{transcript}" in tpl, "the frozen prompt lost a placeholder"
    # The placeholders alone do not distinguish the two prompts, so a configuration pointing at the
    # wrong file would run and produce plausible numbers. Check the wire format each protocol parses.
    marker = {"edit_script": "INSERT", "select_locate": "DISCUSSED"}[spec["protocol"]]
    assert marker in tpl, (f"{config}'s protocol is {spec['protocol']} but its prompt never mentions "
                           f"{marker!r}; the prompt and the parser disagree")
    return tpl, hashlib.sha256(tpl.encode()).hexdigest()[:12]


def load_inputs(anchor_mode=ANCHOR_MODE):
    """(candidates per window, our transcript per window, index map per window, scoreable rows).

    The scoreable rows are the subject of every figure this module prints, so the four conditions
    are applied in a fixed order and each exclusion is counted: a formula is scoreable when we
    matched it, the ground truth resolved an anchor for it, the ground truth marks it discussed, and
    its window is not one of the two whose transcript our slicing cannot reproduce.
    """
    with open(FINAL_MATCH) as f:
        match = json.load(f)
    with open(INVENTORY) as f:
        inv = json.load(f)
    with open(ALIGNMENT) as f:
        align = json.load(f)
    anchors = {}
    for path in HAND_LABELS:
        with open(path) as f:
            anchors.update(json.load(f)["windows"])
    # Llama's quotes, for the circularity check only. Never a source of a verdict or a span.
    draft = {}
    for p in ("anchors_llm.json", "dev_rest/anchors_llm.json", "test/anchors_llm.json"):
        with open(os.path.join(LLAMA_DRAFT, p)) as f:
            draft.update(json.load(f))

    cands = {w["window_id"]: [c["latex"] or "" for c in w["candidates"]] for w in inv["windows"]}
    windows = align["windows"]
    assert set(cands) == set(windows), "inventory and alignment disagree on the window set"
    assert len(cands) == 93, f"expected 93 evaluation windows, got {len(cands)}"
    assert not any(w.startswith("CHI") for w in cands), "a non-MLS lecture reached the evaluation"

    rows, dropped = [], collections.Counter()
    for r in match["rows"]:
        if not r["matched"]:
            continue
        if r["split"] not in HAND_LABELLED_SPLITS:
            # No hand labels for this split. Scoring it against Llama's draft would measure
            # agreement with a model the annotator post-edited, which is not what is claimed.
            dropped["no_human_label"] += 1
            continue
        a = anchors[r["window_id"]][r["gold_index"]]
        if anchor_mode == "end":
            # A degenerate one-word span, so every distance, ceiling and drop rule downstream works
            # unchanged and the two modes cannot diverge through separate code paths.
            if a["anchor_end"] is None:
                dropped["no_anchor_end"] += 1
                continue
            ref_span = [a["anchor_end"] - 1, a["anchor_end"]]
        else:
            if a["anchor_start"] is None or a["anchor_end"] is None:
                dropped["no_anchor_span"] += 1
                continue
            ref_span = [a["anchor_start"], a["anchor_end"]]
        if not a["discussed"]:
            # post-edited to not-discussed while the drafted anchor stayed in the row. The ground
            # truth says the speaker does not discuss it, so there is nothing to place it against.
            dropped["not_discussed"] += 1
            continue
        if r["window_id"] in MEMBERSHIP_MISMATCH:
            dropped["membership_mismatch"] += 1
            continue
        rows.append({"window_id": r["window_id"], "rec": r["rec"], "split": r["split"],
                     "gold_index": r["gold_index"], "gold_latex": r["gold_latex"],
                     "match_type": r["match_type"], "cdm_score": r["cdm_score"],
                     "candidate_index": r["candidate_index"],
                     "our_latex": cands[r["window_id"]][r["candidate_index"]],
                     "anchor_ref": ref_span, "anchor_mode": anchor_mode,
                     "anchor_label": [a["anchor_start"], a["anchor_end"]],
                     "anchor_match_type": a["match_type"],
                     # Llama's quote for this formula, carried ONLY so a quoting configuration can
                     # be checked for reproducing the draft the annotator post-edited. Never scored.
                     "llama_quote": (draft[r["window_id"]][r["gold_index"]].get("model_quote")
                                     if r["window_id"] in draft else None)})
    return match, cands, windows, rows, dropped


def reference_words(window_ids):
    """M3AV's reference words per window, rebuilt through the same pure function as the key.

    Only `placer_control` reads this. It is M3AV's transcript used as a search space rather than as
    a coordinate frame, which is more than the three inputs this evaluation declares, and that is
    precisely why the control is labelled a control and reported separately from the configurations.
    """
    _fusion_on_path()
    import yaml
    from window_map import build_window_map
    with open("fusion/config.yaml") as f:
        wmap = build_window_map(yaml.safe_load(f))
    return {w: wmap[w]["ref_words"] for w in window_ids}


def transcript_of(win):
    """Our ASR words for the window, as one string. The placer works on characters, the scorer on
    word indices, and the two are reconciled by counting words before the insertion point."""
    return " ".join(win["our_words"])


def earliest_best_window(query, words):
    """The EARLIEST word window that achieves the best score, as (index after it, score in 0..1).

    THE DEFECT THIS FIXES. `rapidfuzz.partial_ratio_alignment` returns one best alignment and
    guarantees nothing about which, so a query that matches many places equally well lands on an
    arbitrary one. The formula `\pi` verbalizes to the single word "pi"; in `MLS-E9A6D-1984450` the
    lecturer says it dozens of times, every occurrence scores 1.0, and the frozen placer returned
    word **1310** against a hand label at **193**, reporting a confident 1.0 while doing it.

    Ties are broken toward the earliest position, which is the right prior for this task: a slide's
    formula is normally introduced the first time the lecturer utters it, and the later occurrences
    are the discussion that follows. Measured worth: **+6.2 points** on the 277 scoreable formulas,
    41.5% to 47.7%, replicating on both splits (dev +5.6, test +6.8). Adopted by the author 2026-10-08.

    Scores a sliding window of the query's own word length rather than calling partial_ratio, so
    that every candidate position is scored by the same comparison and "earliest among the best" is
    well defined. O(len(words)) ratio calls per formula, which is microseconds here.
    """
    from rapidfuzz.fuzz import ratio
    q = " ".join(query)
    width = max(1, len(query))
    n = max(1, len(words) - width + 1)
    scores = [ratio(q, " ".join(words[i:i + width])) for i in range(n)]
    best = max(scores)
    return scores.index(best) + width, best / 100.0


def locate(latex, transcript, min_sim=LOCATE_MIN_SIMILARITY):
    """Word index at which this candidate's spoken form best matches, or None below the floor.

    Returns the number of words before the insertion point, so the value is directly comparable with
    an index into the window's word list. Derived from
    `fusion/step_08_run_p2.py:locate_verbalization`, with the tie-break above replacing that
    function's bare `partial_ratio_alignment` call.
    """
    _fusion_on_path()
    import verbalize as V
    words = V.verbalize(latex)
    if not words:
        return None, 0.0
    end, score = earliest_best_window(words, [w.lower() for w in transcript.split()])
    if score < min_sim:
        return None, score
    return end, score


def parse_selection(raw, n_candidates):
    """`DISCUSSED: 1 3 7` -> zero-based indices, with the two failure modes counted separately.

    `bad_number` is the model naming a formula that is not on the list, which is a different defect
    from naming none at all, and both are invisible in a placement figure.
    """
    m = DISCUSSED_RE.search(raw or "")
    numbers = re.findall(r"\d+", m.group(1)) if m else []
    stats = {"n_named": 0, "bad_number": 0, "no_answer": int(m is None)}
    out = []
    for k in dict.fromkeys(int(n) - 1 for n in numbers):   # dedupe, keep the model's order
        stats["n_named"] += 1
        if 0 <= k < n_candidates:
            out.append(k)
        else:
            stats["bad_number"] += 1
    return out, stats


def parse_edit_script(raw, n_candidates):
    """`INSERT 3 AFTER: "quote"` -> [(index, quote)], with each failure mode counted separately.

    Mirrors `fusion/step_08_run_p2.py:apply_edit_script`'s parsing, including keeping only the first
    directive per formula, because a model that quotes the same formula twice is asking for it to be
    inserted twice and that is duplication rather than two placements.
    """
    stats = {"n_named": 0, "bad_number": 0, "duplicate": 0, "no_answer": 0}
    out, seen = [], set()
    for m in INSERT_RE.finditer(raw or ""):
        stats["n_named"] += 1
        k = int(m.group(1)) - 1
        quote = " ".join(m.group(2).split())
        if not 0 <= k < n_candidates:
            stats["bad_number"] += 1
            continue
        if k in seen:
            stats["duplicate"] += 1
            continue
        seen.add(k)
        out.append((k, quote))
    stats["no_answer"] = int(not out and not stats["n_named"])
    return out, stats


def resolve_quote(quote, transcript, min_sim=QUOTE_MIN_SIMILARITY):
    """Word index just after the quote in the transcript, or None if the quote is fabricated.

    An exact `find` first, because the prompt demands a word-for-word copy and an exact hit needs no
    tolerance; then a fuzzy fallback. Returns `(word_index, score, how)` where `how` is `exact`,
    `fuzzy` or `fabricated`, so the report can say whether the model copied the transcript or
    invented text, which is the failure the key's own prompt notes dominated `loc_qwen_bias`.
    """
    lo = transcript.lower()
    q = (quote or "").lower()
    if not q:
        return None, 0.0, "fabricated"
    pos = lo.find(q)
    if pos >= 0:
        # `str.find` already returns the first occurrence, so the exact path needs no tie-break.
        end = pos + len(q)
        while end < len(transcript) and not transcript[end].isspace():
            end += 1
        return len(transcript[:end].split()), 1.0, "exact"
    end, score = earliest_best_window(q.split(), lo.split())
    if score < min_sim:
        return None, score, "fabricated"
    return end, score, "fuzzy"


def ceiling(rows, tolerance=TOLERANCE_WORDS, split=None):
    """The best placement accuracy a perfect placer could reach, given our crop granularity.

    For each crop, the anchors of the formulas it holds are turned into the intervals of positions
    that would score them correct, `[start - tol, end - 1 + tol]`, and the largest number of those
    intervals a single point can hit is counted. One crop gets one position, so that maximum is the
    most it can satisfy. Summed over crops.
    """
    by = collections.defaultdict(list)
    for r in rows:
        if split and r["split"] != split:
            continue
        by[(r["window_id"], r["candidate_index"])].append(r["anchor_ours"])
    best = n = 0
    for spans in by.values():
        spans = [s for s in spans if s]
        n += len(spans)
        if not spans:
            continue
        iv = [(s - tolerance, e + tolerance) for s, e in spans]
        points = sorted({p for a, b in iv for p in (a, b)})
        best += max(sum(1 for a, b in iv if a <= p <= b) for p in points)
    return best, n


def map_anchor(index_map, start, end, search=10):
    """The hand-labelled target, expressed in our word indices. `end` is EXCLUSIVE.

    Returns `[first, last]` INCLUSIVE, from the positions inside the span that aligned. Taking only
    the endpoints would null out a span whose interior aligned cleanly, and at a median 93% word
    coverage that would quietly shrink the denominator.

    A ONE-WORD TARGET NEEDS A FALLBACK. In end-point mode the span is the single word `end - 1`, and
    if our ASR deleted exactly that word the target would be unmappable even though its neighbours
    aligned fine. So the search widens outward, nearest first, up to `search` words either side, and
    the nearest aligned position stands in. Only our own alignment is consulted; no value from
    Llama's draft is involved, here or anywhere a metric is computed.
    """
    inside = [j for j in index_map[start:end] if j is not None]
    if inside:
        return [min(inside), max(inside)]
    for d in range(1, search + 1):
        for i in (start - d, end - 1 + d):
            if 0 <= i < len(index_map) and index_map[i] is not None:
                return [index_map[i], index_map[i]]
    return None


def stage_select(config):
    """Run the selector over the 93 windows and record its raw answers. Idempotent per window."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    _fusion_on_path()
    import verbalize as V

    spec = CONFIGS[config]
    name, protocol = spec["model"], spec["protocol"]
    tpl, prompt_hash = frozen_prompt(config)
    _, cands, windows, rows, _ = load_inputs()
    out_path = os.path.join(OUT_DIR, f"selection.{config}.json")
    done = {}
    if os.path.isfile(out_path):
        with open(out_path) as f:
            done = json.load(f)["windows"]
        print(f"{len(done)} windows already selected, skipping those")

    def formula_list(wid):
        lines = []
        for i, latex in enumerate(cands[wid]):
            hint = " ".join(V.verbalize(latex)[:18])
            lines.append(f'{i + 1}. {latex}   (spoken roughly as: "{hint}")')
        return "\n".join(lines)

    todo = [w for w in sorted(cands) if w not in done]
    if not todo:
        print("nothing to do")
        return
    assert torch.cuda.is_available(), "no GPU visible; the CPU torch build reports this silently"
    print(f"loading {name} on {torch.cuda.device_count()} GPU(s)...", flush=True)
    tok = AutoTokenizer.from_pretrained(name)
    tok.padding_side = "left"          # decoder-only batching: right padding corrupts generation
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, device_map="auto")
    model.eval()

    t0, bs = time.time(), 4
    for i in range(0, len(todo), bs):
        batch = todo[i:i + bs]
        prompts = [tpl.replace("{formulas}", formula_list(w))
                      .replace("{transcript}", transcript_of(windows[w])) for w in batch]
        texts = [tok.apply_chat_template([{"role": "user", "content": p}],
                                         add_generation_prompt=True, tokenize=False)
                 for p in prompts]
        enc = tok(texts, return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=spec["max_new_tokens"], do_sample=False,
                                 pad_token_id=tok.pad_token_id or tok.eos_token_id)
        new = gen[:, enc["input_ids"].shape[1]:]
        truncated = (new != (tok.pad_token_id or tok.eos_token_id)).sum(dim=1)
        for wid, seq, n_new in zip(batch, new, truncated):
            raw = tok.decode(seq, skip_special_tokens=True).strip()
            if protocol == "edit_script":
                pairs, stats = parse_edit_script(raw, len(cands[wid]))
                extra = {"selected": [k for k, _ in pairs],
                         "quotes": {str(k): q for k, q in pairs}}
            else:
                sel, stats = parse_selection(raw, len(cands[wid]))
                extra = {"selected": sel}
            # A truncated answer silently loses the formulas it had not reached yet, which reads as
            # the model declining to select them. Recorded per window so it cannot hide in a rate.
            done[wid] = {"raw": raw, **extra, "n_candidates": len(cands[wid]),
                         "n_prompt_tokens": int(enc["input_ids"].shape[1]),
                         "truncated": bool(int(n_new) >= spec["max_new_tokens"]), **stats}
        payload = {"generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
                   "config": config, "model": name, "temperature": 0.0,
                   "protocol": protocol, "prompt_sha256_12": prompt_hash, "prompt": tpl,
                   "windows": done}
        with open(out_path, "w") as f:
            json.dump(payload, f, indent=1, ensure_ascii=False)
        print(f"  {min(i + bs, len(todo))}/{len(todo)} windows, {time.time() - t0:.0f}s", flush=True)

    named = sum(w["n_named"] for w in done.values())
    print(f"\n{len(done)} windows, {named} formulas named, "
          f"{sum(w['bad_number'] for w in done.values())} bad numbers, "
          f"{sum(w.get('duplicate', 0) for w in done.values())} duplicate directives, "
          f"{sum(w['no_answer'] for w in done.values())} windows with no parseable answer, "
          f"{sum(w.get('truncated', False) for w in done.values())} truncated")
    print(f"wrote {out_path}")


def _score_control(match, rows, dropped, tolerance, anchor_mode=ANCHOR_MODE):
    """The placement mechanism alone: M3AV's formula, M3AV's words, M3AV's own index space.

    No alignment is involved, because both the search space and the anchor live on M3AV's word axis.
    `anchor_end` is EXCLUSIVE, so the last word of the span is `end - 1`.
    """
    refs = reference_words({r["window_id"] for r in rows})
    out_rows = []
    for r in rows:
        text = " ".join(refs[r["window_id"]])
        pos, score = locate(r["gold_latex"], text)
        row = dict(r)
        row.update(anchor_ours=[r["anchor_ref"][0], r["anchor_ref"][1] - 1],
                   n_our_words=len(refs[r["window_id"]]), selected=True,
                   placed_at=pos, locate_score=round(score, 4),
                   distance_words=None, correct=None, drop_reason=None)
        if pos is None:
            row["drop_reason"] = "unlocatable"
        else:
            s, e = row["anchor_ours"]
            dist = 0 if s <= pos <= e else min(abs(pos - s), abs(pos - e))
            row["distance_words"] = 0 if dist == 0 else (-dist if pos < s else dist)
            row["correct"] = dist <= tolerance
        out_rows.append(row)
    return _finish(match, out_rows, dropped, tolerance, config="placer_control",
                   anchor_mode=anchor_mode,
                   meta={"model": None, "prompt_sha256_12": None,
                         "note": "control: M3AV's formula searched in M3AV's reference words, so "
                                 "neither our OCR nor our ASR nor any selection step is involved"},
                   proxies={"note": "not applicable: no model and no extraction in this "
                                    "configuration"})


def stage_score(config, tolerance=TOLERANCE_WORDS, anchor_mode=ANCHOR_MODE):
    """Place every selected candidate, score every scoreable formula, write `placement.<config>`."""
    match, cands, windows, rows, dropped = load_inputs(anchor_mode)
    matched_cands = collections.defaultdict(set)
    for r in match["rows"]:
        if r["matched"]:
            matched_cands[r["window_id"]].add(r["candidate_index"])

    if config == "placer_control":
        return _score_control(match, rows, dropped, tolerance, anchor_mode)
    if config == "all_matched":
        selection = {w: {"selected": sorted(matched_cands[w]), "raw": None, "n_named": len(matched_cands[w]),
                         "bad_number": 0, "no_answer": 0} for w in cands}
        meta = {"model": None, "prompt_sha256_12": None, "protocol": "select_locate",
                "note": "no selection step: every candidate that matched a ground-truth formula"}
    else:
        path = os.path.join(OUT_DIR, f"selection.{config}.json")
        if not os.path.isfile(path):
            raise SystemExit(f"missing {path}: run --stage select --config {config} first")
        with open(path) as f:
            sel_payload = json.load(f)
        selection = sel_payload["windows"]
        if len(selection) != 93:
            raise SystemExit(f"{path} has {len(selection)} of 93 windows; the select stage is "
                             f"incomplete and a partial run would understate selection")
        meta = {"model": sel_payload["model"], "prompt_sha256_12": sel_payload["prompt_sha256_12"],
                "prompt": sel_payload["prompt"], "protocol": sel_payload["protocol"],
                "note": None}

    # Place every selected candidate once, per window. Which string is searched for is the whole
    # difference between the two protocols: `select_locate` searches for the SCRIPT's verbalization
    # of our LaTeX, `edit_script` for the MODEL's quote of our transcript.
    protocol = meta.get("protocol", "select_locate")
    placed_at, locate_score, how_placed = {}, {}, {}
    n_unlocatable = n_placed_cands = 0
    for wid in cands:
        text = transcript_of(windows[wid])
        for k in selection[wid]["selected"]:
            if protocol == "edit_script":
                quote = (selection[wid].get("quotes") or {}).get(str(k), "")
                pos, score, how = resolve_quote(quote, text)
            else:
                pos, score = locate(cands[wid][k], text)
                how = "verbalization" if pos is not None else "unlocatable"
            placed_at[(wid, k)] = pos
            locate_score[(wid, k)] = round(score, 4)
            how_placed[(wid, k)] = how
            n_placed_cands += pos is not None
            n_unlocatable += pos is None

    out_rows = []
    for r in rows:
        wid, k = r["window_id"], r["candidate_index"]
        row = dict(r)
        row["anchor_ours"] = map_anchor(windows[wid]["index_map"], *r["anchor_ref"])
        row["n_our_words"] = windows[wid]["n_our_words"]
        row["selected"] = k in selection[wid]["selected"]
        row["placed_at"] = placed_at.get((wid, k))
        row["locate_score"] = locate_score.get((wid, k))
        row["placed_how"] = how_placed.get((wid, k))
        row["model_quote"] = ((selection[wid].get("quotes") or {}).get(str(k))
                              if protocol == "edit_script" else None)
        row["distance_words"] = row["correct"] = None
        if not row["selected"]:
            row["drop_reason"] = "not_selected"
        elif row["placed_at"] is None:
            row["drop_reason"] = "unlocatable"
        elif row["anchor_ours"] is None:
            row["drop_reason"] = "anchor_unmappable"
        else:
            row["drop_reason"] = None
            s, e = row["anchor_ours"]
            pos = min(row["placed_at"], row["n_our_words"])
            dist = 0 if s <= pos <= e else min(abs(pos - s), abs(pos - e))
            # signed: negative = placed EARLY, before the anchor; positive = LATE
            row["distance_words"] = 0 if dist == 0 else (-dist if pos < s else dist)
            row["correct"] = dist <= tolerance
        out_rows.append(row)

    # Reference-free proxies. Three of the four this phase planned are zero by construction under
    # select_locate and saying so is worth more than printing zeros: the placer can only emit
    # candidates from the list (no hallucination), `dict.fromkeys` dedupes the selection (no
    # duplication), and speech is never rewritten (WER against our own words is 0). What does carry
    # information is where the placements land and how often the model names a formula that is not
    # on the list.
    tail = sum(1 for (wid, _k), pos in placed_at.items()
               if pos is not None and pos >= windows[wid]["n_our_words"] * 0.9)
    n_sel_total = sum(len(selection[w]["selected"]) for w in cands)
    n_sel_matched = sum(1 for w in cands for k in selection[w]["selected"]
                        if k in matched_cands[w])
    quote_how = collections.Counter(how_placed.values())
    leakage = None
    if protocol == "edit_script":
        # THE CIRCULARITY CHECK. The ground-truth key was itself drafted from a model's quote, so
        # a configuration that also quotes could be reproducing the key's own text rather than
        # locating the formula independently. Measured directly: how similar is this model's quote
        # to the snippet the key records for the same formula? A high similarity would mean the
        # figure is partly the two models agreeing on a phrase, not a placement being right.
        from rapidfuzz.fuzz import token_set_ratio
        sims = []
        for r in out_rows:
            q, gt = r.get("model_quote"), r.get("llama_quote")
            if q and gt:
                sims.append(token_set_ratio(q.lower(), gt.lower()) / 100.0)
        sims.sort()
        if sims:
            leakage = {"n_pairs": len(sims),
                       "median_quote_vs_key_snippet": round(sims[len(sims) // 2], 4),
                       "p90": round(sims[int(0.9 * (len(sims) - 1))], 4),
                       "frac_over_0_80": round(sum(1 for x in sims if x >= 0.80) / len(sims), 4),
                       "frac_over_0_95": round(sum(1 for x in sims if x >= 0.95) / len(sims), 4)}

    proxies = {
        "quote_resolution": dict(quote_how),
        "quote_vs_key_snippet": leakage,
        "n_candidates_selected": n_sel_total,
        "n_selected_that_matched_ground_truth": n_sel_matched,
        "selection_precision_vs_matched": round(n_sel_matched / n_sel_total, 4) if n_sel_total else None,
        "n_selected_placed": n_placed_cands,
        "n_selected_unlocatable": n_unlocatable,
        "n_bad_number": sum(selection[w]["bad_number"] for w in cands),
        "n_windows_no_answer": sum(selection[w]["no_answer"] for w in cands),
        "n_placed_in_final_tenth": tail,
        "hallucination_rate": 0.0,
        "duplication_rate": 0.0,
        "wer_stripped": 0.0,
        "zero_by_construction": ["hallucination_rate", "duplication_rate", "wer_stripped"],
    }

    return _finish(match, out_rows, dropped, tolerance, config, meta, proxies, anchor_mode)


def _finish(match, out_rows, dropped, tolerance, config, meta, proxies,
            anchor_mode=ANCHOR_MODE):
    """Summarize, sweep the tolerance, write `placement.<config>.json` and print it.

    Shared by every configuration so that no two of them can summarize differently. The
    numbers a reader compares across configurations are produced by this one function.
    """
    def summarize(split=None):
        sub = [r for r in out_rows if split is None or r["split"] == split]
        if not sub:
            return None
        scored = [r for r in sub if r["drop_reason"] is None]
        correct = sum(1 for r in scored if r["correct"])
        ceil_n, ceil_d = ceiling(sub, tolerance, split)
        dist = sorted(abs(r["distance_words"]) for r in scored)
        return {
            "n_scoreable": len(sub),
            "n_selected": sum(1 for r in sub if r["selected"]),
            "n_scored": len(scored),
            "n_correct": correct,
            "placement_accuracy_over_scored": round(correct / len(scored), 4) if scored else None,
            "placement_accuracy_over_scoreable": round(correct / len(sub), 4),
            "selection_rate_over_scoreable": round(
                sum(1 for r in sub if r["selected"]) / len(sub), 4),
            "ceiling_over_scoreable": round(ceil_n / ceil_d, 4) if ceil_d else None,
            "ceiling_n": ceil_n,
            "median_abs_distance": dist[len(dist) // 2] if dist else None,
            "drop_reasons": dict(collections.Counter(
                r["drop_reason"] for r in sub if r["drop_reason"])),
        }

    # Sensitivity, not a choice: the tolerance was frozen in fusion/config.yaml before this data.
    sweep = {}
    for tol in (3, 5, 10, 15, 25, 40):
        scored = [r for r in out_rows if r["drop_reason"] is None]
        k = sum(1 for r in scored if abs(r["distance_words"]) <= tol)
        c_n, c_d = ceiling(out_rows, tol)
        sweep[str(tol)] = {"correct": k, "n_scored": len(scored),
                           "accuracy": round(k / len(scored), 4) if scored else None,
                           "ceiling": round(c_n / c_d, 4) if c_d else None}

    payload = {
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "config": config,
        "protocol": "placer_only" if config == "placer_control" else "select_locate",
        **meta,          # a model configuration's own protocol overrides the default above
        "tolerance_words": tolerance, "tolerance_source": "fusion/config.yaml:942, frozen",
        "anchor_mode": anchor_mode,
        "ground_truth": {"source": list(HAND_LABELS),
                         "note": "the author's hand labels only. No value from Llama's draft enters any "
                                 "metric: a blank cell in their column is recorded as null and is "
                                 "never filled from the model's column."},
        "locate_min_similarity": LOCATE_MIN_SIMILARITY,
        "recognizer": match["recognizer"], "cdm_threshold": match["cdm_threshold"],
        "n_gold": match["n_gold"], "n_matched": match["n_matched"],
        "excluded_from_scoreable": dict(dropped),
        "overall": summarize(), "dev": summarize("dev"), "test": summarize("test"),
        "tolerance_sweep": sweep, "proxies": proxies, "rows": out_rows,
    }
    suffix = "" if anchor_mode == "end" else f".{anchor_mode}"
    path = os.path.join(OUT_DIR, f"placement.{config}{suffix}.json")
    with open(path, "w") as f:
        json.dump(payload, f, indent=1, ensure_ascii=False)

    o = payload["overall"]
    print(f"configuration: {config}   model: {meta['model'] or 'none (script only)'}")
    print(f"coverage gate: {match['n_matched']} of {match['n_gold']} ground-truth formulas matched")
    print(f"scoreable:     {o['n_scoreable']}  (excluded: "
          + ", ".join(f"{k} {v}" for k, v in sorted(dropped.items())) + ")")
    print(f"\n{'':6s} {'scoreable':>9s} {'selected':>9s} {'scored':>7s} {'correct':>8s} "
          f"{'accuracy':>9s} {'ceiling':>8s}")
    for key in ("overall", "dev", "test"):
        s = payload[key]
        if s is None:          # test has no hand labels, so it has no rows at all
            print(f"{key:6s} {'(no hand labels for this split; nothing scored)':>55s}")
            continue
        print(f"{key:6s} {s['n_scoreable']:9d} {s['n_selected']:9d} {s['n_scored']:7d} "
              f"{s['n_correct']:8d} {s['placement_accuracy_over_scored']:9.1%} "
              f"{s['ceiling_over_scoreable']:8.1%}")
    print(f"\ndropped from scoring: {o['drop_reasons']}")
    print(f"median absolute distance: {o['median_abs_distance']} words")
    print(f"\ntolerance sensitivity (the frozen value is {tolerance}):")
    for tol, v in sweep.items():
        print(f"  {tol:>3s} words: {v['correct']:3d}/{v['n_scored']} = {v['accuracy']:6.1%}"
              f"   ceiling {v['ceiling']:.1%}")
    if "n_candidates_selected" in proxies:
        print(f"\nselection: {proxies['n_candidates_selected']} candidates named, "
              f"{proxies['selection_precision_vs_matched']:.1%} of them matched a ground-truth "
              f"formula, {proxies['n_selected_unlocatable']} unlocatable, "
              f"{proxies['n_bad_number']} bad numbers")
    print(f"wrote {path}")
    return payload





#: The resemblance above which a configuration's quote counts as agreeing with the draft's.
CIRCULARITY_THRESHOLD = 0.80


def circularity_band_keys(quote_rows):
    """The two halves the circularity check reads every configuration on.

    Extracted so a configuration scored OUTSIDE this module can be read on the same halves without
    importing a fuzzy matcher of its own. The direct-placement ablation does exactly that, and its
    own gate forbids a similarity function anywhere in its source, since a similarity floor is the
    thing it ablates. The split is a diagnostic computed after scoring, never a step in locating
    anything, and keeping it here is what makes that distinction enforceable.

    Membership is fixed by ONE configuration's quotes, `qwen32b_quote`'s, and every other
    configuration is then read on those same two sets. That is the point: a configuration that does
    not quote cannot benefit from the resemblance, so its swing between the halves measures
    difficulty alone.
    """
    from rapidfuzz.fuzz import token_set_ratio

    scored = {(r["window_id"], r["gold_index"]) for r in quote_rows if r["drop_reason"] is None}
    hi, lo = set(), set()
    for r in quote_rows:
        k = (r["window_id"], r["gold_index"])
        if k not in scored:
            continue
        a, b = r.get("model_quote"), r.get("llama_quote")
        sim = token_set_ratio(a.lower(), b.lower()) / 100.0 if (a and b) else 0.0
        (hi if sim >= CIRCULARITY_THRESHOLD else lo).add(k)
    return hi, lo, CIRCULARITY_THRESHOLD


def _circularity_bands(out, rows):
    """Is the quote configuration's advantage real localization, or agreement with the key's drafter?

    THE CONCERN. The key is the author's hand labels, but they produced them by **post-editing a
    Llama-3.3-70B draft that located each formula by quoting the transcript**. Post-editing replaces
    the drafting *verdict*, not the drafting *mechanism*: a formula whose draft anchor looked
    plausible attracts less scrutiny than one that looked wrong. So a configuration that also
    locates by quoting is aligned with whatever residual anchoring the draft left in the labels,
    which is a closer resemblance than the verbalize configuration has.

    THE TEST, AND WHY A SIMILARITY NUMBER ALONE WOULD NOT DO. That the model's quote resembles the
    draft quote is not by itself evidence of anything: two correct answers about the same sentence
    look alike. So split the scored formulas by that resemblance and look at **every**
    configuration on both halves. The configurations that do not quote cannot benefit from the
    resemblance, so their swing between the halves measures how much of it is just difficulty. Any
    swing the quote configuration has beyond theirs is the shared mechanism.

A WIDER TARGET IS NOT A CONFOUND HERE. The agreeing band may carry longer anchor spans, which are
    easier to hit. That is already controlled: the non-quoting configurations face the same spans in
    the same band, so their swing absorbs the effect and only the excess is attributed.
    """
    hi, lo, thr = circularity_band_keys(out["qwen32b_quote"]["rows"])

    bands = {"threshold": thr, "n_agrees": len(hi), "n_disagrees": len(lo),
             "configurations": {}}
    for name, payload in out.items():
        byk = {(r["window_id"], r["gold_index"]): r for r in payload["rows"]}
        cell = {}
        for label, sub in (("agrees", hi), ("disagrees", lo)):
            ok = n = 0
            for k in sub:
                r = byk.get(k)
                if r is None or r["drop_reason"] is not None:
                    continue
                n += 1
                ok += bool(r["correct"])
            cell[label] = {"correct": ok, "n": n, "accuracy": round(ok / n, 4) if n else None}
        if cell["agrees"]["accuracy"] is not None and cell["disagrees"]["accuracy"] is not None:
            cell["swing"] = round(cell["agrees"]["accuracy"] - cell["disagrees"]["accuracy"], 4)
        bands["configurations"][name] = cell

    print("\nCIRCULARITY CHECK. Scored formulas split by whether the quote configuration's quote")
    print("resembles LLAMA'S DRAFT quote, the draft the annotator post-edited. A configuration")
    print("that does not quote cannot benefit from the resemblance, so its swing is difficulty.")
    print(f"\n{'configuration':22s} {'agrees (>=0.80)':>17s} {'disagrees':>17s} {'swing':>8s}")
    for name, cell in bands["configurations"].items():
        a, d = cell["agrees"], cell["disagrees"]
        print(f"{name:22s} {a['correct']:5d}/{a['n']:<3d} {a['accuracy']:7.1%} "
              f"{d['correct']:5d}/{d['n']:<3d} {d['accuracy']:7.1%} "
              f"{cell.get('swing', 0):+8.1%}")
    # THE BASELINE MUST CONTAIN ONLY NON-QUOTING, NON-COLLINEAR CONFIGURATIONS, and getting this
    # wrong is easy. Two exclusions:
    #   every `edit_script` configuration, because a quoting configuration is exactly what the
    #     baseline is supposed to be compared against. Folding a second quote variant in silently
    #     moves the baseline toward the thing being measured; it happened on 2026-10-08 the moment
    #     `qwen32b_quote15` was added.
    #   `all_matched`, because it places the same candidates with the same deterministic placer as
    #     `qwen32b` and the two agree row for row, so averaging both in counts one measurement twice.
    # It is still printed above, as a consistency check.
    quoting = {n for n, p in out.items() if p.get("protocol") == "edit_script"}
    excluded = quoting | {"all_matched"}
    nonq = [c["swing"] for n, c in bands["configurations"].items()
            if n not in excluded and "swing" in c]
    if nonq:
        baseline = sum(nonq) / len(nonq)
        bands["difficulty_baseline_over"] = [n for n in bands["configurations"]
                                             if n not in excluded]
        bands["excess_swing_per_quoting_configuration"] = {
            n: round(bands["configurations"][n]["swing"] - baseline, 4)
            for n in sorted(quoting) if "swing" in bands["configurations"][n]}
        excess = bands["configurations"]["qwen32b_quote"]["swing"] - baseline
        bands["difficulty_swing_baseline"] = round(baseline, 4)
        bands["excess_swing_attributable_to_shared_mechanism"] = round(excess, 4)
        print(f"\ndifficulty accounts for {baseline:+.1%}, averaged over "
              f"{', '.join(bands['difficulty_baseline_over'])}")
        print("(every quoting configuration is excluded from the baseline, and all_matched as "
              "collinear with qwen32b)")
        print("excess swing not explained by difficulty, per quoting configuration:")
        for n, v in bands["excess_swing_per_quoting_configuration"].items():
            print(f"  {n:22s} {v:+.1%}")
    return bands


def stage_compare():
    """Compare the three configurations on the SAME formulas, and on the full scoreable set.

    WHY BOTH TABLES, AND WHY ONE OF THEM IS A TRAP. The configurations score different numbers of
    formulas, because `qwen32b` only places what it selected. Dividing each configuration's correct
    count by its own denominator compares different formula sets: if the selector prefers formulas
    with long distinctive verbalizations, and the length breakdown says those place best, then its
    accuracy is measured on an easier subset. So:

      COMMON SUBSET   the formulas every configuration placed. The only table from which a sentence
                      of the form "X costs Y points" may be written.
      FULL SCOREABLE  all 257, with a formula a configuration never placed counted against it. The
                      system-level figure, because a formula left unplaced is not a free pass.

    `placer_control` is **not** an upper bound and must not be called a ceiling. It searches M3AV's
    reference words while the configurations search our ASR, so it is a different search space. The
    only ceiling here is the crop-granularity one.
    """
    out = {}
    for c in NO_MODEL_CONFIGS[::-1] + tuple(CONFIGS):
        path = os.path.join(OUT_DIR, f"placement.{c}.json")
        if not os.path.isfile(path):
            if c.startswith("qwen32b_quote"):
                continue          # optional: only present once that configuration has run
            raise SystemExit(f"missing {path}: run --stage score --config {c} first")
        with open(path) as f:
            out[c] = json.load(f)

    def key(r):
        return (r["window_id"], r["gold_index"])
    rows = {c: {key(r): r for r in d["rows"]} for c, d in out.items()}
    scoreable = len(out["placer_control"]["rows"])
    scored = {c: {k for k, r in rs.items() if r["drop_reason"] is None} for c, rs in rows.items()}
    common = set.intersection(*scored.values())

    report = {"generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
              "tolerance_words": TOLERANCE_WORDS, "n_scoreable": scoreable,
              "n_common": len(common), "common_subset": {}, "full_scoreable": {},
              "by_anchor_match_type": {}, "by_split": {}}

    print(f"common subset: {len(common)} of {scoreable} formulas placed by all "
          f"{len(out)} configurations\n")
    print(f"{'configuration':17s} {'common subset':>14s} {'full scoreable':>15s} "
          f"{'over what it placed':>20s}")
    for c in out:
        ok_c = sum(1 for k in common if rows[c][k]["correct"])
        o = out[c]["overall"]
        report["common_subset"][c] = {"correct": ok_c, "n": len(common),
                                      "accuracy": round(ok_c / len(common), 4)}
        report["full_scoreable"][c] = {"correct": o["n_correct"], "n": scoreable,
                                       "accuracy": round(o["n_correct"] / scoreable, 4),
                                       "n_scored": o["n_scored"],
                                       "accuracy_over_scored": o["placement_accuracy_over_scored"]}
        print(f"{c:17s} {ok_c:4d}/{len(common)} {ok_c / len(common):7.1%} "
              f"{o['n_correct']:5d}/{scoreable} {o['n_correct'] / scoreable:7.1%} "
              f"{o['n_scored']:9d} placed {o['placement_accuracy_over_scored']:7.1%}")

    for c in out:
        bt = collections.defaultdict(lambda: [0, 0])
        for r in out[c]["rows"]:
            if r["drop_reason"]:
                continue
            b = bt[r["anchor_match_type"]]
            b[1] += 1
            b[0] += bool(r["correct"])
        report["by_anchor_match_type"][c] = {
            t: {"correct": ok, "n": n, "accuracy": round(ok / n, 4)} for t, (ok, n) in bt.items()}
    print("\nby how the ground truth says the formula was spoken:")
    cols = list(out)
    print(f"{'':20s} " + " ".join(f"{c:>16s}" for c in cols))
    for t in ("fully_spoken", "partially_spoken", "named_reference"):
        cells = []
        for c in cols:
            v = report["by_anchor_match_type"][c].get(t)
            cells.append(f"{v['correct']:3d}/{v['n']:3d} {v['accuracy']:6.1%}" if v else " " * 16)
        print(f"{t:20s} " + " ".join(f"{x:>16s}" for x in cells))

    for c in out:
        report["by_split"][c] = {sp: (out[c][sp] or {}).get("placement_accuracy_over_scored")
                                 for sp in ("dev", "test")}

    if "qwen32b_quote" in out:
        report["circularity_check"] = _circularity_bands(out, rows)
    path = "pipeline/reports/eval-placement-comparison.json"
    with open(path, "w") as f:
        json.dump(report, f, indent=1, ensure_ascii=False)
    print(f"\nwrote {path}")
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m pipeline.eval_placement", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=("select", "score", "compare"), required=True)
    ap.add_argument("--config", choices=ALL_CONFIGS, default="qwen32b")
    ap.add_argument("--anchor-mode", choices=("end", "span"), default=ANCHOR_MODE,
                    help="'end' scores against the hand-labelled anchor_end, which is the only mode "
                         "both splits support; 'span' needs both endpoints and so is dev-only")
    args = ap.parse_args(argv)
    if args.stage == "compare":
        stage_compare()
        return 0
    if args.stage == "select":
        if args.config not in CONFIGS:
            ap.error(f"{args.config} has no selection step; run --stage score directly")
        stage_select(args.config)
    else:
        stage_score(args.config, anchor_mode=args.anchor_mode)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
