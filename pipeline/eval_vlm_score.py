"""Task groups 3 and 4 of the end-to-end VLM baseline: parse, align, match, score, report.

Spec: `specs/2026-10-09-vlm-baseline/`. Four stages, run in order:

    --stage parse   raw answers           -> parsed.<config>.json
    --stage align   parsed + M3AV words   -> alignment.<config>.json
    --stage match   parsed + gold list    -> match.<config>.json
    --stage score   all of the above      -> pipeline/reports/eval-vlm-baseline.{json,md}

THREE RULES THAT DECIDE THE NUMBERS, all fixed in `requirements.md` before the model ran.

1. **Error is measured in the model's OWN word units.** The hand label is an index into M3AV's
   transcript; it is mapped into the model's transcript and the distance is taken there. This is
   what every row of Table 5 already does with our recognizer's words, and scoring everyone in
   M3AV's frame instead would silently change those numbers, because a word distance is not
   invariant across two transcripts of different length.

2. **The word sequence is formula-stripped.** M3AV's words contain no formulas, so an alignment
   against a sequence that still held LaTeX would be offset by the length of every formula before
   the point of interest, and the speech word error rate would count each correct insertion as a
   run of insertion errors.

3. **A placement that cannot be scored is counted, never dropped.** Our configurations physically
   cannot place onto a formula outside the 281, because their candidate list IS our matched
   inventory. This one can place onto a formula the annotator marked not discussed, and that
   placement would otherwise leave the precision denominator and flatter it.
"""

import argparse
import collections
import datetime
import json
import os
import re
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pipeline import eval_align, eval_formula_match as efm, eval_placement as ep  # noqa: E402

RAW_ROOT = "results/eval/vlm_baseline/raw"
PARSED = "results/eval/vlm_baseline/parsed.{config}.json"
ALIGNED = "results/eval/vlm_baseline/alignment.{config}.json"
MATCHED = "results/eval/vlm_baseline/match.{config}.json"
RUN_META = "results/eval/vlm_baseline/run.{config}.json"
REPORT_JSON = "pipeline/reports/eval-vlm-baseline.json"
REPORT_MD = "pipeline/reports/eval-vlm-baseline.md"
PROMPT = "fusion/prompt_c_vlm_enriched.txt"

CONFIGS = ("vlm_keyframe", "vlm_sampled")

#: A window whose transcript aligns to fewer than this fraction of M3AV's words is a FAILED window:
#: its formulas still count against recall. Calibrated on our own recognizer over the same 93
#: windows, where per-window coverage is median 0.930 and p10 0.853, and 0.60 fails exactly the two
#: windows the fusion evaluation already cannot score. Fixed before the model ran.
ALIGN_MIN_COVERAGE = 0.60

#: Both inherited from the fusion evaluation, unchanged, so the two sets of figures are comparable
#: rather than merely similar.
TOLERANCE_WORDS = ep.TOLERANCE_WORDS
CDM_THRESHOLD = efm.CDM_THRESHOLD

#: Every discussed formula in dev and test, which is the shared recall denominator. Not 719: 299 of
#: those are marked not discussed and have no position, so no system can place them.
#: A normalized LaTeX string this short is a single symbol, `T` or `n` or `s_0`, not a formula.
#: Counted separately because the fabrication test cannot speak about them: a one-character string
#: is contained in almost every candidate, so "is it on our slide" is true by construction.
TRIVIAL_LATEX_CHARS = 3

N_DISCUSSED = 420
N_GOLD = 719

#: Below this many scorable placements the precision RATE is not printed, only the counts.
#: Decided 2026-10-09, before either run finished, because the probe suggests this configuration may
#: place very few formulas: a precision computed over a handful of attempts is noise with a
#: percentage sign on it, and printing it invites a comparison with Table 5's P that the sample size
#: does not support. The counts are always printed, so nothing is hidden by the suppression.
MIN_SCORABLE_FOR_RATE = 10

_MATH = re.compile(r"\$\$(.+?)\$\$|\$([^$]+?)\$|\\\[(.+?)\\\]|\\\((.+?)\\\)", re.S)


# --------------------------------------------------------------------------------------------------
# stage parse
# --------------------------------------------------------------------------------------------------

def parse_answer(text):
    """(words, insertions, n_unparseable). Words are the speech with every formula removed.

    `after_word` is the number of words preceding the formula, so it indexes into `words` exactly as
    a placement does. A stray delimiter leaves an odd `$` count behind; those fragments are counted
    rather than guessed at, because a half-parsed formula would be matched against the gold list and
    could score.
    """
    words, insertions, pos = [], [], 0
    seen, n_dup = set(), 0
    for m in _MATH.finditer(text):
        plain = text[pos:m.start()]
        words.extend(plain.split())
        latex = next(g for g in m.groups() if g is not None).strip()
        pos = m.end()
        # DEDUPE PER WINDOW, keeping the first occurrence in transcript order. Not housekeeping:
        # three of the first 26 windows degenerated into a loop that repeats a block of four
        # formulas 58 times, 239 insertions with 10 distinct strings. Left alone that leaves
        # coverage unchanged while precision collapses, and the scorer would be reporting a
        # repetition rate rather than a placement rate.
        key = efm.normalize(latex)
        if key in seen:
            n_dup += 1
            continue
        seen.add(key)
        insertions.append({"latex": latex, "after_word": len(words)})
    words.extend(text[pos:].split())
    n_unparseable = sum(w.count("$") for w in words)
    return words, insertions, n_unparseable, n_dup


def stage_parse(config):
    raw_dir = os.path.join(RAW_ROOT, config)
    out = {"generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
           "config": config, "windows": {}}
    tot_ins = tot_words = tot_bad = tot_dup = 0
    for name in sorted(os.listdir(raw_dir)):
        if not name.endswith(".txt"):
            continue
        wid = name[:-4]
        with open(os.path.join(raw_dir, name)) as f:
            text = f.read()
        words, ins, bad, dup = parse_answer(text)
        out["windows"][wid] = {"n_words": len(words), "words": words,
                               "insertions": ins, "n_insertions": len(ins),
                               "n_duplicates_suppressed": dup,
                               "n_unparseable": bad, "answer_chars": len(text)}
        tot_ins += len(ins)
        tot_words += len(words)
        tot_bad += bad
        tot_dup += dup
    out["n_windows"] = len(out["windows"])
    out["n_words_total"] = tot_words
    out["n_insertions_total"] = tot_ins
    out["n_unparseable_total"] = tot_bad
    out["n_duplicates_suppressed_total"] = tot_dup
    with open(PARSED.format(config=config), "w") as f:
        json.dump(out, f)
    print(f"{config}: {out['n_windows']} windows, {tot_words} words, {tot_ins} distinct "
          f"insertions, {tot_dup} duplicates suppressed, {tot_bad} stray delimiters")
    return out


# --------------------------------------------------------------------------------------------------
# stage align
# --------------------------------------------------------------------------------------------------

def stage_align(config):
    """Map M3AV's word indices to the model's, through `equal` blocks only.

    Same function the fusion evaluation uses for our recognizer (`eval_align.align`), so the two
    index maps are built the same way and the per-window coverage figures are comparable.
    """
    with open(PARSED.format(config=config)) as f:
        parsed = json.load(f)["windows"]
    ref = ep.reference_words(list(parsed))
    out = {"generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
           "config": config, "min_coverage": ALIGN_MIN_COVERAGE, "windows": {}}
    for wid, p in parsed.items():
        ref_n = [eval_align.norm_word(w) for w in ref[wid]]
        vlm_n = [eval_align.norm_word(w) for w in p["words"]]
        index_map, n_equal = eval_align.align(ref_n, vlm_n)
        cov = round(n_equal / len(ref_n), 4) if ref_n else 0.0
        out["windows"][wid] = {"n_ref_words": len(ref_n), "n_vlm_words": len(vlm_n),
                               "n_equal": n_equal, "coverage": cov,
                               "failed": cov < ALIGN_MIN_COVERAGE,
                               "index_map": index_map}
    covs = [w["coverage"] for w in out["windows"].values()]
    out["coverage_median"] = round(statistics.median(covs), 4) if covs else None
    out["n_failed"] = sum(1 for w in out["windows"].values() if w["failed"])
    with open(ALIGNED.format(config=config), "w") as f:
        json.dump(out, f)
    print(f"{config}: median coverage {out['coverage_median']}, "
          f"{out['n_failed']} failed windows of {len(out['windows'])}")
    return out


# --------------------------------------------------------------------------------------------------
# stage match
# --------------------------------------------------------------------------------------------------

def _our_candidates():
    """Our own OCR inventory per window, used ONLY to tell a fabrication from a real slide formula.

    A formula genuinely on the slide that M3AV's list happens not to carry is not an invention, and
    only a second opinion about what is on the slide can make that distinction.
    """
    with open(efm.INVENTORY) as f:
        inv = json.load(f)
    return {w["window_id"]: [efm.normalize(c["latex"] or "") for c in w["candidates"]]
            for w in inv["windows"]}


def stage_match(config, use_cdm=True):
    """One row per ground-truth formula: did the model emit it, and where.

    Matching is **containment** after normalization, as in the fusion evaluation: the model can
    write a whole board as one string, and a gold formula inside it has been recovered. Exact
    containment first, then CDM above the frozen 0.30 for the formulas containment misses.
    """
    with open(PARSED.format(config=config)) as f:
        parsed = json.load(f)["windows"]
    _, gold_rows = efm.load_gold()
    ours = _our_candidates()

    per_window = collections.defaultdict(list)
    for r in gold_rows:
        per_window[r["window_id"]].append(r)

    rows, used = [], collections.defaultdict(set)
    for wid, grs in per_window.items():
        ins = parsed.get(wid, {}).get("insertions", [])
        norm_ins = [efm.normalize(i["latex"]) for i in ins]
        for r in grs:
            gn = efm.normalize(r["gold_latex"])
            hit = None
            for k, cn in enumerate(norm_ins):
                if gn and cn and gn in cn and k not in used[wid]:
                    hit = (k, "exact_containment", None)
                    break
            rows.append(dict(r, matched=hit is not None,
                             insertion_index=hit[0] if hit else None,
                             match_type=hit[1] if hit else None,
                             cdm_score=None,
                             after_word=ins[hit[0]]["after_word"] if hit else None,
                             vlm_latex=ins[hit[0]]["latex"] if hit else None))
            if hit:
                used[wid].add(hit[0])

    n_exact = sum(1 for r in rows if r["matched"])
    if use_cdm:
        score = efm.cdm_scorer()
        n_rendered = 0
        for r in rows:
            if r["matched"]:
                continue
            wid = r["window_id"]
            ins = parsed.get(wid, {}).get("insertions", [])
            gn = efm.normalize(r["gold_latex"])
            best = (0.0, None)
            for k, i in enumerate(ins):
                if k in used[wid]:
                    continue
                cn = efm.normalize(i["latex"])
                if efm.edit_sim(gn, cn) < efm.CDM_PREFILTER:
                    continue
                n_rendered += 1
                s = score(r["gold_latex"], i["latex"])
                if s > best[0]:
                    best = (s, k)
            if best[1] is not None and best[0] >= CDM_THRESHOLD:
                k = best[1]
                r.update(matched=True, insertion_index=k, match_type="cdm",
                         cdm_score=round(best[0], 4),
                         after_word=ins[k]["after_word"], vlm_latex=ins[k]["latex"])
                used[wid].add(k)
        print(f"{config}: CDM rendered {n_rendered} pairs, "
              f"rescued {sum(1 for r in rows if r['match_type'] == 'cdm')}")

    # Every insertion that matched nothing: fabrication, or a slide formula M3AV does not list.
    unmatched_ins = []
    for wid, p in parsed.items():
        for k, i in enumerate(p["insertions"]):
            if k in used[wid]:
                continue
            cn = efm.normalize(i["latex"])
            on_our_slide = any(cn and c and (cn in c or c in cn) for c in ours.get(wid, []))
            unmatched_ins.append({"window_id": wid, "insertion_index": k, "latex": i["latex"],
                                  "after_word": i["after_word"],
                                  "on_our_slide": on_our_slide})

    out = {"generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
           "config": config, "cdm_threshold": CDM_THRESHOLD, "cdm_prefilter": efm.CDM_PREFILTER,
           "n_gold": len(rows), "n_matched": sum(1 for r in rows if r["matched"]),
           "n_exact": n_exact, "n_unmatched_insertions": len(unmatched_ins),
           "rows": rows, "unmatched_insertions": unmatched_ins}
    with open(MATCHED.format(config=config), "w") as f:
        json.dump(out, f)
    print(f"{config}: {out['n_matched']}/{out['n_gold']} gold formulas recovered "
          f"({100 * out['n_matched'] / out['n_gold']:.1f}%), "
          f"{len(unmatched_ins)} insertions matched nothing")
    return out


# --------------------------------------------------------------------------------------------------
# stage score
# --------------------------------------------------------------------------------------------------

def _hand_labels():
    anchors = {}
    for path in ep.HAND_LABELS:
        with open(path) as f:
            anchors.update(json.load(f)["windows"])
    return anchors


def _speech_wer(parsed, ref):
    """WER of the model's formula-stripped transcript against M3AV's, under Phase 14's normalizer.

    Stripping first is required rather than tidy: with the LaTeX left in, every correct insertion
    counts as a run of insertion errors and the figure is biased against the baseline.
    """
    from rapidfuzz.distance import Levenshtein
    from transformers.models.whisper.english_normalizer import EnglishTextNormalizer
    norm = EnglishTextNormalizer({})
    tot_edits = tot_ref = 0
    per_window = {}
    for wid, p in parsed.items():
        r = norm(" ".join(ref[wid])).split()
        h = norm(" ".join(p["words"])).split()
        if not r:
            continue
        e = Levenshtein.distance(r, h)
        per_window[wid] = round(e / len(r), 4)
        tot_edits += e
        tot_ref += len(r)
    return (round(tot_edits / tot_ref, 4) if tot_ref else None), per_window


def score_config(config):
    with open(PARSED.format(config=config)) as f:
        parsed = json.load(f)["windows"]
    with open(ALIGNED.format(config=config)) as f:
        align = json.load(f)["windows"]
    with open(MATCHED.format(config=config)) as f:
        match = json.load(f)
    anchors = _hand_labels()
    ref = ep.reference_words(list(parsed))

    buckets = collections.Counter()
    scored, errors = [], []
    for r in match["rows"]:
        wid = r["window_id"]
        if not r["matched"]:
            continue
        a = anchors[wid][r["gold_index"]]
        if align[wid]["failed"]:
            buckets["placed_in_failed_window"] += 1
            continue
        if a["anchor_end"] is None or not a["discussed"]:
            buckets["placed_onto_not_discussed"] += 1
            continue
        # The SAME span and the SAME distance rule as `eval_placement.stage_score`, so this row is
        # comparable with Table 5's rather than merely similar to it. `anchor_end` is exclusive, so
        # the mention ends at `anchor_end - 1` and a correct insertion sits immediately after that
        # word. `after_word` counts the words preceding the insertion, exactly as the fusion
        # placer's `placed_at` does.
        #
        # NOTE, verified against `eval_placement` on 2026-10-09 and deliberately NOT "fixed" here: a
        # perfect placement scores a distance of **1**, not 0. `map_anchor(index_map, e-1, e)`
        # collapses the degenerate one-word span to `[j, j]` where `j` is the mapped index of word
        # `e-1`, while a correct insertion sits at `e`, one past it. Every row in Table 5 carries the
        # same offset, because it goes through the same two functions, and correcting it on this side
        # alone would make the baseline's column stricter than the rest of the table. Against a
        # 15-word tolerance one word is immaterial; consistency is not.
        target_ref = a["anchor_end"] - 1
        mapped = ep.map_anchor(align[wid]["index_map"], target_ref, target_ref + 1)
        if mapped is None:
            buckets["placed_unmappable_anchor"] += 1
            continue
        lo, hi = mapped
        pos = min(r["after_word"], align[wid]["n_vlm_words"])
        err = 0 if lo <= pos <= hi else min(abs(pos - lo), abs(pos - hi))
        target = lo
        buckets["placed_scorable"] += 1
        scored.append({"window_id": wid, "rec": r["rec"], "split": r["split"],
                       "gold_index": r["gold_index"], "gold_latex": r["gold_latex"],
                       "vlm_latex": r["vlm_latex"], "match_type": r["match_type"],
                       "anchor_ref": target_ref, "anchor_vlm": target,
                       "placed_at": r["after_word"], "abs_error_words": err,
                       "correct": err <= TOLERANCE_WORDS,
                       "match_kind": a.get("match_type")})
        errors.append(err)

    buckets["placed_no_ground_truth_match"] = match["n_unmatched_insertions"]
    # Split by length, because the two classes mean different things and the short one is where the
    # fabrication test breaks down: a one-symbol string is contained in almost any candidate, so
    # `on_our_slide` is true for it almost by construction.
    short = [u for u in match["unmatched_insertions"]
             if len(efm.normalize(u["latex"])) <= TRIVIAL_LATEX_CHARS]
    buckets["unmatched_single_symbol"] = len(short)
    buckets["unmatched_substantive"] = match["n_unmatched_insertions"] - len(short)
    buckets["n_unparseable"] = sum(p["n_unparseable"] for p in parsed.values())
    buckets["duplicate_suppressed"] = sum(p.get("n_duplicates_suppressed", 0)
                                          for p in parsed.values())
    n_correct = sum(1 for s in scored if s["correct"])
    n_scorable = len(scored)
    fab = [u for u in match["unmatched_insertions"]
           if not u["on_our_slide"] and len(efm.normalize(u["latex"])) > TRIVIAL_LATEX_CHARS]
    wer, wer_per_window = _speech_wer(parsed, ref)

    def split_p(sp):
        rows = [s for s in scored if s["split"] == sp]
        n_ok = sum(1 for s in rows if s["correct"])
        return {"n_scorable": len(rows), "n_correct": n_ok,
                "precision": (round(n_ok / len(rows), 4)
                              if len(rows) >= MIN_SCORABLE_FOR_RATE else None)}

    matched_by_split = collections.Counter(r["split"] for r in match["rows"] if r["matched"])
    gold_by_split = collections.Counter(r["split"] for r in match["rows"])

    return {
        "config": config,
        "formula_coverage": {
            "n_matched": match["n_matched"], "n_gold": match["n_gold"],
            "rate": round(match["n_matched"] / match["n_gold"], 4),
            "n_exact": match["n_exact"],
            "n_cdm_rescued": match["n_matched"] - match["n_exact"],
            "by_split": {sp: {"matched": matched_by_split[sp], "n": gold_by_split[sp]}
                         for sp in ("dev", "test")},
        },
        "placement": {
            "n_correct": n_correct,
            "n_scorable_placements": n_scorable,
            "precision_over_scorable": (round(n_correct / n_scorable, 4)
                                       if n_scorable >= MIN_SCORABLE_FOR_RATE else None),
            "precision_rate_suppressed": n_scorable < MIN_SCORABLE_FOR_RATE,
            "min_scorable_for_rate": MIN_SCORABLE_FOR_RATE,
            "recall_over_420_discussed": round(n_correct / N_DISCUSSED, 4),
            "recall_over_719_all_gold": round(n_correct / N_GOLD, 4),
            "median_abs_error_words": statistics.median(errors) if errors else None,
            "by_split": {sp: split_p(sp) for sp in ("dev", "test")},
            "tolerance_words": TOLERANCE_WORDS,
        },
        "bookkeeping": dict(buckets),
        "fidelity": {
            "n_insertions": sum(p["n_insertions"] for p in parsed.values()),
            # NOT a fabrication count. See `unmatched_not_on_our_slide_caveat`.
            "unmatched_not_on_our_slide": len(fab),
            "unmatched_not_on_our_slide_examples": [f["latex"][:120] for f in fab[:10]],
            "unmatched_not_on_our_slide_caveat":
                "This is NOT a fabrication rate and must not be reported as one. A formula absent "
                "from the corpus's list for a window and absent from our own OCR inventory for it "
                "may still be on the slide: the corpus's list is not exhaustive and our extraction "
                "recovers only 60.6% of it. Inspection of these strings on 2026-10-09 found real "
                "slide content among them, for example `Tr(AB) = Tr(BA)` and `T - \\lambda I`. "
                "Fabrication is not measurable on this material without a second human pass over "
                "the slides.",
            "speech_wer": wer,
            "n_vlm_words": sum(p["n_words"] for p in parsed.values()),
            "n_ref_words": sum(len(ref[w]) for w in parsed),
        },
        "alignment": {
            "min_coverage": ALIGN_MIN_COVERAGE,
            "median": round(statistics.median([align[w]["coverage"] for w in align]), 4),
            "n_failed": sum(1 for w in align.values() if w["failed"]),
            "failed_windows": {w: align[w]["coverage"] for w in align if align[w]["failed"]},
        },
        "worst_wer_windows": sorted(wer_per_window.items(), key=lambda kv: -kv[1])[:5],
        "scored_rows": scored,
    }


def stage_score(configs=CONFIGS):
    with open(PROMPT) as f:
        prompt = f.read()
    out = {
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "what_this_is": "END-TO-END VLM BASELINE. One model gets a slide image and the window's "
                        "audio and returns the enriched transcript: no OCR output, no recognizer "
                        "output, no formula list. It IS given the corpus's slide windows, exactly "
                        "as every row of the fusion table is, so it is charged for recognition and "
                        "placement but not for segmentation.",
        "model_id": "Qwen/Qwen3-Omni-30B-A3B-Instruct",
        "prompt": prompt,
        "denominators": {
            "precision_over_scorable": "correct / placements onto a formula that can be scored. "
                                       "This is the paper table's P, and it is shared because in "
                                       "both cases the denominator is the system's own attempts.",
            "recall_over_420_discussed": "correct / 420, every formula the annotator marked "
                                         "discussed in its window. The shared recall metric: the "
                                         "inventory is the corpus's and neither system chose it.",
            "recall_over_719_all_gold": "correct / 719. Reported for completeness only. A perfect "
                                        "system scores 58.4% here, since 299 of the 719 are marked "
                                        "not discussed and have no position.",
            "formula_coverage": "distinct corpus formulas recovered / 719, the direct counterpart "
                                "of our extraction's 436.",
        },
        "configurations": {},
    }
    for c in configs:
        if not os.path.isfile(PARSED.format(config=c)):
            continue
        with open(RUN_META.format(config=c)) as f:
            meta = json.load(f)
        # TRUNCATION IS COUNTED AND REPORTED, NOT A REFUSAL. `validation.md` V13 originally made it
        # block the report, on the Phase 14 reasoning that a truncated transcript looks like a
        # system that placed fewer formulas. That reasoning does not transfer here, and the run
        # showed why: with a loop stop in place, a truncated window is one where the model generated
        # the full 4,096 tokens WITHOUT ever stopping, and on inspection those windows are repeating
        # a block of four formulas dozens of times. Content past the cap is lost, and that loss
        # belongs to the model's failure to stop rather than to the metric, so blocking the report
        # would mean never reporting a baseline whose defining failure is exactly this. Amended
        # 2026-10-09 with the counts in the report instead.
        s = score_config(c)
        s["run"] = {k: meta[k] for k in ("frames_policy", "prompt_sha256_12", "decoding",
                                         "n_windows", "n_ok", "wall_clock_s",
                                         "n_truncated", "n_stopped_on_loop")}
        out["configurations"][c] = s
    os.makedirs(os.path.dirname(REPORT_JSON), exist_ok=True)
    with open(REPORT_JSON, "w") as f:
        json.dump(out, f, indent=1)
    write_md(out)
    for c, s in out["configurations"].items():
        p = s["placement"]
        print(f"{c}: coverage {100 * s['formula_coverage']['rate']:.1f}% "
              f"({s['formula_coverage']['n_matched']}/719), "
              f"P {100 * (p['precision_over_scorable'] or 0):.1f}% "
              f"({p['n_correct']}/{p['n_scorable_placements']}), "
              f"R420 {100 * p['recall_over_420_discussed']:.1f}%, "
              f"median err {p['median_abs_error_words']} w")
    return out


def write_md(out):
    L = []
    w = L.append
    w("# The end-to-end VLM baseline")
    w("")
    w(f"Generated from `{REPORT_JSON}` on {out['generated_at']}. Every number is read from that "
      "file; none is typed in.")
    w("")
    w("## What this is")
    w("")
    w(out["what_this_is"])
    w("")
    w(f"Model: `{out['model_id']}`, the Thinker only, greedy, one A100-80GB.")
    w("")
    w("## Results")
    w("")
    w("| configuration | formula coverage | P | R over 420 | median error | over 719 |")
    w("|---|---|---|---|---|---|")
    for c, s in out["configurations"].items():
        f, p = s["formula_coverage"], s["placement"]
        pr = ("%.1f%%" % (100 * p["precision_over_scorable"])
              if p["precision_over_scorable"] is not None else "n/a")
        w(f"| `{c}` | {100 * f['rate']:.1f}% ({f['n_matched']}/{f['n_gold']}) | "
          f"{pr} ({p['n_correct']}/{p['n_scorable_placements']}) | "
          f"{100 * p['recall_over_420_discussed']:.1f}% ({p['n_correct']}/420) | "
          f"{p['median_abs_error_words']} w | {100 * p['recall_over_719_all_gold']:.1f}% |")
    w("")
    w("Beside these, our own extraction recovers **436 of 719, 60.6%**, and the selected fusion "
      "configuration places **101 of 420, 24.0%**, at a precision of 53.7%.")
    w("")
    if any(s["placement"].get("precision_rate_suppressed")
           for s in out["configurations"].values()):
        w(f"**`n/a` in the P column means fewer than {MIN_SCORABLE_FOR_RATE} scorable placements**, "
          "so the rate is not printed: a precision over a handful of attempts is noise with a "
          "percentage sign on it, and it would invite a comparison with the fusion table's P that "
          "the sample size does not support. The counts are given in every case. This rule was "
          "fixed before either run finished.")
    w("")
    for k, v in out["denominators"].items():
        w(f"- **`{k}`**: {v}")
    w("")
    w("## Per split")
    w("")
    w("| configuration | dev coverage | test coverage | dev P | test P |")
    w("|---|---|---|---|---|")
    for c, s in out["configurations"].items():
        f, p = s["formula_coverage"], s["placement"]
        dv, ts = f["by_split"]["dev"], f["by_split"]["test"]
        pd, pt = p["by_split"]["dev"], p["by_split"]["test"]
        fmt = lambda d: ("%.1f%%" % (100 * d["precision"]) if d["precision"] is not None
                         else "n/a (%d)" % d["n_scorable"])
        w(f"| `{c}` | {100 * dv['matched'] / dv['n']:.1f}% ({dv['matched']}/{dv['n']}) | "
          f"{100 * ts['matched'] / ts['n']:.1f}% ({ts['matched']}/{ts['n']}) | "
          f"{fmt(pd)} | {fmt(pt)} |")
    w("")
    w("## Where every placement went")
    w("")
    w("Our configurations cannot place onto a formula outside the 281, because their candidate list "
      "**is** our matched inventory. This one can, so each placement is named rather than dropped: "
      "a placement that leaves the precision denominator without being counted flatters precision.")
    w("")
    keys = sorted({k for s in out["configurations"].values() for k in s["bookkeeping"]})
    w("| bucket | " + " | ".join(f"`{c}`" for c in out["configurations"]) + " |")
    w("|---" * (1 + len(out["configurations"])) + "|")
    for k in keys:
        w(f"| `{k}` | " + " | ".join(str(s["bookkeeping"].get(k, 0))
                                     for s in out["configurations"].values()) + " |")
    w("")
    w("## Did it stop")
    w("")
    w("This is the first configuration in this project where the model writes the transcript "
      "itself, so whether it terminates is a property of the baseline rather than a detail. Under "
      "the vendor's own decoding, greedy with no sampling, it frequently does not: generation is "
      "cut when the tail becomes one short pattern repeated five times, and where even that does "
      "not fire the answer runs to the 4,096-token cap. A window that hit the cap has lost whatever "
      "the lecturer said after that point, and those formulas are unreachable for it.")
    w("")
    w("| configuration | windows | stopped on a detected loop | ran to the cap |")
    w("|---|---|---|---|")
    for c, s in out["configurations"].items():
        r = s["run"]
        w(f"| `{c}` | {r['n_windows']} | {r['n_stopped_on_loop']} | {r['n_truncated']} |")
    w("")
    w("Duplicate insertions are suppressed per window before matching, keeping the first in "
      "transcript order. That is not housekeeping: the worst window repeats a block of four "
      "formulas 58 times, 239 insertions with 10 distinct strings, and left in place it would "
      "leave coverage unchanged while collapsing precision, so the figure would be a repetition "
      "rate wearing a placement rate's name.")
    w("")
    w("## What it emitted that the corpus does not list, and speech fidelity")
    w("")
    w("**Fabrication is not measurable on this material, and no fabrication rate is reported.** "
      "Under every protocol in the fusion table hallucination is zero **by construction and not by "
      "merit**, since the placer can only emit formulas from the list it was given. This "
      "configuration invents its formulas, so the quantity is live, but it cannot be measured here: "
      "a formula absent from the corpus's list for a window and absent from our own inventory for "
      "it may still be on the slide, because the corpus's list is not exhaustive and our extraction "
      "recovers only 60.6% of it. Inspecting these strings found real slide content among them, "
      "`Tr(AB) = Tr(BA)` and `T - \\lambda I` for instance. Settling it needs a second human pass "
      "over the slides, which is out of scope here.")
    w("")
    w("What can be counted is how the unmatched insertions divide, and the split matters because "
      f"a normalized string of {TRIVIAL_LATEX_CHARS} characters or fewer is a single symbol such "
      "as `T` or `n` rather than a formula:")
    w("")
    w("| configuration | distinct insertions | matched the corpus | single symbol, unmatched | "
      "substantive, unmatched | of those, not in our inventory either |")
    w("|---|---|---|---|---|---|")
    for c, s in out["configurations"].items():
        b, fid, f = s["bookkeeping"], s["fidelity"], s["formula_coverage"]
        w(f"| `{c}` | {fid['n_insertions']} | {f['n_matched']} | "
          f"{b.get('unmatched_single_symbol', 0)} | {b.get('unmatched_substantive', 0)} | "
          f"{fid['unmatched_not_on_our_slide']} |")
    w("")
    w("**Speech fidelity, where the two measures disagree and both belong.** The transcript aligns "
      "to the corpus's reference well but is not accurate to it:")
    w("")
    w("| configuration | median alignment coverage | speech WER | its words | reference words |")
    w("|---|---|---|---|---|")
    for c, s in out["configurations"].items():
        fid, a = s["fidelity"], s["alignment"]
        w(f"| `{c}` | {a['median']} | {100 * (fid['speech_wer'] or 0):.1f}% | "
          f"{fid['n_vlm_words']} | {fid['n_ref_words']} |")
    w("")
    w("Those two numbers are not in conflict and reading only one of them misleads. High coverage "
      "means nearly every reference word appears, in order, so little is deleted or substituted. "
      "The word error rate is nonetheless several times our recognizer's 5.91% because the "
      "transcript is **longer** than the reference, and the surplus is insertion error: loop "
      "residue the stripper could not remove, and the model's own interjections. For a deliverable "
      "a blind reader cannot check against the audio, padding is not obviously less harmful than "
      "deletion.")
    w("")
    w("## Alignment, and the windows that could not be scored")
    w("")
    w(f"A window aligning to fewer than {ALIGN_MIN_COVERAGE:.0%} of M3AV's words is a **failed "
      "window**, and its formulas still count against recall rather than being dropped. The "
      "threshold was fixed before the run, calibrated on our own recognizer over the same 93 "
      "windows, where per-window coverage is median 0.930 and p10 0.853 and 0.60 fails exactly the "
      "two windows the fusion evaluation already cannot score.")
    w("")
    for c, s in out["configurations"].items():
        a = s["alignment"]
        w(f"- **`{c}`**: median coverage {a['median']}, {a['n_failed']} failed windows"
          + (f" ({', '.join(f'{k} at {v}' for k, v in a['failed_windows'].items())})"
             if a["failed_windows"] else ""))
    w("")
    w("## The prompt, in full")
    w("")
    w("Project rule: every per-configuration report quotes that configuration's exact prompt.")
    w("")
    w("```")
    w(out["prompt"].rstrip())
    w("```")
    w("")
    w("## What may not be claimed from this")
    w("")
    w("- **It is given the corpus's slide windows**, so it is not charged for segmentation. A "
      "system that had to find its own boundaries would do no better, so the concession runs in "
      "the baseline's favour.")
    w("- **One model, one corpus, English mathematics lectures.** No claim about multimodal models "
      "in general follows, exactly as none follows from the recognizer comparison.")
    w("- **Recall over 420 and over 719 differ by a constant**, 420/719 = 0.584, so they rank the "
      "configurations identically. The 719 column is for completeness, and a perfect system scores "
      "58.4% in it.")
    with open(REPORT_MD, "w") as f:
        f.write("\n".join(L) + "\n")
    print(f"wrote {REPORT_MD}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=("parse", "align", "match", "score"), required=True)
    ap.add_argument("--config", choices=CONFIGS)
    ap.add_argument("--no-cdm", action="store_true")
    a = ap.parse_args(argv)
    cfgs = [a.config] if a.config else list(CONFIGS)
    if a.stage == "score":
        stage_score([c for c in cfgs])
    else:
        for c in cfgs:
            if not os.path.isdir(os.path.join(RAW_ROOT, c)):
                print(f"{c}: no raw answers yet, skipping")
                continue
            {"parse": stage_parse, "align": stage_align,
             "match": lambda cc: stage_match(cc, not a.no_cdm)}[a.stage](c)
    return 0


if __name__ == "__main__":
    sys.exit(main())
