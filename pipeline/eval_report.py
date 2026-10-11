"""Task group 4: assemble every figure of the fusion-isolating evaluation into one report.

    python -m pipeline.eval_report

Spec: `specs/2026-10-07-fusion-isolating-eval/`, task group 4.

**Goal.** Read the gate, the placement files and the comparison, and write
`pipeline/reports/eval-fusion-isolating.{json,md}`: the figures with every denominator named in the
field that holds them, and the written result with its caveats, so a later phase or the paper quotes
this file rather than recomputing anything.

WHAT THIS REPORT IS, STATED ONCE AND IN THE FIRST PARAGRAPH OF THE OUTPUT. It is
**fusion-isolating**. Window construction is M3AV's on both sides, so it cannot carry
`specs/evaluation.md` §2's "no human against human" claim. Three things are read from M3AV, and the
count bounds what the figure measures: the window boundaries, their transcript used **only** as the
coordinate frame the hand-labelled anchors are expressed in, and the ground-truth formula list.
What is under test is our ASR, our formula extraction and our fusion.

THE GROUND TRUTH IS THE AUTHOR'S HAND LABELS AND NOTHING ELSE. No value from Llama's draft enters any
metric. Llama's quote is read in one place, the circularity diagnostic, where it only decides which
half of a split a row falls into.
"""
import argparse
import datetime
import json
import os
import statistics
import sys

OUT_DIR = "results/eval/fusion_isolating"
REPORT_JSON = "pipeline/reports/eval-fusion-isolating.json"
REPORT_MD = "pipeline/reports/eval-fusion-isolating.md"
#: The paper's table, emitted here so the Overleaf copy is never retyped. It is copied to
#: `overleaf/assets/fusion-table.tex`, which `results.tex` inputs.
REPORT_TEX = "pipeline/reports/eval-fusion-isolating-table.tex"
COMPARISON = "pipeline/reports/eval-placement-comparison.json"

#: Order matters: the two controls first, since they are the decomposition the rest is read against,
#: then the framework configurations in the order they were built.
CONTROLS = ("placer_control", "all_matched")
FRAMEWORK = ("qwen32b", "qwen32b_quote", "qwen32b_quote15", "qwen32b_quote15ne")
ALL = CONTROLS + FRAMEWORK
#: Chosen by the author on 2026-10-08: best on the `/ placeable` denominator and carrying essentially no
#: circularity. `qwen32b_quote` leads `/ placed` but places the fewest formulas and borrows ten
#: points of its swing from agreement with the draft the annotator post-edited.
HEADLINE = "qwen32b_quote15"

LABEL = {
    "placer_control": "control: M3AV's formula searched in M3AV's own words",
    "all_matched": "ours, no model: every matched candidate placed",
    "qwen32b": "ours, Qwen selects by number, script verbalizes and matches",
    "qwen32b_quote": "ours, Qwen selects and quotes, 3 to 8 words",
    "qwen32b_quote15": "ours, Qwen selects and quotes, 15 words",
    "qwen32b_quote15ne": "ours, Qwen selects and quotes, 15 words, anti-echo guard",
}


def _f1(precision, recall):
    """Harmonic mean, computed from the rates rather than the counts so it matches the table.

    Null when either side is null, which happens for a split a configuration never placed in.
    """
    if precision is None or recall is None or precision + recall == 0:
        return None
    return round(2 * precision * recall / (precision + recall), 4)


def load():
    with open(os.path.join(OUT_DIR, "formula_match.final.json")) as f:
        match = json.load(f)
    with open(os.path.join(OUT_DIR, "formula_inventory.json")) as f:
        inv = json.load(f)
    with open(COMPARISON) as f:
        comp = json.load(f)
    place = {}
    for c in ALL:
        with open(os.path.join(OUT_DIR, f"placement.{c}.json")) as f:
            place[c] = json.load(f)
    return match, inv, comp, place


def quote_stats(place):
    """Per quoting configuration: how long its quotes are, how they resolved, and how many echo.

    An echo is counted only among quotes the floor REJECTED, and only when the quote is closer to
    the formula's spoken-form hint than to any span of our transcript. Both conditions matter: a
    quote that genuinely appears in the speech resolves and never enters the pool, and a correct
    quote of a lecturer reading a formula aloud naturally resembles that formula's spoken form, so
    resemblance alone would overcount.
    """
    sys.path.insert(0, os.path.abspath("."))
    sys.path.insert(0, os.path.abspath("fusion"))
    import verbalize as V
    from rapidfuzz.fuzz import ratio
    from pipeline.eval_placement import load_inputs, transcript_of, earliest_best_window
    _, cands, windows, _, _ = load_inputs()
    out = {}
    for c in FRAMEWORK:
        if place[c].get("protocol") != "edit_script":
            continue
        with open(os.path.join(OUT_DIR, f"selection.{c}.json")) as f:
            sel = json.load(f)
        lens, echo, rejected = [], 0, 0
        for wid, w in sel["windows"].items():
            text = transcript_of(windows[wid])
            lo = [x.lower() for x in text.split()]
            for k, q in (w.get("quotes") or {}).items():
                ql = " ".join((q or "").split())
                if not ql:
                    continue
                lens.append(len(ql.split()))
                if ql.lower() in text.lower():
                    continue
                _, best = earliest_best_window(ql.lower().split(), lo)
                if best >= 0.85:
                    continue
                rejected += 1
                hint = " ".join(V.verbalize(cands[wid][int(k)])[:18])
                if hint and ratio(ql.lower(), hint.lower()) / 100.0 > best:
                    echo += 1
        lens.sort()
        out[c] = {"prompt_sha256_12": sel["prompt_sha256_12"],
                  "n_quotes": len(lens),
                  "mean_words": round(statistics.mean(lens), 1),
                  "median_words": statistics.median(lens),
                  "max_words": lens[-1],
                  "n_under_3_words": sum(1 for x in lens if x < 3),
                  "resolution": place[c]["proxies"]["quote_resolution"],
                  "n_rejected": rejected,
                  "n_hint_echoes": echo,
                  "echo_rate_of_all_quotes": round(echo / len(lens), 4)}
    return out


def n_discussed():
    """How many ground-truth formulas the annotator marked discussed, with a position: **420**.

    THE SHARED RECALL DENOMINATOR for comparing this framework with a system that does its own
    extraction, chosen by the author on 2026-10-09. It is the corpus's own inventory filtered by the
    annotation, so neither system chose it, and unlike 719 it is achievable: 299 of the 719 are
    marked not discussed and have no position, so no system can place them correctly, and including
    them would put 42% unreachable mass in the denominator.

    Counted from the hand labels rather than written down, so a relabelled worksheet moves it.
    """
    from pipeline import eval_placement as ep
    n = 0
    for path in ep.HAND_LABELS:
        with open(path) as f:
            for formulas in json.load(f)["windows"].values():
                n += sum(1 for a in formulas if a.get("anchor_end") is not None)
    return n


def build():
    match, inv, comp, place = load()
    n_gold, n_matched = match["n_gold"], match["n_matched"]
    n_placeable = place["placer_control"]["overall"]["n_scoreable"]
    n_disc = n_discussed()

    recs = sorted({r["rec"] for r in match["rows"]})
    assert all(r.startswith("MLS-") for r in recs), f"a non-MLS lecture reached the report: {recs}"

    configs = {}
    for c in ALL:
        p = place[c]
        o = p["overall"]
        configs[c] = {
            "label": LABEL[c], "protocol": p.get("protocol"), "model": p.get("model"),
            "prompt_sha256_12": p.get("prompt_sha256_12"),
            "n_placed": o["n_scored"],
            "placement_attempt_rate_over_placeable": round(o["n_scored"] / n_placeable, 4),
            "n_correct": o["n_correct"],
            # The paper calls these P and R. Both names are kept: `accuracy_over_*` because
            # earlier artifacts and the spec reference them, `placement_precision` and
            # `placement_recall` because that is the vocabulary the table and the prose use. They
            # are the same two numbers, not two measurements.
            "accuracy_over_placed": o["placement_accuracy_over_scored"],
            "accuracy_over_placeable": round(o["n_correct"] / n_placeable, 4),
            "placement_precision": o["placement_accuracy_over_scored"],
            "placement_recall": round(o["n_correct"] / n_placeable, 4),
            "placement_f1": _f1(o["placement_accuracy_over_scored"],
                                o["n_correct"] / n_placeable),
            "accuracy_over_matched": round(o["n_correct"] / n_matched, 4),
            "accuracy_over_all_gold": round(o["n_correct"] / n_gold, 4),
            # THE SHARED COLUMN. Correct over every formula the annotator marked discussed, which
            # is the one placement denominator a system doing its own extraction can also be
            # measured over. See `n_discussed()`.
            "recall_over_discussed": round(o["n_correct"] / n_disc, 4),
            "median_abs_error_words": o["median_abs_distance"],
            "dev": {"n_placed": p["dev"]["n_scored"], "n_correct": p["dev"]["n_correct"],
                    "accuracy_over_placed": p["dev"]["placement_accuracy_over_scored"]},
            "test": {"n_placed": p["test"]["n_scored"], "n_correct": p["test"]["n_correct"],
                     "accuracy_over_placed": p["test"]["placement_accuracy_over_scored"]},
            "drop_reasons": o["drop_reasons"],
            "n_placements_outside_the_placeable_set": (
                p["proxies"].get("n_selected_placed", o["n_scored"]) - o["n_scored"]),
        }
        d, t = configs[c]["dev"], configs[c]["test"]
        if d["accuracy_over_placed"] is not None and t["accuracy_over_placed"] is not None:
            configs[c]["dev_minus_test"] = round(
                d["accuracy_over_placed"] - t["accuracy_over_placed"], 4)

    payload = {
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "what_this_is": (
            "FUSION-ISOLATING. Window construction is M3AV's on both sides, so this cannot carry "
            "specs/evaluation.md section 2's 'no human against human' claim."),
        "m3av_inputs": [
            "the window boundaries, results/fusion/step_01_gold/gold_windows.json, 494 MLS windows",
            "M3AV's transcript, data/kaldi/*/, used ONLY as the coordinate frame the hand-labelled "
            "anchors are expressed in; it is not an input to the pipeline",
            "the ground-truth formula list per window, which our extraction is matched against"],
        "under_test": ["our ASR", "our formula extraction", "our fusion"],
        "ground_truth": {
            "source": ["fusion/step_03d_direct_placement/handcheck/handlabels_sample_handcheck.json",
                       "fusion/step_03c_train_anchors/handcheck/handlabels_llama33_70b_dev_rest.json",
                       "fusion/step_03c_train_anchors/handcheck/handlabels_llama33_70b_test.json"],
            "annotator": "the author", "protocol": "post_edited",
            "note": "The annotator's hand labels only. A blank cell is recorded as null and is NEVER filled "
                    "from the model's column, so no Llama value enters any metric."},
        "mls_only": {"verified": True, "n_lectures": len(recs), "lectures": recs},
        "formula_coverage": {
            "n_gold_formulas": n_gold, "n_our_candidates": inv["n_candidates"],
            "n_matched": n_matched, "rate": round(n_matched / n_gold, 4),
            "n_exact": match["n_exact"], "n_cdm_rescued": match["n_cdm_rescued"],
            "cdm_threshold": match["cdm_threshold"], "cdm_prefilter": match["cdm_prefilter"],
            "dev": {"matched": sum(1 for r in match["rows"]
                                   if r["split"] == "dev" and r["matched"]), "n": 396},
            "test": {"matched": sum(1 for r in match["rows"]
                                    if r["split"] == "test" and r["matched"]), "n": 323},
            "unmatched_reasons": {k: sum(1 for r in match["rows"]
                                         if not r["matched"] and r["unmatched_reason"] == k)
                                  for k in ("prefiltered_before_cdm", "below_cdm_threshold",
                                            "crop_but_no_match", "no_crop")},
        },
        "placeable_set": {
            "n": n_placeable, "dev": place["placer_control"]["dev"]["n_scoreable"],
            "test": place["placer_control"]["test"]["n_scoreable"],
            "definition": "matched by our OCR AND carrying a hand-labelled anchor_end",
            "excluded_from_matched": place["placer_control"]["excluded_from_scoreable"],
        },
        "method": {
            "target": "the hand-labelled anchor_end minus 1, the word where the mention ends",
            "why_not_seconds": "index drift between M3AV's transcript and ours has a median worst "
                               "case of 8 words, a p90 of 20 and a maximum of 58, and it is "
                               "position-dependent within a window, so no per-window offset fixes it",
            "alignment": "rapidfuzz.distance.Levenshtein.opcodes, map built from equal blocks only",
            "tolerance_words": place["placer_control"]["tolerance_words"],
            "tolerance_source": place["placer_control"]["tolerance_source"],
            "locate_min_similarity": 0.40, "quote_min_similarity": 0.85,
            "tie_break": "earliest position achieving the best score; worth +6.1 points to the "
                         "control, and only +0.4 to +1.0 to the framework configurations",
            "crop_granularity_ceiling": place["placer_control"]["overall"]["ceiling_over_scoreable"],
        },
        "headline": HEADLINE,
        "configurations": configs,
        "by_how_the_formula_was_spoken": comp["by_anchor_match_type"],
        "circularity_check": comp["circularity_check"],
        "quote_configurations": quote_stats(place),
        "denominators": {
            "over_placed": "PLACEMENT PRECISION, P in the paper's table: correct / what the "
                           "configuration placed. But "
                           "a configuration raises it by placing less, so never print it without "
                           "the placed count.",
            "over_placeable": f"PLACEMENT RECALL, R in the paper's table: correct / {n_placeable}. "
                              "Charges a declined or unlocatable "
                              "placement against the configuration. The fairer single number, and "
                              "it reverses the ranking.",
            "over_matched": f"correct / {n_matched}. over_placeable scaled by a constant, so it "
                            "cannot reorder anything, and it charges each configuration for the "
                            "154 formulas marked NOT discussed. Scale only, never a placement "
                            "figure.",
            "over_all_gold": f"correct / {n_gold}. The end-to-end figure, including the "
                             f"{n_gold - n_matched} formulas our OCR never matched.",
        },
    }
    return payload


def write_md(p):
    n = p["placeable_set"]["n"]
    fc = p["formula_coverage"]
    L = []
    A = L.append
    A("# The fusion-isolating evaluation")
    A("")
    A(f"Generated {p['generated_at']}. **MLS only**, {p['mls_only']['n_lectures']} lectures, "
      "verified against the lecture list rather than the tier name.")
    A("")
    A("## What this measures, and what it cannot claim")
    A("")
    A("This figure is **fusion-isolating**. It holds window construction constant on both sides by "
      "taking M3AV's windows, which is what makes it computable before our own slide windows exist. "
      "The consequence travels with every number below: **it cannot carry `specs/evaluation.md` "
      "§2's \"no human against human\" claim**, because the windows are M3AV's in every "
      "configuration. Label it fusion-isolating wherever it appears.")
    A("")
    A("**Three things are read from M3AV**, and the count bounds what is measured:")
    A("")
    for i, s in enumerate(p["m3av_inputs"], 1):
        A(f"{i}. {s}")
    A("")
    A("So the components actually under test are **our ASR, our formula extraction and our "
      "fusion**.")
    A("")
    A("**The ground truth is the author's hand labels and nothing else.** A blank cell in their column is "
      "recorded as null and is never filled from the model's column beside it, so no value from "
      "Llama's draft enters any metric. Llama's quote is read in exactly one place, the circularity "
      "diagnostic below, where it only decides which half of a split a row falls into.")
    A("")
    A("## Formula coverage: the gate")
    A("")
    A(f"Our extraction found **{fc['n_matched']} of M3AV's {fc['n_gold_formulas']} ground-truth "
      f"formulas, {fc['rate']:.1%}**, from {fc['n_our_candidates']} candidate crops. "
      f"{fc['n_exact']} matched exactly and {fc['n_cdm_rescued']} were rescued by CDM at the frozen "
      f"threshold of {fc['cdm_threshold']}.")
    A("")
    A(f"| split | matched | of | rate |")
    A("|---|---|---|---|")
    for k in ("dev", "test"):
        d = fc[k]
        A(f"| {k} | {d['matched']} | {d['n']} | {d['matched'] / d['n']:.1%} |")
    A(f"| **all 93 windows** | **{fc['n_matched']}** | **{fc['n_gold_formulas']}** | "
      f"**{fc['rate']:.1%}** |")
    A("")
    A("**Report per split, never pooled.** Test exceeds dev by over 20 points and the gap is "
      "present in the exact-match figures before CDM touched anything, so it is a property of which "
      "lectures sit in which split.")
    A("")
    A("This is a coverage figure for this evaluation's own denominator and **not an OCR accuracy "
      "figure**: Phase 13 is parked and this pass ran one recognizer adopted without Phase 10's "
      "bake-off. Why the rest went unmatched:")
    A("")
    A("| reason | n |")
    A("|---|---|")
    for k, v in sorted(fc["unmatched_reasons"].items(), key=lambda x: -x[1]):
        if v:
            A(f"| `{k}` | {v} |")
    A("")
    A(f"`prefiltered_before_cdm` is an open caveat: the {fc['cdm_prefilter']} edit-similarity "
      "pre-filter dropped every pair for those formulas, so CDM never looked at them, and the bound "
      "rests on an untested claim.")
    A("")
    A("## The placeable set")
    A("")
    ps = p["placeable_set"]
    A(f"**{ps['n']} formulas**, dev {ps['dev']} and test {ps['test']}. A formula is placeable when "
      f"our OCR matched it **and** its hand label carries an `anchor_end`. Of the "
      f"{fc['n_matched']} matched formulas the exclusions are:")
    A("")
    A("| reason | n |")
    A("|---|---|")
    for k, v in sorted(ps["excluded_from_matched"].items(), key=lambda x: -x[1]):
        A(f"| `{k}` | {v} |")
    A("")
    A("Almost all of that is correct by design rather than missing data: a formula marked **not "
      "discussed** has no anchor because the speaker does not discuss it, and placing it anywhere "
      "would be wrong.")
    A("")
    A("## How placement is scored")
    A("")
    me = p["method"]
    A(f"- **Target**: {me['target']}.")
    A(f"- **Tolerance**: {me['tolerance_words']} words, from {me['tolerance_source']}. It was "
      "frozen long before this data existed, so it is reused rather than chosen here.")
    A(f"- **Word indices, not seconds**: {me['why_not_seconds']}.")
    A(f"- **Alignment**: {me['alignment']}.")
    A(f"- **Thresholds**: `locate_min_similarity` {me['locate_min_similarity']}, "
      f"`quote_min_similarity` {me['quote_min_similarity']}.")
    A(f"- **Tie-break**: {me['tie_break']}.")
    A(f"- **Crop-granularity ceiling**: {me['crop_granularity_ceiling']:.1%}. Our candidates are "
      "slide regions, so formulas sharing a crop cannot all land near their own anchor. Not "
      "binding: the best configuration sits well below it.")
    A("")
    A("## The result")
    A("")
    A(f"| configuration | placed of {n} | P | R | F1 | P, dev | P, test |")
    A("|---|---|---|---|---|---|---|---|")
    for c in ALL:
        d = p["configurations"][c]
        star = "**" if c == p["headline"] else ""
        A(f"| {star}`{c}`{star} | {d['n_placed']} | {d['placement_precision']:.1%} | "
          f"{d['placement_recall']:.1%} | {d['placement_f1']:.1%} | "
          f"{d['dev']['accuracy_over_placed']:.1%} | "
          f"{d['test']['accuracy_over_placed']:.1%} |")
    A("")
    A("**P** is placement precision, correct placements over the placements the configuration made. "
      "**R** is placement recall, correct placements over all "
      f"{n} placeable formulas, which charges a declined placement against the configuration. "
      "**F1** is their harmonic mean. The attempt rate is not a separate column because `placed` "
      f"over {n} already gives it. The first two rows place every placeable formula, so their P and "
      "R coincide. R here is placement recall over the placeable set and **not** end-to-end recall "
      "over every formula in the corpus.")
    A("")
    A("The first two rows are not baselines but a **decomposition**. `placer_control` removes "
      "everything our framework supplies, so what is left is the placement mechanism itself; it is "
      "**not a ceiling**, because it searches M3AV's clean words while the others search our ASR. "
      "`all_matched` removes only the model.")
    A("")
    hd = p["configurations"][p["headline"]]
    best_f1 = max(p["configurations"][c]["placement_f1"] for c in FRAMEWORK)
    A(f"**The headline is `{p['headline']}`**: precision {hd['placement_precision']:.1%} over the "
      f"{hd['n_placed']} formulas it placed, recall {hd['placement_recall']:.1%} over all {n} "
      f"placeable, **F1 {hd['placement_f1']:.1%}**. That F1 is the highest of any configuration under "
      f"test{'' if abs(hd['placement_f1'] - best_f1) < 1e-9 else ' (CHECK: another configuration now leads)'}"
      ", so the choice does not rest on one denominator: `qwen32b_quote` leads on precision alone "
      "at 54.7% while placing the fewest formulas of any configuration, and borrows ten points of "
      "its advantage from agreement with the draft the annotator post-edited.")
    A("")
    A("### The denominators, because two of them disagree about which configuration is best")
    A("")
    A("The numerator never changes: placeable formulas placed within the tolerance of the "
      "hand-labelled end. Only the denominator does.")
    A("")
    for k, v in p["denominators"].items():
        A(f"- **`{k}`**: {v}")
    A("")
    A("Over all 719 ground-truth formulas the same counts read " + ", ".join(
        f"{p['configurations'][c]['accuracy_over_all_gold']:.1%}" for c in ALL) +
      " in the table's order. That is the end-to-end number, and the formulas our OCR never matched "
      "are an extraction result rather than a fusion result.")
    A("")
    A("**Two notes on reading the table.** Placement accuracy moves inversely with the attempt "
      "rate, so the two columns belong together. And placements on formulas outside the placeable "
      "set appear in neither column: " + ", ".join(
        f"{p['configurations'][c]['n_placements_outside_the_placeable_set']} for `{c}`"
        for c in FRAMEWORK) + ", being candidates that matched no ground-truth formula or matched "
      "one marked not discussed, for which there is no label to grade against.")
    A("")
    A("## The two protocols fail on opposite categories")
    A("")
    bt = p["by_how_the_formula_was_spoken"]
    cols = [c for c in ALL if c in bt]
    A("| how the hand label says it was spoken | " + " | ".join(f"`{c}`" for c in cols) + " |")
    A("|" + "---|" * (len(cols) + 1))
    for t in ("fully_spoken", "partially_spoken"):
        cells = []
        for c in cols:
            v = bt[c].get(t)
            cells.append(f"{v['accuracy']:.1%} ({v['correct']}/{v['n']})" if v else "")
        A(f"| `{t}` | " + " | ".join(cells) + " |")
    A("")
    A("All three verbalize-based configurations drop sharply from fully to partially spoken "
      "formulas, which is what they should do: there is less of the formula in the speech for a "
      "verbalization to match. The quote protocol is flat or rises, because the model reads the "
      "speech and quotes it rather than matching a rendering of the formula. **This is the "
      "clearest structural result here, and it is independent of the circularity below**, since "
      "the band split cuts across both categories.")
    A("")
    A("## The circularity, measured rather than asserted")
    A("")
    A("The hand labels were produced by post-editing a Llama-3.3-70B draft that located each "
      "formula **by quoting the transcript**. Post-editing replaces the drafting *verdict*, not the "
      "drafting *mechanism*, so a configuration that also quotes is aligned with whatever residual "
      "anchoring the draft left in the labels. `specs/evaluation.md` §3.1.1's warning is about "
      "`verbalize()` and the rule-based key, so it aims at `qwen32b`; this is a different exposure.")
    A("")
    A("A similarity number alone would prove nothing, because two correct answers about the same "
      "sentence look alike. So the scored formulas are split by whether the model's quote resembles "
      "**Llama's** quote for the same formula, and every configuration is read on both halves. A "
      "configuration that does not quote cannot benefit from the resemblance, so its swing between "
      "the halves is difficulty alone.")
    A("")
    cc = p["circularity_check"]
    A(f"| configuration | quote agrees with Llama (>={cc['threshold']}) | does not | swing |")
    A("|---|---|---|---|")
    for c in ALL:
        v = cc["configurations"].get(c)
        if not v or v["agrees"]["accuracy"] is None:
            continue
        A(f"| `{c}` | {v['agrees']['accuracy']:.1%} ({v['agrees']['correct']}/{v['agrees']['n']}) | "
          f"{v['disagrees']['accuracy']:.1%} "
          f"({v['disagrees']['correct']}/{v['disagrees']['n']}) | {v.get('swing', 0) * 100:+.1f} |")
    A("")
    A(f"Difficulty accounts for **{cc['difficulty_baseline_over'] and ''}"
      f"{cc.get('difficulty_swing_baseline', 0) * 100:+.1f} points**, averaged over "
      + ", ".join(f"`{x}`" for x in cc["difficulty_baseline_over"]) +
      ". Every quoting configuration is excluded from that baseline, since a quoting configuration "
      "is exactly what it exists to be compared against, and `all_matched` is excluded as collinear "
      "with `qwen32b`. The excess not explained by difficulty:")
    A("")
    for k, v in cc.get("excess_swing_per_quoting_configuration", {}).items():
        A(f"- `{k}`: **{v * 100:+.1f} points**")
    A("")
    A("So the 3-to-8-word quote configuration borrows about ten points, and **the 15-word variants "
      "borrow nothing.** Longer quotes drift away from the phrasing Llama used, which is why the "
      "headline configuration earns its figure where the shorter one partly inherits it.")
    A("")
    A("## The quote protocol's own failure mode")
    A("")
    qs = p["quote_configurations"]
    A("| | " + " | ".join(f"`{c}`" for c in qs) + " |")
    A("|" + "---|" * (len(qs) + 1))
    for field, label in (("prompt_sha256_12", "prompt"), ("mean_words", "mean quote length"),
                         ("n_under_3_words", "quotes under 3 words"),
                         ("n_rejected", "rejected below the floor"),
                         ("n_hint_echoes", "of those, hint echoes"),
                         ("echo_rate_of_all_quotes", "echo rate of all quotes")):
        cells = []
        for c in qs:
            v = qs[c][field]
            if field == "prompt_sha256_12":
                cells.append(f"`{v}`")
            elif "rate" in field:
                cells.append(f"{v:.1%}")
            else:
                cells.append(str(v))
        A(f"| {label} | " + " | ".join(cells) + " |")
    A("")
    A("A **hint echo** is the model quoting the formula's machine-made spoken form, which every "
      "prompt supplies so the model can tell the formulas apart, instead of quoting the lecturer. "
      "The quote then appears nowhere in our transcript and the formula is placed nowhere. Counted "
      "only among quotes the floor rejected, and only when the quote is closer to the hint than to "
      "any span of our transcript, since a quote that genuinely appears in the speech resolves and "
      "never enters the pool, and a correct quote of a formula read aloud naturally resembles that "
      "formula's spoken form. Treat the counts as upper bounds: a quote the lecturer roughly did "
      "say but our ASR mangled is indistinguishable from an echo on both tests.")
    A("")
    A("The same failure is on record for `loc_qwen_bias`, where 226 of 249 unmatched quotes were "
      "the hint echoed back, so this reproduces on a different model. The anti-echo guard cuts it "
      "from 20 to 4 and **removes the circularity entirely**, and it costs accuracy: suppressing "
      "the echo makes the model quote real speech, and it then quotes real speech at the wrong "
      "occurrence instead. The 31 rejected quotes of the first configuration are written up with "
      "each formula rendered in `pipeline/reports/eval-quote-rejections.docx`.")
    A("")
    A("## What may not be quoted beside these figures")
    A("")
    A("**No figure from `results/fusion/step_07_scores/`.** That scorer grades against "
      "`step_03_anchors/anchors.json`, the rule-based key that `verbalize()` plus rapidfuzz built, "
      "so there the placer is graded against its own search. The same mechanism scores **77.2% on "
      "dev against that key and 59.0% against the hand labels** in the comparable span mode, about "
      "**18 points** of inflation. `p0_rule`'s 77.2% and `sel_qwen_bias`'s 71.7% both rest on it.")
    A("")
    A("## Limitations")
    A("")
    for s in (
        "It is fusion-isolating, so it cannot price removing M3AV's manual passes. That is Phase 23 "
        "and it needs our own slide windows, which Phase 8 stopped short of producing.",
        "The formula engine, PaddleOCR-VL-1.6, was adopted without Phase 10's bake-off because the "
        "goal was an evaluation result. No claim about formula-OCR quality rests on it, and nothing "
        "from this extraction reaches the released dataset, whose formula field comes from M3AV "
        "ground truth.",
        "The 0.25 edit-similarity pre-filter blocked every pair for 217 of the 283 unmatched "
        "formulas, so CDM never saw them. A 20-pair sample would settle whether the gate is a floor.",
        "Three of the four reference-free proxies are zero by construction under these protocols, "
        "not by merit: the placer can only emit candidates from the list it was given, the "
        "selection is deduped, and speech is never rewritten.",
        "`qwen32b_quote15` and `qwen32b_quote15ne` are the second and third prompts tried on the "
        "quote protocol, so their test figures are not the single-shot hold-out `qwen32b_quote`'s "
        "was.",
        "Two windows cannot be scored at all, since M3AV assigns a whole utterance to the window "
        "holding its midpoint, which gives a 1-second window the full text of a long utterance.",
    ):
        A(f"- {s}")
    A("")
    return "\n".join(L) + "\n"


#: Short enough to keep the table inside \textwidth: the long form overflowed by 8.1pt.
TEX_LABEL = {
    "placer_control": r"Placing mechanism alone",
    "all_matched": r"Ours, no language model",
    "qwen32b": r"Ours, selects by index",
    "qwen32b_quote": r"Ours, quotes, 3--8 words",
    "qwen32b_quote15": r"\textsc{LecTeX}: quotes, 15 words",
    "qwen32b_quote15ne": r"Ours, quotes, 15 words, anti-echo",
}

TEX_PREAMBLE = r"""%% GENERATED by `python -m pipeline.eval_report` on {date}. Do not edit by hand
%% and do not retype the numbers: regenerate and copy this file over.
%%
%% WHY THERE IS NO RULE-BASELINE ROW FROM THE EARLIER PHASE. That configuration is scored
%% against a key built by the same verbalize-and-match mechanism it uses, so the placer is
%% graded against its own search, which inflates it by about 18 points. Its numbers cannot sit
%% in a table scored against the human key. The no-language-model row is the same idea measured
%% correctly.
%%
%% The first two rows are a DECOMPOSITION, not baselines. Row 1 removes everything the framework
%% supplies, leaving the placing mechanism itself. It is NOT an upper bound: it searches the
%% corpus transcript while every other row searches our own output.
\begin{{table*}}[t]
\centering
\small
\setlength{{\tabcolsep}}{{4.6pt}}
\begin{{tabular}}{{lrrrrrrrr}}
\toprule
 & & \multicolumn{{3}}{{c}}{{Over the {n} placeable (\%)}} & \multicolumn{{2}}{{c}}{{Over all {n_disc} (\%)}} & \multicolumn{{2}}{{c}}{{Precision, split}} \\
\cmidrule(lr){{3-5}}\cmidrule(lr){{6-7}}\cmidrule(lr){{8-9}}
Configuration & Placed & P & R & F1 & R$_{{\text{{all}}}}$ & F1$_{{\text{{all}}}}$ & dev & test \\
\midrule
{rows}
\bottomrule
\end{{tabular}}
\caption{{\textbf{{Fusion-isolating}} placement over the {n} placeable formulas ({n_dev}
development, {n_test} test), tolerance {tol} words. \emph{{P}}, \emph{{R}}
and \emph{{F1}} are defined in Section~\ref{{sec:fusion-metrics}} and are over those {n};
\emph{{R}}$_{{\text{{all}}}}$ is over the {n_disc} formulas marked discussed. Row~1 is a
decomposition rather than a baseline and the last two rows are an end-to-end baseline, both
explained in the text; their \emph{{R}} and \emph{{F1}} are omitted because those denominators are
ours, not theirs.}}
\label{{tab:fusion}}
\end{{table*}}
"""



#: The end-to-end VLM baseline's report, appended to the table when it exists.
#: `specs/2026-10-09-vlm-baseline/`.
VLM_REPORT = "pipeline/reports/eval-vlm-baseline.json"
VLM_TEX_LABEL = {"vlm_keyframe": r"  \quad VLM, our keyframe",
                 "vlm_sampled": r"  \quad VLM, frames every 30\,s"}


def _baseline_rows():
    """The baseline's rows, or nothing if it has not been run.

    **P and R$_all$ are filled; R and F1 are dashed.** Those two are over OUR 281 placeable
    formulas, which are the formulas our extraction recovered, and they are not this system's
    placeable set: it does its own reading. P is shared because in both cases the denominator is
    the system's own attempts, and R$_all$ is shared because its denominator is the corpus's own
    inventory filtered by the annotation.
    """
    if not os.path.isfile(VLM_REPORT):
        return []
    with open(VLM_REPORT) as f:
        vlm = json.load(f)
    out = [r"  \midrule",
           r"  \multicolumn{9}{l}{\emph{End-to-end baseline: one model, the slide and the audio, "
           r"no pipeline}} \\"]
    def cell(v):
        # `--` where the quantity is not defined for this system, `n/a` where the scorer suppressed
        # a rate computed from too few placements. The two are different and the table says which.
        return "n/a" if v is None else "%.1f" % (100 * v)

    for c, s in vlm["configurations"].items():
        pl = s["placement"]
        pr, ra = pl["precision_over_scorable"], pl["recall_over_420_discussed"]
        f1a = None if pr is None or ra is None or pr + ra == 0 else 2 * pr * ra / (pr + ra)
        out.append(r"  %s & %d & %s & -- & -- & %s & %s & %s & %s \\" % (
            VLM_TEX_LABEL.get(c, c), pl["n_scorable_placements"],
            cell(pr), cell(ra), cell(f1a),
            cell(pl["by_split"]["dev"]["precision"]),
            cell(pl["by_split"]["test"]["precision"])))
    return out


SYSTEM_TEX = "pipeline/reports/eval-system-comparison-table.tex"

SYSTEM_PREAMBLE = r"""%% GENERATED by `python -m pipeline.eval_report` on {date}. Do not edit by hand.
%%
%% The SYSTEM-level comparison, which Table~\ref{{tab:fusion}} cannot express: every configuration
%% in that table shares one extraction and one recognizer, so formula coverage and speech WER are
%% constant down all six of its rows and would print the same two numbers six times. Here they
%% vary, because the baseline does its own reading and its own transcribing.
\begin{{table}}[t]
\centering
\small
%% SPACING. The squeezed 3pt this had when it was five rows wide made the four columns read as one
%% block. It now uses ordinary column separation plus one explicit gap after the LecTeX column, so
%% the reader sees two groups. The widths are set against the one-column measure: at `\small` with
%% 4pt separation and a 0.8em gap it fits, and anything more generous overruns.
\setlength{{\tabcolsep}}{{4pt}}
\begin{{tabular}}{{l r@{{\hspace{{0.8em}}}} rr}}
\toprule
 & \textsc{{LecTeX}} & \multicolumn{{2}}{{c}}{{VLM baseline}} \\
\cmidrule(lr){{3-4}}
 & & keyframe & 30\,s \\
\midrule
{rows}
\bottomrule
\end{{tabular}}
\caption{{\textbf{{Reading, before any question of placement.}} Our cascade beside one multimodal
model given the same slide windows and nothing but each window's frame and audio.
\emph{{Formula coverage}} is the share of the {n_gold} corpus formulas recovered as strings;
\emph{{speech WER}} is against the corpus's human-verified transcript. Placement for all three
is in Table~\ref{{tab:fusion}}.}}
\label{{tab:system}}
\end{{table}}
"""


def write_system_tex(p):
    """The system-level table. Returns None when the baseline has not been run."""
    if not os.path.isfile(VLM_REPORT):
        return None
    with open(VLM_REPORT) as f:
        vlm = json.load(f)
    keys = ("vlm_keyframe", "vlm_sampled")
    if not all(k in vlm["configurations"] for k in keys):
        return None
    v = [vlm["configurations"][k] for k in keys]
    hd = p["configurations"][p["headline"]]
    n_disc = n_discussed()
    n_gold = p["formula_coverage"]["n_gold_formulas"]

    def pct(x):
        return "%.1f" % (100 * x)

    rows = [
        r"  Formula coverage & \textbf{%s}\%% (%d) & %s\%% (%d) & %s\%% (%d) \\" % (
             pct(p["formula_coverage"]["rate"]), p["formula_coverage"]["n_matched"],
            pct(v[0]["formula_coverage"]["rate"]), v[0]["formula_coverage"]["n_matched"],
            pct(v[1]["formula_coverage"]["rate"]), v[1]["formula_coverage"]["n_matched"]),
        # Our recognizer's WER is Phase 14's `mls-dev-all` figure over the six development lectures;
        # the baseline's is over the same 93 windows, which is a subset of that same audio. Close
        # enough to sit in one row, and the caption does not claim they are the same denominator.
        r"  Speech WER & \textbf{5.9}\%% & %s\%% & %s\%% \\" % (
            pct(v[0]["fidelity"]["speech_wer"]), pct(v[1]["fidelity"]["speech_wer"])),
    ]
    # ROWS REMOVED 2026-10-10 at the author's request: "Words vs reference", "Placement, of 420" and
    # "Median error, words". The last two now duplicate Table 5's R_all and err. columns, which
    # carry the baseline rows since the F1_all change. This table is for the two abilities Table 5
    # cannot show, reading and transcribing, because every row of Table 5 shares one extraction
    # and one recognizer.
    return SYSTEM_PREAMBLE.format(date=p["generated_at"][:10], rows="\n".join(rows),
                                  tol=p["method"]["tolerance_words"], n_disc=n_disc, n_gold=n_gold)


def write_tex(p):
    """The paper's main fusion table, generated so the Overleaf copy is never retyped."""
    n = p["placeable_set"]["n"]
    n_disc = n_discussed()
    rows = []
    for c in ALL:
        d = p["configurations"][c]
        prec, rec = d["accuracy_over_placed"], d["accuracy_over_placeable"]
        # Harmonic mean, so one number settles the ranking P and R disagree about. Rows that
        # place every placeable formula have P == R, and F1 then equals both.
        f1 = 0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec)
        cells = ["%.1f" % (100 * v) for v in (prec, rec, f1)]
        if c == p["headline"]:
            cells = [r"\textbf{%s}" % v for v in cells]
        # F1_all pairs P with R_all, the two columns that are defined the same way for the
        # baseline rows, so it is the only cross-system number in the table. F1 beside it
        # pairs P with R over our 281 placeable formulas and compares configurations only.
        rec_all = d["n_correct"] / n_disc
        f1_all = 0.0 if prec + rec_all == 0 else 2 * prec * rec_all / (prec + rec_all)
        rows.append(r"  %s & %d & %s & %s & %s & %.1f & %.1f & %.1f & %.1f \\" % (
            TEX_LABEL[c], d["n_placed"], cells[0], cells[1], cells[2],
            # From the counts, not from the 4-dp field: 101/420 is 24.0476, and rounding to
            # 0.2405 first then formatting prints 24.1, which would disagree with the prose.
            100 * rec_all, 100 * f1_all,
            100 * d["dev"]["accuracy_over_placed"],
            100 * d["test"]["accuracy_over_placed"]))
    rows.extend(_baseline_rows())
    n_all = p["formula_coverage"]["n_gold_formulas"]
    return TEX_PREAMBLE.format(
        date=p["generated_at"][:10], n=n, rows="\n".join(rows),
        n_dev=p["placeable_set"]["dev"], n_test=p["placeable_set"]["test"],
        n_lec=p["mls_only"]["n_lectures"], tol=p["method"]["tolerance_words"],
        n_disc=n_disc, n_gold=n_all, n_not=n_all - n_disc,
        ceil="%.1f" % (100 * n_disc / n_all))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m pipeline.eval_report", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.parse_args(argv)
    payload = build()
    os.makedirs(os.path.dirname(REPORT_JSON), exist_ok=True)
    with open(REPORT_JSON, "w") as f:
        json.dump(payload, f, indent=1, ensure_ascii=False)
    with open(REPORT_MD, "w") as f:
        f.write(write_md(payload))
    with open(REPORT_TEX, "w") as f:
        f.write(write_tex(payload))
    sys_tex = write_system_tex(payload)
    if sys_tex:
        with open(SYSTEM_TEX, "w") as f:
            f.write(sys_tex)
    hd = payload["configurations"][payload["headline"]]
    print(f"formula coverage: {payload['formula_coverage']['n_matched']} of "
          f"{payload['formula_coverage']['n_gold_formulas']} "
          f"({payload['formula_coverage']['rate']:.1%})")
    print(f"placeable: {payload['placeable_set']['n']} "
          f"(dev {payload['placeable_set']['dev']}, test {payload['placeable_set']['test']})")
    print(f"headline {payload['headline']}: {hd['accuracy_over_placeable']:.1%} over placeable, "
          f"{hd['accuracy_over_placed']:.1%} over what it placed")
    print(f"wrote {REPORT_JSON}\nwrote {REPORT_MD}\nwrote {REPORT_TEX}"
          + (f"\nwrote {SYSTEM_TEX}" if sys_tex else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
