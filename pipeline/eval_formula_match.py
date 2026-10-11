"""Task group 1b: for every ground-truth formula, did we find it? Exact match first, then CDM.

    python -m pipeline.eval_formula_match --stage exact      # cheap, no rendering
    python -m pipeline.eval_formula_match --stage cdm        # renders the residue with pdflatex
    python -m pipeline.eval_formula_match --stage gate       # the coverage figure and the curve

Spec: `specs/2026-10-07-fusion-isolating-eval/`, Key Decision 3 (exact then CDM, by the author) and
Key Decision 4 (containment, not equality).

THE ROW IS THE GROUND-TRUTH FORMULA, NEVER THE CANDIDATE. The gate's denominator is the answer key:
719 formulas across the 93 windows. A formula silently absent from this file would inflate the match
rate, which is the same failure shape as a tier that quietly covers 28 of 41.

CONTAINMENT, NOT EQUALITY. The detector returns one crop per handwritten block and a block routinely
holds several ground-truth formulas, so the question asked of each ground-truth formula is "does
**some** candidate contain it". One candidate may satisfy several ground-truth formulas, and that is
correct rather than double counting: the candidate is the slide region those formulas live in.

WHY TWO STAGES. CDM renders both LaTeX strings with pdflatex and matches coloured glyph boxes, so it
costs seconds per pair, against microseconds for a string comparison. Running it only on what exact
matching missed is what keeps the pass affordable. Its cost is bounded three ways, all recorded:
only on unmatched formulas, only against candidates from the same window, and only above a cheap
edit-distance pre-filter so obviously unrelated pairs are never rendered.
"""
import argparse
import datetime
import json
import os
import re

OUT_DIR = "results/eval/fusion_isolating"
INVENTORY = os.path.join(OUT_DIR, "formula_inventory.json")
MATCH = os.path.join(OUT_DIR, "formula_match.json")
#: Each recognizer writes its own inventory, so `--inventory` lets the two be scored side by side
#: rather than one overwriting the other. The comparison is the point: the detector windows are
#: identical between runs, so any difference in their match rate is the recognizer and nothing else.
INVENTORY_FOR = {"unimernet": os.path.join(OUT_DIR, "formula_inventory.unimernet.json"),
                 "paddleocrvl": os.path.join(OUT_DIR, "formula_inventory.paddleocrvl.json")}
REPORT_JSON = "pipeline/reports/eval-formula-coverage.json"
REPORT_MD = "pipeline/reports/eval-formula-coverage.md"
#: The merged match set: exact matches plus the CDM rescues above the frozen threshold, one row per
#: ground-truth formula. Every placement figure divides by this file.
FINAL = os.path.join(OUT_DIR, "formula_match.final.json")

#: The frozen CDM threshold, chosen by the author on the 61 dev windows on 2026-10-08 and frozen before
#: any test window was scored. The dev curve has no flat region, so this is a judgement about what
#: counts as the same formula rather than a point the data picks out; the 103 rescues it admits were
#: written to `pipeline/reports/eval-cdm-rescues-dev.docx` and read before the choice was made.
CDM_THRESHOLD = 0.30

DEV = ("MLS-15DA1", "MLS-2A8E1", "MLS-792FC", "MLS-BC0F9", "MLS-C00E5", "MLS-FB9EE")
TEST = ("MLS-A74A9", "MLS-E7B23", "MLS-E9A6D", "MLS-ED58D")

#: Below this normalized edit similarity a pair is never rendered. It is a cost bound, not a
#: matching decision: CDM can only be more generous than edit distance, never less, on a pair that
#: shares almost no characters. Recorded so the bound is visible rather than implicit.
CDM_PREFILTER = 0.25

#: Stripped before comparison. These are the differences that are invisible once rendered, which is
#: the whole argument for CDM over edit distance: the same formula has many equivalent spellings.
_WRAPPERS = (r"\displaystyle", r"\limits", r"\!", r"\,", r"\;", r"\:", r"\quad", r"\qquad",
             r"\left", r"\right", r"\big", r"\Big", r"\bigg", r"\Bigg", r"\mathrm", r"\textstyle")
_DELIMS = re.compile(r"^\s*(\$\$?|\\\[|\\\(|\\begin\{(?:equation|align|displaymath)\*?\})"
                     r"|(\$\$?|\\\]|\\\)|\\end\{(?:equation|align|displaymath)\*?\})\s*$")


def normalize(latex):
    """Strip what does not survive rendering: delimiters, spacing macros, whitespace, braces.

    Deliberately conservative. It must not collapse two genuinely different formulas, because a
    false match inflates the gate and there is no second check behind it.
    """
    s = latex or ""
    for _ in range(4):
        s2 = _DELIMS.sub("", s).strip()
        if s2 == s:
            break
        s = s2
    for w in _WRAPPERS:
        s = s.replace(w, "")
    s = re.sub(r"\s+", "", s)
    s = s.replace("{", "").replace("}", "")
    return s


def edit_sim(a, b):
    from rapidfuzz.distance import Levenshtein
    if not a or not b:
        return 0.0
    return 1.0 - Levenshtein.distance(a, b) / max(len(a), len(b))


def load_gold(inventory=INVENTORY):
    """The ground-truth formulas per evaluation window, which are the rows of the output."""
    with open(inventory) as f:
        inv = json.load(f)
    with open("results/fusion/step_01_gold/gold_windows.json") as f:
        gold = {w["window_id"]: w for w in json.load(f)}
    rows = []
    for win in inv["windows"]:
        g = gold[win["window_id"]]
        for i, latex in enumerate(g["gold_formulas"]):
            rows.append({"window_id": win["window_id"], "rec": win["rec"],
                         "split": "test" if win["rec"] in TEST else "dev",
                         "gold_latex": latex, "gold_index": i,
                         "source": win["source"], "n_candidates": win["n_candidates"]})
    return inv, rows


def stage_exact(inventory=INVENTORY, out=MATCH, quiet=False):
    inv, rows = load_gold(inventory)
    cands = {w["window_id"]: w["candidates"] for w in inv["windows"]}
    norm_cands = {wid: [normalize(c["latex"]) for c in cs] for wid, cs in cands.items()}

    n_exact = 0
    for r in rows:
        gn = normalize(r["gold_latex"])
        r["gold_norm"] = gn
        hit = None
        for k, cn in enumerate(norm_cands[r["window_id"]]):
            if gn and cn and gn in cn:        # containment, per Key Decision 4
                # prefer the tightest containing candidate, so the record names the region the
                # formula actually lives in rather than the largest block that happens to span it
                if hit is None or len(cn) < len(norm_cands[r["window_id"]][hit]):
                    hit = k
        if hit is not None:
            r.update(matched=True, match_type="exact", candidate_index=hit,
                     cdm_score=None, unmatched_reason=None, n_cdm_renders=0)
            n_exact += 1
        else:
            r.update(matched=False, match_type=None, candidate_index=None, cdm_score=None,
                     unmatched_reason=("no_crop" if r["n_candidates"] == 0
                                       else "crop_but_no_match"),
                     n_cdm_renders=0)
    payload = {"generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
               "stage": "exact", "recognizer": inv.get("model"), "detector": inv.get("detector"),
               "n_gold": len(rows), "n_exact": n_exact, "rows": rows}
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(out, "w") as f:
        json.dump(payload, f, indent=1, ensure_ascii=False)
    if quiet:
        return payload
    print(f"exact containment: {n_exact} of {len(rows)} ({n_exact / len(rows):.1%})")
    for sp in ("dev", "test"):
        sub = [r for r in rows if r["split"] == sp]
        k = sum(1 for r in sub if r["matched"])
        print(f"  {sp:4s} {k:4d} of {len(sub):4d} ({k / len(sub):.1%})")
    for src in ("detector", "ocr_blocks"):
        sub = [r for r in rows if r["source"] == src]
        if sub:
            k = sum(1 for r in sub if r["matched"])
            print(f"  {src:10s} {k:4d} of {len(sub):4d} ({k / len(sub):.1%})")
    nc = sum(1 for r in rows if r["unmatched_reason"] == "no_crop")
    print(f"  unmatched with no crop at all: {nc}")
    print(f"wrote {out}")
    return payload


def cdm_scorer():
    """Load OmniDocBench's CDM, refusing rather than returning plausible zeros if it is misinstalled.

    Three environment facts are not optional and none is discoverable from the CDM source, because
    each produces wrong numbers rather than an error. They are re-checked here every run:

      PATH .../imenv      CDM shells out to ImageMagick 7's `magick`; this box has IM6, whose stock
                          policy denies the PDF coder. The shim routes rasterization to pdftocairo.
      CDM_COLOR_TOL=4     pdftocairo antialiasing leaves thin glyphs (=, fraction bars) with no
                          exact-palette pixel, so at the default tolerance of 1 they are dropped.
      the mathcolor patch `\\mathcolor` arrived in xcolor 2.13; TeX Live 2021 has 2.12, so without
                          the patch every token renders black and every pair scores 0.000,
                          including a formula against itself.

    `fusion/SETUP_CDM.md` names UniMERNet as the source. That is wrong and cost an hour on
    2026-10-08: `cdm_metrics` lives in **OmniDocBench**, and UniMERNet's `cdm/` has no such function.
    """
    import shutil
    import sys as _sys
    src = os.environ.get("CDM_SRC")
    if not src or not os.path.isdir(src):
        raise SystemExit("CDM_SRC is unset or missing; see the docstring of cdm_scorer()")
    if os.environ.get("CDM_COLOR_TOL") != "4":
        raise SystemExit("CDM_COLOR_TOL must be '4'; thin glyphs are dropped at the default of 1")
    mg = shutil.which("magick")
    if not mg or "imenv" not in mg:
        raise SystemExit(f"`magick` resolves to {mg!r}; expected the pdftocairo shim in imenv")
    _sys.path.insert(0, src)
    from metrics.cdm.cdm import cdm_metrics

    tmp = os.environ.get("CDM_TMP", "/tmp/cdm")
    os.makedirs(tmp, exist_ok=True)
    # Known-answer gate. A renderer that is broken in any of the three ways above returns 0.000
    # for a formula against itself, which looks like a hard corpus rather than a broken install.
    for a, b, want in ((r"E = mc^2", r"E = mc^2", 1.0),
                       (r"\sum_{i=1}^{n} x_i", r"\alpha \beta \gamma", 0.0)):
        got = cdm_metrics(a, b, tmp_dir=os.path.join(tmp, "gate"))["F1_score"]
        if abs(got - want) > 0.01:
            raise SystemExit(f"CDM gate failed: {a!r} vs {b!r} scored {got:.3f}, expected {want}")

    def score(a, b):
        try:
            return float(cdm_metrics(a, b, tmp_dir=os.path.join(tmp, f"w{os.getpid()}"))["F1_score"])
        except Exception:
            return 0.0            # a pair CDM cannot render is not a match; never an exception
    return score


def stage_cdm(split="dev"):
    """Score every unmatched formula in `split` against its own window's candidates.

    Cost is bounded three ways, all recorded: only formulas exact matching missed, only candidates
    from the same window, and only pairs above the edit-distance pre-filter. The pre-filter is a
    cost bound and not a matching decision: a pair sharing under a quarter of its characters is not
    the same formula rendered differently.
    """
    import time
    inv, rows = load_gold()
    # Re-derive the exact matches from the ACTIVE inventory rather than reading whatever is in
    # MATCH. On the 2026-10-08 dev run MATCH still held UniMERNet's flags while the inventory had
    # moved to PaddleOCR-VL, so 63 already-matched formulas were re-scored and the printed baseline
    # was the wrong recognizer's. The cost was only wasted renders, but the figure was misleading.
    prev = {(r["window_id"], r["gold_index"]): r
            for r in stage_exact(INVENTORY, MATCH, quiet=True)["rows"]}
    cands = {w["window_id"]: [normalize(c["latex"]) for c in w["candidates"]]
             for w in inv["windows"]}
    raw = {w["window_id"]: [c["latex"] or "" for c in w["candidates"]] for w in inv["windows"]}

    todo = [r for r in rows
            if r["split"] == split and not prev[(r["window_id"], r["gold_index"])]["matched"]]

    # Top up rather than re-score. A formula already in the file was scored against this same
    # inventory's candidates, so its row is still valid; what changes between runs is the *todo
    # set*, because a different recognizer exact-matches a different subset. On 2026-10-08 the dev
    # file was left holding 354 rows chosen against UniMERNet's exact matches, which both scored 63
    # formulas that no longer needed it and **missed 12 that did**. Those 12 were silently absent
    # from the dev denominator until `--stage gate` refused to merge.
    path = os.path.join(OUT_DIR, f"cdm_scores.{split}.json")
    kept, n_kept_renders = [], 0
    if os.path.isfile(path):
        with open(path) as f:
            prev_payload = json.load(f)
        kept = prev_payload["rows"]
        n_kept_renders = prev_payload.get("n_renders", 0)
        have = {(r["window_id"], r["gold_index"]) for r in kept}
        skipped = sum(1 for r in todo if (r["window_id"], r["gold_index"]) in have)
        todo = [r for r in todo if (r["window_id"], r["gold_index"]) not in have]
        print(f"{len(kept)} rows already on disk ({skipped} of them still needed)")
    print(f"{len(todo)} unmatched {split} formulas to score")

    score = cdm_scorer() if todo else (lambda a, b: 0.0)
    out, n_render, t0 = list(kept), 0, time.time()
    for i, r in enumerate(todo, 1):
        gn = normalize(r["gold_latex"])
        pairs = [(k, c) for k, c in enumerate(cands[r["window_id"]])
                 if edit_sim(gn, c) >= CDM_PREFILTER]
        best, best_k = 0.0, None
        for k, _ in pairs:
            f1 = score(r["gold_latex"], raw[r["window_id"]][k])
            n_render += 1
            if f1 > best:
                best, best_k = f1, k
        out.append({"window_id": r["window_id"], "gold_index": r["gold_index"],
                    "rec": r["rec"], "split": r["split"], "source": r["source"],
                    "gold_latex": r["gold_latex"], "best_cdm": round(best, 4),
                    "best_candidate": best_k, "n_pairs_prefiltered": len(pairs),
                    "n_candidates": len(cands[r["window_id"]])})
        if i % 25 == 0:
            print(f"  [{i}/{len(todo)}] {n_render} renders, {time.time() - t0:.0f}s", flush=True)

    payload = {"generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
               "split": split, "prefilter": CDM_PREFILTER, "n_scored": len(out),
               "n_renders": n_render + n_kept_renders, "n_renders_this_run": n_render,
               "wall_s": round(time.time() - t0, 1), "rows": out}
    with open(path, "w") as f:
        json.dump(payload, f, indent=1, ensure_ascii=False)

    base = sum(1 for r in rows if r["split"] == split
               and prev[(r["window_id"], r["gold_index"])]["matched"])
    total = sum(1 for r in rows if r["split"] == split)
    print(f"\n{n_render} renders in {payload['wall_s']:.0f}s "
          f"({payload['wall_s'] / max(n_render, 1):.2f}s each)")
    # Count rescues only over formulas that are UNMATCHED under the active inventory. `out` can
    # carry rows a previous run scored for formulas that now exact-match, and counting those as
    # rescues double counts them: the 2026-10-08 dev file holds 63 such rows, which would have
    # printed 228/396 against the true 216/396.
    live = {(r["window_id"], r["gold_index"]) for r in rows
            if r["split"] == split and not prev[(r["window_id"], r["gold_index"])]["matched"]}
    scored = [r for r in out if (r["window_id"], r["gold_index"]) in live]
    print(f"\nthreshold curve on {split} (exact match alone is {base}/{total} = {base / total:.1%}, "
          f"over {len(scored)} unmatched formulas)")
    print(f"  {'thr':>5s} {'rescued':>8s} {'total':>9s} {'rate':>7s}")
    for thr in (0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55, 0.50, 0.40, 0.30):
        k = sum(1 for r in scored if r["best_cdm"] >= thr)
        print(f"  {thr:5.2f} {k:8d} {base + k:9d} {(base + k) / total:7.1%}")
    print(f"\nwrote {path}")


def stage_compare():
    """Score both recognizers over the same crops and print the difference.

    The 70 detector windows get identical crops in both runs, so their match rate is a controlled
    comparison: any difference there is the recognizer and nothing else. The 23 fallback windows are
    identical too, since the crop stage is shared.
    """
    results = {}
    for name, path in INVENTORY_FOR.items():
        if not os.path.isfile(path):
            print(f"  (no inventory for {name}, skipping)")
            continue
        out = os.path.join(OUT_DIR, f"formula_match.{name}.json")
        results[name] = stage_exact(path, out, quiet=True)

    if len(results) < 2:
        print("need both inventories to compare")
        return
    print(f"{'':14s} {'overall':>14s} {'dev':>12s} {'test':>12s} "
          f"{'detector':>12s} {'fallback':>12s}")
    for name, pay in results.items():
        rows = pay["rows"]
        def rate(sub):
            k = sum(1 for r in sub if r["matched"])
            return f"{k:4d}/{len(sub):4d}" if sub else "     -"
        print(f"{name:14s} {rate(rows):>14s} "
              f"{rate([r for r in rows if r['split'] == 'dev']):>12s} "
              f"{rate([r for r in rows if r['split'] == 'test']):>12s} "
              f"{rate([r for r in rows if r['source'] == 'detector']):>12s} "
              f"{rate([r for r in rows if r['source'] == 'ocr_blocks']):>12s}")
    names = list(results)
    a, b = (set((r["window_id"], r["gold_index"]) for r in results[n]["rows"] if r["matched"])
            for n in names)
    print(f"\nfound by {names[0]} only: {len(a - b)}")
    print(f"found by {names[1]} only: {len(b - a)}")
    print(f"found by both:            {len(a & b)}")
    print(f"union of the two:         {len(a | b)} of {results[names[0]]['n_gold']} "
          f"({len(a | b) / results[names[0]]['n_gold']:.1%})")


def stage_gate(threshold=CDM_THRESHOLD):
    """Merge exact matching with the CDM rescues at the frozen threshold, and write the gate.

    WHY THIS IS A FILE AND NOT A PRINTOUT. Until this stage existed the 429 figure lived in prose:
    `formula_match.json` carried the exact flags and `cdm_scores.{dev,test}.json` carried raw scores
    with no threshold applied, so every consumer had to re-merge the two and pick the threshold
    again. Placement divides by this set, so it is written once with the threshold recorded inside
    it. A second merge done slightly differently somewhere downstream would move the denominator of
    every figure in the evaluation with nothing to catch it.

    IT REFUSES ON A STALE RESIDUE. If a formula is unmatched here but absent from the CDM files, the
    CDM pass ran against a different inventory, so its rescues describe candidates that no longer
    exist. That is the defect this phase already hit once, when the sweep read UniMERNet's flags
    while the inventory had moved to PaddleOCR-VL. It raises instead of reporting the merge.
    """
    exact = stage_exact(INVENTORY, MATCH, quiet=True)
    rows = exact["rows"]
    cdm = {}
    for split in ("dev", "test"):
        path = os.path.join(OUT_DIR, f"cdm_scores.{split}.json")
        if not os.path.isfile(path):
            raise SystemExit(f"missing {path}: run --stage cdm --split {split} first")
        with open(path) as f:
            payload = json.load(f)
        for r in payload["rows"]:
            cdm[(r["window_id"], r["gold_index"])] = r

    n_exact = sum(1 for r in rows if r["matched"])
    n_rescued = 0
    for r in rows:
        if r["matched"]:
            continue
        c = cdm.get((r["window_id"], r["gold_index"]))
        if c is None:
            raise SystemExit(
                f"{r['window_id']}#{r['gold_index']} is unmatched but was never CDM-scored, so the "
                f"CDM pass ran against a different inventory; re-run --stage cdm for both splits")
        r["cdm_score"] = c["best_cdm"]
        r["n_cdm_renders"] = c["n_pairs_prefiltered"]
        if c["best_cdm"] >= threshold:
            r.update(matched=True, match_type="cdm", candidate_index=c["best_candidate"],
                     unmatched_reason=None)
            n_rescued += 1
        elif r["n_candidates"] == 0:
            r["unmatched_reason"] = "no_crop"
        elif c["n_pairs_prefiltered"] == 0:
            # every pair was dropped by the edit-similarity pre-filter, so CDM never looked at this
            # formula at all. Distinguished from a genuine below-threshold score because the two
            # point at different fixes, and because the pre-filter bound is itself untested.
            r["unmatched_reason"] = "prefiltered_before_cdm"
        else:
            r["unmatched_reason"] = "below_cdm_threshold"

    final = {"generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
             "stage": "gate", "recognizer": exact["recognizer"], "detector": exact["detector"],
             "cdm_threshold": threshold, "cdm_prefilter": CDM_PREFILTER,
             "n_gold": len(rows), "n_exact": n_exact, "n_cdm_rescued": n_rescued,
             "n_matched": n_exact + n_rescued, "rows": rows}
    with open(FINAL, "w") as f:
        json.dump(final, f, indent=1, ensure_ascii=False)

    def rate(sub):
        k = sum(1 for r in sub if r["matched"])
        return {"matched": k, "n": len(sub), "rate": round(k / len(sub), 4) if sub else None}

    breakdown = {
        "overall": rate(rows),
        "dev": rate([r for r in rows if r["split"] == "dev"]),
        "test": rate([r for r in rows if r["split"] == "test"]),
        "detector": rate([r for r in rows if r["source"] == "detector"]),
        "ocr_blocks": rate([r for r in rows if r["source"] == "ocr_blocks"]),
    }
    reasons = {}
    for r in rows:
        if not r["matched"]:
            reasons[r["unmatched_reason"]] = reasons.get(r["unmatched_reason"], 0) + 1

    curve = {}
    for thr in (0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55, 0.50, 0.40, 0.30):
        row = {}
        for split in ("dev", "test"):
            sub = [r for r in rows if r["split"] == split]
            base = sum(1 for r in sub if r["match_type"] == "exact")
            k = sum(1 for r in sub
                    if r["match_type"] != "exact"
                    and (cdm.get((r["window_id"], r["gold_index"])) or {}).get("best_cdm", 0) >= thr)
            row[split] = {"matched": base + k, "n": len(sub),
                          "rate": round((base + k) / len(sub), 4)}
        curve[f"{thr:.2f}"] = row

    report = {"generated_at": final["generated_at"], "recognizer": exact["recognizer"],
              "detector": exact["detector"], "cdm_threshold": threshold,
              "cdm_prefilter": CDM_PREFILTER, "n_windows": 93,
              "n_exact": n_exact, "n_cdm_rescued": n_rescued,
              "gate": breakdown, "unmatched_reasons": reasons, "threshold_curve": curve}
    os.makedirs(os.path.dirname(REPORT_JSON), exist_ok=True)
    with open(REPORT_JSON, "w") as f:
        json.dump(report, f, indent=1, ensure_ascii=False)

    print(f"gate at CDM threshold {threshold}: {breakdown['overall']['matched']} of "
          f"{breakdown['overall']['n']} ({breakdown['overall']['rate']:.1%})")
    print(f"  exact {n_exact}, CDM rescues {n_rescued}")
    for key in ("dev", "test", "detector", "ocr_blocks"):
        b = breakdown[key]
        print(f"  {key:11s} {b['matched']:4d} of {b['n']:4d} ({b['rate']:.1%})")
    print("  unmatched by reason: " + ", ".join(f"{k} {v}" for k, v in sorted(reasons.items())))
    lines = [
        "# Formula coverage: the gate for the fusion-isolating evaluation", "",
        f"Generated {final['generated_at']}. Recognizer `{exact['recognizer']}`, detector "
        f"`{exact['detector']}`, CDM threshold **{threshold}** (frozen on dev before test was "
        f"scored), CDM pre-filter {CDM_PREFILTER}.", "",
        "**What this number is.** The share of M3AV's ground-truth formulas, over the 93 evaluation",
        "windows, that our own extraction found. It is the denominator of every placement figure in",
        "this evaluation, and it is not an OCR accuracy figure: Phase 13 is parked and this pass",
        "ran one recognizer adopted without Phase 10's bake-off.", "",
        "| set | matched | of | rate |", "|---|---|---|---|",
    ]
    for key, label in (("overall", "**all 93 windows**"), ("dev", "dev (61 windows)"),
                       ("test", "test (32 windows)"), ("detector", "detector windows"),
                       ("ocr_blocks", "OCR-fallback windows")):
        b = breakdown[key]
        lines.append(f"| {label} | {b['matched']} | {b['n']} | **{b['rate']:.1%}** |")
    lines += ["",
              f"Exact containment matched {n_exact}; CDM rescued a further {n_rescued}.", "",
              "**Report per split, never pooled.** Test exceeds dev by over 20 points and the gap is",
              "present in the exact-match figures before CDM touched anything, so it is a property",
              "of which lectures sit in which split.", "",
              "## Why the unmatched are unmatched", "",
              "| reason | n |", "|---|---|"]
    for k, v in sorted(reasons.items(), key=lambda x: -x[1]):
        lines.append(f"| `{k}` | {v} |")
    lines += ["",
              "`prefiltered_before_cdm` is the open caveat: the edit-similarity pre-filter at "
              f"{CDM_PREFILTER} dropped every pair for these formulas, so CDM never saw them. The "
              "bound rests on the claim that CDM can only be more generous than edit distance on a "
              "pair sharing almost no characters, and that claim is untested.", "",
              "## The threshold curve, dev and test", "",
              "| threshold | dev | test |", "|---|---|---|"]
    for thr, row in curve.items():
        lines.append(f"| {thr} | {row['dev']['rate']:.1%} | {row['test']['rate']:.1%} |")
    lines += ["",
              "The dev curve has no flat region, so 0.30 is a judgement about what counts as the",
              "same formula rather than a point the data picks out. The rescues it admits were",
              "written to `pipeline/reports/eval-cdm-rescues-dev.docx` and read before the choice.",
              ""]
    with open(REPORT_MD, "w") as f:
        f.write("\n".join(lines))

    print(f"wrote {FINAL}\nwrote {REPORT_JSON}\nwrote {REPORT_MD}")
    return final


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m pipeline.eval_formula_match", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=("exact", "cdm", "gate", "compare"), required=True)
    ap.add_argument("--split", choices=("dev", "test"), default="dev",
                    help="CDM runs on dev first; the threshold is frozen before test is touched")
    ap.add_argument("--inventory", choices=tuple(INVENTORY_FOR), default=None,
                    help="score a specific recognizer's inventory instead of the active one")
    args = ap.parse_args(argv)
    if args.stage == "exact":
        inv = INVENTORY_FOR[args.inventory] if args.inventory else INVENTORY
        out = (os.path.join(OUT_DIR, f"formula_match.{args.inventory}.json")
               if args.inventory else MATCH)
        stage_exact(inv, out)
    elif args.stage == "compare":
        stage_compare()
    elif args.stage == "cdm":
        stage_cdm(args.split)
    else:
        stage_gate()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
