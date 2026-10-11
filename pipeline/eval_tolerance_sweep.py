"""Tolerance sensitivity. Spec: `specs/2026-10-10-tolerance-sensitivity/`.

Fusion placement counts as correct within **15 words** of the annotator's mark, frozen in
`fusion/config.yaml:942` before the test split was scored. This recomputes every column of the
paper's fusion table at 5, 10, 15, 25, 30 and 50 words, over the same six configurations and the
same placeable formulas.

**Read-only, and that is a design decision rather than an optimisation.** `eval_placement`'s scorer
takes a tolerance, and calling it would rewrite `placement.<config>.json`, the artifact every
published number is read from. Each scored row already carries the mapped anchor and the chosen
position, so the tolerance enters only in the final comparison, which is recomputed here. The hashes
of those files are taken before and after and must match.

**The deliverable is the ordering's stability, not a best tolerance.** A larger tolerance lifts every
configuration, so the level carries little information: at 50 words a placement can be a sentence
and a half away and still count. Whether the quotation protocol still leads the verbalize protocol
across the range is the claim worth having.

Usage:
    python -m pipeline.eval_tolerance_sweep
"""

import datetime
import hashlib
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pipeline import eval_placement as ep, eval_report as er  # noqa: E402

TOLERANCES = (5, 10, 15, 25, 30, 50)
REPORT_JSON = "pipeline/reports/eval-tolerance-sweep.json"
REPORT_MD = "pipeline/reports/eval-tolerance-sweep.md"

#: The six rows of the paper's table, in its order. The end-to-end VLM baseline is excluded: its
#: scorable set is its own, so it belongs to the system comparison rather than to this curve.
CONFIGS = er.ALL


def _sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _paths():
    return {c: os.path.join(ep.OUT_DIR, f"placement.{c}.json") for c in CONFIGS}


def distance(row):
    """The scorer's rule, copied rather than re-derived, and verified against the stored sweep.

    `eval_placement.stage_score`:
        pos  = min(placed_at, n_our_words)
        dist = 0 if s <= pos <= e else min(|pos - s|, |pos - e|)
    """
    s, e = row["anchor_ours"]
    pos = min(row["placed_at"], row["n_our_words"])
    return 0 if s <= pos <= e else min(abs(pos - s), abs(pos - e))


def sweep_one(payload, n_placeable, n_discussed):
    """Every column of the paper's table, at each tolerance, for one configuration."""
    rows = [r for r in payload["rows"] if r["drop_reason"] is None]
    dists = [distance(r) for r in rows]
    by_split = {sp: [d for d, r in zip(dists, rows) if r["split"] == sp] for sp in ("dev", "test")}
    out = {}
    for tol in TOLERANCES:
        ok = sum(1 for d in dists if d <= tol)
        p = ok / len(rows) if rows else 0.0
        r_ = ok / n_placeable
        out[str(tol)] = {
            "n_placed": len(rows), "n_correct": ok,
            "precision": round(p, 4),
            "recall_over_placeable": round(r_, 4),
            "f1": (None if p + r_ == 0 else round(2 * p * r_ / (p + r_), 4)),
            "recall_over_discussed": round(ok / n_discussed, 4),
            "dev_precision": (round(sum(1 for d in by_split["dev"] if d <= tol) /
                                    len(by_split["dev"]), 4) if by_split["dev"] else None),
            "test_precision": (round(sum(1 for d in by_split["test"] if d <= tol) /
                                     len(by_split["test"]), 4) if by_split["test"] else None),
        }
    return out, (statistics.median(dists) if dists else None), rows


def check_stored(payload, swept):
    """T3. Each file carries a partial precision-only sweep; where they overlap they must agree.

    This is the only independent evidence that `distance()` is the scorer's rule and not a near
    miss, which would look exactly like a tolerance effect.
    """
    stored = payload.get("tolerance_sweep") or {}
    bad = []
    for tol, cell in stored.items():
        if tol in swept:
            if cell["correct"] != swept[tol]["n_correct"] or cell["n_scored"] != swept[tol]["n_placed"]:
                bad.append((tol, cell["correct"], swept[tol]["n_correct"],
                            cell["n_scored"], swept[tol]["n_placed"]))
    return bad


def main(argv=None):
    paths = _paths()
    missing = [c for c, p in paths.items() if not os.path.isfile(p)]
    if missing:
        raise SystemExit(f"not scored yet: {missing}")
    before = {c: _sha(p) for c, p in paths.items()}

    n_discussed = er.n_discussed()
    payloads = {}
    for c, p in paths.items():
        with open(p) as f:
            payloads[c] = json.load(f)
    n_placeable = payloads["placer_control"]["overall"]["n_scoreable"]
    frozen = payloads["placer_control"]["tolerance_words"]

    configs, medians, mismatches = {}, {}, {}
    for c, payload in payloads.items():
        swept, med, rows = sweep_one(payload, n_placeable, n_discussed)
        configs[c] = swept
        medians[c] = med
        bad = check_stored(payload, swept)
        if bad:
            mismatches[c] = bad
        # T4: the scored set must not move with the tolerance.
        assert len({v["n_placed"] for v in swept.values()}) == 1, f"{c}: n_placed moved"

    # `placer_control` searches the corpus transcript while every other row searches ours, so it is
    # ranked alongside them for completeness but the decision the paper makes is among the rest.
    framework = [c for c in CONFIGS if c != "placer_control"]
    ranking = {}
    for tol in TOLERANCES:
        t = str(tol)
        ranking[t] = {
            "by_f1": sorted(CONFIGS, key=lambda c: -(configs[c][t]["f1"] or 0)),
            "by_recall": sorted(CONFIGS, key=lambda c: -configs[c][t]["recall_over_placeable"]),
            "framework_by_f1": sorted(framework, key=lambda c: -(configs[c][t]["f1"] or 0)),
        }
    ref = ranking[str(frozen)]
    changes = {t: {k: v for k, v in ranking[t].items() if v != ref[k]}
               for t in ranking if ranking[t] != ref}

    # The second question: does the quotation protocol's lead widen or narrow?
    #
    # `placer_control` is EXCLUDED from the verbalize side, and getting this wrong inverted the
    # answer on the first run. It is not a competing system: it is a decomposition row, given the
    # corpus's own clean formula and clean transcript, so a "lead over verbalize" computed against
    # it measures our inputs rather than our mechanism. The comparison the paper makes is between
    # the quotation protocol and the verbalize-and-match protocol ON OUR OWN INPUTS, which is
    # `all_matched` and `qwen32b`.
    quote = [c for c in CONFIGS if payloads[c].get("protocol") == "edit_script"]
    verbal = [c for c in CONFIGS if c not in quote and c != "placer_control"]
    gap = {}
    for tol in TOLERANCES:
        t = str(tol)
        bq = max(configs[c][t]["f1"] or 0 for c in quote)
        bv = max(configs[c][t]["f1"] or 0 for c in verbal)
        gap[t] = {"best_quote_f1": round(100 * bq, 1), "best_verbalize_f1": round(100 * bv, 1),
                  "lead_points": round(100 * (bq - bv), 1)}

    after = {c: _sha(p) for c, p in paths.items()}
    untouched = before == after
    out = {
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "what_this_is": "SENSITIVITY ANALYSIS. The published tolerance is unchanged; this reports "
                        "what the table would say at other values. The deliverable is whether the "
                        "ordering survives, not which tolerance is best.",
        "frozen_tolerance": frozen,
        "tolerances": list(TOLERANCES),
        "n_placeable": n_placeable,
        "n_discussed": n_discussed,
        "configurations": configs,
        "median_abs_error_words": medians,
        "ranking": ranking,
        "ranking_changes": changes,
        "protocol_gap_f1": gap,
        "reproduces_stored_sweep": not mismatches,
        "stored_sweep_mismatches": mismatches,
        "frozen_artifacts_untouched": untouched,
    }
    os.makedirs(os.path.dirname(REPORT_JSON), exist_ok=True)
    with open(REPORT_JSON, "w") as f:
        json.dump(out, f, indent=1)
    _write_md(out)

    if mismatches:
        print("T3 FAILED: the recomputation disagrees with the stored sweep:", mismatches)
    if not untouched:
        print("T1 FAILED: a frozen artifact changed")
    print(f"frozen tolerance {frozen}; {len(changes)} tolerance(s) where the ordering differs")
    for tol in TOLERANCES:
        t = str(tol)
        hd = configs["qwen32b_quote15"][t]
        print(f"  {tol:3d} w: LecTeX P {100 * hd['precision']:5.1f}  R {100 * hd['recall_over_placeable']:5.1f}"
              f"  F1 {100 * hd['f1']:5.1f}   lead over verbalize {gap[t]['lead_points']:+5.1f}")
    print(f"wrote {REPORT_JSON}\nwrote {REPORT_MD}")
    return 1 if (mismatches or not untouched) else 0


def _write_md(out):
    L, w = [], None
    L.append("# Tolerance sensitivity")
    w = L.append
    w("")
    w(f"Generated from `{REPORT_JSON}` on {out['generated_at']}. Every number is read from that "
      "file; none is typed in.")
    w("")
    w(out["what_this_is"])
    w("")
    w(f"The published tolerance is **{out['frozen_tolerance']} words** and this phase does not "
      f"change it. Frozen artifacts untouched: **{out['frozen_artifacts_untouched']}**. "
      f"Recomputation reproduces the partial sweep already stored in each scored file: "
      f"**{out['reproduces_stored_sweep']}**.")
    w("")
    for tol in out["tolerances"]:
        t = str(tol)
        w(f"## Tolerance {tol} words" + ("  *(published)*" if tol == out["frozen_tolerance"] else ""))
        w("")
        w("| configuration | placed | P | R | F1 | R, of "
          f"{out['n_discussed']} | dev P | test P | median err |")
        w("|---|---|---|---|---|---|---|---|---|")
        for c in CONFIGS:
            d = out["configurations"][c][t]
            w(f"| `{c}` | {d['n_placed']} | {100 * d['precision']:.1f} | "
              f"{100 * d['recall_over_placeable']:.1f} | {100 * (d['f1'] or 0):.1f} | "
              f"{100 * d['recall_over_discussed']:.1f} | {100 * (d['dev_precision'] or 0):.1f} | "
              f"{100 * (d['test_precision'] or 0):.1f} | {out['median_abs_error_words'][c]} |")
        w("")
    w("## Does the ordering move")
    w("")
    if not out["ranking_changes"]:
        w(f"**No.** At every tolerance from {min(out['tolerances'])} to {max(out['tolerances'])} "
          "words the six configurations rank identically, by F1 and by recall, to the published "
          "order. The paper's conclusion does not depend on where the line was drawn.")
    else:
        w("**Yes, and this matters more than the curve.** The ordering differs from the published "
          "one at:")
        w("")
        for t, ch in out["ranking_changes"].items():
            for key, order in ch.items():
                w(f"- **{t} words**, {key}: " + " > ".join(f"`{c}`" for c in order))
    w("")
    w("## Does the quotation protocol's lead widen or narrow")
    w("")
    w("| tolerance | best quoting F1 | best verbalize F1 | lead |")
    w("|---|---|---|---|")
    for tol in out["tolerances"]:
        g = out["protocol_gap_f1"][str(tol)]
        w(f"| {tol} | {g['best_quote_f1']} | {g['best_verbalize_f1']} | "
          f"{g['lead_points']:+.1f} |")
    w("")
    w("A lead that shrinks as the tolerance grows would say the quotation protocol's advantage is "
      "precision in the final few words, which is a sharper claim than the paper makes today. A "
      "lead that holds says the advantage is finding the mention at all.")
    w("")
    w("## What may not be concluded from this")
    w("")
    w("- **No tolerance here is better than another.** A larger tolerance lifts every "
      "configuration, so the level carries almost no information: at 50 words a placement can be a "
      "sentence and a half from the mark and still count.")
    w("- **The published figure stays at "
      f"{out['frozen_tolerance']} words**, frozen before the test split was scored. Adopting a "
      "value from this curve afterwards would make it a fitted parameter.")
    with open(REPORT_MD, "w") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    sys.exit(main())
