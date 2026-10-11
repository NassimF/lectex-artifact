"""Check Phase 15's gated invariants, and report the figures that are not gated.

    python -m pipeline.validate_utterances --all            # check what is on disk
    python -m pipeline.validate_utterances --all --run      # regenerate first, then check
    python -m pipeline.validate_utterances --rec MLS-C00E5

The invariants are V1 to V5 of `specs/2026-10-05-utterance-segmentation/validation.md`, implemented
in `pipeline.segmenter.check_invariants` so that the stage handler, the unit tests and this validator
all decide them with the same code. V6, determinism, is checked here by segmenting twice and
comparing the serialized records; V7, the unit tests, is a subprocess.

**Why the checks are structural and not accuracy-shaped.** There is no ground truth for correct
utterance boundaries that generalizes beyond M3AV, and our rules deliberately differ from theirs, so
boundary agreement would measure a difference we chose. What is left is that the stage must lose
nothing and respect its own bound. The duration distribution and the forced-cut rate are reported
with no threshold attached, because a threshold invented after seeing the data is not a gate.

Writes `pipeline/reports/phase-15-utterances.json`, so the report's numbers have a source that is
not a terminal scrollback.
"""
import argparse
import datetime
import json
import os
import subprocess
import sys

from . import handlers, pconfig, segmenter, stages

REPORT_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "reports", "phase-15-utterances.json")


def _recs(results_root, explicit=None):
    if explicit:
        return [r.strip() for r in explicit.split(",") if r.strip()]
    asr_dir = stages.BY_TOKEN["asr"].dirname
    return sorted(r for r in os.listdir(results_root)
                  if os.path.isfile(os.path.join(results_root, r, asr_dir, handlers.ASR_JSONL)))


def _read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def _pct(sorted_vals, p):
    if not sorted_vals:
        return None
    return round(sorted_vals[min(len(sorted_vals) - 1, int(p * len(sorted_vals)))], 3)


def check_lecture(results_dir, rec, cfg):
    """Validate one lecture. Returns (per_lecture_record, [violations], [utterance dicts])."""
    u = cfg.utterances
    cap_s = float(u["cap_s"])
    asr_dir = os.path.join(results_dir, stages.BY_TOKEN["asr"].dirname)
    utt_dir = os.path.join(results_dir, stages.BY_TOKEN["utterances"].dirname)

    words = _read_jsonl(os.path.join(asr_dir, handlers.ASR_JSONL))
    rows = _read_jsonl(os.path.join(utt_dir, handlers.UTT_JSONL))
    with open(os.path.join(utt_dir, handlers.UTT_META)) as f:
        meta = json.load(f)

    # V1 to V5 are decided on the objects, so the same code the handler used decides them again
    # here, over the file as it was actually written rather than over an in-memory list.
    utterances = [segmenter.Utterance(
        i=r["i"], t0=r["t0"], t1=r["t1"], w0=r["w0"], w1=r["w1"], cut=r["cut"],
        text=r["text"], gap_s=r["gap_s"], spans_seam=r["spans_seam"]) for r in rows]
    bad = [f"{rec}: {b}" for b in segmenter.check_invariants(words, utterances, cap_s)]

    # The meta file must agree with the file beside it, or `is_complete` would accept a short write.
    if meta.get("n_utterances") != len(rows):
        bad.append(f"{rec}: meta says {meta.get('n_utterances')} utterances, file holds {len(rows)}")
    if meta.get("n_words") != len(words):
        bad.append(f"{rec}: meta says {meta.get('n_words')} words, transcript holds {len(words)}")
    if sum(meta.get("cuts", {}).values()) != len(rows):
        bad.append(f"{rec}: cut counts do not sum to the utterance count")
    if meta.get("cuts", {}).get("end") not in (0, 1):
        bad.append(f"{rec}: cuts.end is {meta.get('cuts', {}).get('end')}, expected 0 or 1")

    # Schema: exactly the specified fields, no more, and gap_s set exactly when it should be.
    expected_fields = {"i", "t0", "t1", "w0", "w1", "cut", "gap_s", "spans_seam", "text"}
    for r in rows:
        if set(r) != expected_fields:
            bad.append(f"{rec}: utterance {r.get('i')} has fields {sorted(set(r))}")
            break
    # `gap_s` is set exactly when the cut came from the largest-gap search. The one forced cut that
    # has no gap is the single-word carve-out, where no split point existed at all. Note a forced cut
    # CAN legitimately produce a single-word utterance WITH a gap, when the largest silence happened
    # to fall right after the first word; an earlier version of this check conflated that case with
    # the carve-out and failed on 8 of the 11 lectures.
    for r in rows:
        carve_out = r["w1"] - r["w0"] == 1 and r["t1"] - r["t0"] > cap_s + 1e-6
        want_gap = r["cut"] == "forced" and not carve_out
        if want_gap and r["gap_s"] is None:
            bad.append(f"{rec}: forced utterance {r['i']} reports no gap")
            break
        if not want_gap and r["gap_s"] is not None:
            bad.append(f"{rec}: {r['cut']} utterance {r['i']} reports a gap of {r['gap_s']}")
            break

    # V6: determinism. Segment the same words again and compare the records byte for byte.
    again = [x.as_record() for x in segmenter.plan_utterances(words, u)]
    if again != rows:
        bad.append(f"{rec}: V6 re-segmenting the same words gave a different result")
    # The companion check: the output must actually depend on the config, or V6 is vacuous.
    tighter = segmenter.plan_utterances(words, dict(u, cap_s=cap_s / 3))
    if len(tighter) <= len(rows):
        bad.append(f"{rec}: V6 a third of the cap produced no more utterances, so the "
                   f"determinism check proves nothing")

    rec_out = {"rec": rec, "n_words": len(words)}
    rec_out.update({k: meta[k] for k in
                    ("n_utterances", "cuts", "forced_frac", "duration_s", "forced_gap_s",
                     "n_over_cap_single_word", "n_spans_seam", "asr_unexplained_speech_s",
                     "audio_duration_s") if k in meta})
    return rec_out, bad, rows


def pool(per_lecture, all_rows, cap_s):
    """Pool the underlying utterances. Never average per-lecture rates.

    The caller pools MLS only for anything publishable; see `main`. This function pools what it is
    given.

    CHI-57172 is 234 seconds of audio and MLS-E9A6D is 3,240. Averaging their forced-cut rates would
    weight them equally, which would be a different and less meaningful quantity. Phase 14's scorer
    follows the same rule.
    """
    n = len(all_rows)
    durations = sorted(r["t1"] - r["t0"] for r in all_rows)
    gaps = sorted(r["gap_s"] for r in all_rows if r["gap_s"] is not None)
    cuts = {c: sum(1 for r in all_rows if r["cut"] == c) for c in segmenter.CUTS}
    return {
        "n_lectures": len(per_lecture),
        "n_words": sum(p["n_words"] for p in per_lecture),
        "n_utterances": n,
        "cuts": cuts,
        "forced_frac": round(cuts["forced"] / n, 4) if n else None,
        "duration_s": {"median": _pct(durations, 0.5), "p90": _pct(durations, 0.9),
                       "max": round(durations[-1], 3) if durations else None,
                       "mean": round(sum(durations) / n, 3) if n else None,
                       "frac_under_2s": round(sum(1 for d in durations if d < 2.0) / n, 4),
                       "frac_single_word": round(
                           sum(1 for r in all_rows if r["w1"] - r["w0"] == 1) / n, 4)},
        "forced_gap_s": {"median": _pct(gaps, 0.5), "p10": _pct(gaps, 0.1),
                         "p25": _pct(gaps, 0.25), "p75": _pct(gaps, 0.75),
                         "frac_under_0_2": round(sum(1 for g in gaps if g < 0.2) / len(gaps), 4)
                         } if gaps else None,
        "n_over_cap_single_word": sum(1 for r in all_rows
                                      if r["t1"] - r["t0"] > cap_s + 1e-6
                                      and r["w1"] - r["w0"] == 1),
        "n_spans_seam": sum(1 for r in all_rows if r["spans_seam"]),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--all", action="store_true", help="every lecture with a transcript on disk")
    ap.add_argument("--rec", default=None, help="comma list of recording ids")
    ap.add_argument("--run", action="store_true",
                    help="run the stage before checking, so one command regenerates and validates")
    ap.add_argument("--config", default=None)
    ap.add_argument("--no-report", action="store_true", help="skip writing the report JSON")
    args = ap.parse_args(argv)
    if not (args.all or args.rec):
        ap.error("pass --all or --rec")

    cfg = pconfig.load(args.config)
    root = pconfig.resolve_path(cfg, (cfg.paths or {})["results_root"])
    recs = _recs(root, args.rec)
    cap_s = float(cfg.utterances["cap_s"])

    if args.run:
        for rec in recs:
            ctx = {"cfg": cfg, "results_dir": os.path.join(root, rec), "rec": rec}
            r = handlers.run_utterances(ctx)
            print(f"ran    {rec:11s} words={r['words']:6d} utterances={r['utterances']:5d} "
                  f"forced={r['forced_frac']:.3f} wall={r['wall_s']}s")
        print()

    per_lecture, violations, all_rows, per_lecture_rows = [], [], [], []
    for rec in recs:
        try:
            p, bad, rows = check_lecture(os.path.join(root, rec), rec, cfg)
        except FileNotFoundError as e:
            violations.append(f"{rec}: missing output ({e.filename})")
            continue
        per_lecture.append(p)
        per_lecture_rows.append(rows)
        violations += bad
        all_rows += rows
        d, g = p["duration_s"], p.get("forced_gap_s") or {}
        print(f"{'OK  ' if not bad else 'FAIL'} {rec:11s} "
              f"words {p['n_words']:6d} utt {p['n_utterances']:5d} "
              f"forced {p['forced_frac']:.3f}  "
              f"dur med {d['median']:5.2f} p90 {d['p90']:5.2f} max {d['max']:5.2f}  "
              f"gap med {g.get('median', 0) or 0:4.2f}  "
              f"seam {p['n_spans_seam']:2d}  over-cap-1w {p['n_over_cap_single_word']}  "
              f"unexpl {p.get('asr_unexplained_speech_s')}s")

    pooled = pool(per_lecture, all_rows, cap_s) if all_rows else {}
    # MLS only, which is the publishable figure. The project's scope is MLS (specs/evaluation.md §0:
    # no published figure may contain a non-MLS lecture), and the tier includes CHI-57172 as a smoke
    # fixture. The `pooled` block above covers whatever was run and is a diagnostic; `pooled_mls` is
    # what a report or a paper may quote.
    mls_lect = [p_ for p_ in per_lecture if p_["rec"].startswith("MLS-")]
    mls_rows = [r for p_, rs in zip(per_lecture, per_lecture_rows) for r in rs
                if p_["rec"].startswith("MLS-")]
    pooled_mls = pool(mls_lect, mls_rows, cap_s) if mls_rows else {}
    if pooled_mls:
        pm = pooled_mls
        print(f"\nPUBLISHABLE, MLS only, {pm['n_lectures']} lectures: {pm['n_utterances']} utterances, "
              f"{pm['n_words']} words, forced {100 * pm['forced_frac']:.1f}%, "
              f"median {pm['duration_s']['median']}s, p90 {pm['duration_s']['p90']}s, "
              f"under 2 s {100 * pm['duration_s']['frac_under_2s']:.1f}%, "
              f"single-word {100 * pm['duration_s']['frac_single_word']:.1f}%")
    if pooled:
        print(f"diagnostic, all {pooled['n_lectures']} lectures: {pooled['n_utterances']} utterances, "
              f"{pooled['n_words']} words, forced {100 * pooled['forced_frac']:.1f}%, "
              f"median {pooled['duration_s']['median']}s, p90 {pooled['duration_s']['p90']}s, "
              f"under 2 s {100 * pooled['duration_s']['frac_under_2s']:.1f}%, "
              f"single-word {100 * pooled['duration_s']['frac_single_word']:.1f}%")

    # V7: the unit tests, for both the segmenter and the config loader the constants live in.
    test_results = {}
    for mod in ("pipeline.tests.test_segmenter", "pipeline.tests.test_pconfig"):
        r = subprocess.run([sys.executable, "-m", mod], capture_output=True, text=True)
        test_results[mod] = r.returncode == 0
        line = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ""
        print(f"{'OK  ' if r.returncode == 0 else 'FAIL'} {mod}: {line}")
        if r.returncode != 0:
            violations.append(f"{mod} failed")

    names = ("V1 partition", "V2 monotonic", "V3 cap with carve-out", "V4 no empty utterance",
             "V5 text round-trip", "V6 determinism")
    invariants = {}
    for n in names:
        tag = n.split()[0]
        hits = [v for v in violations if f": {tag} " in v or v.endswith(tag)]
        invariants[n] = {"passed": not hits, "failures": hits}
    # Anything that matched no V-prefix is a schema or bookkeeping failure rather than an invariant.
    other = [v for v in violations
             if not any(f": {n.split()[0]} " in v for n in names)]
    invariants["schema and bookkeeping"] = {"passed": not other, "failures": other}
    invariants["V7 unit tests"] = {"passed": all(test_results.values()),
                                   "failures": [m for m, ok in test_results.items() if not ok]}

    if not args.no_report:
        os.makedirs(os.path.dirname(REPORT_JSON), exist_ok=True)
        with open(REPORT_JSON, "w") as f:
            json.dump({"generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
                       "config": {k: cfg.utterances.get(k) for k in
                                  ("cap_s", "sentence_enders", "strip_trailing")},
                       "scope_note": ("`pooled_mls` is the publishable figure: the project's scope "
                                      "is MLS only and no published figure may contain a non-MLS "
                                      "lecture (specs/evaluation.md section 0). `pooled` covers every "
                                      "lecture run, including the CHI-57172 smoke fixture, and is a "
                                      "diagnostic."),
                       "invariants": invariants,
                       "per_lecture": per_lecture,
                       "pooled_mls": pooled_mls,
                       "pooled": pooled}, f, indent=1)
        print(f"\nwrote {os.path.relpath(REPORT_JSON)}")

    print()
    for name, res in invariants.items():
        print(f"  {'PASS' if res['passed'] else 'FAIL'}  {name}")
        for f_ in res["failures"][:5]:
            print(f"        {f_}")
    ok = all(r["passed"] for r in invariants.values())
    print(f"\n{'ALL CHECKS PASS' if ok else 'CHECKS FAILED'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
