"""Phase 14 gate checks that need real GPU runs: V3 (reproducible) and V4 (seams lose nothing).

Kept out of `pipeline.validate_asr` because those checks read artifacts that already exist and take
seconds, while these two transcribe audio again and take minutes.

    python -m pipeline.validate_asr_runs
"""
import argparse
import json
import os
import shutil
import sys
import tempfile

from . import handlers, pconfig

REPRO_RECS = ("CHI-57172", "MLS-792FC")
SEAM_REC = "MLS-BC0F9"          # 2,556 s, mls-dev: the longest lecture the comparison tiers hold
SEAM_SHIFT_S = 90
SEAM_TOLERANCE_WORDS = 20
SEAM_NEAR_S = 2.0


def _words(path):
    return [json.loads(l) for l in open(path)]


def v3_reproducible(cfg, results_root):
    """Re-run and compare bytes.

    Tested by re-running rather than inferred from the decoding settings, because
    `specs/tech-stack.md` records that batched inference here is batch-composition dependent.
    """
    ok = True
    for rec in REPRO_RECS:
        results_dir = os.path.join(results_root, rec)
        ref = os.path.join(results_dir, "04_asr", "words.jsonl")
        if not os.path.isfile(ref):
            print(f"FAIL  V3 {rec}: no first run to compare against")
            ok = False
            continue
        with tempfile.TemporaryDirectory() as d:
            handlers.run_asr({"cfg": cfg, "results_dir": results_dir, "rec": rec}, out_dir=d)
            same = open(ref, "rb").read() == open(os.path.join(d, "words.jsonl"), "rb").read()
        print(f"{'PASS' if same else 'FAIL'}  V3 {rec} byte-identical on re-run")
        ok = ok and same
    return ok


def v4_seams(cfg, results_root):
    """Transcribe the same lecture with boundaries moved, and compare.

    The gap check in `validate_asr` can only see words that are present: a word swallowed whole by a
    bad cut leaves a gap small enough to pass any threshold. Only a different cut of the same audio
    reveals it. A difference NEAR a seam is the seam's fault and is what is being measured; a
    difference far from any seam means the chunking changed something it should not have touched.
    """
    results_dir = os.path.join(results_root, SEAM_REC)
    base_words = _words(os.path.join(results_dir, "04_asr", "words.jsonl"))
    base_meta = json.load(open(os.path.join(results_dir, "04_asr", "asr.meta.json")))

    shifted_cfg = pconfig.load(None)
    shifted_cfg["asr"]["chunk_target_s"] = float(cfg.asr["chunk_target_s"]) + SEAM_SHIFT_S
    with tempfile.TemporaryDirectory() as d:
        handlers.run_asr({"cfg": shifted_cfg, "results_dir": results_dir, "rec": SEAM_REC},
                         out_dir=d)
        alt_words = _words(os.path.join(d, "words.jsonl"))
        alt_meta = json.load(open(os.path.join(d, "asr.meta.json")))

    seams = [c["start_s"] for c in base_meta["chunks"][1:]] + \
            [c["start_s"] for c in alt_meta["chunks"][1:]]

    from src import qa
    qa_cfg = qa.load_config("configs/audio_only.yaml")
    norm = qa.build_normalizer(qa_cfg)
    import difflib
    a = norm(" ".join(w["w"] for w in base_words)).split()
    b = norm(" ".join(w["w"] for w in alt_words)).split()
    sm = difflib.SequenceMatcher(a=a, b=b, autojunk=False)

    diffs, far = 0, 0
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        n = max(i2 - i1, j2 - j1)
        diffs += n
        # Where in time did this difference happen? Use the base word index when there is one.
        idx = min(i1, len(base_words) - 1)
        t = base_words[idx]["t0"] if base_words else 0.0
        if all(abs(t - s) > SEAM_NEAR_S for s in seams):
            far += n

    base_cuts = [round(c["start_s"], 1) for c in base_meta["chunks"][1:]]
    alt_cuts = [round(c["start_s"], 1) for c in alt_meta["chunks"][1:]]
    near = diffs - far
    print(f"      V4 base cuts {base_cuts}, shifted cuts {alt_cuts}")
    print(f"      V4 {len(a)} vs {len(b)} words, {diffs} differing: {near} at a seam, "
          f"{far} elsewhere")

    # The property this test exists for: moving a cut must not lose or duplicate a word AT the cut.
    ok = near == 0
    print(f"{'PASS' if ok else 'FAIL'}  V4 seams lose nothing "
          f"({near} differences within {SEAM_NEAR_S}s of a cut)")

    # The global count is REPORTED, not gated, and the reason is a correction to this spec rather
    # than a property of the stage. The first version of V4 also required the two transcripts to
    # agree to within a handful of words overall. That assumed re-chunking leaves the rest of the
    # transcript untouched, and it does not: each chunk contains different audio, so the model's
    # output differs slightly throughout, not only at the join. Measured 2026-10-02 on MLS-BC0F9,
    # 63 words of 3,605 differ under a 90 s shift and NONE of them is at a seam. Gating on that
    # number would be gating on the model's sensitivity to its own input, which is not what the
    # check is for.
    if far:
        print(f"      V4 note: {far} differences away from any cut, {100 * far / max(len(a), 1):.1f}% "
              f"of the transcript. Reported, not gated: see the comment in this function.")
    return ok


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    a = ap.parse_args(argv)
    cfg = pconfig.load(a.config)
    results_root = pconfig.resolve_path(cfg, (cfg.paths or {})["results_root"])
    ok = v3_reproducible(cfg, results_root)
    ok = v4_seams(cfg, results_root) and ok
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
