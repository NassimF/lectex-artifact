"""Run the baseline configurations over the same audio and the same chunk boundaries.

Every configuration goes through `handlers.run_asr`, so the chunk plan, the gap repair and the
output schema are identical and a single scorer reads them all without a special case. The only
thing that differs between configurations is the model, which is the point.

Writes to `pipeline/results/<REC>/04_asr/arms/<config>/`, leaving the chosen configuration's output
at `04_asr/` untouched.

    python -m pipeline.asr_baselines --configs whisper_large_v3,granite_speech_41_2b
"""
import argparse
import os
import sys
import traceback

from . import handlers, pconfig, runctx, stages

TIERS = ("smoke", "mls-dev")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--configs", default="whisper_large_v3,granite_speech_41_2b")
    ap.add_argument("--recs", default=None, help="comma list; default is smoke + mls-dev")
    ap.add_argument("--config", default=None, help="pipeline config YAML")
    args = ap.parse_args(argv)

    cfg = pconfig.load(args.config)
    if args.recs:
        recs = [r.strip() for r in args.recs.split(",") if r.strip()]
    else:
        from . import sample
        manifest = sample.load()
        recs = sorted({l["rec"] for t in TIERS
                       for l in sample.filter_lectures(manifest, tier=t)})

    results_root = pconfig.resolve_path(cfg, (cfg.paths or {})["results_root"])
    failures = 0
    for name in [c.strip() for c in args.configs.split(",") if c.strip()]:
        for rec in recs:
            results_dir = os.path.join(results_root, rec)
            out_dir = os.path.join(results_dir, stages.BY_TOKEN["asr"].dirname,
                                   handlers.ASR_ARMS_DIR, name)
            if os.path.isfile(os.path.join(out_dir, handlers.ASR_META)):
                print(f"skip   {name:22} {rec}  (already done)")
                continue
            ctx = {"cfg": cfg, "results_dir": results_dir, "rec": rec}
            try:
                r = handlers.run_asr(ctx, config_name=name, out_dir=out_dir)
                print(f"ok     {name:22} {rec}  words={r['words']} chunks={r['chunks']} "
                      f"wall={r['wall_s']}s")
            except Exception as e:
                failures += 1
                print(f"FAIL   {name:22} {rec}  {type(e).__name__}: {e}")
                traceback.print_exc(limit=3)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
