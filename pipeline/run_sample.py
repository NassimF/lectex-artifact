"""Run pipeline stages over every lecture in a sample manifest.

The CLI in `pipeline/run.py` deliberately takes one video, because the framework must work on a
single arbitrary lecture. This is the development-time convenience wrapper that walks a tier of
`samples/m3av_mls_sample.json` and invokes that same CLI per lecture, so batch runs and single runs
go through identical code.

  python -m pipeline.run_sample --tier smoke --stages audio,frames
  python -m pipeline.run_sample --stages audio,frames --fresh frames
"""
import argparse
import subprocess
import sys
import time

from pipeline import sample


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m pipeline.run_sample",
                                 description="Run pipeline stages over a manifest tier.")
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--tier", default=None, choices=sample.TIERS)
    ap.add_argument("--stages", default="all")
    ap.add_argument("--fresh", nargs="?", const="", default=None)
    ap.add_argument("--config", default=None)
    ap.add_argument("--only", default=None, help="comma list of recording ids")
    args = ap.parse_args(argv)

    m = sample.load(args.manifest)
    lectures = sample.filter_lectures(m, tier=args.tier, available_only=True)
    if args.only:
        want = set(args.only.split(","))
        lectures = [l for l in lectures if l["rec"] in want]
    if not lectures:
        print("no lectures selected", file=sys.stderr)
        return 1

    print(f"{len(lectures)} lecture(s), stages={args.stages}\n")
    failed, t0 = [], time.time()
    for i, lec in enumerate(lectures, 1):
        rec = lec["rec"]
        cmd = [sys.executable, "-m", "pipeline.run",
               "--video", lec["video_path"], "--id", rec, "--stages", args.stages]
        if lec.get("url"):
            cmd += ["--source-url", lec["url"]]
        if args.config:
            cmd += ["--config", args.config]
        if args.fresh is not None:
            cmd += ["--fresh"] + ([args.fresh] if args.fresh else [])
        t = time.time()
        out = subprocess.run(cmd, capture_output=True, text=True)
        status = "ok" if out.returncode == 0 else "FAILED"
        if out.returncode != 0:
            failed.append(rec)
        lines = [l for l in out.stdout.splitlines() if "stage.ok" in l or "stage.skip" in l]
        print(f"[{i}/{len(lectures)}] {rec:<11} {status}  {time.time() - t:5.1f}s")
        for l in lines:
            print(f"        {l.split('  ', 1)[-1].strip()}")
        if out.returncode != 0:
            print((out.stderr or out.stdout).strip()[-500:], file=sys.stderr)

    print(f"\ndone in {time.time() - t0:.0f}s: {len(lectures) - len(failed)} ok, "
          f"{len(failed)} failed" + (f" ({', '.join(failed)})" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
