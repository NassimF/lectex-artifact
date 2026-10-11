#!/usr/bin/env python3
"""Video to accessible enriched transcript: the single CLI entry point.

One command runs the whole pipeline (Phase 22, 2026-10-11). Every stage is implemented; none
reports `not_implemented` any more.

  python -m pipeline.run --video data/videos/MLS-A74A9.mp4 --id MLS-A74A9
  python -m pipeline.run --video lec.mp4 --stages ocr..slides
  python -m pipeline.run --video lec.mp4 --dry-run

RESUMABLE, and that is not new: a stage whose outputs are complete is skipped, and a stage whose
inputs were replaced is marked stale and refuses to be used until re-run. Interrupt it and run the
same command again.

THREE STAGES CANNOT SHARE THIS INTERPRETER, which is why one command used to be three. The layout
detector needs paddle, with no GPU build here; the formula recognizer and the selector need torch
and a GPU. Each such stage names an `env` in the stage table, the config maps that name to an
interpreter under `envs:`, and the driver re-invokes itself there for that stage alone. The plan
is printed before anything runs. A missing or unset interpreter is refused rather than defaulted,
because falling back to this one would run a different engine than the run record claims.

Imports nothing heavy on purpose: no torch, transformers, librosa, paddleocr, and not `src/qa.py`,
whose `load_config` raises without an M3AV corpus. That is what lets this run on any lecture video.
See `specs/2026-07-30-pipeline-scaffold/requirements.md`, Key Decision 3.
"""
import argparse
import datetime
import os
import shlex
import subprocess
import sys

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    __package__ = "pipeline"

from pipeline import handlers, pconfig, provenance, runctx, stages

EPILOG = f"""{stages.help_table()}

examples:
  python -m pipeline.run --video data/videos/MLS-A74A9.mp4 --id MLS-A74A9
  python -m pipeline.run --video lec.mp4 --stages audio,frames
  python -m pipeline.run --video lec.mp4 --stages ocr..slides --fresh
  python -m pipeline.run --video lec.mp4 --dry-run

Stages that need another interpreter are delegated to it automatically; see `envs:` in the
config. Re-running the same command resumes: complete stages are skipped.
The full recipe and the phase order live in specs/.
"""


def build_parser():
    p = argparse.ArgumentParser(
        prog="python -m pipeline.run",
        description="Turn a lecture video into an accessible enriched transcript.",
        epilog=EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--video", required=True, metavar="PATH",
                   help="the input lecture video (a local file)")
    p.add_argument("--id", dest="video_id", metavar="VIDEO_ID", default=None,
                   help="name for the artifact directory; defaults to the video filename stem. "
                        "Use an M3AV recording id (e.g. MLS-A74A9) to line up with M3AV gold.")
    p.add_argument("--stages", default="all", metavar="SPEC",
                   help="comma list and/or inclusive first..last range of stage tokens, "
                        "or 'all' (default). See the stage table below.")
    p.add_argument("--config", default=None, metavar="PATH",
                   help="pipeline config YAML (default: pipeline/config.yaml)")
    p.add_argument("--results-root", default=None, metavar="PATH",
                   help="override paths.results_root from the config. A relative path resolves "
                        "against the current directory (the config's own value resolves against "
                        "the config file's directory).")
    p.add_argument("--seed", type=int, default=None,
                   help="override the config seed")
    p.add_argument("--fresh", nargs="?", const="", default=None, metavar="STAGES",
                   help="redo work: bare --fresh clears every selected stage; --fresh audio,frames "
                        "clears only those. Stages that CONSUME what was cleared are marked stale "
                        "(never deleted) and refuse to be used until re-run. Refuses entirely "
                        f"unless the directory has a {provenance.SNAPSHOT_NAME}, proving we made it.")
    p.add_argument("--dry-run", action="store_true",
                   help="print the resolved plan and config, then exit. Writes nothing.")
    p.add_argument("--source-url", default=None, metavar="URL",
                   help="where the video came from. Recorded in the run directory as "
                        "url/<VIDEO_ID>.mp4.ytbUrl, so the run says what it was built from. "
                        "Set automatically by pipeline.run_sample.")
    p.add_argument("--show-graph", action="store_true",
                   help="print the stage dependency graph and exit")
    return p


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--show-graph" in argv:
        print(stages.graph_table())
        return 0
    args = build_parser().parse_args(argv)

    try:
        return _run(args, argv)
    except stages.StageSelectionError as e:
        return _fail(f"bad --stages value: {e}")
    except runctx.PipelineError as e:
        return _fail(str(e))
    except (FileNotFoundError, ValueError, KeyError) as e:
        return _fail(f"config error: {e}")


def _fail(message):
    print(f"ERROR: {message}", file=sys.stderr)
    return 1


def _interpreter_for(stage, cfg):
    """The interpreter this stage needs, or None when the running one will do.

    Returns None rather than the current path when they are the same file, so the common case
    costs no subprocess and the child invocation cannot recurse into itself.
    """
    if not stage.env:
        return None
    configured = (cfg.envs or {}).get(stage.env)
    if not configured:
        raise stages.StageSelectionError(
            f"{stage.token}: stage needs the `{stage.env}` interpreter but config `envs.{stage.env}` "
            f"is empty. It is required rather than defaulted: falling back to this interpreter "
            f"would run a different engine than the run record claims.")
    if not (os.path.isfile(configured) and os.access(configured, os.X_OK)):
        raise stages.StageSelectionError(
            f"{stage.token}: config `envs.{stage.env}` is not an executable file: {configured}")
    if os.path.realpath(configured) == os.path.realpath(sys.executable):
        return None
    return configured


def _child_argv(argv, token):
    """The same invocation, narrowed to one stage, with --fresh dropped.

    --fresh is the parent's business: it has already cleared the stage, and passing it on would
    have the child clear what it is about to write.
    """
    out, skip = [], False
    for i, a in enumerate(argv):
        if skip:
            skip = False
            continue
        if a == "--stages":
            skip = True
            continue
        if a.startswith("--stages="):
            continue
        if a == "--fresh":
            # bare --fresh takes an optional value; drop a following non-flag token with it
            if i + 1 < len(argv) and not argv[i + 1].startswith("-"):
                skip = True
            continue
        if a.startswith("--fresh="):
            continue
        out.append(a)
    return out + ["--stages", token]


def _delegate(python, token, argv):
    """Run one stage in another interpreter, streaming its output. Returns its exit code."""
    cmd = [python, "-m", "pipeline.run"] + _child_argv(argv, token)
    print(f"  -> {token} needs a different interpreter; delegating to {python}", flush=True)
    print(f"     {shlex.join(cmd)}", flush=True)
    return subprocess.call(cmd, cwd=os.getcwd())


def _run(args, argv):
    selected = stages.parse_selection(args.stages)
    # --fresh with no value means "every selected stage"; with a value, only those stages.
    fresh_tokens = None if args.fresh is None else stages.parse_selection(args.fresh or "all")
    if args.fresh == "":
        fresh_tokens = ()
    cfg = pconfig.load(args.config, overrides={"seed": args.seed})

    video_path = runctx.check_video(args.video)
    video_id = runctx.derive_id(video_path, args.video_id)

    # A relative --results-root resolves against the cwd, which is what someone typing a path
    # expects. A relative config value resolves against the config file's directory, so that
    # `results_root: results` means pipeline/results/ no matter where the command is run from.
    if args.results_root:
        results_root = os.path.abspath(os.path.expanduser(args.results_root))
    else:
        root_value = (cfg.paths or {}).get("results_root")
        if not root_value:
            raise runctx.PipelineError(
                "no results root: set paths.results_root in the config or pass --results-root")
        results_root = pconfig.resolve_path(cfg, root_value)
    results_dir = os.path.join(results_root, video_id)

    now = datetime.datetime.now()
    run = {
        "video_id": video_id,
        "video_path": video_path,
        "results_dir": results_dir,
        "stages": selected,
        "seed": cfg.seed,
        "fresh": list(fresh_tokens) if fresh_tokens else (fresh_tokens is not None),
        "source_url": args.source_url,
        "command": "python -m pipeline.run " + " ".join(shlex.quote(a) for a in argv),
        "started_at": now.isoformat(timespec="seconds"),
    }

    print(f"video     {video_path}")
    print(f"id        {video_id}")
    print(f"config    {cfg.config_path}")
    print(f"seed      {cfg.seed}")
    print(f"results   {results_dir}")
    print(f"stages    {', '.join(selected)}")

    # Phase 22: say up front which stages this one command will hand to another interpreter, so
    # the plan is visible before anything runs rather than discovered 40 minutes in.
    delegated = [(t, _interpreter_for(stages.BY_TOKEN[t], cfg)) for t in selected]
    delegated = [(t, p) for t, p in delegated if p]
    if delegated:
        print("delegated " + ", ".join(f"{t} -> {p}" for t, p in delegated))

    if args.dry_run:
        print("\n--dry-run: nothing was written. Resolved config follows.\n")
        print(pconfig.to_yaml(provenance.snapshot(cfg, run)), end="")
        return 0

    runctx.check_results_root(results_root)
    runctx.create_layout(results_dir)
    runctx.write_source_url(results_dir, video_id, args.source_url)

    # --fresh: report the full blast radius BEFORE touching anything, so a surprising cascade can
    # be seen and interrupted rather than discovered afterwards.
    cleared = marked = ()
    if fresh_tokens is not None:
        will_clear = fresh_tokens or selected
        will_stale = stages.dependents_of_many(will_clear)
        holding = set(runctx.existing_artifacts(results_dir))
        print(f"\n--fresh: will clear   {', '.join(will_clear)}")
        print(f"--fresh: will mark stale {', '.join(t for t in will_stale if t in holding) or '(none)'}")
        untouched = [t for t in stages.TOKENS if t not in set(will_clear) | set(will_stale)]
        print(f"--fresh: untouched    {', '.join(untouched) or '(none)'}\n")
        marked = runctx.mark_stale(results_dir, will_stale, because=will_clear,
                                   command=run["command"])
        cleared = runctx.clear_stages(results_dir, will_clear)

    pre_existing = runctx.existing_artifacts(results_dir)

    snapshot_path = os.path.join(results_dir, provenance.SNAPSHOT_NAME)
    run["stale_at_start"] = sorted(runctx.stale_stages(results_dir))
    provenance.write_snapshot(snapshot_path, cfg, run)

    log = provenance.RunLog(os.path.join(results_dir, provenance.LOG_NAME))
    stamp = run["started_at"]
    log.event(stamp, "run.start", f"id={video_id} video={video_path}")
    log.event(stamp, "run.config", f"{cfg.config_path} seed={cfg.seed}")
    log.event(stamp, "run.stages", ", ".join(selected))
    if cleared:
        log.event(stamp, "run.fresh", f"cleared {', '.join(cleared)}")
    if marked:
        log.event(stamp, "run.stale", f"marked stale {', '.join(marked)}")

    run["cfg"] = cfg
    n_ok = n_skipped = 0
    for token in selected:
        stage = stages.BY_TOKEN[token]
        # A stage marked stale is NOT complete, however many files it holds: its outputs were built
        # from inputs that have since been replaced. Skipping it here would silently pass stale
        # results downstream, which is the exact failure this design exists to prevent.
        own_stale = runctx.read_stale(results_dir, token)
        if handlers.is_complete(results_dir, token) and token not in set(cleared) and not own_stale:
            detail = (f"{stage.dirname} already complete "
                      f"({', '.join(pre_existing.get(token, [])[:3])}); "
                      f"left untouched (use --fresh {token} to redo)")
            log.event(stamp, "stage.skip", f"{token:<11} {detail}")
            n_skipped += 1
            continue
        if own_stale:
            log.event(stamp, "stage.stale",
                      f"{token:<11} rebuilding: stale since {own_stale.get('since', '?')} "
                      f"({', '.join(own_stale.get('stale_because') or ['?'])} was replaced)")
        runctx.check_inputs_fresh(results_dir, token)   # refuses rather than using stale input

        # Phase 22: three stages cannot share an interpreter with the rest, so rather than asking
        # for three invocations the driver re-invokes itself for those stages. Resumability is
        # unchanged: the child skips what is already complete, exactly as the parent does.
        other = _interpreter_for(stage, cfg)
        if other:
            rc = _delegate(other, token, argv)
            if rc != 0:
                log.event(stamp, "stage.failed", f"{token:<11} delegated run exited {rc}")
                return _fail(f"{token}: delegated run in {other} exited {rc}")
            log.event(stamp, "stage.ok", f"{token:<11} {stage.dirname:<13} (delegated)")
            n_ok += 1
            continue

        result = stage.handler(run)
        if result.get("status") == "not_implemented":
            log.event(stamp, "stage.not_implemented",
                      f"{token:<11} {stage.dirname:<13} arrives in {result['implemented_in']}")
            continue
        extra = " ".join(f"{k}={v}" for k, v in result.items() if k != "status")
        log.event(stamp, "stage.ok", f"{token:<11} {stage.dirname:<13} {extra}")
        n_ok += 1

    log.event(datetime.datetime.now().isoformat(timespec="seconds"), "run.end",
              f"{len(selected)} selected, {n_ok} ran, {n_skipped} already complete")
    print(f"\nwrote {os.path.relpath(snapshot_path)} and {provenance.LOG_NAME}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
