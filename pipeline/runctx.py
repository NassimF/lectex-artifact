"""Input validation, the staged output layout, and the `--fresh` guard.

Every failure here raises `PipelineError`, which `run.py` turns into a non-zero exit with a specific
message. Nothing is guessed and nothing falls back, per the "no silent fallbacks" non-negotiable in
`specs/mission.md`.

The directory tree is defined by `stages.STAGES` plus `stages.EXTRA_DIRS`, so it cannot drift from
the CLI's idea of what the stages are. It must match `specs/dataset-schema.md` section 1.
"""
import json
import os
import re
import shutil

from . import provenance, stages

# Anything that would escape the results root or confuse a path.
_ID_OK = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")

VIDEO_SUFFIXES = (".mp4", ".mkv", ".webm", ".mov", ".avi", ".m4v", ".flv", ".mpg", ".mpeg", ".ts")


class PipelineError(Exception):
    """A user-facing failure: bad input, bad config, or an unusable output location."""


def check_video(path):
    """Resolve and validate the input video. Phase 1 does not decode it, only stats it."""
    if not path:
        raise PipelineError("no video given. Pass --video /path/to/lecture.mp4")
    resolved = os.path.abspath(os.path.expanduser(path))
    if not os.path.exists(resolved):
        raise PipelineError(f"video not found: {resolved}")
    if os.path.isdir(resolved):
        raise PipelineError(f"--video expects a file, but this is a directory: {resolved}")
    if not os.path.isfile(resolved):
        raise PipelineError(f"--video is not a regular file: {resolved}")
    if not os.access(resolved, os.R_OK):
        raise PipelineError(f"video is not readable (check permissions): {resolved}")
    if os.path.getsize(resolved) == 0:
        raise PipelineError(f"video file is empty: {resolved}")
    suffix = os.path.splitext(resolved)[1].lower()
    if suffix not in VIDEO_SUFFIXES:
        raise PipelineError(
            f"unrecognized video extension {suffix or '(none)'}: {resolved}\n"
            f"Expected one of: {', '.join(VIDEO_SUFFIXES)}. "
            f"Rename the file if it really is a video container.")
    return resolved


def derive_id(video_path, explicit=None):
    """The artifact directory name. Defaults to the video's filename stem.

    An explicit --id lets a run carry an M3AV recording id (for example MLS-A74A9) so Stage E can
    line our output up with M3AV gold. Nothing here resolves an M3AV path from the id.
    """
    video_id = explicit if explicit else os.path.splitext(os.path.basename(video_path))[0]
    video_id = video_id.strip()
    if not video_id:
        raise PipelineError("--id is empty")
    if not _ID_OK.match(video_id):
        raise PipelineError(
            f"invalid id {video_id!r}. Use letters, digits, dot, dash, or underscore, "
            f"starting with a letter or digit, since the id becomes a directory name.")
    return video_id


def check_results_root(root):
    """The results root must exist or be creatable, and be writable. Fail loudly if not."""
    root = os.path.abspath(os.path.expanduser(root))
    probe = root
    while probe and not os.path.exists(probe):
        parent = os.path.dirname(probe)
        if parent == probe:
            break
        probe = parent
    if not os.path.isdir(probe):
        raise PipelineError(f"results root is not usable, no existing parent directory: {root}")
    if not os.access(probe, os.W_OK | os.X_OK):
        raise PipelineError(f"results root is not writable: {root} (blocked at {probe})")
    try:
        os.makedirs(root, exist_ok=True)
    except OSError as e:
        raise PipelineError(f"could not create results root {root}: {e}") from e
    if not os.access(root, os.W_OK):
        raise PipelineError(f"results root exists but is not writable: {root}")
    return root


def layout(results_dir):
    """Every directory in the run tree, per specs/dataset-schema.md section 1."""
    dirs = [os.path.join(results_dir, s.dirname) for s in stages.STAGES]
    dirs += [os.path.join(results_dir, extra) for extra in stages.EXTRA_DIRS]
    return dirs


def is_pipeline_owned(results_dir):
    """True when the ownership sentinel is present, meaning we wrote this directory.

    The sentinel is `config.snapshot.yaml` at the directory root. Only this pipeline writes it, so
    it is what keeps --fresh from becoming an unguarded recursive delete on a user-supplied
    --results-root.
    """
    return os.path.isfile(os.path.join(results_dir, provenance.SNAPSHOT_NAME))


def _require_owned(results_dir):
    if not is_pipeline_owned(results_dir):
        raise PipelineError(
            f"refusing --fresh on {results_dir}\n"
            f"It has no {provenance.SNAPSHOT_NAME}, so this pipeline did not create it and "
            f"clearing it could destroy unrelated data. Delete the directory by hand if you are "
            f"sure it is not needed.")


def clear_artifacts(results_dir):
    """Remove a previous run's artifacts. Refuses unless the ownership sentinel is present."""
    if not os.path.exists(results_dir):
        return
    _require_owned(results_dir)
    for entry in sorted(os.listdir(results_dir)):
        target = os.path.join(results_dir, entry)
        if os.path.islink(target) or os.path.isfile(target):
            os.unlink(target)
        else:
            shutil.rmtree(target)


def clear_stages(results_dir, tokens):
    """Clear only the named stages' directories, leaving every other stage untouched.

    This is what makes --fresh safe to use on one stage: redoing `audio` must not destroy the OCR
    pass, which is the most expensive artifact in a run and does not depend on audio at all. The
    layout subdirectories (`url`, `slide_imgs`, `raw_selector`) are recreated, since they belong to
    the layout rather than to the stage's output.
    """
    if not os.path.exists(results_dir):
        return ()
    _require_owned(results_dir)
    cleared = []
    for token in tokens:
        d = os.path.join(results_dir, stages.BY_TOKEN[token].dirname)
        if not os.path.isdir(d):
            continue
        for entry in sorted(os.listdir(d)):
            target = os.path.join(d, entry)
            if os.path.islink(target) or os.path.isfile(target):
                os.unlink(target)
            else:
                shutil.rmtree(target)
        cleared.append(token)
    create_layout(results_dir)
    return tuple(cleared)


# ----------------------------- staleness -----------------------------
#
# Staleness is MARKED, never resolved by deletion (spec Key Decision 1). If `audio` is redone, the
# ASR built from it is not merely old, it is wrong: keeping it would silently yield a transcript
# derived from audio that no longer exists. Deleting it would also prevent that, but re-running
# Qwen2.5-Omni on a 54-minute lecture is expensive, so we refuse to consume it instead of destroying
# it. The marker is per stage directory because --fresh operates per stage.

STALE_NAME = ".stale.json"


def stale_marker_path(results_dir, token):
    return os.path.join(results_dir, stages.BY_TOKEN[token].dirname, STALE_NAME)


def mark_stale(results_dir, tokens, because, command=None):
    """Mark every given stage stale. Only stages that actually hold output are marked."""
    import datetime

    have = existing_artifacts(results_dir)
    marked = []
    for token in tokens:
        if token not in have:
            continue
        path = stale_marker_path(results_dir, token)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump({"stage": token, "stale_because": list(because),
                       "since": datetime.datetime.now().isoformat(timespec="seconds"),
                       "command": command}, f, indent=1)
        marked.append(token)
    return tuple(marked)


def clear_stale(results_dir, token):
    path = stale_marker_path(results_dir, token)
    if os.path.isfile(path):
        os.unlink(path)


def read_stale(results_dir, token):
    path = stale_marker_path(results_dir, token)
    if not os.path.isfile(path):
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return {"stage": token, "stale_because": ["unknown"], "since": "unknown"}


def stale_stages(results_dir):
    return {s.token: m for s in stages.STAGES
            if (m := read_stale(results_dir, s.token)) is not None}


def check_inputs_fresh(results_dir, token):
    """Raise if any stage `token` consumes is stale. Called before a stage runs.

    This is the guard that turns a silent wrong answer into a loud stop.
    """
    stale = stale_stages(results_dir)
    blocking = [d for d in stages.dependencies(token) if d in stale]
    if not blocking:
        return
    lines = [f"refusing to run '{token}': its input(s) are stale."]
    for d in blocking:
        m = stale[d]
        lines.append(f"  {d:<11} stale since {m.get('since', '?')} "
                     f"because {', '.join(m.get('stale_because') or ['?'])} was replaced")
    need = [d for d in stages.TOKENS if d in set(blocking) | {token}]
    lines.append(f"Re-run them first:  --stages {','.join(need)}")
    raise PipelineError("\n".join(lines))


def existing_artifacts(results_dir):
    """Stage tokens that already have output, so a resumed run can report and skip them.

    Counts FILES only, found recursively. An empty directory does not count, because the layout
    itself creates `03_slides/slide_imgs/` and `08_fusion/raw_selector/` on every run; treating those
    as pre-existing output would make the slides and fusion stages skip themselves forever.
    """
    found = {}
    for s in stages.STAGES:
        d = os.path.join(results_dir, s.dirname)
        if not os.path.isdir(d):
            continue
        present = []
        for walk_root, _, filenames in os.walk(d):
            for name in filenames:
                if name.startswith("."):
                    continue
                present.append(os.path.relpath(os.path.join(walk_root, name), d))
        if present:
            found[s.token] = sorted(present)
    return found


SOURCE_URL_SUFFIX = ".mp4.ytbUrl"


def write_source_url(results_dir, video_id, url):
    """Record where the source video came from, as `url/<VIDEO_ID>.mp4.ytbUrl`.

    Makes a run directory self-describing: it names its own source without anyone consulting
    `samples/m3av_mls_sample.json`. The manifest stays the durable record, since `results/` is
    gitignored and regenerable; this is a convenience copy rewritten on every run.

    The `.ytbUrl` name is M3AV's convention and is kept for symmetry even though the framework
    accepts any URL.
    """
    if not url:
        return None
    d = os.path.join(results_dir, "url")
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"{video_id}{SOURCE_URL_SUFFIX}")
    with open(path, "w") as f:
        f.write(url.strip() + "\n")
    return path


def create_layout(results_dir):
    try:
        for d in layout(results_dir):
            os.makedirs(d, exist_ok=True)
    except OSError as e:
        raise PipelineError(f"could not create the run layout under {results_dir}: {e}") from e
    return layout(results_dir)
