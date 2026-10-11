"""The stage table: the contract between the CLI, the output layout, and every later phase.

One entry per stage token. The tokens are the `--stages` vocabulary and map one-to-one onto the
numbered directories in `specs/dataset-schema.md` section 1. Order matters: it is the execution
order, and it is what `a..b` ranges are resolved against.

Adding a stage means adding a row here and nothing else in the CLI. Implementing a stage means
replacing its `handler` with a real function; the signature is `handler(ctx) -> dict` where the
returned dict is merged into the run log's status line.

The lettered Stage A-E vocabulary in `specs/` is prose only. It is deliberately not the CLI
vocabulary, because a single letter spans several directories (Stage A alone covers `00_` through
`03_`) and so cannot express what is independently resumable.

The stages form a **DAG, not a chain**. `depends_on` records what actually feeds what, which is the
same graph drawn in `specs/mission.md`. Order alone is not dependency: `ocr` runs after `audio` but
does not consume it, so redoing audio must leave the OCR pass alone. Anything reasoning about "what
else is affected" must use `dependents()`, never a slice of `TOKENS`.
"""
import collections

#: `env` names a key under `envs:` in the config whose value is the interpreter that stage needs.
#: None means "whatever interpreter is running", which is true of every stage that is pure CPU
#: python. It exists because three stages cannot share an interpreter with the rest: the layout
#: detector needs paddle, which has no GPU build on this box, while the formula recognizer and the
#: selector need torch. Phase 22 dispatches on this so one command still runs the whole pipeline.
Stage = collections.namedtuple(
    "Stage", "token dirname letter summary produces depends_on handler env",
    defaults=(None,))


def _not_implemented(phase):
    """Placeholder handler. Named per phase so the run log says which phase will fill it in."""

    def handler(ctx):
        return {"status": "not_implemented", "implemented_in": phase}

    return handler


def _handler(name):
    """Late-bound handler from pipeline.handlers, imported on call so `pipeline.run` stays light."""

    def handler(ctx):
        from pipeline import handlers
        return getattr(handlers, f"run_{name}")(ctx)

    return handler


# Order is execution order. `depends_on` is the true data dependency, which is NOT the same thing.
STAGES = (
    Stage("audio", "00_audio", "A",
          "extract 16 kHz mono audio from the video",
          ("audio.flac", "audio.meta.json"), (), _handler("audio")),
    Stage("frames", "01_frames", "A",
          "sample frames at 1 fps",
          ("frames.index.json",), (), _handler("frames")),
    Stage("ocr", "02_ocr", "A",
          "PaddleOCR text pass over the sampled frames",
          ("frames_ocr.jsonl", "ocr.meta.json"), ("frames",), _handler("ocr")),
    Stage("slides", "03_slides", "A",
          "detect slide boundaries between adjacent frames and emit windows with time intervals",
          ("slides.json", "slides.meta.json"), ("ocr",), _handler("slides")),
    Stage("asr", "04_asr", "C",
          "transcribe the audio to words with timestamps",
          ("words.jsonl", "asr.meta.json"), ("audio",), _handler("asr")),
    Stage("utterances", "05_utterances", "C",
          "cut the word stream into navigable utterances",
          ("utterances.jsonl", "utterances.meta.json"), ("asr",), _handler("utterances")),
    # `bias` and `asr_biased` (06_asr_biased) were removed on 2026-10-02 when contextual ASR was
    # parked. There is one ASR pass now and `fusion` reads it directly. The components are not
    # abandoned: specs/parked-components.md holds what they were, the measured evidence behind them,
    # and what reinstating them would require. `bias` wrote `05_bias`; that directory number was
    # taken by `utterances` above on 2026-10-05, so reinstating it needs a new number.
    # Phase 16, 2026-10-11. Dir is 05b rather than 06 because 06_crops below was numbered
    # first and renumbering it would move `08_fusion`, which EXTRA_DIRS names by string. The
    # `b` suffix follows Phase 6b and the step_03b..e series.
    Stage("align", "05b_window_speech", "C",
          "route each word to the slide window holding its midpoint; no word is dropped",
          ("window_speech.jsonl",), ("slides", "asr"), _handler("align")),
    # Phases 20 and 11 at once, 2026-10-11. Two stages rather than one because the detector needs
    # paddle (no GPU build on this box) and the recognizer needs torch, so they cannot share an
    # interpreter; the crops on disk are the interface, exactly as in the evaluation. The recipe
    # itself lives in `pipeline/formula_extract.py`, which imports it from the evaluation module
    # rather than restating it, so the framework cannot drift from the measured numbers.
    Stage("formula_crops", "06_crops", "D",
          "crop formula regions from each window's keyframe, detector with an OCR-block fallback",
          ("crops.json",), ("slides", "ocr"), _handler("formula_crops"), "paddle"),
    Stage("formulas", "07_formulas", "D",
          "read every crop to LaTeX with PaddleOCR-VL, one record per slide window",
          ("formulas.jsonl",), ("formula_crops",), _handler("formulas"), "pvl"),
    Stage("fusion", "08_fusion", "D",
          "select the discussed formulas and splice them into the transcript",
          # depends on `align`, not `asr`: fusion reads a window's speech, which is what the
          # alignment stage produces. Reading `asr` directly would mean routing inside fusion.
          ("enriched.jsonl",), ("formulas", "align"), _handler("fusion"), "llm"),
)

TOKENS = tuple(s.token for s in STAGES)
BY_TOKEN = {s.token: s for s in STAGES}

# Subdirectories that are part of the layout but are not themselves stages.
# `url/` records where the source video came from, so a run directory says what it was built from
# without consulting the sample manifest. The filename mirrors M3AV's `<REC>.mp4.ytbUrl`; the
# directory is named `url` rather than their `raw` because ours holds only the pointer, not media.
EXTRA_DIRS = ("url", "03_slides/slide_imgs", "08_fusion/raw_selector")


class StageSelectionError(ValueError):
    """Raised for an unknown token or a malformed range, so the CLI can exit non-zero."""


class StageGraphError(ValueError):
    """The stage table is malformed. Raised at import so a bad edit cannot reach run time."""


def _check_graph():
    """Reject unknown, self, forward, or cyclic dependencies at import time.

    Because STAGES is in execution order, requiring every dependency to appear strictly earlier is
    both the acyclicity guarantee and the runnability guarantee: a stage can never depend on
    something that has not run yet.
    """
    seen = []
    for s in STAGES:
        for dep in s.depends_on:
            if dep not in BY_TOKEN:
                raise StageGraphError(f"stage {s.token!r} depends on unknown stage {dep!r}")
            if dep == s.token:
                raise StageGraphError(f"stage {s.token!r} depends on itself")
            if dep not in seen:
                raise StageGraphError(
                    f"stage {s.token!r} depends on {dep!r}, which runs later or not at all. "
                    f"Dependencies must appear earlier in STAGES, which is what keeps the graph "
                    f"acyclic and runnable in order.")
        seen.append(s.token)


_check_graph()


def dependencies(token, transitive=True):
    """Stages `token` consumes, directly or transitively, in execution order."""
    _check_token(token)
    out = set()
    frontier = [token]
    while frontier:
        for dep in BY_TOKEN[frontier.pop()].depends_on:
            if dep not in out:
                out.add(dep)
                if transitive:
                    frontier.append(dep)
    return tuple(t for t in TOKENS if t in out)


def dependents(token, transitive=True):
    """Stages that consume `token`, directly or transitively, in execution order.

    This is what `--fresh` and staleness must use. It is deliberately NOT a slice of TOKENS:
    `dependents("audio")` is (asr, fusion) and must never include frames, ocr,
    slides, or formulas, which come from the video's images and are unaffected by redoing the audio.
    `fusion` is in there transitively, via the transcript the asr stage produces.
    """
    _check_token(token)
    out, changed = set(), True
    while changed:
        changed = False
        for s in STAGES:
            if s.token in out:
                continue
            if token in s.depends_on or (transitive and out & set(s.depends_on)):
                out.add(s.token)
                changed = True
    return tuple(t for t in TOKENS if t in out)


def dependents_of_many(tokens):
    """Union of dependents for several stages, excluding the given stages themselves."""
    out = set()
    for t in tokens:
        out |= set(dependents(t))
    return tuple(x for x in TOKENS if x in out and x not in set(tokens))


def graph_table():
    """Human-readable dependency graph, for --show-graph."""
    width = max(len(t) for t in TOKENS)
    lines = ["stage dependency graph (what each stage consumes, and what redoing it invalidates):"]
    for s in STAGES:
        deps = ", ".join(s.depends_on) or "(the input video)"
        dpts = ", ".join(dependents(s.token)) or "(nothing)"
        lines.append(f"  {s.token:<{width}}  consumes: {deps}")
        lines.append(f"  {'':<{width}}  redoing it invalidates: {dpts}")
    return "\n".join(lines)


def parse_selection(spec):
    """Parse a --stages value into an ordered, deduplicated tuple of tokens.

    Accepts a comma list ("audio,frames"), an inclusive range ("ocr..slides"), "all", and any
    mixture. Raises StageSelectionError rather than silently dropping anything.
    """
    if spec is None or spec.strip().lower() in ("", "all"):
        return TOKENS

    selected = []
    for piece in spec.split(","):
        piece = piece.strip()
        if not piece:
            raise StageSelectionError(
                f"empty stage token in {spec!r}; check for a stray or trailing comma")
        if ".." in piece:
            selected.extend(_parse_range(piece))
        else:
            selected.append(_check_token(piece))
    return tuple(dict.fromkeys(selected))


def _parse_range(piece):
    ends = piece.split("..")
    if len(ends) != 2 or not ends[0].strip() or not ends[1].strip():
        raise StageSelectionError(
            f"malformed stage range {piece!r}; expected exactly one 'first..last', "
            f"for example 'ocr..slides'")
    lo, hi = (_check_token(e.strip()) for e in ends)
    i, j = TOKENS.index(lo), TOKENS.index(hi)
    if i > j:
        raise StageSelectionError(
            f"malformed stage range {piece!r}: '{lo}' runs after '{hi}'. "
            f"Stage order is {', '.join(TOKENS)}")
    return TOKENS[i:j + 1]


def _check_token(token):
    if token not in BY_TOKEN:
        raise StageSelectionError(
            f"unknown stage {token!r}. Valid stages, in order: {', '.join(TOKENS)}")
    return token


def help_table():
    lines = ["stages (use with --stages, as a comma list or an inclusive first..last range):"]
    width = max(len(t) for t in TOKENS)
    for s in STAGES:
        lines.append(f"  {s.token:<{width}}  {s.dirname:<13} [{s.letter}]  {s.summary}")
    lines.append("  " + "-" * (width + 2))
    lines.append(f"  {'all':<{width}}  every stage in the order above (the default)")
    return "\n".join(lines)
