"""Step 03b, LLM ground-truth anchors: which ground truth formulas the speech discusses, and where.

Spec: ./spec/ (symlink to specs/2026-09-03-llm-ground-truth-anchors/)

Usage. Anything that touches the model needs the CUDA interpreter, since the
python3 on PATH is a CPU build; --dry-run and --resolve do not.
  P=/root/miniconda3/envs/m3av-a11y/bin/python
  python3 step_03b_llm_anchors.py --dry-run          # inputs only, no model
  $P     step_03b_llm_anchors.py --smoke-model       # load, one trivial prompt
  $P     step_03b_llm_anchors.py --run-tag TAG       # group 2: one call/window
  python3 step_03b_llm_anchors.py --resolve --run-tag TAG   # group 3, CPU
  $P     step_03b_llm_anchors.py --smoke-model \
             --model meta-llama/Llama-3.3-70B-Instruct --family causal_lm

--model and --family override llm_anchors.model, so a bake-off across models on
the same sample and the same prompt is a flag rather than a config edit.
--sample overrides llm_anchors.sample_file the same way, for running windows
outside the hand-check sample; pair it with its own --run-tag, since a run over a
different window list must not overwrite one already under review.

Adds fusion/ to sys.path so fusion_lib and window_map import from one level up,
and resolves every data path from the repo root, so it runs from any directory.
Configuration lives in fusion/config.yaml under llm_anchors:, never here.

Replaces step_03's MECHANISM, not its output shape. Instead of verbalizing each
formula with a rule set and fuzzy-matching that spoken form against the
transcript, an LLM reads the window's deduplicated ground truth formulas together
with its ground truth transcript and returns, per formula, a DISCUSSED verdict,
a match type, and the VERBATIM transcript words of the mention (`model_quote`).
Deterministic code then converts that quote to anchor word indices, recording
what the anchor span actually holds as `matched_snippet_gt`. The two differ
exactly when the model quoted something the transcript does not contain, which
is how fabrication stays visible.

`verbalize` is NOT imported here, and must never be: step_03 and step_08's
select_locate branch share the verbalize() query, which is what makes the sel_*
configurations self-graded.

Writes beside step_03, never over it. anchors.json is untouched.

Input : results/fusion/step_01_gold/gold_windows.json   (gold_formulas, deduped)
        data/kaldi/* via window_map                     (ref_words per window)
        ./sample_handcheck.json                         (which windows to run)
Output: results/fusion/step_03b_llm_anchors/<run_tag>/anchors_llm.json
        ... raw_responses.jsonl, unresolved.jsonl, meta.json

Status: task groups 1, 2 and 3 are done. --dry-run validates inputs; --smoke-model
loads the model and generates; a plain run does one model call per window and
writes raw_responses.jsonl and parsed_rows.json; --resolve turns those into
anchors_llm.json and unresolved.jsonl without a model or a GPU. What remains is
group 4 (hand labels and agreement), group 5 (prompt iteration) and group 6 (the
write-up).

Named 03b, not 03, because it coexists with step_03_build_anchors.py and both
produce anchors. This one never overwrites that one's anchors.json.
"""

import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # fusion/
from fusion_lib import (atomic_write_json, load_config, repo_path,   # noqa: E402
                        setup_logging, step_dir)
from window_map import build_window_map                             # noqa: E402
from rapidfuzz.fuzz import partial_ratio_alignment                  # noqa: E402


def slug(model_name: str) -> str:
    """Default run tag from the model id, so a bake-off writes to one directory
    per model rather than overwriting a single 'latest'."""
    return re.sub(r"[^a-z0-9]+", "_", model_name.lower()).strip("_")


def git_sha() -> str:
    """Commit the run was made at. Recorded so a result can be tied to the code
    and the prompt that produced it, not just to the config."""
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo_path("."),
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_jsonl(records: list[dict], path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)


def append_jsonl(record: dict, path: Path) -> None:
    with open(path, "a") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

# Reasons a row's verdict was manufactured rather than given by the model.
# Recorded per row so a not-discussed verdict from the model is never confused
# with one the pipeline invented, which matters because both classes land in
# `discussed: false` and would otherwise inflate agreement identically.
NO_MODEL_EMPTY_TRANSCRIPT = "empty_transcript"      # no speech to judge against
NO_MODEL_MISSING_FROM_REPLY = "missing_from_reply"  # model skipped this formula

# The wire format the prompt demands, one line per formula:
#   FORMULA <n>: none
#   FORMULA <n>: <match_type> | <start> <end> | "<quote>"
# Deliberately permissive about whitespace and case, strict about structure: a
# line that does not match is counted and kept, never quietly reinterpreted.
# A line that at least CLAIMS to be an answer. Used to tell chatter apart from a
# broken answer: everything before the first of these is a preamble, everything
# after the last is a sign-off, and both are expected from a chatty model. A line
# that matches this but not REPLY_LINE is a real format error and must not be
# hidden among them.
FORMULA_LINE_START = re.compile(r'^\s*FORMULA\s+\d+\s*:', re.IGNORECASE)

REPLY_LINE = re.compile(
    r'^\s*FORMULA\s+(\d+)\s*:\s*'
    r'(none|fully_spoken|partially_spoken|named_reference|deictic_reference)'
    r'(?:\s*\|\s*(\d+)\s*[|\s]\s*(\d+)\s*\|\s*"([^"]*)")?\s*$',
    re.IGNORECASE)
# The separator between <start> and <end> accepts a space OR a pipe. Measured on
# the first run: Qwen2.5-Omni wrote "| 10 | 22 |" on 3 of 10 windows, losing
# every line in them. That is an ambiguity in the format I specified, not a model
# error, so it is parsed rather than counted as a failure. The prompt now also
# carries a filled example, which it did not.


def not_discussed_row(formula: str, reason: str) -> dict:
    """A row for a formula the model was never asked about.

    Shaped so step_07_score.py reads it unchanged: it needs `discussed`,
    `score`, `anchor_start`, `anchor_end`, and it asserts one row per ground
    truth formula in gold_formulas order (step_07_score.py:158).

    No `gold_idx`: rows are already in gold_formulas order and the scorer
    indexes them positionally, so the field would only restate the position.
    `unresolved.jsonl` does carry it, because its rows are read out of context.
    """
    return {
        "formula": formula,
        "discussed": False,
        "match_type": "none",
        "model_quote": None,
        # The model's OWN word indices, self-reported and never used to build
        # the key: anchor_start/anchor_end always come from resolving the quote.
        # Recorded only so group 4 can measure how often the two agree, which
        # settles by measurement whether an LLM can count word positions at all.
        "model_anchor_start": None,
        "model_anchor_end": None,
        # `score` is the quote resolution score, NOT a verbalization score.
        # It carries that name because step_07_score.py:193 reads a["score"].
        "score": 0.0,
        "anchor_start": None,
        "anchor_end": None,
        "matched_snippet_gt": None,
        # exact | fuzzy | failed | None. Says both whether the quote resolved and
        # how, so a separate `resolved` bool would only repeat it. NOT the same
        # as `match_type` above: that is the model's semantic verdict, this is
        # how its quote was located in the transcript.
        "quote_match_type": None,
        "no_model_reason": reason,
    }


def char_span_to_words(ref_words: list[str], c_start: int, c_end: int) -> tuple[int, int]:
    """Map a char span of ' '.join(ref_words) to (first, last+1) word indices.

    COPIED from step_03_build_anchors.py:28 rather than imported, and that is
    deliberate: that module does `import verbalize as V` at module level, so
    importing it for this one function would put verbalize back in this step's
    import graph and break the single check that proves this phase did its job
    (validation.md, automated check 3). Eight lines of duplication is the cheaper
    price. If it ever changes there, change it here.
    """
    starts, pos = [], 0
    for w in ref_words:
        starts.append(pos)
        pos += len(w) + 1
    first = max(i for i, s in enumerate(starts) if s <= c_start)
    last = max(i for i, s in enumerate(starts) if s < c_end)
    return first, last + 1


def resolve_quote(quote, ref_words: list[str], min_sim: float) -> dict:
    """Locate the model's quote in the ground truth transcript, in WORDS.

    Exact substring first, then rapidfuzz. Reusing rapidfuzz here is not the
    circularity this phase exists to remove: the query is the MODEL'S OWN QUOTE,
    not verbalize() output, which is the same argument that already made the
    edit_script branch clean.

    Below `min_sim` the row is `failed`, but the span and score the matcher DID
    reach are still returned, so the fabrication population can be read rather
    than only counted.
    """
    blank = {"anchor_start": None, "anchor_end": None, "matched_snippet_gt": None,
             "score": 0.0, "quote_match_type": "failed"}
    q = (quote or "").strip()
    if not q or not ref_words:
        return blank

    ref_str = " ".join(ref_words)
    lo, ql = ref_str.lower(), q.lower()

    # Earliest exact occurrence: str.find gives first mention for free, which is
    # the rule the schema and step_07_score.py both assume (one anchor each).
    i = lo.find(ql)
    if i >= 0:
        ws, we = char_span_to_words(ref_words, i, i + len(q))
        return {"anchor_start": ws, "anchor_end": we,
                "matched_snippet_gt": " ".join(ref_words[ws:we]),
                "score": 1.0, "quote_match_type": "exact"}

    aln = partial_ratio_alignment(ql, lo)
    score = round(aln.score / 100.0, 3)
    if aln.dest_end <= aln.dest_start:          # degenerate alignment, nothing to map
        return {**blank, "score": score}
    ws, we = char_span_to_words(ref_words, aln.dest_start, aln.dest_end)
    return {"anchor_start": ws, "anchor_end": we,
            "matched_snippet_gt": " ".join(ref_words[ws:we]), "score": score,
            "quote_match_type": "fuzzy" if score >= min_sim else "failed"}


def resolve_rows(rows: list[dict], ref_words: list[str], min_sim: float) -> list[dict]:
    """Fill the converter's fields on every row the model called discussed.

    A row the model called `none` keeps `quote_match_type: None`, which is what
    separates the three states: null means nothing was claimed, exact/fuzzy means
    the quote resolved, failed means it did not.
    """
    for r in rows:
        if r["match_type"] == "none":
            continue
        r.update(resolve_quote(r["model_quote"], ref_words, min_sim))
        # A formula cannot be discussed at a location that does not exist.
        r["discussed"] = r["quote_match_type"] != "failed"
    return rows


def model_row(formula: str, match_type: str, quote, m_start, m_end) -> dict:
    """A row carrying what the MODEL said, before any resolution.

    `discussed` is provisional here: task group 3 forces it false when the quote
    fails to resolve, since a formula cannot be discussed at a location that
    does not exist. Everything the converter fills is null at this stage.
    """
    row = not_discussed_row(formula, None)
    row.update({
        "discussed": match_type != "none",
        "match_type": match_type,
        "model_quote": quote,
        "model_anchor_start": m_start,
        "model_anchor_end": m_end,
    })
    return row


def build_prompt(template: str, formulas: list[str], transcript: str) -> str:
    """Fill the config prompt. Formula lines carry NO spoken hint, unlike
    step_08_run_p2.py:234, which appends `(spoken roughly as: "...")`. That hint
    is verbalize.py output and would reintroduce the dependency this phase
    exists to remove."""
    numbered = "\n".join(f"{i + 1}. {f}" for i, f in enumerate(formulas))
    return template.replace("{formulas}", numbered).replace("{transcript}", transcript)


def strip_chatter(raw: str) -> tuple[list[str], int, int]:
    """Drop a chatty model's preamble and sign-off. Returns (body, n_pre, n_post).

    Everything before the first FORMULA line and after the last one is
    conversational filler. It was already being dropped, as an unparsed line, but
    counting it as such made a chatty model indistinguishable from one whose
    format is broken. That distinction is what the Qwen `| 10 | 22 |` bug turned
    on, so it is worth keeping honest.

    Guard: if the discarded text mentions FORMULA anywhere, nothing is stripped.
    A model that buries its answers inside a prose paragraph must land in
    `unparsed` and be looked at, not be silently emptied and appear to have said
    nothing.
    """
    lines = raw.splitlines()
    idx = [i for i, ln in enumerate(lines) if FORMULA_LINE_START.match(ln)]
    if not idx:
        return lines, 0, 0
    first, last = idx[0], idx[-1]
    pre, post = lines[:first], lines[last + 1:]
    if any("formula" in ln.lower() for ln in pre + post):
        return lines, 0, 0          # ambiguous: keep everything, let it be seen
    return lines[first:last + 1], len(pre), len(post)


def parse_reply(raw: str, formulas: list[str]) -> tuple[list[dict], dict]:
    """Model reply -> one row per formula, in gold_formulas order.

    Always returns exactly len(formulas) rows: step_07_score.py:158 asserts the
    length against the formula list and indexes the two together, so a short
    list would silently misalign every later row. A formula the model omitted
    gets a manufactured not-discussed row tagged `missing_from_reply`, which
    keeps it separable from a real negative verdict.

    Nothing is repaired. An unparseable line, an out-of-range number and a
    repeated number are each counted and dropped, never guessed at.
    """
    stats = {"lines": 0, "parsed": 0, "unparsed": 0, "out_of_range": 0,
             "duplicate": 0, "missing": 0, "bad_span": 0,
             "preamble_lines": 0, "trailer_lines": 0}
    by_idx: dict[int, dict] = {}

    body, stats["preamble_lines"], stats["trailer_lines"] = strip_chatter(raw)

    for line in body:
        if not line.strip():
            continue
        stats["lines"] += 1
        m = REPLY_LINE.match(line)
        if not m:
            # Inside the body, so this is a malformed answer line, not chatter.
            stats["unparsed"] += 1
            continue
        num, match_type, s, e, quote = m.groups()
        k = int(num) - 1                       # the prompt numbers from 1
        if not 0 <= k < len(formulas):          # same guard as step_08_run_p2.py:65
            stats["out_of_range"] += 1
            continue
        if k in by_idx:
            stats["duplicate"] += 1             # first mention wins
            continue
        match_type = match_type.lower()
        m_start = int(s) if s is not None else None
        m_end = int(e) if e is not None else None
        if m_start is not None and m_end is not None and m_end <= m_start:
            stats["bad_span"] += 1              # kept, but flagged: it is data
        stats["parsed"] += 1
        by_idx[k] = model_row(formulas[k], match_type, quote, m_start, m_end)

    rows = []
    for i, f in enumerate(formulas):
        if i in by_idx:
            rows.append(by_idx[i])
        else:
            stats["missing"] += 1
            rows.append(not_discussed_row(f, NO_MODEL_MISSING_FROM_REPLY))
    return rows, stats


def load_sample(cfg: dict, sample_file: str, split: str | None = None) -> dict:
    """The window list to run. It is the contract the hand labels are made
    against, so a mismatch against config is a hard failure.

    The window-count check applies only to the configured hand-check sample.
    Any other list, such as the dev complement, carries its own count and is not
    required to be sample_windows long; the seed, the split and the per-window
    re-derivation in main() still apply to it unchanged.
    """
    acfg = cfg["llm_anchors"]
    path = repo_path(sample_file)
    assert path.exists(), f"{path} missing; run make_handcheck_sample.py first"
    with open(path) as f:
        sample = json.load(f)
    assert sample["seed"] == cfg["seed"], (
        f"sample was drawn with seed {sample['seed']}, config says {cfg['seed']}")
    if sample_file == acfg["sample_file"]:
        assert sample["n"] == acfg["sample_windows"], (
            f"sample has {sample['n']} windows, config asks for {acfg['sample_windows']}")
    assert sample["n"] == len(sample["windows"])
    # The split guard is what keeps the 4 test recordings unseen while the prompt
    # is being tuned, so running test must be TYPED (--split test), never reached
    # by pointing --sample at a test file and hoping. Added 2026-09-13.
    want = split or acfg["sample_split"]
    assert sample["split"] == want, (
        f"sample is split {sample['split']!r} but this run wants {want!r}; "
        "pass --split explicitly to run a split other than llm_anchors.sample_split")
    return sample


def load_inputs(cfg: dict, window_ids: list[str]) -> list[dict]:
    """Per window: the deduplicated ground truth formulas and the transcript.

    Formulas come from step_01 already deduplicated (whitespace-free identity)
    and filtered; this step does not redo either. The transcript is that
    window's ref_words only, with no neighbouring-window padding.
    """
    with open(repo_path("results/fusion/step_01_gold/gold_windows.json")) as f:
        gold = {w["window_id"]: w for w in json.load(f)}
    wmap = build_window_map(cfg)
    wmap.pop("_unassigned")

    out = []
    for wid in window_ids:
        assert wid in gold, f"{wid} not in gold_windows.json"
        w, m = gold[wid], wmap[wid]
        out.append({
            "window_id": wid,
            "rec": w["rec"],
            "split": m["utt_word_offsets"][0]["split"] if m["utt_word_offsets"] else None,
            "formulas": w["gold_formulas"],
            "ref_words": m["ref_words"],
        })
    return out


def check_context(cfg: dict, win: dict) -> None:
    """Refuse an oversized window loudly rather than truncating it.

    A silently shortened transcript would make every formula discussed after
    the cut look not-discussed, which is indistinguishable from a model failure.
    """
    limit = cfg["llm_anchors"]["max_ref_words"]
    n = len(win["ref_words"])
    assert n <= limit, (
        f"{win['window_id']}: transcript is {n} words, over max_ref_words={limit}. "
        "Raise the limit deliberately or split the window; never truncate here.")


def empty_transcript_windows(cfg: dict) -> list[str]:
    """Corpus-wide list of formula-bearing windows with no speech assigned.

    Reported by --dry-run so the empty-transcript path is visible even when the
    sample happens to contain none of them.
    """
    with open(repo_path("results/fusion/step_01_gold/gold_windows.json")) as f:
        gold = [w for w in json.load(f) if w["has_latex"]]
    wmap = build_window_map(cfg)
    wmap.pop("_unassigned")
    return [w["window_id"] for w in gold if not wmap[w["window_id"]]["ref_words"]]


def resolve_stage(cfg, acfg, args, wins, log) -> None:
    """Task group 3: parsed_rows.json -> anchors_llm.json.

    Deterministic and model-free, so it re-runs in seconds on CPU whenever the
    threshold changes, without paying for generation again. That separation is
    the reason group 2 writes parsed_rows.json rather than resolving inline.
    """
    run_tag = args.run_tag or slug(acfg["model"]["name"])
    out_dir = step_dir(cfg, "step_03b_llm_anchors") / run_tag
    parsed_path = out_dir / "parsed_rows.json"
    assert parsed_path.exists(), (
        f"{parsed_path} missing; run task group 2 first (no --resolve) for this run tag")
    with open(parsed_path) as f:
        parsed = json.load(f)

    min_sim = acfg["resolve_min_similarity"]
    by_wid = {w["window_id"]: w for w in wins}
    anchors, unresolved = {}, []
    counts = {"exact": 0, "fuzzy": 0, "failed": 0, "not_claimed": 0}

    for wid, rows in parsed.items():
        ref_words = by_wid[wid]["ref_words"]
        rows = resolve_rows(rows, ref_words, min_sim)
        anchors[wid] = rows
        for gi, r in enumerate(rows):
            counts[r["quote_match_type"] or "not_claimed"] += 1
            if r["quote_match_type"] == "failed":
                unresolved.append({
                    "window_id": wid, "gold_idx": gi, "formula": r["formula"],
                    "model_quote": r["model_quote"], "match_type": r["match_type"],
                    "best_score": r["score"], "best_method": "failed",
                    "best_anchor_start": r["anchor_start"],
                    "best_anchor_end": r["anchor_end"],
                    "best_matched_snippet_gt": r["matched_snippet_gt"],
                })

    # Invariants step_07_score.py depends on, asserted here so a broken key can
    # never reach the scorer and be discovered as a confusing failure there.
    for wid, rows in anchors.items():
        assert len(rows) == len(by_wid[wid]["formulas"]), f"{wid}: row count drifted"
        n = len(by_wid[wid]["ref_words"])
        for r in rows:
            if r["anchor_start"] is None:
                assert r["anchor_end"] is None
                continue
            assert 0 <= r["anchor_start"] < r["anchor_end"] <= n, (
                f"{wid}: bad span {r['anchor_start']}..{r['anchor_end']} against {n} words")
            assert 0.0 <= r["score"] <= 1.0
        for r in rows:
            if r["discussed"]:
                assert r["quote_match_type"] in ("exact", "fuzzy"), \
                    "discussed rows must have resolved; a formula cannot be discussed nowhere"

    n_disc = sum(r["discussed"] for rows in anchors.values() for r in rows)
    n_total = sum(len(rows) for rows in anchors.values())
    claimed = counts["exact"] + counts["fuzzy"] + counts["failed"]

    atomic_write_json(anchors, out_dir / "anchors_llm.json")
    write_jsonl(unresolved, out_dir / "unresolved.jsonl")
    meta_path = out_dir / "meta.json"
    meta = json.load(open(meta_path)) if meta_path.exists() else {}
    meta.update({
        "stage": "group_3_resolved",
        "resolve_min_similarity": min_sim,
        "resolve_counts": counts,
        "n_discussed_final": n_disc,
        "quote_resolution_rate": round((counts["exact"] + counts["fuzzy"]) / claimed, 4)
                                  if claimed else None,
        "resolved_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "resolved_git_sha": git_sha(),
    })
    atomic_write_json(meta, meta_path)

    log.info("resolve: %s", counts)
    log.info("quote resolution rate: %s of %d claimed (the rest is the fabrication "
             "population, see unresolved.jsonl)",
             meta["quote_resolution_rate"], claimed)
    log.info("discussed after resolution: %d/%d (the model claimed %d)",
             n_disc, n_total, claimed)
    log.info("wrote %s and %s", out_dir / "anchors_llm.json", out_dir / "unresolved.jsonl")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true",
                    help="load and validate inputs, call no model, write nothing")
    ap.add_argument("--model", help="override llm_anchors.model.name, for a bake-off "
                                    "across models on the same sample and prompt")
    ap.add_argument("--family", choices=("causal_lm", "qwen2_5_omni"),
                    help="override llm_anchors.model.family; causal_lm covers any "
                         "HF instruct model, e.g. meta-llama/Llama-3.3-70B-Instruct")
    ap.add_argument("--run-tag", help="output directory name under "
                                      "results/fusion/step_03b_llm_anchors/; "
                                      "defaults to a slug of the model name")
    ap.add_argument("--sample", help="repo-relative window list to run, overriding "
                                     "llm_anchors.sample_file; use llm_anchors.rest_file "
                                     "to run the dev windows outside the hand-check "
                                     "sample. Give it its own --run-tag: a run over a "
                                     "different window list must never overwrite one "
                                     "already under review.")
    ap.add_argument("--split", choices=("dev", "test"),
                    help="split the --sample file must declare, overriding "
                         "llm_anchors.sample_split. 'test' must be typed: it is the "
                         "guard that keeps the 4 test recordings unseen during prompt "
                         "tuning, so only use it once the prompt is frozen")
    ap.add_argument("--resolve", action="store_true",
                    help="task group 3: read parsed_rows.json from --run-tag, resolve "
                         "each model quote to word indices, write anchors_llm.json "
                         "and unresolved.jsonl. Deterministic, no model, no GPU.")
    ap.add_argument("--smoke-model", action="store_true",
                    help="load the configured model, send one trivial prompt, print "
                         "the reply and exit. Proves the adapter works before a run.")
    args = ap.parse_args()

    cfg = load_config()
    log = setup_logging(cfg, "step_03b_llm_anchors")
    acfg = cfg["llm_anchors"]
    # CLI overrides win over config, and are recorded in meta.json by the caller
    # so a bake-off run cannot be confused with the configured one.
    if args.model:
        acfg["model"]["name"] = args.model
    if args.family:
        acfg["model"]["family"] = args.family
    log.info("params: %s", {k: v for k, v in acfg.items() if k != "prompt"})

    if args.smoke_model:
        import text_model
        m = acfg["model"]
        log.info("loading %s (family=%s, dtype=%s, device_map=%s)...",
                 m["name"], m["family"], m["dtype"], m["device_map"])
        proc, model = text_model.load(m)
        reply = text_model.chat(m, {"max_new_tokens": 32, "temperature": acfg["temperature"]},
                                proc, model, ["Reply with exactly the word: ready"])[0]
        log.info("reply: %r", reply)
        log.info("adapter works; no anchors written")
        return

    sample = load_sample(cfg, args.sample or acfg["sample_file"], args.split)
    # Recorded in meta.json and read back by make_anchors_docx, so an artifact
    # always names the window list it was made from, not the configured default.
    if args.sample:
        acfg["sample_file"] = args.sample
    wids = [w["window"] for w in sample["windows"]]
    log.info("sample: %s, %d windows, %d formulas, split=%s",
             acfg["sample_file"], sample["n"], sample["n_formulas"], sample["split"])

    wins = load_inputs(cfg, wids)
    for w in wins:
        assert w["split"] == sample["split"], (
            f"{w['window_id']} is split {w['split']}, sample claims {sample['split']}")
        check_context(cfg, w)

    n_formulas = sum(len(w["formulas"]) for w in wins)
    assert n_formulas == sample["n_formulas"], (
        f"step_01 gives {n_formulas} formulas, sample file records {sample['n_formulas']}; "
        "step_01 output changed under a committed sample")

    # The sample carries its own copy of the formulas, transcript and slide path
    # so it is self-contained for hand labelling. Re-derive all three and refuse
    # on any disagreement: a sample that has drifted from its sources would be
    # labelled against one version of the data and scored against another.
    by_wid = {w["window_id"]: w for w in wins}
    for s in sample["windows"]:
        wid, live = s["window"], by_wid[s["window"]]
        assert s["formulas"] == live["formulas"], (
            f"{wid}: sample formulas differ from step_01's; redraw with --fresh "
            "(this invalidates any hand labels already made)")
        assert s["transcript"] == " ".join(live["ref_words"]), (
            f"{wid}: sample transcript differs from the current ref_words; redraw with --fresh")
        assert repo_path(s["slide_image"]).exists(), f"{wid}: missing {s['slide_image']}"

    log.info("loaded %d windows, %d formulas, %d ground truth words",
             len(wins), n_formulas, sum(len(w["ref_words"]) for w in wins))
    for w in wins:
        log.info("  %s  rec=%s  formulas=%2d  ref_words=%4d",
                 w["window_id"], w["rec"], len(w["formulas"]), len(w["ref_words"]))

    empties = empty_transcript_windows(cfg)
    log.info("corpus windows with ground truth formulas but an EMPTY transcript: %d %s",
             len(empties), empties)
    log.info("  these skip the model entirely and emit not_discussed_row(reason=%r)",
             NO_MODEL_EMPTY_TRANSCRIPT)
    in_sample = [w for w in empties if w in set(wids)]
    log.info("  of which in this sample: %d", len(in_sample))

    if args.dry_run:
        log.info("dry run: inputs validated, no model called, nothing written")
        return

    if args.resolve:
        resolve_stage(cfg, acfg, args, wins, log)
        return

    # ---- task group 2: one model call per window -------------------------
    import text_model
    mcfg, prompt_tpl = acfg["model"], acfg["prompt"]
    run_tag = args.run_tag or slug(mcfg["name"])
    out_dir = step_dir(cfg, "step_03b_llm_anchors") / run_tag
    out_dir.mkdir(parents=True, exist_ok=True)
    prompt_sha = hashlib.sha256(prompt_tpl.encode()).hexdigest()
    log.info("run_tag=%s -> %s", run_tag, out_dir)

    log.info("loading %s (family=%s, dtype=%s, device_map=%s)...",
             mcfg["name"], mcfg["family"], mcfg["dtype"], mcfg["device_map"])
    t_load = time.time()
    proc, model = text_model.load(mcfg)
    log.info("loaded in %.1f s", time.time() - t_load)

    dcfg = {"max_new_tokens": acfg["max_new_tokens"], "temperature": acfg["temperature"],
            "seed": cfg["seed"]}
    tok = proc if hasattr(proc, "encode") else proc.tokenizer

    all_rows, raw_records, failed = {}, [], []
    totals = {k: 0 for k in ("lines", "parsed", "unparsed", "out_of_range",
                             "duplicate", "missing", "bad_span")}
    t0 = time.time()
    for n, w in enumerate(wins, 1):
        wid = w["window_id"]
        if not w["ref_words"]:      # never send a zero-length transcript
            log.info("[%d/%d] %s: empty transcript, skipping the model", n, len(wins), wid)
            all_rows[wid] = [not_discussed_row(f, NO_MODEL_EMPTY_TRANSCRIPT)
                             for f in w["formulas"]]
            continue

        prompt = build_prompt(prompt_tpl, w["formulas"], " ".join(w["ref_words"]))
        n_tok = len(tok(prompt)["input_ids"])
        assert n_tok <= acfg["max_input_tokens"], (
            f"{wid}: prompt is {n_tok} tokens, over max_input_tokens="
            f"{acfg['max_input_tokens']}. Raise it deliberately; never truncate.")

        # One window per call, not a batch. Batched greedy decoding is
        # batch-composition-dependent (specs/tech-stack.md, Conventions), and at
        # tens of windows there is nothing to gain by risking it.
        t_w = time.time()
        raw = text_model.chat(mcfg, dcfg, proc, model, [prompt])[0]
        dt = time.time() - t_w

        rows, stats = parse_reply(raw, w["formulas"])
        for k in totals:
            totals[k] += stats[k]
        all_rows[wid] = rows

        # A window that parsed nothing is a failure, not "nothing discussed".
        # Recorded here and raised at the end, after every artifact is on disk.
        err = None
        if stats["parsed"] == 0:
            err = "no parseable FORMULA lines in the reply"
            failed.append(wid)
            log.error("[%d/%d] %s: %s", n, len(wins), wid, err)
        else:
            log.info("[%d/%d] %s: %d/%d formulas answered, %d discussed, %.1f s%s",
                     n, len(wins), wid, stats["parsed"], len(w["formulas"]),
                     sum(r["discussed"] for r in rows), dt,
                     "" if stats == {**stats, "unparsed": 0, "out_of_range": 0,
                                     "duplicate": 0, "missing": 0, "bad_span": 0}
                     else f"  [{ {k: v for k, v in stats.items() if v and k not in ('lines','parsed')} }]")

        raw_records.append({
            "window_id": wid, "rec": w["rec"], "split": w["split"],
            "n_formulas": len(w["formulas"]), "n_ref_words": len(w["ref_words"]),
            "prompt": prompt, "prompt_sha256": prompt_sha, "raw": raw,
            "n_prompt_tokens": n_tok, "wall_clock_s": round(dt, 2),
            "model": mcfg["name"], "temperature": acfg["temperature"],
            "parse_stats": stats, "error": err,
        })

    wall = time.time() - t0
    n_discussed = sum(r["discussed"] for rows in all_rows.values() for r in rows)

    # Written before any failure is raised, so a bad run is still inspectable.
    write_jsonl(raw_records, out_dir / "raw_responses.jsonl")
    atomic_write_json(all_rows, out_dir / "parsed_rows.json")
    meta = {
        "run_tag": run_tag, "spec": "specs/2026-09-03-llm-ground-truth-anchors/",
        "stage": "group_2_parsed",   # NOT a usable key yet; group 3 resolves quotes
        "git_sha": git_sha(), "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "model": mcfg["name"], "family": mcfg["family"], "dtype": mcfg["dtype"],
        "temperature": acfg["temperature"], "n_samples": acfg["n_samples"],
        "max_new_tokens": acfg["max_new_tokens"],
        "cli_overrides": {"model": args.model, "family": args.family},
        "prompt": prompt_tpl, "prompt_sha256": prompt_sha,
        "sample_file": acfg["sample_file"], "sample_sha256": file_sha(repo_path(acfg["sample_file"])),
        "llm_anchors": {k: v for k, v in acfg.items() if k != "prompt"},
        "n_windows": len(wins), "n_formulas": n_formulas,
        "n_discussed_claimed": n_discussed, "parse_totals": totals,
        "n_failed_windows": len(failed), "failed_windows": failed,
        "wall_clock_s": round(wall, 1),
    }
    atomic_write_json(meta, out_dir / "meta.json")
    append_jsonl({"run_tag": run_tag, "timestamp": meta["timestamp"],
                  "model": mcfg["name"], "prompt_sha256": prompt_sha,
                  "prompt": prompt_tpl, "sample_file": acfg["sample_file"],
                  "parse_totals": totals, "n_discussed_claimed": n_discussed,
                  "agreement": None},   # filled by group 4, once hand labels exist
                 step_dir(cfg, "step_03b_llm_anchors") / "iterations.jsonl")

    log.info("%d windows in %.1f s; %d/%d formulas claimed discussed",
             len(wins), wall, n_discussed, n_formulas)
    log.info("parse totals: %s", totals)
    log.info("wrote %s", out_dir)

    if failed:
        raise SystemExit(
            f"{len(failed)} window(s) produced no parseable output: {failed}. "
            f"Artifacts are written, read raw_responses.jsonl in {out_dir}. "
            "Not treated as 'nothing discussed': that would look like a "
            "confident negative rather than a failure.")

    log.info("task group 2 done. anchors_llm.json needs group 3, the "
             "quote-to-index converter; parsed_rows.json is its input.")


if __name__ == "__main__":
    main()
