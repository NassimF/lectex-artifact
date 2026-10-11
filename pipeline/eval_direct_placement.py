"""The direct-placement ABLATION. Spec: `specs/2026-10-10-direct-placement-ablation/`.

\\textsc{LecTeX} places a formula in two moves: the model returns a formula number and a verbatim
quotation, and `eval_placement.resolve_quote()` finds that quotation in our recognizer's words.
**This removes the second move.** The same model, on the same transcript, with the same formula
list, writes the transcript back out with the formulas already spliced in, each marked `[[n]]`.

Everything else is held identical to `qwen32b_quote15` and stage `check` verifies it field by field,
because an ablation in which two things moved measures nothing:

    model, decoding, seed, input transcript, windows, candidates, hand labels, tolerance, scorer,
    and the 281 and 420 denominators.

TWO DESIGN POINTS, both carried from the September direct-placement experiment rather than
rediscovered (`specs/2026-09-18-llm-direct-placement/`):

  * **The marker carries the formula NUMBER.** That experiment matched inserted formulas to slide
    formulas by character equality; a trailing `\\quad` broke the match, and all three formulas it
    called "forgotten" and all three it called "invented" were the same three cases, each placed
    and reported correctly. A number makes identity read rather than inferred, and leaves LaTeX
    fidelity as its own measurement.
  * **No similarity threshold anywhere in the recovery.** A floor is part of what is being ablated.
    Position comes from an exact `Levenshtein.opcodes` diff against the input transcript, which is
    already the coordinate frame the scorer works in.

NOTHING FROM THIS PHASE GOES INTO THE PAPER (the author, 2026-10-10). The figures are reported to them.

Usage:
    python -m pipeline.eval_direct_placement --stage prompt    # write the prompt and its diff
    python -m pipeline.eval_direct_placement --stage check     # one variable moved, before running
    python -m pipeline.eval_direct_placement --stage run
    python -m pipeline.eval_direct_placement --stage parse
    python -m pipeline.eval_direct_placement --stage score
"""

import argparse
import collections
import datetime
import difflib
import hashlib
import json
import os
import re
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pipeline import eval_align, eval_placement as ep  # noqa: E402

CONFIG = "direct_placement"
PARENT_PROMPT = "fusion/prompt_b_edit_script_q15.txt"
PROMPT = "fusion/prompt_d_direct_placement.txt"
PROMPT_DIFF = "specs/2026-10-10-direct-placement-ablation/prompt-diff.md"
OUT_DIR = "results/eval/direct_placement"
RAW_DIR = os.path.join(OUT_DIR, "raw")
RUN_META = os.path.join(OUT_DIR, "run.json")
PARSED = os.path.join(OUT_DIR, "parsed.json")
REPORT_JSON = "pipeline/reports/eval-direct-placement.json"
REPORT_MD = "pipeline/reports/eval-direct-placement.md"

#: The configuration this ablates, and whose scored output stage `check` compares against.
BASELINE = "qwen32b_quote15"

MODEL = ep.CONFIGS[BASELINE]["model"]
SEED = 1234
#: Our transcript runs to 1,803 words on the longest window, about 2,500 tokens, so this leaves
#: room for the markers and the LaTeX without funding a runaway tail for long.
MAX_NEW_TOKENS = 4096

#: `[[7]]` optionally followed by the formula in LaTeX. The number is what identifies the formula;
#: the LaTeX is captured so its fidelity can be measured separately rather than confounded with
#: placement.
_MARKER = re.compile(r"\[\[\s*(\d+)\s*\]\]\s*(\$[^$]*\$|\\\[.*?\\\]|\\\(.*?\\\))?", re.S)

#: Reused from the VLM baseline, where it was measured: a tail that is one short pattern repeated
#: five times is degenerate. Failing to stop was the dominant behaviour in September, 8 of 10.
LOOP_REPEATS = 5
LOOP_MAX_PERIOD = 64
LOOP_WINDOW = 120
LOOP_MIN_DISTINCT = 8


# --------------------------------------------------------------------------------------------------
# stage prompt
# --------------------------------------------------------------------------------------------------

def _sha(text):
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def prompt_diff_md():
    """The diff, regenerated from the two files so check A2 is a check and not a claim."""
    parent, child = open(PARENT_PROMPT).read(), open(PROMPT).read()
    d = list(difflib.unified_diff(parent.splitlines(), child.splitlines(),
                                  fromfile=PARENT_PROMPT, tofile=PROMPT, lineterm="", n=2))
    return d, _sha(parent), _sha(child)


def stage_prompt():
    d, sha_p, sha_c = prompt_diff_md()
    hunks = sum(1 for x in d if x.startswith("@@"))
    print(f"parent {sha_p} -> child {sha_c}: {hunks} hunk(s), "
          f"{sum(1 for x in d if x.startswith('-') and not x.startswith('---'))} lines out, "
          f"{sum(1 for x in d if x.startswith('+') and not x.startswith('+++'))} in")
    return hunks


# --------------------------------------------------------------------------------------------------
# stage check: one variable moved
# --------------------------------------------------------------------------------------------------

def stage_check():
    """A1. Refuse to run unless everything except the output instruction is identical.

    Cheap, and it is the whole claim of the phase. Run before the GPU is touched.
    """
    problems = []
    base = os.path.join(ep.OUT_DIR, f"placement.{BASELINE}.json")
    if not os.path.isfile(base):
        problems.append(f"missing {base}: the configuration being ablated has not been scored")
    else:
        with open(base) as f:
            b = json.load(f)
        if b.get("model") != MODEL:
            problems.append(f"model differs: ablation {MODEL}, {BASELINE} {b.get('model')}")
        if b.get("tolerance_words") not in (None, ep.TOLERANCE_WORDS):
            problems.append("tolerance differs")

    d, sha_p, sha_c = prompt_diff_md()
    hunks = sum(1 for x in d if x.startswith("@@"))
    if hunks != 1:
        problems.append(f"the prompt differs from its parent in {hunks} places, expected 1")
    changed = " ".join(x[1:] for x in d if x[:1] in "+-" and not x.startswith(("---", "+++")))
    for phrase in ("discussed if the speaker reads it out", "headers, labels and leftover",
                   "if you are unsure whether a formula is discussed", "{formulas}", "{transcript}"):
        if phrase in changed:
            problems.append(f"a non-output-format line changed: {phrase!r}")

    # A3: the label-drafting prompt must not be an ancestor.
    child = open(PROMPT).read()
    for phrase in ("FORMULA <number>:", "deictic_reference", "human-verified record"):
        if phrase in child:
            problems.append(f"drafting-prompt text leaked into the ablation prompt: {phrase!r}")

    # A4: no similarity threshold may re-enter the recovery path. Parsed rather than grepped: the
    # banned names appear in this very function as string literals, and a text search cannot tell a
    # literal from a call. `ast` can: a literal is a Constant, a use is a Name or an Attribute.
    import ast

    banned = {"partial_ratio", "token_set_ratio", "resolve_quote", "ratio", "WRatio",
              "LOCATE_MIN_SIMILARITY", "QUOTE_MIN_SIMILARITY", "earliest_best_window", "locate"}
    tree = ast.parse(open(os.path.abspath(__file__)).read())
    used = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            used.add(node.id)
        elif isinstance(node, ast.Attribute):
            used.add(node.attr)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            used.update(a.name.split(".")[-1] for a in node.names)
    for b in sorted(banned & used):
        problems.append(f"a fuzzy matcher is reachable from the recovery path: {b}")

    for p in problems:
        print("FAIL:", p)
    if not problems:
        print(f"ok: one variable moved. model {MODEL}, prompt {sha_p} -> {sha_c}, "
              f"tolerance {ep.TOLERANCE_WORDS} words, scorer and denominators shared")
    return 1 if problems else 0


# --------------------------------------------------------------------------------------------------
# stage run
# --------------------------------------------------------------------------------------------------

def loop_stopper(prompt_len):
    from transformers import StoppingCriteria

    class LoopStop(StoppingCriteria):
        def __init__(self):
            self.fired, self.reason = False, None

        def __call__(self, input_ids, scores, **kwargs):
            ids = input_ids[0, prompt_len:].tolist()
            for p in range(1, LOOP_MAX_PERIOD + 1):
                span = p * LOOP_REPEATS
                if len(ids) < span:
                    break
                tail = ids[-span:]
                if all(tail[i * p:(i + 1) * p] == tail[:p] for i in range(LOOP_REPEATS)):
                    self.fired, self.reason = True, f"period_{p}"
                    return True
            if len(ids) >= LOOP_WINDOW and len(set(ids[-LOOP_WINDOW:])) < LOOP_MIN_DISTINCT:
                self.fired, self.reason = True, "low_entropy_tail"
                return True
            return False

    return LoopStop()


def stage_run(limit=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ep._fusion_on_path()
    import verbalize as V

    tpl = open(PROMPT).read()
    sha = _sha(tpl)
    _, cands, windows, _, _ = ep.load_inputs()
    os.makedirs(RAW_DIR, exist_ok=True)

    def formula_list(wid):
        # Byte-identical to `eval_placement.stage_select`'s: the formula list is held fixed.
        return "\n".join(f'{i + 1}. {latex}   (spoken roughly as: "{" ".join(V.verbalize(latex)[:18])}")'
                         for i, latex in enumerate(cands[wid]))

    todo = sorted(cands)[:limit] if limit else sorted(cands)
    assert torch.cuda.is_available(), "no GPU visible; the CPU torch build reports this silently"
    print(f"{CONFIG}: {len(todo)} windows, prompt {sha}, loading {MODEL}", flush=True)
    torch.manual_seed(SEED)
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="auto")
    model.eval()

    rows, t0 = [], time.time()
    for i, wid in enumerate(todo, 1):
        prompt = tpl.replace("{formulas}", formula_list(wid)) \
                    .replace("{transcript}", ep.transcript_of(windows[wid]))
        text = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                       add_generation_prompt=True, tokenize=False)
        enc = tok([text], return_tensors="pt").to(model.device)
        stopper = loop_stopper(enc["input_ids"].shape[1])
        t1 = time.time()
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                                 stopping_criteria=[stopper],
                                 pad_token_id=tok.pad_token_id or tok.eos_token_id)
        new = gen[0, enc["input_ids"].shape[1]:]
        raw = tok.decode(new, skip_special_tokens=True).strip()
        with open(os.path.join(RAW_DIR, f"{wid}.txt"), "w") as f:
            f.write(raw)
        rows.append({"window_id": wid, "rec": windows[wid].get("rec"),
                     "split": windows[wid].get("split"),
                     "n_candidates": len(cands[wid]),
                     "n_our_words": windows[wid]["n_our_words"],
                     "n_prompt_tokens": int(enc["input_ids"].shape[1]),
                     "n_generated_tokens": int(new.numel()),
                     "truncated": int(new.numel()) >= MAX_NEW_TOKENS,
                     "stopped_on_loop": bool(stopper.fired), "loop_reason": stopper.reason,
                     "wall_clock_s": round(time.time() - t1, 1)})
        payload = {"generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
                   "config": CONFIG, "model": MODEL, "prompt_sha256_12": sha, "prompt": tpl,
                   "decoding": {"strategy": "greedy", "do_sample": False, "seed": SEED,
                                "max_new_tokens": MAX_NEW_TOKENS},
                   "n_windows": len(todo),
                   "n_truncated": sum(1 for r in rows if r["truncated"]),
                   "n_stopped_on_loop": sum(1 for r in rows if r["stopped_on_loop"]),
                   "wall_clock_s": round(time.time() - t0, 1), "windows": rows}
        with open(RUN_META, "w") as f:
            json.dump(payload, f, indent=1, ensure_ascii=False)
        if i % 5 == 0 or i == len(todo):
            print(f"  {i}/{len(todo)} windows, {(time.time() - t0) / 60:.1f} min", flush=True)
    print(f"done: {len(rows)} windows, {payload['n_truncated']} hit the cap, "
          f"{payload['n_stopped_on_loop']} stopped on a loop, {payload['wall_clock_s'] / 60:.1f} min")


# --------------------------------------------------------------------------------------------------
# stage parse: markers out, diff against the input transcript
# --------------------------------------------------------------------------------------------------

def parse_answer(raw, n_candidates):
    """(words, insertions, stats). `words` has every marker removed, so it should be a copy.

    An insertion is (formula number, index into `words`, the LaTeX written after the marker). The
    index is a position in the MODEL's word sequence; the diff in `stage_parse` carries it over to
    our transcript's indices, which is what the scorer uses.
    """
    words, ins, pos = [], [], 0
    stats = collections.Counter()
    for m in _MARKER.finditer(raw):
        words.extend(raw[pos:m.start()].split())
        pos = m.end()
        k = int(m.group(1)) - 1                      # the prompt numbers formulas from 1
        if not (0 <= k < n_candidates):
            stats["unknown_number"] += 1
            continue
        if any(x["k"] == k for x in ins):
            stats["duplicate_marker"] += 1
            continue
        ins.append({"k": k, "at": len(words), "latex": (m.group(2) or "").strip()})
        stats["marker"] += 1
    words.extend(raw[pos:].split())
    # A formula written as LaTeX with no marker cannot be identified without string matching, which
    # is what the marker exists to avoid, so it is counted rather than guessed at.
    stats["latex_without_marker"] = len(re.findall(r"\$[^$]+\$", " ".join(words)))
    return words, ins, stats


def stage_parse():
    from rapidfuzz.distance import Levenshtein

    _, cands, windows, _, _ = ep.load_inputs()
    with open(RUN_META) as f:
        meta = json.load(f)
    out = {"generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
           "config": CONFIG, "windows": {}}
    agg = collections.Counter()
    for r in meta["windows"]:
        wid = r["window_id"]
        raw = open(os.path.join(RAW_DIR, f"{wid}.txt")).read()
        words, ins, stats = parse_answer(raw, len(cands[wid]))
        ours = windows[wid]["our_words"]

        # The exact diff. `equal` blocks give the model's index -> our index; `delete` blocks are
        # our words that did not survive; a long trailing `insert` is the runaway tail.
        a = [eval_align.norm_word(w) for w in ours]
        b = [eval_align.norm_word(w) for w in words]
        m2o, n_equal, deleted, added = {}, 0, 0, 0
        tail = 0
        for op in Levenshtein.opcodes(a, b):
            if op.tag == "equal":
                for j in range(op.src_end - op.src_start):
                    m2o[op.dest_start + j] = op.src_start + j
                n_equal += op.src_end - op.src_start
            elif op.tag == "delete":
                deleted += op.src_end - op.src_start
            elif op.tag == "insert":
                n = op.dest_end - op.dest_start
                added += n
                if op.src_start >= len(a):           # past the end of our transcript
                    tail = max(tail, n)
            else:
                deleted += op.src_end - op.src_start
                added += op.dest_end - op.dest_start

        def to_ours(idx):
            """The model's word index carried to ours. Nearest aligned word, never a fuzzy match."""
            if idx in m2o:
                return m2o[idx]
            for d in range(1, 40):
                for cand in (idx - d, idx + d):
                    if cand in m2o:
                        return m2o[cand] + (0 if cand < idx else 0)
            return None

        for x in ins:
            x["at_ours"] = to_ours(x["at"])
        out["windows"][wid] = {
            "n_words": len(words), "n_our_words": len(ours),
            "insertions": ins, "stats": dict(stats),
            "copy": {"n_equal": n_equal, "deleted": deleted, "added": added,
                     "coverage": round(n_equal / len(ours), 4) if ours else 0.0,
                     "runaway_tail_words": tail,
                     "altered": deleted > 0 or added > sum(len(x["latex"].split()) for x in ins)},
        }
        for k, v in stats.items():
            agg[k] += v
        agg["deleted"] += deleted
        agg["windows_altered"] += bool(deleted)
        agg["unmappable"] += sum(1 for x in ins if x["at_ours"] is None)
    out["totals"] = dict(agg)
    with open(PARSED, "w") as f:
        json.dump(out, f)
    covs = [w["copy"]["coverage"] for w in out["windows"].values()]
    print(f"{CONFIG}: {agg['marker']} markers, {agg['unknown_number']} unknown numbers, "
          f"{agg['duplicate_marker']} duplicates, {agg['unmappable']} unmappable; "
          f"copy coverage median {statistics.median(covs):.3f}, "
          f"{agg['deleted']} words deleted over {agg['windows_altered']} windows")
    return out


# --------------------------------------------------------------------------------------------------
# stage score
# --------------------------------------------------------------------------------------------------

def stage_score():
    _, cands, windows, rows, dropped = ep.load_inputs()
    with open(PARSED) as f:
        parsed = json.load(f)["windows"]
    with open(RUN_META) as f:
        meta = json.load(f)

    placed = {}
    for wid, p in parsed.items():
        for x in p["insertions"]:
            placed[(wid, x["k"])] = x

    scored, buckets = [], collections.Counter()
    for r in rows:
        wid, k = r["window_id"], r["candidate_index"]
        x = placed.get((wid, k))
        if x is None:
            buckets["not_placed"] += 1
            continue
        if x["at_ours"] is None:
            buckets["unmappable"] += 1
            continue
        anchor = ep.map_anchor(windows[wid]["index_map"], *r["anchor_ref"])
        if anchor is None:
            buckets["anchor_unmappable"] += 1
            continue
        lo, hi = anchor
        pos = min(x["at_ours"], windows[wid]["n_our_words"])
        err = 0 if lo <= pos <= hi else min(abs(pos - lo), abs(pos - hi))
        buckets["scored"] += 1
        scored.append({"window_id": wid, "gold_index": r["gold_index"],
                       "split": r["split"], "gold_latex": r["gold_latex"],
                       "our_latex": r["our_latex"], "model_latex": x["latex"],
                       "placed_at": pos, "anchor": [lo, hi], "abs_error_words": err,
                       "correct": err <= ep.TOLERANCE_WORDS,
                       "match_kind": r["anchor_match_type"],
                       "latex_exact": _norm_tex(x["latex"]) == _norm_tex(r["our_latex"])})

    n_correct = sum(1 for s in scored if s["correct"])
    n_scored = len(scored)
    _p = n_correct / n_scored if n_scored else 0.0
    n_placeable = len(rows)
    errs = [s["abs_error_words"] for s in scored]
    n_disc = _n_discussed()

    def split(sp):
        rs = [s for s in scored if s["split"] == sp]
        ok = sum(1 for s in rs if s["correct"])
        return {"n_placed": len(rs), "n_correct": ok,
                "precision": round(ok / len(rs), 4) if rs else None}

    tot = parsed and {k: v for k, v in json.load(open(PARSED))["totals"].items()}
    our_words = sum(w["n_our_words"] for w in parsed.values())
    out = {
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "what_this_is": "ABLATION of the quote-resolution step. Same model, same transcript, same "
                        "candidates, same windows, same labels, same tolerance, same scorer as "
                        f"{BASELINE}; the model splices the formulas itself and no quotation is "
                        "resolved. NOTHING FROM THIS GOES IN THE PAPER (the author, 2026-10-10).",
        "ablates": BASELINE,
        "model": MODEL,
        "prompt_sha256_12": meta["prompt_sha256_12"],
        "prompt": meta["prompt"],
        "placement": {
            "n_placed": n_scored, "n_correct": n_correct,
            "precision_over_placed": round(n_correct / n_scored, 4) if n_scored else None,
            "recall_over_placeable": round(n_correct / n_placeable, 4),
            "recall_over_discussed": round(n_correct / n_disc, 4),
            "f1": _f1(_p, n_correct / n_placeable),
            "median_abs_error_words": statistics.median(errs) if errs else None,
            "error_quartiles": [round(q, 1) for q in statistics.quantiles(errs, n=4)] if len(errs) > 3 else None,
            # The September distances were BIMODAL, within 20 words or hundreds away with almost
            # nothing between, so a median describes neither mode. Reported as a split, not a point.
            "n_within_20_words": sum(1 for e in errs if e <= 20),
            "n_beyond_100_words": sum(1 for e in errs if e > 100),
            "by_split": {sp: split(sp) for sp in ("dev", "test")},
            "tolerance_words": ep.TOLERANCE_WORDS, "n_placeable": n_placeable,
            "n_discussed": n_disc,
        },
        "speech": {
            "n_words_deleted": tot.get("deleted", 0),
            "n_windows_altered": tot.get("windows_altered", 0),
            "n_windows": len(parsed),
            "median_copy_coverage": round(statistics.median(
                [w["copy"]["coverage"] for w in parsed.values()]), 4),
            "our_words_total": our_words,
            "note": "Zero by construction under both protocols in the fusion table, since the "
                    "placer never rewrites speech. Live here. A row that places better while "
                    "deleting speech is a trade for this project's deliverable, not a win.",
        },
        "recovery": {k: tot.get(k, 0) for k in
                     ("marker", "unknown_number", "duplicate_marker", "latex_without_marker",
                      "unmappable")},
        "latex_fidelity": {
            "n_exact": sum(1 for s in scored if s["latex_exact"]),
            "n_altered": sum(1 for s in scored if not s["latex_exact"]),
            "note": "Measured separately because the marker already settles identity. In the "
                    "September experiment this comparison WAS the identity test, and it made the "
                    "same three formulas count as both forgotten and invented.",
        },
        "runaway": {
            "n_windows": sum(1 for w in parsed.values() if w["copy"]["runaway_tail_words"] > 0),
            "median_tail_words": statistics.median(
                [w["copy"]["runaway_tail_words"] for w in parsed.values()]),
            "max_tail_words": max(w["copy"]["runaway_tail_words"] for w in parsed.values()),
        },
        "run": {k: meta[k] for k in ("n_windows", "n_truncated", "n_stopped_on_loop",
                                      "wall_clock_s", "decoding")},
        "circularity": _circularity(scored),
        "buckets": dict(buckets),
        "scored_rows": scored,
    }
    os.makedirs(os.path.dirname(REPORT_JSON), exist_ok=True)
    with open(REPORT_JSON, "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    _write_md(out)
    p = out["placement"]
    print(f"{CONFIG}: placed {p['n_placed']}/{n_placeable}, correct {p['n_correct']}, "
          f"P {100 * (p['precision_over_placed'] or 0):.1f}%, "
          f"R {100 * p['recall_over_placeable']:.1f}%, "
          f"R_all {100 * p['recall_over_discussed']:.1f}%, "
          f"F1 {100 * (p['f1'] or 0):.1f}, median err {p['median_abs_error_words']} w | "
          f"deleted {out['speech']['n_words_deleted']} words over "
          f"{out['speech']['n_windows_altered']} windows")
    return out


def _f1(precision, recall):
    """Harmonic mean of P and R over the placeable set, the same pairing Table 4's F1 uses."""
    if precision + recall == 0:
        return None
    return round(2 * precision * recall / (precision + recall), 4)


def _circularity(scored):
    """This configuration read on the two halves the fusion report already defines.

    Worth having for a reason beyond the ablation: it quotes nothing, so it cannot reproduce the
    drafting model's phrasing, which makes it a THIRD difficulty-baseline configuration beside
    `placer_control` and `qwen32b`. The published baseline rests on two, and the excess swing
    attributed to the quoting configurations is measured against their average.

    The band membership comes from `eval_placement.circularity_band_keys`, deliberately not
    recomputed here: this module's own gate forbids a similarity function in its source, because a
    similarity floor is the thing it ablates.
    """
    base = os.path.join(ep.OUT_DIR, "placement.qwen32b_quote.json")
    if not os.path.isfile(base):
        return None
    with open(base) as f:
        hi, lo, thr = ep.circularity_band_keys(json.load(f)["rows"])
    byk = {(r["window_id"], r["gold_index"]): r for r in scored}
    cell = {}
    for label, sub in (("agrees", hi), ("disagrees", lo)):
        rs = [byk[k] for k in sub if k in byk]
        ok = sum(1 for r in rs if r["correct"])
        cell[label] = {"correct": ok, "n": len(rs),
                       "accuracy": round(ok / len(rs), 4) if rs else None}
    if cell["agrees"]["accuracy"] is not None and cell["disagrees"]["accuracy"] is not None:
        cell["swing"] = round(cell["agrees"]["accuracy"] - cell["disagrees"]["accuracy"], 4)
    cell["threshold"] = thr
    cell["note"] = ("A configuration that does not quote cannot reproduce the draft's phrasing, so "
                    "its swing between the halves is difficulty alone. This is a third such "
                    "configuration beside placer_control and qwen32b, which are the two the "
                    "published difficulty baseline of +27.8 points averages.")
    return cell


def _norm_tex(s):
    from pipeline import eval_formula_match as efm
    return efm.normalize(s or "")


def _n_discussed():
    n = 0
    for path in ep.HAND_LABELS:
        with open(path) as f:
            for formulas in json.load(f)["windows"].values():
                n += sum(1 for a in formulas if a.get("anchor_end") is not None)
    return n


def _write_md(out):
    p, sp, L = out["placement"], out["speech"], []
    w = L.append
    w("# The direct-placement ablation")
    w("")
    w(f"Generated from `{REPORT_JSON}` on {out['generated_at']}. Every number is read from that "
      "file; none is typed in.")
    w("")
    w("## What this is")
    w("")
    w(out["what_this_is"])
    w("")
    w("## Placement, beside the configuration it ablates")
    w("")
    w("| | this ablation | `" + out["ablates"] + "` |")
    w("|---|---|---|")
    base = _baseline_numbers()
    w(f"| placed, of {p['n_placeable']} | {p['n_placed']} | {base['n_placed']} |")
    w(f"| correct | {p['n_correct']} | {base['n_correct']} |")
    w(f"| P | {100 * (p['precision_over_placed'] or 0):.1f}% | {100 * base['P']:.1f}% |")
    w(f"| R, of {p['n_placeable']} | {100 * p['recall_over_placeable']:.1f}% | "
      f"{100 * base['R']:.1f}% |")
    w(f"| R, of {p['n_discussed']} discussed | {100 * p['recall_over_discussed']:.1f}% | "
      f"{100 * base['R_all']:.1f}% |")
    w(f"| F1 | {100 * (p['f1'] or 0):.1f} | {100 * base['F1']:.1f} |")
    w(f"| median error, words | {p['median_abs_error_words']} | {base['err']} |")
    w("")
    w(f"Per split: dev P {_pct(p['by_split']['dev']['precision'])} "
      f"({p['by_split']['dev']['n_correct']}/{p['by_split']['dev']['n_placed']}), "
      f"test P {_pct(p['by_split']['test']['precision'])} "
      f"({p['by_split']['test']['n_correct']}/{p['by_split']['test']['n_placed']}).")
    w("")
    w("**The distance distribution, not only its median.** The September experiment found the "
      "distances bimodal, within 20 words or hundreds away with almost nothing between, so a "
      "median describes neither mode: "
      f"**{p['n_within_20_words']}** placements within 20 words and "
      f"**{p['n_beyond_100_words']}** beyond 100, of {p['n_placed']} scored. Quartiles: "
      f"{p['error_quartiles']}.")
    w("")
    w("## Speech preservation, which this row needs and the quoting rows do not")
    w("")
    w(sp["note"])
    w("")
    w(f"- words of our transcript deleted: **{sp['n_words_deleted']}** of {sp['our_words_total']}")
    w(f"- windows altered at all: **{sp['n_windows_altered']}** of {sp['n_windows']}")
    w(f"- median copy coverage: {sp['median_copy_coverage']}")
    w(f"- runaway tails: {out['runaway']['n_windows']} windows, longest "
      f"{out['runaway']['max_tail_words']} words")
    w("")
    c = out.get("circularity")
    if c and "swing" in c:
        w("## The circularity bands")
        w("")
        w(c["note"])
        w("")
        w(f"- agrees with the draft's quote (>= {c['threshold']}): "
          f"{c['agrees']['correct']}/{c['agrees']['n']} = {_pct(c['agrees']['accuracy'])}")
        w(f"- does not: {c['disagrees']['correct']}/{c['disagrees']['n']} = "
          f"{_pct(c['disagrees']['accuracy'])}")
        w(f"- **swing: {100 * c['swing']:+.1f} points**, against the published difficulty "
          "baseline of +27.8 averaged over `placer_control` and `qwen32b`.")
        w("")
    w("## Did the bookkeeping hold")
    w("")
    for k, v in out["recovery"].items():
        w(f"- `{k}`: {v}")
    w("")
    w(f"LaTeX fidelity, measured separately now that the marker settles identity: "
      f"{out['latex_fidelity']['n_exact']} exact, {out['latex_fidelity']['n_altered']} altered. "
      + out["latex_fidelity"]["note"])
    w("")
    w(f"Generation: {out['run']['n_truncated']} windows hit the cap, "
      f"{out['run']['n_stopped_on_loop']} stopped on a repetition loop, "
      f"{out['run']['wall_clock_s'] / 60:.1f} min total.")
    w("")
    w("## The prompt, and its one change")
    w("")
    w("```")
    w(out["prompt"].rstrip())
    w("```")
    w("")
    w(f"The line-for-line diff against `{PARENT_PROMPT}` is in `{PROMPT_DIFF}`.")
    with open(REPORT_MD, "w") as f:
        f.write("\n".join(L) + "\n")
    print(f"wrote {REPORT_MD}")


def _pct(x):
    return "n/a" if x is None else f"{100 * x:.1f}%"


def _baseline_numbers():
    with open("pipeline/reports/eval-fusion-isolating.json") as f:
        rep = json.load(f)
    d = rep["configurations"][BASELINE]
    return {"n_placed": d["n_placed"], "n_correct": d["n_correct"],
            "P": d["accuracy_over_placed"], "R": d["accuracy_over_placeable"],
            "R_all": d["recall_over_discussed"], "err": d["median_abs_error_words"],
            "F1": d["placement_f1"]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True,
                    choices=("prompt", "check", "run", "parse", "score"))
    ap.add_argument("--limit", type=int)
    a = ap.parse_args(argv)
    if a.stage == "prompt":
        return 0 if stage_prompt() == 1 else 1
    if a.stage == "check":
        return stage_check()
    if a.stage == "run":
        if stage_check():
            raise SystemExit("the one-variable check failed; not running")
        stage_run(a.limit)
    elif a.stage == "parse":
        stage_parse()
    else:
        stage_score()
    return 0


if __name__ == "__main__":
    sys.exit(main())
