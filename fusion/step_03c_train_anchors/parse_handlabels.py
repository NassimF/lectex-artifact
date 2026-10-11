"""Turn the author's post-edited .docx into the tracked handlabels JSON.

Spec: ./spec/ (symlink to specs/2026-09-17-llm-train-anchors/).

Usage:
  /root/miniconda3/bin/python parse_handlabels.py           # the dev_rest labels
  /root/miniconda3/bin/python parse_handlabels.py \
      --docx <path> --window-list <path> --run-tag <tag> --out <path>

BASE env: needs python-docx. Generalised 2026-09-20 so a second label document,
the 10-window sample for specs/2026-09-18-llm-direct-placement/, could be read
by the same checks rather than a near-copy of them. Defaults reproduce the
original dev_rest invocation exactly.

They label by post-editing the fused document, writing their answers into a second
column named "Annotator" beside the model's. One table per formula, field names down
the first column. This reads that column, validates it, and writes the JSON every
metric consumes.

Labels only, no transcript text: the rows carry a verdict, a match type and two
word indices, so the output is safe to TRACK even though everything else under
handcheck/ is gitignored for redistribution reasons.

Validation, all fatal
---------------------
  * one table per formula, per-window counts equal to the window list's
  * `discussed` is true or false
  * `match_type` is one of train_anchors.match_types (SEVEN values: the hand
    labels use fully_spoken_disjoint and partially_spoken_disjoint, which the
    frozen five do not carry)
  * a discussed row has a match_type and two integer anchors, end > start, both
    inside the window's transcript
  * a not-discussed row carries no anchor

Normalisation, recorded in the output
-------------------------------------
  * match_type is LOWERCASED. They type Fully_spoken and Partially_spoken
    interchangeably with the lowercase forms; nothing is lost (the author,
    2026-09-18).
  * a not-discussed row is written as match_type "none" with null anchors, which
    is the shape the model's own rows already use. They leave those cells blank,
    and blank plus discussed=false means exactly this.

Input : ./handcheck/<the .docx they send>
        the window list naming the same windows, for transcript lengths
Output: ./handcheck/handlabels_<run_tag>.json   (TRACKED)
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

from docx import Document
from docx.table import Table
from docx.text.paragraph import Paragraph

FUSION = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(FUSION))
from fusion_lib import atomic_write_json, load_config, repo_path, setup_logging  # noqa: E402

HERE = Path(__file__).resolve().parent
DOCX = HERE / "handcheck" / "LLama-ground-truth-dev-rest-complete.docx"
WINDOW_LIST = "fusion/step_03_llm_ground_truth_anchors/handcheck/sample_dev_rest.json"
RUN_TAG = "llama33_70b/dev_rest"
OUT = HERE / "handcheck" / "handlabels_llama33_70b_dev_rest.json"

# "12. MLS-BC0F9-1821450" or the same with a trailing marker added by hand.
WIN_RE = re.compile(r"^\d+\.\s+(MLS-[0-9A-Fa-f]+-\d+)\*?\s*$")
NUM_RE = re.compile(r"^-?\d+$")
ANNOTATOR_COLUMN = "Annotator"


def read_tables(path: Path) -> list[dict]:
    """Walk the body in document order so each table keeps its window and index."""
    doc = Document(str(path))
    out, win, idx = [], None, 0
    for child in doc.element.body.iterchildren():
        tag = child.tag.split("}")[-1]
        if tag == "p":
            text = Paragraph(child, doc).text.strip()
            m = WIN_RE.match(text)
            if m:
                win, idx = m.group(1), 0
            elif text.startswith("▸"):          # the per-formula marker
                n = re.match(r"▸(\d+)", text)
                if n:
                    idx = int(n.group(1))
        elif tag == "tbl":
            fields = {}
            for row in Table(child, doc).rows:
                cells = [c.text.strip() for c in row.cells]
                if len(cells) >= 3 and cells[0]:
                    fields[cells[0]] = cells[2]      # the annotator's column
                elif len(cells) >= 3 and cells[2] == ANNOTATOR_COLUMN:
                    fields["_header"] = cells[2]
            assert win, "a table appeared before any window heading"
            out.append({"window": win, "formula": idx, "f": fields})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--docx", default=str(DOCX))
    ap.add_argument("--window-list", default=WINDOW_LIST,
                    help="repo-relative window list the anchors index into")
    ap.add_argument("--run-tag", default=RUN_TAG,
                    help="the draft run these labels were post-edited from; labels "
                         "made against different drafts never share a statistic")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--allow-missing-anchors", action="store_true",
                    help="record a discussed row with blank anchor cells as a null span instead of "
                         "refusing the document. Needed for the test worksheet, where 123 of 177 "
                         "discussed rows carry a verdict but no span. The count is written to the "
                         "output as n_discussed_without_anchor so it can never be overlooked")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    cfg = load_config()
    log = setup_logging(cfg, "parse_handlabels")
    types = set(cfg["train_anchors"]["match_types"])
    docx, window_list = Path(args.docx), args.window_list
    out = Path(args.out)

    assert docx.exists(), f"{docx} missing"
    with open(repo_path(window_list)) as f:
        wins = {w["window"]: w for w in json.load(f)["windows"]}

    tables = read_tables(docx)
    log.info("%s: %d tables across %d windows", docx.name, len(tables),
             len({t["window"] for t in tables}))

    # Structure first: a missing or duplicated table would shift every answer.
    assert set(t["window"] for t in tables) == set(wins), (
        "the document and the window list name different windows")
    for wid, w in wins.items():
        got = [t for t in tables if t["window"] == wid]
        assert len(got) == len(w["formulas"]), (
            f"{wid}: {len(got)} tables for {len(w['formulas'])} formulas")
        assert [t["formula"] for t in got] == list(range(1, len(got) + 1)), (
            f"{wid}: formula numbering is not 1..{len(got)}")

    labels: dict[str, list] = {}
    lowered = Counter()
    n_disc = 0
    n_no_anchor = 0
    n_bare_verdict = 0
    n_end_only = 0
    n_no_match_type = 0
    n_start_only = 0
    n_start_dropped = 0
    for t in tables:
        tag = f"{t['window']} formula {t['formula']}"
        get = lambda k: t["f"].get(k, "").strip()          # noqa: E731
        dis, mt = get("discussed"), get("match_type")
        a0, a1 = get("anchor_start"), get("anchor_end")

        assert dis, f"{tag}: no verdict in the {ANNOTATOR_COLUMN} column"
        low = dis.lower()
        assert low in ("true", "false"), f"{tag}: discussed is {dis!r}, not true or false"
        discussed = low == "true"

        if mt and mt != mt.lower():
            lowered[mt] += 1
            mt = mt.lower()

        if discussed:
            n_disc += 1
            if args.allow_missing_anchors and not mt:
                # A blank match_type in their column. 122 of the test worksheet's 177 discussed rows
                # are like this. It is recorded as None rather than guessed: the field feeds the
                # per-category breakdown only, never a score, so an absent one costs a row's
                # appearance in one table and nothing else.
                n_no_match_type += 1
                mt = None
            else:
                assert mt, (f"{tag}: discussed with no match_type"
                            + ("" if args.allow_missing_anchors else
                               "; pass --allow-missing-anchors for a partly filled worksheet"))
                assert mt in types, f"{tag}: match_type {mt!r} is not one of {sorted(types)}"
                assert mt != "none", f"{tag}: discussed but match_type is none"
            if args.allow_missing_anchors and not a0 and NUM_RE.match(a1):
                # END ONLY, and the author confirmed on 2026-10-08 that this is NORMAL rather than
                # unfinished: they mark where the mention ENDS and leave the start blank. 119 of the
                # test worksheet's 177 discussed rows are in this state. The end alone is a complete
                # target for placement, because the placer inserts after the mention, so the row is
                # kept with a null start and scored in end-point mode.
                n_end_only += 1
                s, e = None, int(a1)
                n = len(wins[t["window"]]["transcript"].split())
                assert 0 <= e <= n, f"{tag}: anchor_end {e} outside the {n}-word transcript"
            elif args.allow_missing_anchors and NUM_RE.match(a0) and not a1:
                # START ONLY, 2 rows in the test worksheet. Kept with a null end, which means it is
                # not scoreable in end-point mode; recorded rather than dropped so the count is
                # visible and the row can still be inspected.
                n_start_only += 1
                s, e = int(a0), None
            elif args.allow_missing_anchors and not (a0 or a1):
                # Neither endpoint. Recorded as null so a consumer sees it is absent rather than
                # inferring one, and counted so the gap is never invisible.
                n_no_anchor += 1
                s = e = None
            else:
                assert NUM_RE.match(a0) and NUM_RE.match(a1), (
                    f"{tag}: anchors must be single integers, got {a0!r} and {a1!r}"
                    + ("" if args.allow_missing_anchors else
                       "; pass --allow-missing-anchors to record a verdict with no span as null"))
                s, e = int(a0), int(a1)
                n = len(wins[t["window"]]["transcript"].split())
                if args.allow_missing_anchors and e <= s:
                    # The two endpoints they gave are equal, so the span is zero-width under this
                    # file's end-EXCLUSIVE convention. The end is the value the placement metric
                    # uses, so it is kept and the start, which cannot be reconciled with it, is
                    # dropped: the row becomes end-only, the same shape as the 119 others in this
                    # worksheet. Counted so the choice is never invisible.
                    n_start_dropped += 1
                    s = None
                else:
                    assert e > s, f"{tag}: anchor_end {e} is not after anchor_start {s}"
                    assert 0 <= s, f"{tag}: anchor_start {s} is negative"
                assert e <= n, f"{tag}: anchor_end {e} outside the {n}-word transcript"
        else:
            # They leave these blank; blank plus false is recorded as the model's
            # own shape, match_type none with null anchors.
            assert not a0 and not a1, f"{tag}: not discussed but carries an anchor"
            assert mt in ("", "none"), f"{tag}: not discussed but match_type is {mt!r}"
            mt, s, e = "none", None, None

        labels.setdefault(t["window"], []).append(
            {"discussed": discussed, "match_type": mt,
             "anchor_start": s, "anchor_end": e})

    payload = {
        "run_tag": args.run_tag,
        "protocol": "post_edited",
        "n_discussed_without_anchor": n_no_anchor,
        "n_discussed_bare_verdict": n_bare_verdict,
        "n_discussed_end_only": n_end_only,
        "n_discussed_without_match_type": n_no_match_type,
        "n_discussed_start_only": n_start_only,
        "n_zero_width_start_dropped": n_start_dropped,
        "annotator": "the author",
        "split": args.split,
        "source_docx": docx.name,
        "window_list": window_list,
        "spec": "specs/2026-09-17-llm-train-anchors/",
        "match_types": cfg["train_anchors"]["match_types"],
        "n_windows": len(labels),
        "n_formulas": len(tables),
        "n_discussed": n_disc,
        # Recorded rather than silent: these are the only edits made to what they
        # typed, and both were agreed on 2026-09-18.
        "normalisations": {
            "match_type_lowercased": dict(lowered),
            "not_discussed_written_as": 'match_type "none", anchors null',
        },
        "windows": labels,
    }
    atomic_write_json(payload, out)
    log.info("wrote %s: %d windows, %d formulas, %d discussed (%.1f%%)",
             out, payload["n_windows"], payload["n_formulas"], n_disc,
             100 * n_disc / len(tables))
    log.info("match types: %s", dict(Counter(
        r["match_type"] for rows in labels.values() for r in rows)))
    log.info("lowercased %d rows: %s", sum(lowered.values()), dict(lowered))


if __name__ == "__main__":
    main()
