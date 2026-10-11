"""Phases 25 to 27: the released dataset, spliced from the corpus formulas and the hand labels.

    python -m pipeline.release                     # writes results/release/dataset
    python -m pipeline.release --out DIR           # the same tree, elsewhere

THIS IS NOT A STAGE AND IT IS NOT THE FRAMEWORK'S OUTPUT. `specs/roadmap.md` calls Phase 25
"release-time rendering, not a stage", and that distinction is the design. The framework
(`pipeline/run.py`) turns a video into an enriched transcript with its own OCR, its own ASR and a
32B model choosing placements. This module ships none of that. It takes the formulas M3AV's
annotators checked by hand, the transcript M3AV's annotators checked by hand, and the placements
The author labelled by hand, and splices the three together. Every row is human on every axis, which is
what makes the result an answer key rather than a result, and why no figure may be computed from
the framework's agreement with a row the framework helped produce.

WHAT IT SHIPS, AND WHAT IT CANNOT YET. The hand labels cover the evaluation splits: 61 dev and 32
test windows, 719 formulas, of which 420 are marked discussed and carry a mention end. Those 93
windows live in 10 recordings, and the release emits **every** window of those 10 so that each
`transcripts/<REC>.txt` is a whole lecture rather than one with holes; a window with no labelled
formula simply carries its speech. The other 41 recordings are the train split and wait on Phase
28, which is parked while the author annotates it. `manifest.json` says so in those words, because a
consumer must not read the absence of train as a claim about coverage.

HOW A LABEL BECOMES A POSITION. `anchor_end` is EXCLUSIVE, so the mention ends at word
`anchor_end - 1` and the formula follows it. `fusion_stage.splice` takes exactly that number, "the
count of words through the mention", so the index is passed through unmodified rather than adjusted
by one. The splice itself is imported, not re-written: the framework and the release must put a
formula in the same place given the same index, and one implementation is the only way to promise
it. Formulas sharing an `anchor_end` keep label order, which is the order of each window's
`gold_formulas` and therefore the order the labels are indexed by.

THE GUARANTEE THIS ASSERTS RATHER THAN TESTS. The speech is verbatim: delete every `$...$` from
`enriched_transcript` and what remains is `spoken_text`, word for word. A consumer cannot check
that without the corpus, so it is checked here for every record and the run fails if one breaks.

WHAT IS DELIBERATELY ABSENT. No frames, no audio, no slide images: `specs/dataset-schema.md` §3
forbids redistributing M3AV media, and nothing here reads it. The output is written under
`results/`, which is gitignored, so generating a release never changes what the published artifact
shows a reviewer.

WHY `eval_placement.MEMBERSHIP_MISMATCH` IS NOT HONOURED HERE. Those two windows are ones whose
transcript *our ASR slicing* could not reproduce, which is a property of the framework's words. The
release reads the corpus `ref_words` the labels are indexed against and never our own, so the
mismatch cannot arise and excluding them would drop two real lectures' worth of speech.

CPU only, no model, a few seconds.
"""
import argparse
import collections
import datetime
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys

from pipeline import eval_placement as P
from pipeline.fusion_stage import splice, strip_delimiters

OUT_DIR = "results/release/dataset"
GOLD_WINDOWS = "results/fusion/step_01_gold/gold_windows.json"
#: M3AV's own licence file, which is the full CC-BY-NC-SA-4.0 legal code. Copied rather than
#: retyped: a licence altered by a typo is not that licence.
M3AV_LICENSE = "../M3AV-dataset/LICENSE"
DOMAIN = "MLS"

#: Every shipped row's anchors were made this way: an LLM drafted a verdict and a span for each
#: formula and the author corrected every one by hand (`specs/dataset-schema.md`, the
#: `anchor_provenance` table). The other three values belong to train rows, which this release does
#: not contain, so they appear nowhere in the output.
ANCHOR_PROVENANCE = "human_postedited"

#: The inputs to every shipped row are human-verified: M3AV's `mathpix+check` slide OCR and M3AV's
#: checked transcript. `silver` would mean a machine made them, and no shipped row is machine-made.
LABEL = "gold"

SOURCE_CORPUS = {
    "name": "M3AV", "version": "v1.0", "subset": "MLS (Oxford Mathematics lectures)",
    "paper": "Chen et al., M3AV: A Multimodal, Multigenre, and Multipurpose Audio-Visual Academic "
             "Lecture Dataset (ACL 2024), arXiv:2403.14168",
    "licence": "CC-BY-NC-SA-4.0",
    "media": "none redistributed; M3AV itself ships no media, only annotations and .ytbUrl links",
}


def _git_sha():
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                             timeout=15)
        return out.stdout.strip() if out.returncode == 0 else "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _sha256_12(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:12]


def _hhmmss(t):
    t = int(round(t))
    return f"{t // 3600:d}:{(t % 3600) // 60:02d}:{t % 60:02d}"


def corpus():
    """(window map, gold windows by id, slide OCR text by id, split by recording).

    The window map is rebuilt by the same `fusion/window_map.py:build_window_map` the labels were
    indexed against, so a label's `anchor_end` means the same thing here as it did in the
    worksheet. Re-deriving it rather than caching it is the point: a cache could drift.
    """
    P._fusion_on_path()
    import yaml
    from window_map import build_window_map

    with open("fusion/config.yaml") as f:
        cfg = yaml.safe_load(f)
    wmap = build_window_map(cfg)
    unassigned = wmap.pop("_unassigned")
    assert not unassigned, f"{len(unassigned)} utterances belong to no window; the release would " \
                           "silently drop their speech"

    with open(GOLD_WINDOWS) as f:
        gold = {w["window_id"]: w for w in json.load(f)}
    assert set(gold) == set(wmap), "gold_windows.json and the window map disagree on the windows"

    # One split per recording: M3AV splits recordings, not utterances, and the release's `split`
    # field is per record, so a recording whose utterances disagreed would be a corpus bug.
    split = {}
    for wid, w in wmap.items():
        for u in w["utt_word_offsets"]:
            prev = split.setdefault(w["rec"], u["split"])
            assert prev == u["split"], f"{w['rec']} has utterances in {prev} and {u['split']}"

    # M3AV's human-checked slide text, read from the same file step_01 extracted the formulas from.
    root = cfg["data"]["noaudio_root"]
    ocr_text = {}
    for rec in sorted({w["rec"] for w in wmap.values()}):
        with open(os.path.join(root, rec, "ocr", "seg_speech_ocr.json")) as f:
            for entry in json.load(f):
                ocr_text[entry["name"].removesuffix(".jpg")] = entry["ocr_text"]
    missing = sorted(set(wmap) - set(ocr_text))
    assert not missing, f"no slide text for {len(missing)} windows (first {missing[0]})"
    return wmap, gold, ocr_text, split


def labels():
    """The hand labels, keyed by window, with the file each window came from.

    `eval_placement.HAND_LABELS` is the one list of label files in the repo and it is imported
    rather than repeated, so the release and the evaluation can never read different keys.
    """
    rows, source = {}, {}
    for path in P.HAND_LABELS:
        with open(path) as f:
            doc = json.load(f)
        assert doc["annotator"] == "the author", f"{path}: unexpected annotator {doc['annotator']!r}"
        for wid, formulas in doc["windows"].items():
            assert wid not in rows, f"{wid} is labelled in two files"
            rows[wid] = formulas
            source[wid] = {"file": path, "split": doc["split"], "run_tag": doc["run_tag"],
                           "sha256_12": _sha256_12(path)}
    return rows, source


def _utt_at(window, index):
    """The id of the utterance containing word `index`, or None when the window has no speech.

    This answers the question `specs/roadmap.md` raises against Phase 25: a formula spliced into a
    slide window also sits inside some utterance, and which one is a rendering fact the release
    records rather than leaving a consumer to recompute. `utt_word_offsets` is sorted by
    construction, so the containing utterance is the last one that starts at or before the index.
    """
    home = None
    for u in window["utt_word_offsets"]:
        if u["word_offset"] <= index:
            home = u["utt"]
        else:
            break
    return home


def records(wmap, gold, ocr_text, split, hand, source):
    """One record per slide window, for every window of every hand-labelled recording."""
    recs = sorted({w["rec"] for wid, w in wmap.items() if wid in hand})
    out = []
    for wid in sorted(wmap, key=lambda k: (wmap[k]["rec"], wmap[k]["start"])):
        w = wmap[wid]
        if w["rec"] not in recs:
            continue
        words = w["ref_words"]
        assert not any("$" in t for t in words), f"{wid}: a corpus word contains '$'"
        rows = hand.get(wid)
        formulas, placements = [], []
        for i, latex in enumerate(gold[wid]["gold_formulas"]):
            entry = {"id": f"{wid}-f{i:02d}", "latex": latex,
                     "source_engine": "m3av_slide_ocr_mathpix_human_checked"}
            if rows is None:
                # Never labelled, which is not the same as labelled not-discussed, so the verdict
                # is null rather than false. One window is in this state: MLS-2A8E1-0819450 holds 7
                # formulas and no speech at all, so no mention of one can exist to be labelled.
                entry.update(discussed=None, match_type=None, anchor_start=None, anchor_end=None,
                             insert_index=None, utt=None)
                formulas.append(entry)
                continue
            a = rows[i]
            assert not (a["discussed"] and a["anchor_end"] is None), \
                f"{wid} formula {i} is discussed with no anchor end; the release cannot place it"
            entry.update(discussed=bool(a["discussed"]), match_type=a["match_type"],
                         anchor_start=a["anchor_start"], anchor_end=a["anchor_end"],
                         insert_index=a["anchor_end"] if a["discussed"] else None,
                         utt=_utt_at(w, a["anchor_end"] - 1) if a["discussed"] else None)
            if a["discussed"]:
                assert 0 <= a["anchor_end"] <= len(words), \
                    f"{wid} formula {i}: anchor end {a['anchor_end']} outside {len(words)} words"
                placements.append((a["anchor_end"], latex))
            formulas.append(entry)

        assert rows is None or len(rows) == len(formulas), \
            f"{wid}: {len(rows)} labels against {len(formulas)} formulas"
        spoken = " ".join(words)
        out.append({
            "rec": w["rec"], "window_id": wid, "split": split[w["rec"]], "domain": DOMAIN,
            "start": w["start"], "end": w["end"], "label": LABEL,
            "slide_ocr_text": ocr_text[wid],
            "formulas": formulas,
            "spoken_text": spoken,
            "enriched_transcript": splice(words, placements) if placements else spoken,
            "n_words": len(words), "n_utterances": len(w["utts"]),
            "n_formulas": len(formulas),
            "n_placed": len(placements),
            "provenance": {
                "ocr_engine": "mathpix + human check (M3AV slide annotation, flag 'mathpix+check')",
                "asr_model": "none; M3AV's human-checked transcript (data/kaldi/<split>/text), "
                             "assigned to slide windows by utterance midpoint",
                "selector": "none; the placements are the author's hand labels, drafted by "
                            "Llama-3.3-70B and corrected row by row",
                "versions": {"source_corpus": f"{SOURCE_CORPUS['name']} "
                                              f"{SOURCE_CORPUS['version']}",
                             "label_file": (source[wid]["file"] if wid in source else None),
                             "label_sha256_12": (source[wid]["sha256_12"] if wid in source
                                                 else None),
                             "release_code": _git_sha()[:12]},
                "seed": 1234,
            },
            "anchor_provenance": ANCHOR_PROVENANCE if rows is not None else None,
        })
    return out


def _speech_only(enriched):
    """The record's text with every formula deleted. `$` appears in no corpus word (asserted)."""
    return " ".join(re.sub(r"\$[^$]*\$", " ", enriched).split())


def validate(recs):
    """Fail the run on any record that breaks a promise the dataset makes.

    The verbatim check is the one that matters: it is the dataset's only claim a consumer cannot
    verify without obtaining M3AV, so it is verified here for all of them.
    """
    fields = {"rec", "window_id", "split", "domain", "start", "end", "label", "slide_ocr_text",
              "formulas", "spoken_text", "enriched_transcript", "n_words", "n_utterances",
              "n_formulas", "n_placed", "provenance", "anchor_provenance"}
    seen = set()
    for r in recs:
        assert set(r) == fields, f"{r['window_id']}: fields {set(r) ^ fields} differ from schema"
        assert r["window_id"] not in seen, f"{r['window_id']} emitted twice"
        seen.add(r["window_id"])
        assert r["split"] in ("dev", "test"), f"{r['window_id']}: split {r['split']!r}"
        assert r["label"] == LABEL and r["domain"] == DOMAIN
        assert r["anchor_provenance"] in (ANCHOR_PROVENANCE, None)
        assert _speech_only(r["enriched_transcript"]) == r["spoken_text"], \
            f"{r['window_id']}: the speech is not verbatim in enriched_transcript"
        n_dollars = r["enriched_transcript"].count("$")
        assert n_dollars == 2 * r["n_placed"], \
            f"{r['window_id']}: {n_dollars} delimiters for {r['n_placed']} placements"
        for f in r["formulas"]:
            assert f["latex"], f"{f['id']}: empty latex"
            if f["discussed"]:
                assert f["insert_index"] == f["anchor_end"] is not None
                assert f["utt"], f"{f['id']}: discussed but in no utterance"
            else:
                assert f["insert_index"] is None
        if r["n_words"] == 0:
            assert r["enriched_transcript"] == "" and r["n_placed"] == 0


def transcript_text(rec, recs):
    """One lecture, every slide window in time order, as plain text for a screen reader.

    Rendered from the records that were just emitted, not from the corpus a second time, so the
    `.txt` and the `.jsonl` cannot disagree about a single word.
    """
    mine = [r for r in recs if r["rec"] == rec]
    n_placed = sum(r["n_placed"] for r in mine)
    head = [f"{rec}", "",
            f"Enriched transcript, {len(mine)} slide windows, {n_placed} formulas placed.",
            "Formulas are written in LaTeX between dollar signs, at the point in the speech where",
            "the lecturer finishes saying them. The speech itself is verbatim.",
            f"Derived from {SOURCE_CORPUS['name']} {SOURCE_CORPUS['version']} "
            f"({SOURCE_CORPUS['licence']}); see LICENSE and README.md.", ""]
    body = []
    for i, r in enumerate(mine, 1):
        body.append(f"--- slide window {i} of {len(mine)}  "
                    f"[{_hhmmss(r['start'])}-{_hhmmss(r['end'])}]  {r['window_id']}")
        body.append("")
        body.append(r["enriched_transcript"] if r["n_words"]
                    else "(no speech in this slide window)")
        body.append("")
    return "\n".join(head + body)


def stats(recs):
    """The dataset-statistics table, computed from the emitted records and nothing else."""
    by_split = collections.defaultdict(lambda: collections.Counter())
    match_types = collections.defaultdict(collections.Counter)
    spans, per_window = [], collections.defaultdict(list)
    spans_by_type = collections.defaultdict(list)
    for r in recs:
        s = by_split[r["split"]]
        s["windows"] += 1
        s["recordings_seen"] = 0
        s["words"] += r["n_words"]
        s["seconds"] += round(r["end"] - r["start"], 2)
        s["formulas"] += r["n_formulas"]
        s["placed"] += r["n_placed"]
        s["windows_with_formulas"] += int(r["n_formulas"] > 0)
        s["windows_unlabelled"] += int(r["anchor_provenance"] is None)
        s["windows_labelled"] += int(r["anchor_provenance"] is not None)
        s["formulas_labelled"] += sum(1 for f in r["formulas"] if f["discussed"] is not None)
        per_window[r["split"]].append(r["n_formulas"])
        for f in r["formulas"]:
            if f["discussed"] is None:
                match_types[r["split"]]["unlabelled"] += 1
                continue
            s["discussed"] += int(f["discussed"])
            # A labelled row can carry a null match_type: the annotator wrote the verdict and
            # left the column blank. Keyed as "unstated" so it is visible rather than merged.
            match_types[r["split"]][f["match_type"] or "unstated"] += 1
            if f["discussed"] and f["anchor_start"] is not None:
                spans.append(f["anchor_end"] - f["anchor_start"])
                spans_by_type[f["match_type"] or "unstated"].append(spans[-1])
    for sp in by_split:
        by_split[sp]["recordings"] = len({r["rec"] for r in recs if r["split"] == sp})
        del by_split[sp]["recordings_seen"]
        counts = sorted(per_window[sp])
        by_split[sp] = dict(by_split[sp])
        by_split[sp]["formulas_per_window"] = {
            "mean": round(sum(counts) / len(counts), 2), "median": counts[len(counts) // 2],
            "max": max(counts)}
        by_split[sp]["match_types"] = dict(sorted(match_types[sp].items()))
    spans.sort()
    return {
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        # The LABELLED subset is reported separately because it is the figure the paper's
        # split table gives, 93 windows and 719 formulas. The window and formula totals are
        # larger only because unlabelled windows are emitted too, so that each lecture's
        # transcript is whole, and a reader comparing the two must not read that as a
        # disagreement.
        "totals": {"recordings": len({r["rec"] for r in recs}), "windows": len(recs),
                   "windows_labelled": sum(1 for r in recs
                                           if r["anchor_provenance"] is not None),
                   "formulas_labelled": sum(1 for r in recs for f in r["formulas"]
                                            if f["discussed"] is not None),
                   "words": sum(r["n_words"] for r in recs),
                   "hours": round(sum(r["end"] - r["start"] for r in recs) / 3600, 2),
                   "formulas": sum(r["n_formulas"] for r in recs),
                   "discussed": sum(1 for r in recs for f in r["formulas"] if f["discussed"]),
                   "placed": sum(r["n_placed"] for r in recs)},
        "by_split": dict(sorted(by_split.items())),
        # Only the rows carrying BOTH endpoints, which is a minority: the annotator marks where a
        # mention ends and leaves the start blank where it is not in doubt. The 15-word cap in the
        # drafting prompt bounded the DRAFT's quote, not a corrected span, which is why the maximum
        # here is far above 15. Dev and test were drafted under the same cap so they may be pooled
        # with each other, and never with train, whose prompt allowed 120
        # (`specs/dataset-schema.md`, last note of the anchor_provenance section).
        "mention_span_words": ({"n": len(spans), "mean": round(sum(spans) / len(spans), 2),
                                "median": spans[len(spans) // 2], "min": spans[0],
                                "max": spans[-1],
                                "tier": "dev+test, drafted under a 15-word quote cap; a "
                                        "hand-corrected span is not capped",
                                "note": "rows with both endpoints only; anchor_start is often "
                                        "null where anchor_end is not. The pooled mean is pulled "
                                        "by the 12 _disjoint rows, whose span brackets a mention "
                                        "split across the speech and so spans everything between "
                                        "the halves; the two contiguous types have a median of 9 "
                                        "to 10 words. Read the breakdown, not the pooled mean.",
                                "by_match_type": {
                                    k: {"n": len(v), "median": sorted(v)[len(v) // 2],
                                        "mean": round(sum(v) / len(v), 2), "max": max(v)}
                                    for k, v in sorted(spans_by_type.items())}}
                               if spans else None),
    }


def manifest(recs, source):
    """What is here, what is not, and what is still open about shipping it."""
    per_rec = {}
    for r in recs:
        d = per_rec.setdefault(r["rec"], {"split": r["split"], "domain": r["domain"],
                                          "windows": 0, "formulas": 0, "placed": 0,
                                          "words": 0, "seconds": 0.0, "labelled_windows": 0})
        d["windows"] += 1
        d["formulas"] += r["n_formulas"]
        d["placed"] += r["n_placed"]
        d["words"] += r["n_words"]
        d["seconds"] = round(d["seconds"] + (r["end"] - r["start"]), 2)
        d["labelled_windows"] += int(r["anchor_provenance"] is not None)
    return {
        "name": "LecTeX enriched-transcript dataset",
        "version": "1.0-dev",
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "source_corpus": SOURCE_CORPUS,
        "licence": "CC-BY-NC-SA-4.0, inherited from M3AV; see LICENSE",
        "scope": (
            "The M3AV MLS evaluation splits only: 10 of M3AV's 51 MLS recordings, 93 hand-labelled "
            "slide windows out of the corpus's 378 with formulas. The remaining 41 recordings are "
            "the train split and are NOT here: their anchors need Phase 28, which is parked while "
            "they are annotated by hand. Absence of train is a statement about this release, not "
            "about the corpus."),
        "record_coverage": (
            "Every slide window of the 10 recordings is emitted, including windows with no formula "
            "and one window with no speech, so each transcripts/<REC>.txt is a whole lecture."),
        "anchor_provenance": {
            ANCHOR_PROVENANCE: "all labelled windows: an LLM drafted each verdict and span and the "
                               "annotator corrected every row by hand",
            "null": "windows never labelled, because they hold no formula or no speech"},
        "label_files": sorted({(s["file"], s["sha256_12"], s["run_tag"], s["split"])
                               for s in source.values()}),
        "code": {"repository_commit": _git_sha(), "entry_point": "python -m pipeline.release"},
        "media_redistributed": "none: no frames, no audio, no slide images",
        "open_issues": [
            "slide_ocr_text ships M3AV's slide text verbatim, which is a separate question from "
            "the transcript and was NOT covered by the 2026-10-11 decision to ship fused "
            "transcripts: that decision reasoned about speech only. The repository's own "
            ".gitignore treats M3AV slide text as media-derived text, and slide text reproduces "
            "the lecturer's written mathematics at least as directly as a transcript reproduces "
            "their words. The licence reasoning is identical and the schema's record table "
            "commits to the field, so it is shipped; dropping it is a two-line change if the "
            "decision is narrowed.",
            "Upstream copyright: M3AV ships no media and licenses its annotations CC-BY-NC-SA-4.0, "
            "but a verbatim transcript reproduces the lecturer's words, whose copyright sits with "
            "the University of Oxford rather than with M3AV. Whether the Oxford Mathematics "
            "YouTube channel carries a CC-BY marking is unresolved.",
            "The train split has no anchors yet (Phase 28), so the dataset covers dev and test "
            "only and no figure computed on it describes train.",
            "Slide windows come from M3AV's own slide segmentation, which merges consecutive "
            "screen states: a formula can be discussed in a window other than the one it is "
            "attached to, which caps recall for any labelling mechanism.",
            "The labels are not uniformly complete. match_type is null on 122 of the 177 "
            "discussed test rows, 69%, so 'how fully it was spoken' is unavailable for most of "
            "test; and anchor_start is null on 123 of the 420 placed rows, 29%, which carry a "
            "mention end and no start. Every placement is unaffected, since a position needs only "
            "the end, but a span-level or fullness-level analysis must state which rows it used.",
        ],
        "recordings": dict(sorted(per_rec.items())),
    }


README = """# LecTeX enriched-transcript dataset

Mathematics lecture speech with the slide's formulas written into it, in LaTeX, at the point in the
speech where the lecturer finishes saying each one.

    y prime of x is equal to f of x y of x $y'(x)=f(x,y(x))$ subject to an initial condition

The audience is readers who cannot see the board: a screen reader reaches the formula in the
sentence that discusses it, instead of a slide image it cannot describe and a transcript that says
"this expression here".

## What is in it

{counts}

One record per slide window in `data/<split>/<REC>.jsonl`, and the whole lecture as plain text in
`transcripts/<REC>.txt`. `schema.md` documents every field; `stats.json` holds the counts above and
`manifest.json` the per-recording breakdown, the provenance and the open issues.

## Where every part comes from

Three human-checked inputs and no model output:

- **the formulas** are M3AV's slide annotations, Mathpix drafts that M3AV's annotators corrected
  (their `mathpix+check` flag);
- **the speech** is M3AV's checked transcript, assigned to slide windows by utterance midpoint;
- **the positions** are hand labels: Llama-3.3-70B drafted a verdict and a mention span for every
  formula and the annotator corrected every row.

So this is an answer key, not a system's output. The LecTeX framework that produced it is in the
same repository and shares one line of code with this release, the splice, so that a formula lands
in the same place for both.

## The guarantee

**The speech is verbatim.** Delete every `$...$` from `enriched_transcript` and what is left is
`spoken_text`, word for word. The generator asserts it for every record and refuses to write the
dataset if one record breaks it. Nothing is paraphrased, reordered, cleaned up or dropped.

## Loading it

    import json, glob
    rows = [json.loads(l) for p in glob.glob("data/*/*.jsonl") for l in open(p)]

## What is not in it

- **No media.** No video, no audio, no frames, no slide images. M3AV itself ships none, only
  annotations and YouTube links, and the licence terms are followed here.
- **No train split.** The hand labels cover M3AV's MLS dev and test splits. The 41 train
  recordings are being annotated; see `manifest.json`, `open_issues`.
- **No framework output.** The enriched transcripts a pipeline produced are a separate thing and
  are not shipped here.

## Licence and attribution

`LICENSE` is CC-BY-NC-SA-4.0, inherited from M3AV, whose terms permit distributing adapted
material under the same licence, non-commercially, with attribution. A fused transcript is adapted
material.

> Chen et al. M3AV: A Multimodal, Multigenre, and Multipurpose Audio-Visual Academic Lecture
> Dataset. ACL 2024. arXiv:2403.14168.

The MLS subset is the University of Oxford's Mathematics lecture channel. A verbatim transcript
reproduces a lecturer's words and that copyright is the university's, not M3AV's; see
`DATASHEET.md` for what that means for a user of this dataset.
"""

SCHEMA = """# Schema

`data/<split>/<REC>.jsonl`, one JSON object per line, one line per slide window.

| Field | Type | Meaning |
|---|---|---|
| `rec` | str | M3AV recording id |
| `window_id` | str | slide-window id, `<REC>-<end in ms>`, stable across every stage |
| `split` | str | `dev` or `test`, M3AV's own split |
| `domain` | str | `MLS`, M3AV's mathematics genre |
| `start`, `end` | float | the slide window in seconds from the start of the lecture |
| `label` | str | `gold`: every input to this row is human-verified |
| `slide_ocr_text` | str | the slide's text, Mathpix drafted and M3AV corrected |
| `formulas` | list | one entry per formula on the slide; see below |
| `spoken_text` | str | the window's speech, verbatim |
| `enriched_transcript` | str | `spoken_text` with `$LaTeX$` spliced in at each discussed mention |
| `n_words` | int | words in `spoken_text` |
| `n_utterances` | int | M3AV utterances assigned to this window |
| `n_formulas`, `n_placed` | int | formulas on the slide, and of those how many were placed |
| `provenance` | obj | `{ocr_engine, asr_model, selector, versions, seed}` |
| `anchor_provenance` | str or null | how the verdicts and spans were made; `null` if never labelled |

## `formulas[]`

| Field | Type | Meaning |
|---|---|---|
| `id` | str | `<window_id>-f<NN>`; `NN` indexes the window's formula list |
| `latex` | str | the formula as M3AV's annotation has it |
| `source_engine` | str | `m3av_slide_ocr_mathpix_human_checked` |
| `discussed` | bool or null | does the speaker say this formula in this window; `null` = never labelled |
| `match_type` | str or null | how fully the formula was spoken: `fully_spoken`, `partially_spoken`, either of those with `_disjoint` when the mention is split across the speech, `named_reference` when the speaker names it instead of reading it, `none` when not discussed, and **null** where the annotator wrote the verdict and left this column blank (122 rows, all of them discussed) |
| `anchor_start`, `anchor_end` | int or null | the mention's word span in `spoken_text`, **`anchor_end` exclusive** |
| `insert_index` | int or null | where the formula is spliced: `anchor_end`, so it follows word `anchor_end - 1` |
| `utt` | str or null | the M3AV utterance id containing the end of the mention |

A null `match_type` on a `discussed: true` row means unstated, not `none`: the verdict and the
position are there and only the fullness is missing.

`anchor_start` is often null where `anchor_end` is not. That is normal rather than unfinished: the
annotator marked where a mention ends and left the start blank where the start was not in doubt.
Code that needs a span must skip those rows; code that needs a position uses `insert_index`.

## Null cases, all of them

- `anchor_provenance: null` and every `discussed: null`: the window was never labelled, because it
  has no formula, or (one window, `MLS-2A8E1-0819450`) because it has formulas and no speech at
  all, so no mention of one can exist. `null` is not `false`: a `false` verdict is a human saying
  the speaker does not discuss the formula.
- `discussed: false`: labelled, and the speaker does not say it. `match_type` is then `none` and
  the anchors are null.
- `n_words: 0`: no speech in the window, so `spoken_text` and `enriched_transcript` are empty.

## Invariants the generator asserts

- deleting every `$...$` from `enriched_transcript` leaves exactly `spoken_text`;
- `enriched_transcript` holds exactly `2 * n_placed` dollar signs;
- `discussed` implies an `anchor_end`, and `0 <= anchor_end <= n_words`;
- `window_id` is unique, and the label list length equals the formula list length.
"""

DATASHEET = """# Datasheet

Following Gebru et al., *Datasheets for Datasets*.

## Motivation

Blind and low-vision readers cannot use a lecture recording's slides, and a transcript alone drops
the mathematics: the speech says "this expression here" and points at a board. This dataset is the
answer key for putting the formula back into the sentence that discusses it, so that a screen
reader meets it in context. It was built for the LecTeX paper and for anyone measuring where a
formula belongs in speech.

## Composition

{counts}

Each instance is one slide window of one lecture: the slide's text, the slide's formulas, the
speech during that window, and the speech with the formulas spliced in. The formulas are M3AV's
corrected slide annotations; the speech is M3AV's corrected transcript; the positions are hand
labels.

The lectures are Oxford Mathematics undergraduate lectures in English, M3AV's MLS genre. This is a
narrow slice by design and nothing here should be read as representative of lectures generally, of
other disciplines, of other languages, or of handwritten-board teaching in other traditions.

## Collection

No new recording took place. M3AV's released annotations were read, the formulas were taken from
the slide text's `$...$` spans and deduplicated within a window, and the speech was assigned to
slide windows by utterance midpoint. One annotator then labelled, for every formula, whether the
speaker discusses it, how fully, and which words are the mention. A 70B model drafted those three
answers and the annotator corrected every row; the corrections are the data.

## Preprocessing

The only transformation of the speech is splicing: `$LaTeX$` is inserted at a word boundary. The
speech is otherwise untouched, and the generator refuses to write a record where it is not.
Formulas are deduplicated per window on a whitespace-free key, and spans under three non-space
characters without a backslash are dropped as OCR noise rather than formulas.

## Uses

Suited to: training or evaluating formula placement in speech; building accessible transcripts;
studying how lecturers verbalise mathematics.

**Not suited to** two things in particular. It is not a measure of any automatic pipeline's output,
because every row is human on every axis; and it is not a sample of lecture mathematics at large,
because it is one university's mathematics channel.

Two cautions for anyone computing a number on it. The mention spans were drafted under a 15-word
cap, so span widths are not comparable with labels drafted under a different cap. And M3AV's slide
segmentation merges consecutive screen states, so a formula is sometimes discussed in a window
other than the one it is attached to; that caps achievable recall and is a property of the window
boundaries, not of a system.

## Distribution and licence

CC-BY-NC-SA-4.0, inherited from M3AV. No M3AV media is redistributed: no video, no audio, no
frames, no slide images. Reconstructing a record from the corpus requires M3AV and the code in
this repository.

## Limitations and risks

- **Upstream copyright.** M3AV licenses its annotations but ships no media, and a verbatim
  transcript reproduces the lecturer's words, whose copyright sits with the University of Oxford.
  Whether the source channel carries a CC-BY marking is unresolved, and a user redistributing this
  dataset inherits that question.
- **One annotator.** No second labeller, so no inter-annotator agreement figure exists for these
  verdicts and spans.
- **The labels are not uniformly complete.** Every discussed formula has a position, so every
  placement is sound. But `match_type` is null on 122 of the 177 discussed test rows, and
  `anchor_start` is null on 123 of the 420 placed rows, which carry an end and no start. A
  span-level or fullness-level analysis has to say which rows it used; `stats.json` does.
- **The slide text is M3AV's, shipped verbatim.** `slide_ocr_text` reproduces the lecturer's
  written mathematics, which raises the same upstream question as the transcript and is listed
  separately in `manifest.json` under `open_issues` because it is a separate decision.
- **Dev and test only.** The train split's anchors are not finished, so this release covers 10
  recordings.
- **Formula-level, not symbol-level.** A formula is placed at one position; a long derivation
  discussed clause by clause is still one insertion.
"""


def docs(out, recs, st):
    """Phase 27: the release docs, with their counts filled in from the data they describe."""
    t = st["totals"]
    counts = (f"- {t['recordings']} recordings, {t['hours']} hours of slide time, "
              f"{t['windows']} slide windows, {t['words']:,} words of speech\n"
              f"- **{t['windows_labelled']} of those windows are labelled**, holding "
              f"{t['formulas_labelled']} formulas, of which {t['discussed']} are marked as "
              f"discussed by the speaker and {t['placed']} are placed in the transcript\n"
              f"- the other {t['windows'] - t['windows_labelled']} windows are emitted "
              f"unlabelled, so that each lecture's transcript is whole rather than full of "
              f"holes\n"
              + "\n".join(
                  f"- **{sp}**: {d['recordings']} recordings, {d['windows_labelled']} labelled "
                  f"windows of {d['windows']}, {d['formulas_labelled']} labelled formulas, "
                  f"{d['placed']} placed"
                  for sp, d in st["by_split"].items()))
    with open(os.path.join(out, "README.md"), "w") as f:
        f.write(README.format(counts=counts))
    with open(os.path.join(out, "schema.md"), "w") as f:
        f.write(SCHEMA)
    with open(os.path.join(out, "DATASHEET.md"), "w") as f:
        f.write(DATASHEET.format(counts=counts))
    assert os.path.exists(M3AV_LICENSE), \
        f"{M3AV_LICENSE} missing; the release must ship the licence it inherits"
    shutil.copyfile(M3AV_LICENSE, os.path.join(out, "LICENSE"))


def write(out, recs, st, man):
    for sub in ("data", "transcripts"):
        os.makedirs(os.path.join(out, sub), exist_ok=True)
    by_rec = collections.defaultdict(list)
    for r in recs:
        by_rec[r["rec"]].append(r)
    for rec, rows in sorted(by_rec.items()):
        d = os.path.join(out, "data", rows[0]["split"])
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, f"{rec}.jsonl"), "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        with open(os.path.join(out, "transcripts", f"{rec}.txt"), "w") as f:
            f.write(transcript_text(rec, recs))
    for name, payload in (("manifest.json", man), ("stats.json", st)):
        with open(os.path.join(out, name), "w") as f:
            json.dump(payload, f, indent=1, ensure_ascii=False)
    docs(out, recs, st)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=OUT_DIR,
                    help=f"release tree to write (default {OUT_DIR}, which is gitignored)")
    ap.add_argument("--dry-run", action="store_true",
                    help="build and validate the records, write nothing")
    args = ap.parse_args(argv)

    wmap, gold, ocr_text, split = corpus()
    hand, source = labels()
    recs = records(wmap, gold, ocr_text, split, hand, source)
    validate(recs)
    st, man = stats(recs), manifest(recs, source)
    t = st["totals"]
    print(f"{t['recordings']} recordings, {t['windows']} windows, {t['words']:,} words, "
          f"{t['formulas']} formulas, {t['discussed']} discussed, {t['placed']} placed")
    for sp, d in st["by_split"].items():
        print(f"  {sp:4s} {d['recordings']:2d} recordings  {d['windows']:3d} windows  "
              f"{d['formulas']:3d} formulas  {d['placed']:3d} placed  "
              f"{d['windows_unlabelled']:2d} unlabelled windows")
    if args.dry_run:
        print("dry run: nothing written")
        return 0
    os.makedirs(args.out, exist_ok=True)
    write(args.out, recs, st, man)
    print(f"wrote {args.out}: data/<split>/<REC>.jsonl, transcripts/<REC>.txt, manifest.json, "
          f"stats.json, README.md, schema.md, DATASHEET.md, LICENSE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
