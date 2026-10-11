"""Utterance <-> slide-window assignment and per-window spoken references.

Shared by step_03 (anchors), step_04 (WER plumbing) and the scoring step.
Assignment rule: an utterance belongs to the slide window that contains its
temporal midpoint (windows never overlap within a recording; utterances that
straddle a slide change or precede the first slide are assigned by midpoint or
left unassigned, both counted).
"""

import json

from fusion_lib import repo_path

SPLITS = ("train", "dev", "test")


def load_utterances(cfg: dict) -> list[dict]:
    """All kaldi utterances of the configured genre, with spoken-form text."""
    genre = cfg["data"]["genre"] + "-"
    utts = []
    for split in SPLITS:
        seg_path = repo_path(f"data/kaldi/{split}/segments")
        text_path = repo_path(f"data/kaldi/{split}/text")
        with open(text_path) as f:
            texts = dict(line.strip().split(" ", 1) if " " in line.strip()
                         else (line.strip(), "") for line in f)
        n_split = 0
        with open(seg_path) as f:
            for line in f:
                utt_id, rec, start, end = line.split()
                if not rec.startswith(genre):
                    continue
                assert utt_id in texts, f"{utt_id} in segments but not in text"
                utts.append({"utt": utt_id, "rec": rec, "split": split,
                             "start": float(start), "end": float(end),
                             "words": texts[utt_id].split()})
                n_split += 1
        expected = cfg["windows"]["expected_utts"][split]
        assert n_split == expected, (
            f"{split}: expected {expected} {genre}* utterances, got {n_split}")
    return sorted(utts, key=lambda u: (u["rec"], u["start"]))


def build_window_map(cfg: dict) -> dict:
    """Return {window_id: {rec, start, end, utts, ref_words, utt_word_offsets},
    "_unassigned": [...]} using step_01's window definitions."""
    gold_path = repo_path("results/fusion/step_01_gold/gold_windows.json")
    assert gold_path.exists(), "run step_01 first (gold_windows.json missing)"
    with open(gold_path) as f:
        windows = json.load(f)

    by_rec: dict = {}
    for w in windows:
        by_rec.setdefault(w["rec"], []).append(w)
    for rec_windows in by_rec.values():
        rec_windows.sort(key=lambda w: w["start"])
        for a, b in zip(rec_windows, rec_windows[1:]):  # midpoint rule needs this
            assert a["end"] <= b["start"] + 1e-6, f"overlapping windows in {a['rec']}"

    wmap = {w["window_id"]: {"rec": w["rec"], "start": w["start"], "end": w["end"],
                             "utts": [], "ref_words": [], "utt_word_offsets": []}
            for w in windows}
    unassigned = []
    for u in load_utterances(cfg):
        mid = (u["start"] + u["end"]) / 2
        home = next((w for w in by_rec.get(u["rec"], [])
                     if w["start"] <= mid < w["end"]), None)
        if home is None:
            unassigned.append(u["utt"])
            continue
        entry = wmap[home["window_id"]]
        entry["utt_word_offsets"].append({"utt": u["utt"], "split": u["split"],
                                          "start": u["start"], "end": u["end"],
                                          "word_offset": len(entry["ref_words"])})
        entry["utts"].append(u["utt"])
        entry["ref_words"].extend(u["words"])

    wmap["_unassigned"] = unassigned
    return wmap
