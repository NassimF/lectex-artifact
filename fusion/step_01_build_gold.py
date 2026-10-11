"""Step 01 — Build the gold formula set from M3AV slide-OCR annotations.

Input : data/raw/dataset_v1.0_noaudio/<GENRE>-*/ocr/seg_speech_ocr.json
        (one entry per slide window: [start,end) seconds, ocr_text with
        human-checked inline LaTeX in $...$ spans, flag "mathpix+check")
Output: results/fusion/step_01_gold/gold_windows.json  (all windows, with
        raw/deduped/filtered formula lists — the answer key for scoring)
        results/fusion/step_01_gold/stats.json          (extraction statistics)

Deterministic, idempotent, CPU-only. Fails loudly if the corpus does not match
the structural expectations pinned in config.yaml.
"""

import json
import re
from collections import Counter

from fusion_lib import atomic_write_json, load_config, repo_path, setup_logging, step_dir

SPAN_RE = re.compile(r"\$([^$]*)\$")
REQUIRED_KEYS = {"name", "check", "ocr_text", "speech_text", "start", "end"}


def normalize_span(span: str) -> str:
    """Whitespace-collapsed span text; the identity used for within-window dedup."""
    return " ".join(span.split())


def extract_spans(ocr_text: str) -> tuple[list[str], bool]:
    """Return ($...$ span texts, balanced?) for one window's ocr_text.

    `\\$` is an escaped literal dollar (OCR renders "§" as `\\$`), never a math
    delimiter, so it is neutralized first. If the remaining `$` count is even,
    spans are paired across the whole text (display formulas legitimately span
    newlines). Otherwise one stray OCR `$` would shift every later pairing, so
    we degrade to per-line pairing: only the stray's own line is affected, and
    the window is flagged unbalanced for the record.
    """
    text = ocr_text.replace("\\$", " ")
    if text.count("$") % 2 == 0:
        return SPAN_RE.findall(text), True
    spans = []
    for line in text.split("\n"):
        spans.extend(SPAN_RE.findall(line))
    return spans, False


def dedup_key(span: str, variants: list) -> str:
    """The identity two spans must share to count as one formula.

    Whitespace is always removed. With `gold.normalize_dedup`, notation variants
    are folded too, so a formula transcribed two ways counts once. The case that
    forced this: a handwritten slide writes the same symbol twice and Mathpix
    returned `\\geqslant` for one and `\\geq` for the other, which the exact key
    cannot see are the same. `fusion/config.yaml` already listed that exact pair
    under CDM `glyph_variants`.

    Only the KEY is normalised. The formula kept is the original span, untouched,
    so nothing downstream ever sees a rewritten LaTeX string.
    """
    s = span
    for a, b in variants:
        # (?![a-zA-Z]) so \ge does not eat \geq, and \left does not eat \lefteqn
        s = re.sub(re.escape(a) + r"(?![a-zA-Z])", b.replace("\\", "\\\\"), s)
    s = re.sub(r"\\text\s*\{[^}]*\}", "", s)   # trailing "\text{.}" and friends
    s = re.sub(r"\{(\w)\}", r"\1", s)          # {n} -> n
    return re.sub(r"[\s.,!;:]", "", s)


def keep_span(norm: str, min_nonspace_chars: int) -> bool:
    nonspace = len(norm.replace(" ", ""))
    return nonspace >= min_nonspace_chars or "\\" in norm


def extract_window(entry: dict, min_nonspace_chars: int, variants: list = ()) -> dict:
    """Raw $...$ spans -> deduped -> filtered gold list, with per-stage counts."""
    spans, balanced = extract_spans(entry["ocr_text"])
    raw = [normalize_span(s) for s in spans]
    raw = [s for s in raw if s]  # empty spans (e.g. "$$", "$ $") carry nothing
    # Dedup identity is at minimum WHITESPACE-FREE: LaTeX ignores spaces, so
    # "b_{ij}" and "b_{i j}" are the same formula (CDM renders them identically,
    # F1=1.0); keeping both would make one unrecoverable and the other a
    # "duplicate". With gold.normalize_dedup it also folds notation variants.
    # First occurrence in sorted order wins, so the choice is deterministic.
    by_key = {}
    for s in sorted(raw):
        by_key.setdefault(dedup_key(s, variants), s)
    deduped = sorted(by_key.values())
    gold = [s for s in deduped if keep_span(s, min_nonspace_chars)]
    return {
        "balanced_dollars": balanced,
        "raw_spans": raw,
        "n_raw": len(raw),
        "n_deduped": len(deduped),
        "dropped_short": sorted(set(deduped) - set(gold)),
        "gold_formulas": gold,
        "n_gold": len(gold),
    }


def main() -> None:
    cfg = load_config()
    log = setup_logging(cfg, "step_01_build_gold")
    out_dir = step_dir(cfg, "step_01_gold")
    gcfg = cfg["gold"]
    exp = gcfg["expected"]
    min_chars = gcfg["min_nonspace_chars"]
    # empty tuple when normalize_dedup is false: dedup_key then only strips space
    variants = gcfg['dedup_variants'] if gcfg.get('normalize_dedup') else ()
    log.info("params: genre=%s min_nonspace_chars=%d expected=%s",
             cfg["data"]["genre"], min_chars, exp)

    root = repo_path(cfg["data"]["noaudio_root"])
    rec_dirs = sorted(d for d in root.iterdir()
                      if d.is_dir() and d.name.startswith(cfg["data"]["genre"] + "-"))
    assert len(rec_dirs) == exp["recordings"], (
        f"expected {exp['recordings']} {cfg['data']['genre']} recordings, "
        f"found {len(rec_dirs)} under {root}")

    windows = []
    for rec_dir in rec_dirs:
        seg_path = rec_dir / "ocr" / "seg_speech_ocr.json"
        assert seg_path.exists(), f"missing {seg_path}"
        with open(seg_path) as f:
            entries = json.load(f)
        assert isinstance(entries, list) and entries, f"empty/invalid {seg_path}"

        prev_gold: set = set()
        for entry in sorted(entries, key=lambda e: e["start"]):
            missing = REQUIRED_KEYS - set(entry)
            assert not missing, f"{seg_path}: entry missing keys {missing}"
            assert entry["check"] == exp["check_flag"], (
                f"{seg_path}: unexpected check flag {entry['check']!r} "
                f"(gold quality assumption relies on {exp['check_flag']!r})")
            assert entry["end"] > entry["start"], f"{seg_path}: bad window times"

            ext = extract_window(entry, min_chars, variants)
            cur_gold = set(ext["gold_formulas"])
            windows.append({
                "rec": rec_dir.name,
                "window_id": entry["name"].removesuffix(".jpg"),
                "start": entry["start"],
                "end": entry["end"],
                "has_latex": ext["n_gold"] > 0,
                # formulas also shown on the immediately previous slide
                # (incremental-slide builds); counted once per window, but the
                # overlap is reported so the inflation is visible.
                "n_repeat_prev_window": len(cur_gold & prev_gold),
                **ext,
            })
            prev_gold = cur_gold

    ids = [w["window_id"] for w in windows]
    assert len(ids) == len(set(ids)), "window_id collision — cannot key results"
    assert len(windows) == exp["windows"], (
        f"expected {exp['windows']} slide windows, found {len(windows)}")

    n_latex = sum(w["has_latex"] for w in windows)
    gold_counts = [w["n_gold"] for w in windows if w["has_latex"]]
    stats = {
        "recordings": len(rec_dirs),
        "windows_total": len(windows),
        "windows_with_gold": n_latex,
        "spans_raw": sum(w["n_raw"] for w in windows),
        "spans_after_dedup": sum(w["n_deduped"] for w in windows),
        "spans_gold": sum(gold_counts),
        "spans_dropped_short": sum(len(w["dropped_short"]) for w in windows),
        "gold_per_window": {
            "mean": round(sum(gold_counts) / len(gold_counts), 2),
            "median": sorted(gold_counts)[len(gold_counts) // 2],
            "max": max(gold_counts),
        },
        "repeat_prev_window_total": sum(w["n_repeat_prev_window"] for w in windows),
        "unbalanced_windows": sorted(
            w["window_id"] for w in windows if not w["balanced_dollars"]),
        "windows_with_gold_per_rec": dict(sorted(Counter(
            w["rec"] for w in windows if w["has_latex"]).items())),
        "params": {"min_nonspace_chars": min_chars},
    }

    atomic_write_json(windows, out_dir / "gold_windows.json")
    atomic_write_json(stats, out_dir / "stats.json")
    for key, val in stats.items():
        if key != "windows_with_gold_per_rec":
            log.info("%s: %s", key, val)
    log.info("most-dropped short spans: %s", Counter(
        s for w in windows for s in w["dropped_short"]).most_common(10))
    log.info("wrote %s and %s", out_dir / "gold_windows.json", out_dir / "stats.json")


if __name__ == "__main__":
    main()
