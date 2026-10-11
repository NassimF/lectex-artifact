#!/usr/bin/env python3
"""Build the two-panel corpus statistics figure for the paper.

Panel (a): per-source share of slides against share of annotated formulas, over the 212
development and test lectures. The point is the mismatch: one source holds almost all the
mathematics while being a small fraction of the slides, which is why formula metrics are
computed on that source alone.

Panel (b): formulas per slide window across the annotation pool, which is the unit the
task actually operates on.

Formula counts come from the project's OWN extraction rule (fusion/step_01_build_gold.py
with fusion/config.yaml), not a fresh regex, so the figure and the pipeline cannot drift
apart. Blocks are joined with a single space, which is the convention that reproduces the
887-formula total.

Usage: python3 tools/make_corpus_stats_figure.py
Writes: overleaf/assets/figures/corpus-stats.pdf
"""
import collections
import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "fusion"))
from step_01_build_gold import extract_window  # noqa: E402

CORPUS = ROOT / "data/raw/dataset_v1.0_noaudio"
POOLS = [
    "fusion/step_03_llm_ground_truth_anchors/handcheck/sample_dev_rest.json",
    "fusion/step_03_llm_ground_truth_anchors/handcheck/sample_handcheck.json",
    "fusion/step_03c_train_anchors/handcheck/pool_train.json",
]
OUT = ROOT / "overleaf/assets/figures/corpus-stats.pdf"


def panel_a_data():
    cfg = yaml.safe_load(open(ROOT / "fusion/config.yaml"))["gold"]
    variants = cfg["dedup_variants"] if cfg.get("normalize_dedup") else ()
    minc = cfg["min_nonspace_chars"]
    recs = set()
    for split in ("dev", "test"):
        for line in open(ROOT / f"data/kaldi/{split}/{split}_ocr.txt"):
            recs.add(line.split()[0])
    slides, formulas = collections.Counter(), collections.Counter()
    for rec in sorted(recs):
        src = rec.split("-")[0]
        for entry in json.load(open(CORPUS / rec / "ocr" / "ocr_result.json")):
            slides[src] += 1
            text = " ".join(b.get("transcription", "") for b in entry.get("ocr_data", []))
            formulas[src] += extract_window({"ocr_text": text}, minc, variants)["n_gold"]
    return slides, formulas


def panel_b_data():
    sizes = []
    for rel in POOLS:
        data = json.load(open(ROOT / rel))
        windows = data["windows"] if isinstance(data, dict) and "windows" in data else data
        if isinstance(windows, dict):
            windows = list(windows.values())
        sizes += [len(w["formulas"]) for w in windows
                  if isinstance(w, dict) and "formulas" in w]
    return sizes


def main():
    slides, formulas = panel_a_data()
    sizes = panel_b_data()
    total_s, total_f = sum(slides.values()), sum(formulas.values())
    order = sorted(formulas, key=lambda k: -formulas[k])
    print(f"panel a: {total_s} slides, {total_f} formulas")
    for src in order:
        print(f"  {src:4} {100*slides[src]/total_s:5.1f}% of slides"
              f"  {100*formulas[src]/total_f:5.1f}% of formulas")
    print(f"panel b: {len(sizes)} windows, {sum(sizes)} formulas, max {max(sizes)}")

    # Okabe-Ito blue and orange. This is the standard colour-blind-safe pair and the one
    # ACL figures most often use. It also survives a black-and-white print, because the
    # blue is much darker than the orange, which the ACL guidance asks for.
    BLUE, ORANGE = "#0072B2", "#E69F00"
    plt.rcParams.update({"font.size": 7, "font.family": "serif",
                         "axes.spines.top": False, "axes.spines.right": False})
    # 2026-10-10: height 3.3 -> 3.7 and an explicit h_pad. At pad=0.3 alone, panel (a)'s
    # x-label sat against panel (b)'s title with no daylight between the two panels.
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.1, 3.7),
                                   gridspec_kw={"height_ratios": [1.15, 1]})

    y = range(len(order))
    h = 0.38
    ax1.barh([i + h / 2 for i in y], [100 * slides[s] / total_s for s in order],
             height=h, color=ORANGE, edgecolor="0.25", linewidth=0.4, label="slides")
    ax1.barh([i - h / 2 for i in y], [100 * formulas[s] / total_f for s in order],
             height=h, color=BLUE, edgecolor="0.15", linewidth=0.4, label="formulas")
    ax1.set_yticks(list(y))
    ax1.set_yticklabels(order)
    ax1.invert_yaxis()
    # No LaTeX rendering here, so a backslash before % would print literally.
    ax1.set_xlabel("share of the development and test split (%)")
    ax1.legend(frameon=False, loc="lower right", handlelength=1.2)
    ax1.set_title("(a) slides versus mathematics, by source", loc="left", fontsize=7)
    for i, s in enumerate(order):
        ax1.text(100 * formulas[s] / total_f + 1.5, i - h / 2,
                 f"{100*formulas[s]/total_f:.0f}", va="center", fontsize=6)

    hist = collections.Counter(sizes)
    xs = sorted(hist)
    ax2.bar(xs, [hist[x] for x in xs], color=BLUE, edgecolor="0.15", linewidth=0.4)
    ax2.set_xlabel("formulas on a slide window")
    ax2.set_ylabel("windows")
    ax2.set_xticks(range(0, max(xs) + 1, 4))  # counts are integers, not 2.5
    ax2.set_title(f"(b) {len(sizes)} annotated windows", loc="left", fontsize=7)

    fig.tight_layout(pad=0.3, h_pad=2.2)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
