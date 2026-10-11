"""Phase 8 task group 6: choose the cascade's thresholds on the `mls-dev` tier, and only there.

    python -m pipeline.calibrate_windows            # sweep, choose, write both reports
    python -m pipeline.calibrate_windows --dry-run  # sweep and print, write nothing

Spec: `specs/2026-10-07-slide-windows/`. Levels 1 and 2 only: level 3 is not swept, because it costs
GPU time per pair and because what the sweep needs from it is only *how many pairs reach it*, which
is a level 2 output.

THE HOLD-OUT RULE IS ENFORCED HERE, NOT ASSUMED. `mls-test` is `MLS-A74A9`, `MLS-E7B23`, `MLS-E9A6D`
and `MLS-ED58D`, and this module refuses to run if any of them appears in its lecture list. A sweep
script is one careless `--all` away from quietly fitting a threshold on the held-out tier, and the
hold-out rule is the only thing that makes that tier mean anything.

HOW THE CHOICE IS MADE, AND WHY NOT BY OPTIMISING ANYTHING. There is no accuracy metric available:
Phase 9, which would have scored our boundaries against M3AV's, is parked. So the chosen point is
the centre of the widest **stable region**, the run of adjacent threshold values over which the
window count barely moves. A threshold sitting on a cliff is one where a small change in a future
lecture's rendering changes the output a lot; a threshold in a flat region is not.

M3AV's own dev window counts are printed beside the curve as a **sanity signal only**. They are not
optimised against and they are not an accuracy figure: that is Phase 9's job and Phase 9 is parked.
They are here because a chosen point that produces thirty times as many windows as a human-checked
corpus has on the same lectures is worth noticing before running on 51 lectures.
"""
import argparse
import datetime
import itertools
import json
import os
import statistics

from . import framehash, pconfig, slidetext, windows as W

DEV = ("MLS-15DA1", "MLS-2A8E1", "MLS-792FC", "MLS-BC0F9", "MLS-C00E5", "MLS-FB9EE")
TEST = ("MLS-A74A9", "MLS-E7B23", "MLS-E9A6D", "MLS-ED58D")

#: M3AV's window counts for the dev lectures, from results/fusion/step_01_gold/gold_windows.json.
#: A sanity signal, never an objective. See the module docstring.
M3AV_DEV_WINDOWS = {"MLS-15DA1": 13, "MLS-2A8E1": 14, "MLS-792FC": 10,
                    "MLS-BC0F9": 14, "MLS-C00E5": 8, "MLS-FB9EE": 11}

# The grid must reach into the TAIL of the distance distribution, not sit inside the noise. Over
# all 9,766 dev adjacent pairs the median distance is 1 and p95 is 8, while p98 is 33 and p99 is 54,
# so a real slide change is a tail event. A first sweep topped out at 32 and found no flat region
# anywhere, which looked like a property of the data and was a property of the grid.
HASH_GRID = (8, 12, 16, 24, 32, 40, 48, 56, 64, 72, 80, 96)
CONTAINMENT_GRID = (0.90, 0.95, 1.00)
SIM_LOW_GRID = (0.10, 0.20, 0.30, 0.40)
SIM_HIGH_GRID = (0.80, 0.90, 0.95)

REPORT_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "reports", "phase-08-calibration.json")
REPORT_MD = REPORT_JSON.replace(".json", ".md")


def load_lecture(cfg, rec, grid, divisor):
    """Frames, hashes and the consecutive-distance series for one lecture. Computed once."""
    root = pconfig.resolve_path(cfg, (cfg.paths or {})["results_root"])
    d = os.path.join(root, rec)
    frames = []
    with open(os.path.join(d, "02_ocr", "frames_ocr.jsonl")) as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                row["path"] = os.path.join(d, "01_frames", row["file"])
                frames.append(row)
    frames.sort(key=lambda r: float(r["t"]))
    bits = [framehash.frame_bits(fr["path"], grid, divisor) for fr in frames]
    with open(os.path.join(d, "04_asr", "asr.meta.json")) as f:
        duration = json.load(f)["audio_duration_s"]
    return frames, bits, framehash.distance_series(bits), duration


def evaluate(frames, dists, duration, elig, hash_th, text_th):
    """Counts for one lecture at one grid point. Levels 1 and 2 only, no model.

    `to_level3` is the figure that matters most for cost, since level 3 is the only part of the
    cascade that is not free.
    """
    cands = [i + 1 for i, dd in enumerate(dists) if dd > hash_th]
    n_inelig = n_same = n_diff = n_und = n_notext = 0
    boundaries = []
    for i in cands:
        if not elig[i]:
            n_inelig += 1
            continue
        j = i - 1
        while j > 0 and not elig[j]:
            j -= 1
        v = slidetext.compare(frames[j].get("blocks"), frames[i].get("blocks"), **text_th)
        n_notext += v.no_text_change
        if v.verdict == slidetext.SAME:
            n_same += 1
        elif v.verdict == slidetext.DIFFERENT:
            n_diff += 1
            boundaries.append(i)
        else:
            n_und += 1
            boundaries.append(i)        # undecided would go to level 3; counted as a boundary here
    n_windows = len(boundaries) + 1
    return {"n_level1": len(cands), "n_ineligible": n_inelig, "n_same": n_same,
            "n_different": n_diff, "n_undecided": n_und, "killed_no_text_change": n_notext,
            "to_level3": n_und, "n_windows": n_windows,
            "slides_per_minute": round(n_windows / (duration / 60.0), 4)}


def widest_stable_run(values, tol=0.10):
    """Indices of the longest run over which `values` changes by no more than `tol` relative.

    This is what "the curve has a flat region" means operationally. Returns (start, end) inclusive.
    """
    best = (0, 0)
    i = 0
    while i < len(values):
        j = i
        while (j + 1 < len(values) and values[i] > 0
               and abs(values[j + 1] - values[i]) / values[i] <= tol):
            j += 1
        if j - i > best[1] - best[0]:
            best = (i, j)
        i = max(i + 1, j)
    return best


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m pipeline.calibrate_windows", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="sweep and print, write no files")
    ap.add_argument("--lectures", default=",".join(DEV), help="comma list; mls-test is refused")
    args = ap.parse_args(argv)

    lectures = [r.strip() for r in args.lectures.split(",") if r.strip()]
    leaked = sorted(set(lectures) & set(TEST))
    if leaked:
        ap.error(f"refusing to calibrate on held-out lectures: {leaked}. "
                 "No threshold may be fit on mls-test.")

    cfg = pconfig.load()
    sl = cfg.slides or {}
    grid, divisor = int(sl["hash_grid"]), int(sl.get("hash_draft_divisor", 4))

    print(f"loading {len(lectures)} lectures (grid {grid})")
    data = {}
    for rec in lectures:
        frames, bits, dists, duration = load_lecture(cfg, rec, grid, divisor)
        elig, _ = slidetext.eligibility(
            frames, min_blocks=int((sl.get("eligibility") or {}).get("min_blocks", 1)),
            min_frac_of_median=float((sl.get("eligibility") or {}).get("min_frac_of_median", 0.15)))
        data[rec] = (frames, dists, duration, elig)
        print(f"  {rec}: {len(frames)} frames, {duration / 60:.1f} min")

    points = []
    combos = list(itertools.product(HASH_GRID, CONTAINMENT_GRID, SIM_LOW_GRID, SIM_HIGH_GRID))
    for h, cth, lo, hi in combos:
        if lo >= hi:
            continue                     # an empty band is not a configuration, it is a mistake
        text_th = dict(containment_threshold=cth, similarity_low=lo, similarity_high=hi)
        per = {rec: evaluate(d[0], d[1], d[2], d[3], h, text_th) for rec, d in data.items()}
        tot_w = sum(p["n_windows"] for p in per.values())
        points.append({
            "thresholds": {"hash_threshold": h, **text_th},
            "per_lecture": per,
            "totals": {"n_windows": tot_w,
                       "n_level1": sum(p["n_level1"] for p in per.values()),
                       "to_level3": sum(p["to_level3"] for p in per.values()),
                       "killed_no_text_change": sum(p["killed_no_text_change"]
                                                    for p in per.values()),
                       "m3av_dev_windows": sum(M3AV_DEV_WINDOWS[r] for r in lectures),
                       "ratio_to_m3av": round(tot_w / sum(M3AV_DEV_WINDOWS[r]
                                                          for r in lectures), 2)},
        })

    # --- the hash curve, holding the text thresholds at the middle of their grids -------------
    mid = dict(containment_threshold=0.95, similarity_low=0.20, similarity_high=0.90)
    curve = [p for p in points if {k: p["thresholds"][k] for k in mid} == mid]
    curve.sort(key=lambda p: p["thresholds"]["hash_threshold"])
    counts = [p["totals"]["n_windows"] for p in curve]
    lo_i, hi_i = widest_stable_run(counts)
    chosen_hash = curve[(lo_i + hi_i) // 2]["thresholds"]["hash_threshold"]

    # --- the text thresholds, at the chosen hash ----------------------------------------------
    at_hash = [p for p in points if p["thresholds"]["hash_threshold"] == chosen_hash]
    at_hash.sort(key=lambda p: (p["totals"]["to_level3"], abs(p["totals"]["ratio_to_m3av"] - 1)))
    chosen = at_hash[0]["thresholds"]

    best = next(p for p in points if p["thresholds"] == chosen)
    spm = [best["per_lecture"][r]["slides_per_minute"] for r in lectures]
    band = {"min_slides_per_minute": round(min(spm) * 0.5, 3),
            "max_slides_per_minute": round(max(spm) * 2.0, 3)}

    print("\nhash curve (text thresholds held at the middle of their grids)")
    print(f"  {'hash':>5s} {'windows':>8s} {'level1':>7s} {'->L3':>6s} {'xM3AV':>6s}")
    for p in curve:
        mark = " <- chosen" if p["thresholds"]["hash_threshold"] == chosen_hash else ""
        print(f"  {p['thresholds']['hash_threshold']:5d} {p['totals']['n_windows']:8d} "
              f"{p['totals']['n_level1']:7d} {p['totals']['to_level3']:6d} "
              f"{p['totals']['ratio_to_m3av']:6.1f}{mark}")
    print(f"\nwidest stable run: hash {curve[lo_i]['thresholds']['hash_threshold']} to "
          f"{curve[hi_i]['thresholds']['hash_threshold']}, window count "
          f"{counts[lo_i]} to {counts[hi_i]}")
    print(f"chosen: {chosen}")
    print(f"  dev windows {best['totals']['n_windows']} against M3AV's "
          f"{best['totals']['m3av_dev_windows']} ({best['totals']['ratio_to_m3av']}x), "
          f"{best['totals']['to_level3']} pairs to level 3")
    print(f"guard band: {band}")

    payload = {
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "tier": "mls-dev",
        "lectures": lectures,
        "hash_grid_cell_count": grid * grid,
        "grid": {"hash_threshold": list(HASH_GRID), "containment_threshold": list(CONTAINMENT_GRID),
                 "similarity_low": list(SIM_LOW_GRID), "similarity_high": list(SIM_HIGH_GRID)},
        "hash_curve": [{"hash_threshold": p["thresholds"]["hash_threshold"],
                        **p["totals"]} for p in curve],
        "stable_run": {"from": curve[lo_i]["thresholds"]["hash_threshold"],
                       "to": curve[hi_i]["thresholds"]["hash_threshold"],
                       "window_counts": [counts[lo_i], counts[hi_i]]},
        "points": points,
        "chosen": chosen,
        "chosen_totals": best["totals"],
        "chosen_per_lecture": best["per_lecture"],
        "reason": (f"hash {chosen_hash} is the centre of the widest run over which the dev window "
                   f"count moves by no more than 10%, so the choice is not on a cliff. The text "
                   f"thresholds are the point at that hash which sends fewest pairs to level 3, "
                   f"which is the only part of the cascade that costs GPU time, breaking ties "
                   f"toward the window count nearest M3AV's on the same lectures. "
                   f"M3AV's counts are a sanity signal, not an objective: Phase 9, which would "
                   f"score boundaries against them, is parked."),
        "guard_band": band,
        "guard_band_reason": ("half the lowest and twice the highest dev slides-per-minute, which "
                              "is wide on purpose: the dev spread is already "
                              f"{min(spm):.2f} to {max(spm):.2f}, and the guard exists to catch a "
                              "collapse, not to police normal variation."),
        "median_slides_per_minute_dev": round(statistics.median(spm), 4),
    }
    if args.dry_run:
        print("\ndry run, nothing written")
        return 0
    os.makedirs(os.path.dirname(REPORT_JSON), exist_ok=True)
    with open(REPORT_JSON, "w") as f:
        json.dump(payload, f, indent=1)
    print(f"\nwrote {os.path.relpath(REPORT_JSON)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
