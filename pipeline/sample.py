"""The M3AV MLS sample manifest: build, load, filter, validate.

The manifest (`samples/m3av_mls_sample.json`) is a committed, machine-read input for later phases:
which lectures exist, where their videos live, whether each aligns with M3AV's shipped audio, and
which gold artifacts M3AV provides for it. Later phases import `load`/`filter_lectures` instead of
re-parsing JSON.

`build` is the one part that reads the M3AV trees. That happens at BUILD time on the development
machine, which is allowed; the pipeline itself never reads M3AV artifacts at run time
(specs/mission.md, "runs on any video").

SCOPE: MLS only (specs/evaluation.md section 0). `CHI-57172` is in the `smoke` tier as a FIXTURE
because it is 234 s long, and no published figure may pool it with the MLS lectures.

Tier design (specs/2026-07-30-mls-dev-sample/requirements.md): every phase smoke-tests on the tiny
`smoke` tier first, tunes on `mls-dev`, holds `mls-test` out for the paper's numbers. A future
`full` tier (all domains) is deliberately unscoped until Stage A passes.

  python -m pipeline.sample --validate
  python -m pipeline.sample --list --tier smoke
  python -m pipeline.sample build --m3av-root /path/to/m3av/data/raw
"""
import argparse
import json
import os
import subprocess
import sys

DEFAULT_MANIFEST = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "samples", "m3av_mls_sample.json")

# The decided sample: (rec, split, tiers). See the requirements for why these eleven.
SELECTION = (
    ("MLS-C00E5", "dev", ("smoke", "mls-dev")),
    ("CHI-57172", "dev", ("smoke",)),
    ("MLS-15DA1", "dev", ("mls-dev",)),
    ("MLS-2A8E1", "dev", ("mls-dev",)),
    ("MLS-792FC", "dev", ("mls-dev",)),
    ("MLS-BC0F9", "dev", ("mls-dev",)),
    ("MLS-FB9EE", "dev", ("mls-dev",)),
    ("MLS-A74A9", "test", ("mls-test",)),
    ("MLS-E7B23", "test", ("mls-test",)),
    ("MLS-E9A6D", "test", ("mls-test",)),
    ("MLS-ED58D", "test", ("mls-test",)),
    # --- mls-train, added 2026-10-05 (Phase 6b, specs/2026-10-05-train-stage-a/) ---
    # The 41 MLS train recordings that carry ground-truth fusion labels. Generated from the UNION of
    # fusion/step_03e_train_dual_fusion/handcheck/pool_train_fusion.json (39 recordings, the half of
    # train that was run through dual fusion) and pool_train_handlabel.json (10 recordings, the half
    # over 2,000 transcript words that the author labelled by hand). Two recordings appear only in the
    # second file and are marked below: a list built from the fusion pool alone silently loses them,
    # and their formulas are all `human_labelled`, the strongest provenance train has.
    #
    # Pasted rather than computed at run time on purpose: `pipeline/` must not depend on a `fusion/`
    # artifact. Regenerate with the snippet in that spec's plan.md, task group 1, if the pools change.
    ("MLS-03E08", "train", ("mls-train",)),
    ("MLS-04954", "train", ("mls-train",)),
    ("MLS-09327", "train", ("mls-train",)),
    ("MLS-16C53", "train", ("mls-train",)),
    ("MLS-19C34", "train", ("mls-train",)),
    ("MLS-1A1C8", "train", ("mls-train",)),
    ("MLS-1FFCE", "train", ("mls-train",)),
    ("MLS-23D17", "train", ("mls-train",)),
    ("MLS-2AA0B", "train", ("mls-train",)),
    ("MLS-344EC", "train", ("mls-train",)),   # hand-labelled half only
    ("MLS-37F66", "train", ("mls-train",)),
    ("MLS-39EAD", "train", ("mls-train",)),
    ("MLS-42794", "train", ("mls-train",)),
    ("MLS-455EE", "train", ("mls-train",)),
    ("MLS-468A7", "train", ("mls-train",)),
    ("MLS-4AA61", "train", ("mls-train",)),
    ("MLS-5242A", "train", ("mls-train",)),
    ("MLS-6A8A0", "train", ("mls-train",)),
    ("MLS-6BB8B", "train", ("mls-train",)),
    ("MLS-7F8A3", "train", ("mls-train",)),
    ("MLS-84FE4", "train", ("mls-train",)),
    ("MLS-88811", "train", ("mls-train",)),
    ("MLS-92F26", "train", ("mls-train",)),
    ("MLS-99933", "train", ("mls-train",)),
    ("MLS-99ECF", "train", ("mls-train",)),
    ("MLS-A3102", "train", ("mls-train",)),
    ("MLS-AA020", "train", ("mls-train",)),
    ("MLS-B287C", "train", ("mls-train",)),
    ("MLS-C076A", "train", ("mls-train",)),
    ("MLS-C123F", "train", ("mls-train",)),
    ("MLS-C7532", "train", ("mls-train",)),
    ("MLS-C96FD", "train", ("mls-train",)),
    ("MLS-CD4ED", "train", ("mls-train",)),
    ("MLS-CE5CD", "train", ("mls-train",)),
    ("MLS-D11E0", "train", ("mls-train",)),
    ("MLS-D6032", "train", ("mls-train",)),
    ("MLS-D7FE5", "train", ("mls-train",)),
    ("MLS-E8022", "train", ("mls-train",)),
    ("MLS-EE7E2", "train", ("mls-train",)),
    ("MLS-F1173", "train", ("mls-train",)),
    ("MLS-F74D1", "train", ("mls-train",)),   # hand-labelled half only
)

TIERS = ("smoke", "mls-dev", "mls-test", "mls-train")

REQUIRED_FIELDS = ("rec", "domain", "split", "tiers", "url", "gold")


class ManifestError(Exception):
    """A malformed or incomplete manifest. The CLI turns this into a non-zero exit."""


def load(path=None):
    path = path or DEFAULT_MANIFEST
    if not os.path.isfile(path):
        raise ManifestError(f"manifest not found: {path}")
    with open(path) as f:
        try:
            m = json.load(f)
        except json.JSONDecodeError as e:
            raise ManifestError(f"manifest is not valid JSON: {path}\n{e}") from e
    if "lectures" not in m or not isinstance(m["lectures"], list):
        raise ManifestError(f"manifest has no 'lectures' list: {path}")
    return m


def save(manifest, path=None):
    path = path or DEFAULT_MANIFEST
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(manifest, f, indent=1, ensure_ascii=False)
        f.write("\n")
    os.replace(tmp, path)


def filter_lectures(manifest, tier=None, split=None, domain=None, available_only=False):
    out = []
    for lec in manifest["lectures"]:
        if tier and tier not in lec.get("tiers", ()):
            continue
        if split and lec.get("split") != split:
            continue
        if domain and lec.get("domain") != domain:
            continue
        if available_only and lec.get("available") is False:
            continue
        out.append(lec)
    return out


def validate(manifest, require_video=False, require_alignment=False):
    """Return a list of problems (empty = valid). Missing optional blocks are only problems when
    the corresponding require_* flag is set, so the manifest validates both before and after the
    fetch/alignment steps have filled it in."""
    problems = []
    seen = set()
    for i, lec in enumerate(manifest["lectures"]):
        rec = lec.get("rec", f"<entry {i}>")
        if rec in seen:
            problems.append(f"{rec}: duplicate entry")
        seen.add(rec)
        for field in REQUIRED_FIELDS:
            if field not in lec or lec[field] in (None, "", []):
                problems.append(f"{rec}: missing field '{field}'")
        for t in lec.get("tiers", ()):
            if t not in TIERS:
                problems.append(f"{rec}: unknown tier '{t}'")
        gold = lec.get("gold") or {}
        for g in ("seg_speech_ocr", "ocr_result", "n_slides", "speech_timestamps",
                  "kaldi_text_segments", "flac", "flac_duration_s"):
            if g not in gold:
                problems.append(f"{rec}: gold inventory missing '{g}'")
        if lec.get("available") is False:
            continue                     # a recorded failure needs no video/alignment blocks
        if require_video and not (lec.get("video") or {}).get("sha256"):
            problems.append(f"{rec}: no video record (fetch has not run or failed silently)")
        if require_alignment and "aligned" not in (lec.get("alignment") or {}):
            problems.append(f"{rec}: no alignment result")
    missing = {r for r, _, _ in SELECTION} - seen
    if missing:
        problems.append(f"selection incomplete: manifest lacks {sorted(missing)}")
    return problems


# ----------------------------- build (reads the M3AV trees) -----------------------------

def _flac_duration(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                          "-of", "csv=p=0", path], capture_output=True, text=True, timeout=30)
    if out.returncode != 0 or not out.stdout.strip():
        raise ManifestError(f"ffprobe failed on {path}: {out.stderr.strip()}")
    return round(float(out.stdout.strip()), 3)


def build(m3av_root, videos_dir):
    """Construct the manifest from SELECTION plus an on-disk scan of the M3AV trees."""
    noaudio = os.path.join(m3av_root, "dataset_v1.0_noaudio")
    onlyaudio = os.path.join(m3av_root, "dataset_v1.0_onlyaudio")
    for d in (noaudio, onlyaudio):
        if not os.path.isdir(d):
            raise ManifestError(f"M3AV tree not found: {d}")

    lectures = []
    for rec, split, tiers in SELECTION:
        base = os.path.join(noaudio, rec)
        url_files = [f for f in os.listdir(os.path.join(base, "raw"))] \
            if os.path.isdir(os.path.join(base, "raw")) else []
        url = None
        for f in url_files:
            if f.endswith(".ytbUrl"):
                url = open(os.path.join(base, "raw", f)).read().strip()
        if not url:
            raise ManifestError(f"{rec}: no .ytbUrl pointer under {base}/raw")
        seg_imgs = os.path.join(base, "ocr", "seg_imgs")
        flac = os.path.join(onlyaudio, f"{rec}.flac")
        repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        kaldi_seg = os.path.join(repo, "data", "kaldi", split, "segments")
        in_kaldi = os.path.isfile(kaldi_seg) and any(
            ln.split()[1] == rec for ln in open(kaldi_seg) if ln.strip())
        gold = {
            "kaldi_text_segments": in_kaldi,
            "seg_speech_ocr": os.path.isfile(os.path.join(base, "ocr", "seg_speech_ocr.json")),
            "ocr_result": os.path.isfile(os.path.join(base, "ocr", "ocr_result.json")),
            "n_slides": len(os.listdir(seg_imgs)) if os.path.isdir(seg_imgs) else 0,
            "speech_timestamps": os.path.isfile(
                os.path.join(base, "speech", "final+timestamps.json")),
            "flac": os.path.isfile(flac),
            "flac_duration_s": _flac_duration(flac) if os.path.isfile(flac) else None,
        }
        lectures.append({
            "rec": rec,
            "domain": rec.split("-")[0],
            "split": split,
            "tiers": list(tiers),
            "url": url,
            "video_path": os.path.join(videos_dir, f"{rec}.mp4"),
            "gold": gold,
        })

    return {
        "name": "m3av_mls_sample",
        "built": None,   # stamped by the caller, which knows the date
        "description": "M3AV MLS sample for the video-to-enriched-transcript framework. The "
                       "project's scope is MLS only (specs/evaluation.md section 0); CHI-57172 is "
                       "present as a smoke FIXTURE and must never be pooled into a published "
                       "figure. Four tiers: smoke (fast per-phase checks, 2), mls-dev (tuning and "
                       "Stage A eval, 6), mls-test (held out for the paper, 4), mls-train (41, "
                       "added 2026-10-05 by Phase 6b). mls-train is a PROCESSING tier, not a "
                       "held-out split in the mls-test sense: nothing is withheld from it, and "
                       "whether thresholds may be tuned on it is an open question for Phase 7. The "
                       "future all-domain 'full' tier is deliberately unscoped; adding it is "
                       "additive because tiers is a list field. See "
                       "specs/2026-07-30-mls-dev-sample/ and specs/2026-10-05-train-stage-a/.",
        "m3av_root": m3av_root,
        "tiers": {t: [l["rec"] for l in lectures if t in l["tiers"]] for t in TIERS},
        "lectures": lectures,
    }


# ----------------------------- CLI -----------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m pipeline.sample",
                                 description="Load, validate, or build the dev-sample manifest.")
    ap.add_argument("command", nargs="?", default=None, choices=(None, "build"),
                    help="'build' regenerates the manifest from the M3AV trees")
    ap.add_argument("--manifest", default=None, metavar="PATH")
    ap.add_argument("--validate", action="store_true", help="check schema completeness")
    ap.add_argument("--require-video", action="store_true")
    ap.add_argument("--require-alignment", action="store_true")
    ap.add_argument("--list", action="store_true", dest="do_list")
    ap.add_argument("--tier", default=None, choices=TIERS)
    ap.add_argument("--split", default=None)
    ap.add_argument("--m3av-root", default=None, help="build: the M3AV data/raw directory")
    ap.add_argument("--videos-dir", default="data/videos", help="build: where videos live")
    ap.add_argument("--built-date", default=None, help="build: date stamp to record")
    args = ap.parse_args(argv)

    try:
        if args.command == "build":
            if not args.m3av_root:
                ap.error("build requires --m3av-root")
            m = build(args.m3av_root, args.videos_dir)
            m["built"] = args.built_date
            save(m, args.manifest)
            print(f"built manifest with {len(m['lectures'])} lectures -> "
                  f"{args.manifest or DEFAULT_MANIFEST}")
            return 0

        m = load(args.manifest)
        if args.do_list:
            for lec in filter_lectures(m, tier=args.tier, split=args.split):
                mark = "-" if lec.get("available") is False else "+"
                print(f"{mark} {lec['rec']}  {lec['domain']:<4} {lec['split']:<5} "
                      f"tiers={','.join(lec['tiers'])}")
            return 0
        if args.validate:
            problems = validate(m, require_video=args.require_video,
                                require_alignment=args.require_alignment)
            for p in problems:
                print(f"PROBLEM: {p}", file=sys.stderr)
            print(f"{len(m['lectures'])} lectures, {len(problems)} problem(s)")
            return 1 if problems else 0
        ap.error("nothing to do: pass --validate, --list, or the build command")
    except ManifestError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
