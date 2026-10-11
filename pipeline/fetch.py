"""Fetch lecture videos: by URL (any-video use) or by manifest (the dev sample).

Shells out to the `yt-dlp` binary, which is installed standalone and not importable here. Whole-file
downloads only: `--download-sections` was measured to time out (Phase 1). Target 720p, because 360p
is too low for slide-text OCR; the selector below is the one proven on MLS-A74A9.

Per download the manifest gains a `video` block: exact command, yt-dlp version, sha256, and ffprobe
properties, so the sample is re-fetchable and any later file change is detectable. Failures are
recorded (`available: false` plus the error), never hidden, and never retried silently.

  python -m pipeline.fetch --url https://... --out data/videos/X.mp4
  python -m pipeline.fetch --manifest samples/m3av_mls_sample.json
  python -m pipeline.fetch --manifest samples/m3av_mls_sample.json --only MLS-E7B23
"""
import argparse
import datetime
import hashlib
import json
import os
import shlex
import subprocess
import sys

YTDLP = "yt-dlp"
FORMAT = "136+140/bv*[height<=720]+ba/b[height<=720]"
TIMEOUT_S = 1200


class FetchError(Exception):
    pass


#: Failure classes, matched against yt-dlp's message in order. The point of classifying rather than
#: counting: only `network` is worth retrying. A deleted video does not come back on a second attempt,
#: and retrying it would waste a batch and muddy the coverage record Phase 6b produces.
FAILURE_PATTERNS = (
    # Order matters: the MORE SPECIFIC phrase must come first. yt-dlp prefixes a region block with
    # "Video unavailable" too, so checking `unavailable` first would swallow every region_blocked case.
    # Neither is retried, so this only affects the report, which is the point of classifying at all.
    ("region_blocked", ("available in your country", "blocked it in your country",
                        "geo restricted", "geo-restricted", "not available from your location")),
    ("private", ("private video", "sign in to confirm", "members-only", "join this channel",
                 "requires payment")),
    ("unavailable", ("video unavailable", "this video is not available", "has been removed",
                     "no longer available", "video has been terminated", "account associated")),
    ("format_unavailable", ("requested format is not available", "requested format not available",
                            "no video formats found")),
    ("network", ("timed out", "timeout", "connection reset", "temporary failure",
                 "unable to download", "read operation", "503", "502", "429",
                 "remote end closed", "tunnel connection failed")),
)


def classify_failure(message):
    """Map a yt-dlp error message to one of FAILURE_PATTERNS' classes, or 'other'.

    Deliberately conservative: anything unrecognised is `other` rather than guessed into `network`,
    because `network` is the class that gets retried and a wrong guess there turns one failure into
    two attempts and a misleading record.
    """
    low = (message or "").lower()
    for name, needles in FAILURE_PATTERNS:
        if any(n in low for n in needles):
            return name
    return "other"


def ytdlp_version():
    out = subprocess.run([YTDLP, "--version"], capture_output=True, text=True, timeout=30)
    if out.returncode != 0:
        raise FetchError(f"yt-dlp not runnable: {out.stderr.strip()}")
    return out.stdout.strip()


def probe(path):
    """ffprobe the container; raises if the file is missing or unparseable."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries",
         "format=duration,size:stream=codec_type,codec_name,width,height,avg_frame_rate,sample_rate",
         "-of", "json", path], capture_output=True, text=True, timeout=60)
    if out.returncode != 0:
        raise FetchError(f"ffprobe failed on {path}: {out.stderr.strip()}")
    d = json.loads(out.stdout)
    info = {"duration_s": round(float(d["format"]["duration"]), 3),
            "size_bytes": int(d["format"]["size"])}
    for st in d.get("streams", ()):
        if st.get("codec_type") == "video":
            num, _, den = (st.get("avg_frame_rate") or "0/1").partition("/")
            info.update(width=st.get("width"), height=st.get("height"),
                        vcodec=st.get("codec_name"),
                        fps=round(int(num) / max(int(den or 1), 1), 2))
        elif st.get("codec_type") == "audio":
            info.update(acodec=st.get("codec_name"),
                        audio_sr=int(st.get("sample_rate") or 0))
    return info


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def fetch_url(url, out_path):
    """Download one video. Returns the provenance record; raises FetchError on failure."""
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    stem, ext = os.path.splitext(out_path)
    if ext != ".mp4":
        raise FetchError(f"output must be .mp4 (merge container), got: {out_path}")
    cmd = [YTDLP, "--no-warnings", "--no-progress", "-f", FORMAT,
           "--merge-output-format", "mp4", "-o", f"{stem}.%(ext)s", url]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=TIMEOUT_S)
    except subprocess.TimeoutExpired as e:
        raise FetchError(f"download timed out after {TIMEOUT_S}s: {url}") from e
    if out.returncode != 0 or not os.path.isfile(out_path):
        tail = (out.stderr or out.stdout).strip().splitlines()[-3:]
        raise FetchError(f"yt-dlp failed for {url}:\n  " + "\n  ".join(tail))
    return {
        "path": out_path,
        "command": " ".join(shlex.quote(c) for c in cmd),
        "ytdlp_version": ytdlp_version(),
        "fetched_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "sha256": sha256_file(out_path),
        **probe(out_path),
    }


def existing_record(out_path, note):
    """Provenance for a file that is already on disk and parseable."""
    return {"path": out_path, "note": note, "sha256": sha256_file(out_path), **probe(out_path)}


def fetch_manifest(manifest_path, only=None, force=False):
    """Fetch every lecture in the manifest. Returns (n_ok, n_failed); updates the manifest."""
    from pipeline import sample

    m = sample.load(manifest_path)
    todo = [l for l in m["lectures"] if not only or l["rec"] in only]
    if only:
        unknown = set(only) - {l["rec"] for l in todo}
        if unknown:
            raise FetchError(f"--only names unknown recordings: {sorted(unknown)}")
    ok = failed = 0
    for lec in todo:
        rec, out_path = lec["rec"], lec["video_path"]
        have = os.path.isfile(out_path) and not force
        try:
            if have:
                # verify, do not redownload; a corrupt partial file fails probe and is refetched
                try:
                    lec["video"] = existing_record(out_path, "already present, verified")
                    lec["available"] = True
                    print(f"= {rec}: present ({lec['video']['size_bytes']:,} bytes), verified")
                    ok += 1
                    continue
                except FetchError:
                    print(f"! {rec}: existing file unreadable, refetching")
            lec["video"] = fetch_url(lec["url"], out_path)
            lec["available"] = True
            print(f"+ {rec}: fetched {lec['video']['size_bytes']:,} bytes "
                  f"{lec['video'].get('width')}x{lec['video'].get('height')}")
            ok += 1
        except FetchError as e:
            lec["available"] = False
            lec["video"] = {"path": out_path, "error": str(e),
                            "failed_at": datetime.datetime.now().isoformat(timespec="seconds")}
            print(f"- {rec}: FAILED: {e}", file=sys.stderr)
            failed += 1
        sample.save(m, manifest_path)   # save after every lecture: resumable, nothing lost
    return ok, failed


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m pipeline.fetch",
                                 description="Download lecture videos (yt-dlp, whole files, 720p).")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--url", help="download one video by URL (requires --out)")
    g.add_argument("--manifest", metavar="PATH", help="fetch every lecture in a sample manifest")
    ap.add_argument("--out", help="output .mp4 path for --url")
    ap.add_argument("--only", metavar="REC[,REC]", help="manifest mode: restrict to these recs")
    ap.add_argument("--force", action="store_true", help="redownload even if the file exists")
    args = ap.parse_args(argv)

    try:
        if args.url:
            if not args.out:
                ap.error("--url requires --out")
            rec = fetch_url(args.url, args.out)
            print(json.dumps(rec, indent=1))
            return 0
        only = set(args.only.split(",")) if args.only else None
        ok, failed = fetch_manifest(args.manifest, only=only, force=args.force)
        print(f"\ndone: {ok} ok, {failed} failed")
        return 1 if failed else 0
    except FetchError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
