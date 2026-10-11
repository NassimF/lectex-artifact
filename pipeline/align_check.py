"""Audio alignment check: is a downloaded video on the same timebase as a reference audio file?

M3AV's slide intervals and gold utterance timestamps are measured against THEIR audio. We download
our own copy from YouTube, so before any gold comparison the two clocks must be shown to agree.
Duration equality cannot show that (a head-trimmed, tail-padded copy has the same length and a
nonzero offset), so the check is cross-correlation: extract 16 kHz mono from the video, correlate a
window against the same window of the reference, and report the lag.

Two windows are measured: one at the start and one near the end. If both lags are ~0 the copies are
aligned; if they agree but are large, the copy is uniformly shifted; if they disagree, the copy
drifts and no single shift can fix it. Per the phase decision, failures are RECORDED in the
manifest (`aligned: false`), not auto-corrected.

Lag sign: positive lag means the video's content arrives LATER than the reference's (the video has
extra leading material).

  python -m pipeline.align_check --video data/videos/X.mp4 --ref /path/X.flac
  python -m pipeline.align_check --manifest samples/m3av_mls_sample.json
"""
import argparse
import datetime
import json
import os
import subprocess
import sys

SR = 16000
WINDOW_S = 60          # correlation window length
SEARCH_S = 10          # max detectable |lag|
MAX_LAG_MS = 100       # acceptance threshold (config: fetch.align_max_lag_ms)
MIN_CORR = 0.3         # below this peak correlation the measurement itself is unreliable


class AlignError(Exception):
    pass


def _pcm(path, start_s, dur_s):
    """Decode a segment to 16 kHz mono float32 via ffmpeg (works for mp4 and flac alike)."""
    import numpy as np

    cmd = ["ffmpeg", "-v", "error", "-ss", str(max(start_s, 0)), "-t", str(dur_s), "-i", path,
           "-f", "f32le", "-ac", "1", "-ar", str(SR), "pipe:1"]
    out = subprocess.run(cmd, capture_output=True, timeout=300)
    if out.returncode != 0 or len(out.stdout) < 4 * SR:
        raise AlignError(f"could not decode {dur_s}s at {start_s}s from {path}: "
                         f"{out.stderr.decode(errors='replace').strip()[-200:]}")
    return np.frombuffer(out.stdout, dtype=np.float32)


def _duration(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                          "-of", "csv=p=0", path], capture_output=True, text=True, timeout=60)
    if out.returncode != 0 or not out.stdout.strip():
        raise AlignError(f"ffprobe failed on {path}: {out.stderr.strip()}")
    return float(out.stdout.strip())


def _lag_ms(video_path, ref_path, t0):
    """Lag (ms) and peak normalized correlation for a WINDOW_S ref window starting at t0."""
    import numpy as np

    ref = _pcm(ref_path, t0, WINDOW_S)
    vid = _pcm(video_path, t0 - SEARCH_S, WINDOW_S + 2 * SEARCH_S)
    ref = ref - ref.mean()
    vid = vid - vid.mean()
    n = len(vid) + len(ref)
    corr = np.fft.irfft(np.fft.rfft(vid, n) * np.conj(np.fft.rfft(ref, n)), n)
    valid = corr[:len(vid) - len(ref) + 1]          # ref fully inside the video window
    k = int(np.argmax(valid))
    denom = float(np.linalg.norm(ref)) * float(
        np.linalg.norm(vid[k:k + len(ref)])) or 1.0
    peak = float(valid[k]) / denom
    offset_s = t0 - min(t0, SEARCH_S)               # where the video window actually started
    lag_s = (offset_s + k / SR) - t0
    return round(lag_s * 1000.0, 1), round(peak, 3)


def check(video_path, ref_path, max_lag_ms=MAX_LAG_MS):
    """Measure start and end lags. Returns the result dict; never hides a failure."""
    for p in (video_path, ref_path):
        if not os.path.isfile(p):
            raise AlignError(f"file not found: {p}")
    ref_dur = _duration(ref_path)
    vid_dur = _duration(video_path)
    t_end = max(ref_dur - WINDOW_S - SEARCH_S - 5, 0)
    # The start window begins at SEARCH_S, not 0: at t0=0 there is no earlier video content to
    # search, so a NEGATIVE lag (head-trimmed copy) would be undetectable there and the
    # measurement degrades to noise. At t0=SEARCH_S the full [-SEARCH_S, +SEARCH_S] range is
    # measurable in both windows.
    lag_start, corr_start = _lag_ms(video_path, ref_path, SEARCH_S)
    lag_end, corr_end = _lag_ms(video_path, ref_path, t_end)
    reliable = corr_start >= MIN_CORR and corr_end >= MIN_CORR
    aligned = (reliable and abs(lag_start) <= max_lag_ms and abs(lag_end) <= max_lag_ms)
    return {
        "lag_start_ms": lag_start, "corr_start": corr_start,
        "lag_end_ms": lag_end, "corr_end": corr_end, "end_window_t0_s": round(t_end, 1),
        "duration_video_s": round(vid_dur, 3), "duration_ref_s": round(ref_dur, 3),
        "duration_diff_s": round(vid_dur - ref_dur, 3),
        "max_lag_ms": max_lag_ms, "reliable": reliable, "aligned": aligned,
        "checked_at": datetime.datetime.now().isoformat(timespec="seconds"),
    }


def check_manifest(manifest_path, max_lag_ms=MAX_LAG_MS, m3av_audio_root=None):
    """Run the check for every available lecture; write results into the manifest."""
    from pipeline import sample

    m = sample.load(manifest_path)
    audio_root = m3av_audio_root or os.path.join(m["m3av_root"], "dataset_v1.0_onlyaudio")
    n_aligned = n_failed = n_skipped = 0
    for lec in m["lectures"]:
        rec = lec["rec"]
        if lec.get("available") is False:
            print(f". {rec}: skipped (video unavailable)")
            n_skipped += 1
            continue
        ref = os.path.join(audio_root, f"{rec}.flac")
        try:
            res = check(lec["video_path"], ref, max_lag_ms=max_lag_ms)
        except AlignError as e:
            res = {"aligned": False, "error": str(e),
                   "checked_at": datetime.datetime.now().isoformat(timespec="seconds")}
        lec["alignment"] = res
        sample.save(m, manifest_path)
        if res["aligned"]:
            print(f"+ {rec}: aligned  lag start={res['lag_start_ms']}ms "
                  f"end={res['lag_end_ms']}ms corr={res['corr_start']}/{res['corr_end']}")
            n_aligned += 1
        else:
            print(f"- {rec}: NOT ALIGNED  {json.dumps(res)}", file=sys.stderr)
            n_failed += 1
    print(f"\ndone: {n_aligned} aligned, {n_failed} not aligned, {n_skipped} skipped")
    return n_aligned, n_failed, n_skipped


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="python -m pipeline.align_check",
        description="Cross-correlate a video's audio against a reference to measure clock lag.")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--video", help="video file (requires --ref)")
    g.add_argument("--manifest", metavar="PATH", help="check every available lecture in a manifest")
    ap.add_argument("--ref", help="reference audio file for --video")
    ap.add_argument("--max-lag-ms", type=float, default=MAX_LAG_MS)
    ap.add_argument("--m3av-audio-root", default=None,
                    help="manifest mode: override the shipped-audio directory")
    args = ap.parse_args(argv)

    try:
        if args.video:
            if not args.ref:
                ap.error("--video requires --ref")
            res = check(args.video, args.ref, max_lag_ms=args.max_lag_ms)
            print(json.dumps(res, indent=1))
            return 0 if res["aligned"] else 1
        _, n_failed, _ = check_manifest(args.manifest, max_lag_ms=args.max_lag_ms,
                                        m3av_audio_root=args.m3av_audio_root)
        # failures are recorded in the manifest by design; exit reflects them for CI-style use
        return 1 if n_failed else 0
    except AlignError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
