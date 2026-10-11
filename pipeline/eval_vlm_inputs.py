"""Task group 1 of the end-to-end VLM baseline: build exactly what the model is shown.

Spec: `specs/2026-10-09-vlm-baseline/`. This module writes no figure and reads no label. It cuts
one directory per evaluation window holding the two input shapes the two configurations need:

  `vlm_keyframe`  frame.jpg + audio.flac   the keyframe our own OCR read, and the window's audio
  `vlm_sampled`   frames[] + audio.flac    one frame every 30 s on a grid anchored at the window's
                                           LAST frame, so the complete slide is always included

**Why the grid is anchored at the END of the window.** The last frame is the complete state of a
slide written line by line, and it is `vlm_keyframe`'s own choice, so anchoring there makes
`vlm_sampled` see a superset of what the other configuration saw, with no appended special case to
break the uniform spacing the processor requires. Anchoring at the start would stop a 251 s window
ten seconds short of the finished slide, and losing for that reason would be our fault rather than
the model's.

**Why `clip.mp4` is cut for some windows and not all.** The model positions audio and vision tokens
on one shared time axis, so the frames must carry timestamps. There are two ways to deliver that: a
video clip with its audio track, which the processor samples itself, or our own frame list with
explicit timing metadata beside the audio. The second is exact and free, since the 1 fps frames are
already on disk; the first costs about 90 minutes of CPU re-encoding for all 93 windows, because the
A100 has no video encoder and a stream copy would start at the preceding keyframe and shift every
frame timestamp against the audio. The probe decides which path the processor actually honours, so
clips are cut only for the windows named on the command line, the three probe windows by default.

Usage:
    python -m pipeline.eval_vlm_inputs --stage inputs
    python -m pipeline.eval_vlm_inputs --stage clips          # the three probe windows
    python -m pipeline.eval_vlm_inputs --stage clips --window MLS-E9A6D-3240000
"""

import argparse
import datetime
import hashlib
import json
import os
import shutil
import subprocess
import sys

ALIGNMENT = "results/eval/fusion_isolating/alignment.json"
INVENTORY = "results/eval/fusion_isolating/formula_inventory.json"
OUT_ROOT = "results/eval/vlm_baseline/inputs"
VIDEO_DIR = "data/videos"
LECTURE_ROOT = "pipeline/results"

#: The sampling rule, frozen in `requirements.md` decision 1 before the model ran. Changing any of
#: these three numbers changes what `vlm_sampled` means, so they live here and nowhere else.
SAMPLE_EVERY_S = 30.0
#: A safety valve, not a policy. The strict 30 s grid gives at most 30 frames, on the 894 s window,
#: which is about 36k vision tokens beside 22k audio tokens. The probe confirms that fits; if it
#: does not, this is the one number to lower, and lowering it drops the EARLIEST frames.
SAMPLE_CAP = 30
FORCE_LAST_FRAME = True

#: The probe windows: the duration extremes and, between them, the combination most likely to
#: exceed context. Resolved at run time rather than hardcoded, so a changed window set is visible.
N_WINDOWS = 93


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                return h.hexdigest()
            h.update(b)


def load_windows():
    """The 93 evaluation windows with their boundaries and the keyframe our OCR read.

    Both files are the fusion evaluation's own artifacts, so the baseline is scored over exactly the
    window set and the slide images that evaluation used. A mismatch between them is fatal: it would
    mean one of the two has been regenerated against a different window list.
    """
    with open(ALIGNMENT) as f:
        align = json.load(f)["windows"]
    with open(INVENTORY) as f:
        inv = {w["window_id"]: w for w in json.load(f)["windows"]}
    assert len(align) == N_WINDOWS, f"expected {N_WINDOWS} windows, alignment has {len(align)}"
    assert set(align) == set(inv), "alignment and inventory disagree on the window set"
    assert not any(w.startswith("CHI") for w in align), "a non-MLS window reached the baseline"

    out = {}
    for wid, a in align.items():
        out[wid] = {"window_id": wid, "rec": a["rec"], "split": a["split"],
                    "start_s": a["start"], "end_s": a["end"],
                    "n_ref_words": a["n_ref_words"],
                    "our_coverage": a["coverage"],
                    "frame": inv[wid]["frame"], "frame_t": inv[wid]["frame_t"],
                    "source": inv[wid]["source"]}
    return out


def frames_available(rec):
    """(directory, [(filename, t_s)]) from the frame stage's own index, not from the filenames.

    The filenames are one-based and the timestamps are zero-based: `000392.jpg` is the frame at
    **391.0 s**, not 392.0. Parsing the name would place every frame one second late, which is also
    why `formula_inventory.json` carries `frame_t` beside `frame` rather than deriving it.
    """
    d = os.path.join(LECTURE_ROOT, rec, "01_frames")
    with open(os.path.join(d, "frames.index.json")) as f:
        idx = json.load(f)
    assert idx["fps"] == 1.0, f"{rec}: frame grid is {idx['fps']} fps, the rule assumes 1"
    return d, [(fr["file"], float(fr["t"])) for fr in idx["frames"]]


def sample_frames(w, available):
    """One frame every 30 s, on a grid **anchored at the window's last frame**.

    Anchoring at the end rather than the start is what makes three requirements hold at once, and
    all three matter:

    1. **The cadence is exactly 30 s**, which is the policy the author chose.
    2. **The window's last frame is in the set by construction**, with no special case to force it.
       That frame is the complete state of a slide written line by line, and it is `vlm_keyframe`'s
       own choice, so `vlm_sampled` always sees a superset of what the other configuration saw.
    3. **The spacing is uniform**, which the processor requires: it derives the time axis from a
       single `fps` value, as `video_second_per_grid = temporal_patch_size / fps`, so a set that is
       30 s apart except for one appended frame cannot be expressed and that frame would be
       positioned as if it were a full 30 s later.

    Anchoring at the start would satisfy 1 and 3 but not 2, since a 251 s window would sample
    141, 171 .. 381 and stop ten seconds short of the finished slide.

    Worked example, window 141.0 to 392.0 s. The last frame inside it is at 391.0 s, so the grid is
    391, 361, 331 ... down to 151, nine frames, and 121 is outside the window so it stops there. The
    first sample sits 10 s after the window's start rather than at it, which is the cost of
    anchoring at the end and is the right cost to pay.
    """
    inside = [(n, t) for n, t in available if w["start_s"] <= t < w["end_s"]]
    if not inside:
        # A one-second window can fall between two frames of a 1 fps grid. Take the nearest frame at
        # or before the window's end rather than returning nothing: an empty frame set would make
        # the window unscoreable for a reason unrelated to the model.
        before = [(n, t) for n, t in available if t <= w["end_s"]]
        return before[-1:] if before else available[:1]

    last_t = inside[-1][1]
    by_t = {round(t, 3): (n, t) for n, t in inside}
    picked, k = [], 0
    while True:
        target = round(last_t - k * SAMPLE_EVERY_S, 3)
        if target < w["start_s"]:
            break
        if target in by_t:
            picked.append(by_t[target])
        else:
            # The 1 fps grid can miss a target by up to a second when a window boundary is
            # fractional. Take the nearest frame at or before the target, so a sample is never
            # placed later than the grid says.
            earlier = [it for it in inside if it[1] <= target]
            if earlier:
                cand = earlier[-1]
                if cand not in picked:
                    picked.append(cand)
        k += 1
    picked.reverse()
    if len(picked) > SAMPLE_CAP:
        # Drop the EARLIEST frames: they show the slide least complete, and the last frame must
        # survive any truncation.
        picked = picked[-SAMPLE_CAP:]
    return picked


def cut_audio(rec, start_s, end_s, dest):
    """Exactly `[start_s, end_s)` of the lecture audio, same sample rate, no re-encoding loss.

    Read by sample index rather than by seeking in ffmpeg, so the boundary is exact to the sample
    and the clip's duration cannot drift from `end_s - start_s`.
    """
    import soundfile as sf

    src = os.path.join(LECTURE_ROOT, rec, "00_audio", "audio.flac")
    info = sf.info(src)
    lo = int(round(start_s * info.samplerate))
    hi = min(int(round(end_s * info.samplerate)), info.frames)
    data, sr = sf.read(src, start=lo, stop=hi, dtype="float32", always_2d=False)
    sf.write(dest, data, sr, format="FLAC")
    return {"samplerate": sr, "n_samples": int(len(data)),
            "duration_s": round(len(data) / sr, 3)}


def cut_clip(rec, start_s, end_s, dest):
    """A re-encoded mp4 of the window, video and audio together.

    `-ss` before `-i` seeks fast and `-c copy` would then start at the preceding keyframe, handing
    the decoder a partial GOP and shifting every frame timestamp against the audio. Re-encoding is
    the price of timestamps that mean what they say. `-preset veryfast` because the A100 has no
    hardware encoder and this is the only reason the clip exists.
    """
    src = os.path.join(VIDEO_DIR, f"{rec}.mp4")
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
           "-ss", f"{start_s:.3f}", "-i", src, "-t", f"{end_s - start_s:.3f}",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
           "-c:a", "aac", "-b:a", "96k", "-ac", "1", "-ar", "16000",
           "-movflags", "+faststart", dest]
    subprocess.run(cmd, check=True)
    probe = subprocess.run(
        ["ffprobe", "-hide_banner", "-loglevel", "error", "-show_entries",
         "format=duration:stream=codec_type,nb_frames,avg_frame_rate", "-of", "json", dest],
        check=True, capture_output=True, text=True)
    return json.loads(probe.stdout)


def stage_inputs():
    """Write `frame.jpg`, `audio.flac` and `inputs.json` for all 93 windows. No model, no GPU."""
    windows = load_windows()
    os.makedirs(OUT_ROOT, exist_ok=True)
    per_rec_frames = {}
    rows, n_frames_total = [], 0

    for wid, w in sorted(windows.items()):
        dest = os.path.join(OUT_ROOT, wid)
        os.makedirs(dest, exist_ok=True)
        if w["rec"] not in per_rec_frames:
            per_rec_frames[w["rec"]] = frames_available(w["rec"])
        frame_dir, available = per_rec_frames[w["rec"]]

        shutil.copyfile(os.path.join(frame_dir, w["frame"]), os.path.join(dest, "frame.jpg"))
        audio = cut_audio(w["rec"], w["start_s"], w["end_s"], os.path.join(dest, "audio.flac"))

        sampled = sample_frames(w, available)
        for n, _ in sampled:
            shutil.copyfile(os.path.join(frame_dir, n), os.path.join(dest, f"sampled_{n}"))
        n_frames_total += len(sampled)

        rec = {
            "window_id": wid,
            "rec": w["rec"],
            "split": w["split"],
            "start_s": w["start_s"],
            "end_s": w["end_s"],
            "window_s": round(w["end_s"] - w["start_s"], 3),
            "n_ref_words": w["n_ref_words"],
            "our_asr_alignment_coverage": w["our_coverage"],
            "keyframe": {"file": "frame.jpg", "source_name": w["frame"],
                         "t_s": w["frame_t"],
                         "offset_from_end_s": round(w["end_s"] - w["frame_t"], 3),
                         "ocr_source": w["source"]},
            "sampled_frames": {
                "rule": {"every_s": SAMPLE_EVERY_S, "cap": SAMPLE_CAP,
                         "force_last": FORCE_LAST_FRAME},
                "files": [f"sampled_{n}" for n, _ in sampled],
                "t_s": [t for _, t in sampled],
                "t_rel_s": [round(t - w["start_s"], 3) for _, t in sampled],
                "n": len(sampled)},
            "audio": dict(audio, file="audio.flac"),
            "clip": None,
        }
        with open(os.path.join(dest, "inputs.json"), "w") as f:
            json.dump(rec, f, indent=1)
        rows.append(rec)

    summary = {
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "n_windows": len(rows),
        "rule": {"every_s": SAMPLE_EVERY_S, "cap": SAMPLE_CAP, "force_last": FORCE_LAST_FRAME},
        "n_sampled_frames_total": n_frames_total,
        "audio_s_total": round(sum(r["audio"]["duration_s"] for r in rows), 1),
        "by_split": {s: sum(1 for r in rows if r["split"] == s) for s in ("dev", "test")},
        "windows": {r["window_id"]: {"window_s": r["window_s"],
                                     "n_sampled": r["sampled_frames"]["n"],
                                     "audio_s": r["audio"]["duration_s"]} for r in rows},
    }
    with open(os.path.join(os.path.dirname(OUT_ROOT), "inputs.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(f"{len(rows)} windows, {n_frames_total} sampled frames, "
          f"{summary['audio_s_total'] / 60:.1f} min of audio, "
          f"dev {summary['by_split']['dev']} test {summary['by_split']['test']}")
    return summary


def probe_windows(windows):
    """The duration extremes, which is what the probe matrix in `plan.md` task group 1 names."""
    by_dur = sorted(windows.values(), key=lambda w: w["end_s"] - w["start_s"])
    return [by_dur[-1]["window_id"], by_dur[0]["window_id"]]


def stage_clips(only=None):
    """Re-encode `clip.mp4` for the named windows, or for the probe windows by default."""
    windows = load_windows()
    targets = only or probe_windows(windows)
    for wid in targets:
        w = windows[wid]
        dest = os.path.join(OUT_ROOT, wid)
        os.makedirs(dest, exist_ok=True)
        path = os.path.join(dest, "clip.mp4")
        meta = cut_clip(w["rec"], w["start_s"], w["end_s"], path)
        ip = os.path.join(dest, "inputs.json")
        rec = json.load(open(ip)) if os.path.isfile(ip) else {"window_id": wid}
        rec["clip"] = {"file": "clip.mp4", "bytes": os.path.getsize(path),
                       "sha256_12": sha256_file(path)[:12], "ffprobe": meta,
                       "reencoded": True}
        with open(ip, "w") as f:
            json.dump(rec, f, indent=1)
        dur = float(meta["format"]["duration"])
        print(f"{wid}: {dur:.3f} s clip for a {w['end_s'] - w['start_s']:.3f} s window, "
              f"{os.path.getsize(path) / 1e6:.1f} MB")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=("inputs", "clips"), required=True)
    ap.add_argument("--window", action="append", help="repeatable; clips stage only")
    a = ap.parse_args(argv)
    if a.stage == "inputs":
        stage_inputs()
    else:
        stage_clips(a.window)
    return 0


if __name__ == "__main__":
    sys.exit(main())
