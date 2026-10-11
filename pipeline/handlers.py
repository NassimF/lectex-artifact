"""Stage handlers: the code that actually does each stage's work.

Kept out of `pipeline/run.py` so the entry point stays import-light (`stages._handler` imports this
module only when a stage is invoked). Every handler takes the run context and returns a dict merged
into the run log's status line.

Two disciplines apply to every handler here:

- **Config-driven.** Every parameter comes from `pipeline/config.yaml`. A handler that hardcodes a
  sample rate or an fps is a bug, per the modularity non-negotiable in `specs/mission.md`.
- **Completion is explicit, not inferred from existence.** Each stage writes its outputs and then a
  small metadata file last. That file is the completion marker: an interrupted run leaves outputs
  without it, and `is_complete` treats that as incomplete rather than trusting the bytes on disk.
"""
import collections
import datetime
import hashlib
import json
import math
import re
import os
import platform
import shlex
import shutil
import subprocess
import time

from . import pconfig, runctx, stages

FFMPEG_TIMEOUT_S = 3600

AUDIO_NAME = "audio"
AUDIO_META = "audio.meta.json"
FRAMES_INDEX = "frames.index.json"
OCR_JSONL = "frames_ocr.jsonl"
OCR_META = "ocr.meta.json"
OCR_SHARD_DIR = ".shards"     # dot-prefixed: existing_artifacts ignores it, so a crashed run's
                              # partial shards never count as stage output
OCR_TIMEOUT_S = 6 * 3600


class StageError(runctx.PipelineError):
    """A stage failed. Surfaces as a non-zero exit with the stage named."""


# ----------------------------- shared helpers -----------------------------

def _run_ffmpeg(cmd, what):
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=FFMPEG_TIMEOUT_S)
    except subprocess.TimeoutExpired as e:
        raise StageError(f"{what}: ffmpeg timed out after {FFMPEG_TIMEOUT_S}s") from e
    except OSError as e:
        raise StageError(f"{what}: could not run ffmpeg: {e}") from e
    if out.returncode != 0:
        tail = (out.stderr or out.stdout or "").strip().splitlines()[-4:]
        raise StageError(f"{what}: ffmpeg failed\n  " + "\n  ".join(tail))
    return out


def probe(path, what="probe"):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries",
         "format=duration,size:stream=codec_type,codec_name,sample_rate,channels,width,height",
         "-of", "json", path], capture_output=True, text=True, timeout=120)
    if out.returncode != 0:
        raise StageError(f"{what}: ffprobe failed on {path}: {out.stderr.strip()}")
    d = json.loads(out.stdout)
    info = {"duration_s": round(float(d["format"]["duration"]), 3),
            "size_bytes": int(d["format"]["size"])}
    for st in d.get("streams", ()):
        if st.get("codec_type") == "audio":
            info.update(codec=st.get("codec_name"),
                        sample_rate=int(st.get("sample_rate") or 0),
                        channels=int(st.get("channels") or 0))
        elif st.get("codec_type") == "video":
            info.update(width=st.get("width"), height=st.get("height"))
    return info


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while (b := f.read(chunk)):
            h.update(b)
    return h.hexdigest()


def stage_dir(ctx, token):
    return os.path.join(ctx["results_dir"], stages.BY_TOKEN[token].dirname)


def _fresh_dir(path):
    """Empty a stage directory before writing, so a previous partial run cannot leak through."""
    if os.path.isdir(path):
        for entry in sorted(os.listdir(path)):
            target = os.path.join(path, entry)
            if os.path.islink(target) or os.path.isfile(target):
                os.unlink(target)
            else:
                shutil.rmtree(target)
    os.makedirs(path, exist_ok=True)


def _finish(ctx, token, payload, meta_name):
    """Write the completion marker last, then clear this stage's staleness."""
    with open(os.path.join(stage_dir(ctx, token), meta_name), "w") as f:
        json.dump(payload, f, indent=1)
    runctx.clear_stale(ctx["results_dir"], token)


def is_complete(results_dir, token):
    """True only if the stage's completion marker is present AND its outputs check out.

    Existence of the payload alone is never enough: an interrupted ffmpeg leaves a truncated
    audio.flac that would otherwise be silently reused for the rest of the pipeline.
    """
    d = os.path.join(results_dir, stages.BY_TOKEN[token].dirname)
    if token == "audio":
        meta, flac = os.path.join(d, AUDIO_META), os.path.join(d, f"{AUDIO_NAME}.flac")
        if not (os.path.isfile(meta) and os.path.isfile(flac)):
            return False
        try:
            return probe(flac)["duration_s"] > 0
        except (StageError, KeyError, ValueError):
            return False
    if token == "frames":
        index = os.path.join(d, FRAMES_INDEX)
        if not os.path.isfile(index):
            return False
        try:
            with open(index) as f:
                idx = json.load(f)
        except (OSError, json.JSONDecodeError):
            return False
        return idx.get("count", 0) == len(
            [n for n in os.listdir(d) if not n.startswith(".") and n != FRAMES_INDEX])
    if token == "ocr":
        meta_path, jsonl = os.path.join(d, OCR_META), os.path.join(d, OCR_JSONL)
        if not (os.path.isfile(meta_path) and os.path.isfile(jsonl)):
            return False
        try:
            with open(meta_path) as f:
                meta = json.load(f)
            frames_index = _read_frames_index(results_dir)
        except (OSError, json.JSONDecodeError, StageError, KeyError):
            return False
        # Three-way reconciliation. The marker alone is not enough: a run killed between the last
        # shard and the merge would leave a short JSONL, and a run whose frames were re-extracted at
        # a different fps would leave a complete but wrong-length one.
        if meta.get("count") != frames_index.get("count"):
            return False
        return _count_lines(jsonl) == meta.get("count")
    if token == "asr":
        meta_path, jsonl = os.path.join(d, ASR_META), os.path.join(d, ASR_JSONL)
        if not (os.path.isfile(meta_path) and os.path.isfile(jsonl)):
            return False
        try:
            with open(meta_path) as f:
                meta = json.load(f)
        except (OSError, json.JSONDecodeError):
            return False
        # The marker alone is not enough: a run killed between writing words.jsonl and the marker
        # would leave a short transcript that the rest of the pipeline would silently consume.
        return _count_lines(jsonl) == meta.get("n_words")
    if token == "utterances":
        meta_path, jsonl = os.path.join(d, UTT_META), os.path.join(d, UTT_JSONL)
        if not (os.path.isfile(meta_path) and os.path.isfile(jsonl)):
            return False
        try:
            with open(meta_path) as f:
                meta = json.load(f)
        except (OSError, json.JSONDecodeError):
            return False
        # Same reasoning as `asr` above: an interrupted write leaves a short file that would be
        # rendered by Phase 25 with no sign that the end of the lecture is missing.
        return _count_lines(jsonl) == meta.get("n_utterances")
    if token == "slides":
        meta_path, js = os.path.join(d, SLIDES_META), os.path.join(d, SLIDES_JSON)
        if not (os.path.isfile(meta_path) and os.path.isfile(js)):
            return False
        try:
            with open(meta_path) as f:
                meta = json.load(f)
            with open(js) as f:
                payload = json.load(f)
        except (OSError, json.JSONDecodeError):
            return False
        # Reconcile both ways: the record's own count against its list, and against the run record.
        # A partially written slides.json is worse than none, since Phase 16 would attach speech to
        # a truncated set of windows and the missing tail of the lecture would simply not exist.
        return (len(payload.get("slides") or ()) == payload.get("n_slides")
                == meta.get("n_slides"))
    # Stages without a handler yet: fall back to "holds any file".
    return bool(runctx.existing_artifacts(results_dir).get(token))


def _count_lines(path):
    n = 0
    with open(path, "rb") as f:
        while (chunk := f.read(1 << 20)):
            n += chunk.count(b"\n")
    return n


def _read_frames_index(results_dir):
    path = os.path.join(results_dir, stages.BY_TOKEN["frames"].dirname, FRAMES_INDEX)
    if not os.path.isfile(path):
        raise StageError(
            f"ocr: {FRAMES_INDEX} is missing, so there is no frame-to-timestamp map to read.\n"
            f"Run the frames stage first:  --stages frames")
    with open(path) as f:
        return json.load(f)


# ----------------------------- audio (Phase 3) -----------------------------

def run_audio(ctx):
    """Extract the audio track to 16 kHz mono flac, per config.

    Normally the source is the downloaded video. `ctx["audio_fallback"]` names an audio file to use
    instead **when the video is absent**, which exists for one case: Phase 6b fetches 41 train
    videos from YouTube and some will fail, while M3AV ships a `.flac` for every recording. Without
    the fallback a failed download would cost the transcript as well as the OCR, for a reason that has
    nothing to do with the data. Frames and OCR still need the video and are simply not produced.

    The fallback is **never** preferred over the video when both exist, so a recording that downloads
    cleanly is processed exactly as the original 11 were, and `source_kind` in the run record says
    which path was taken so no later phase has to guess.
    """
    cfg = ctx["cfg"]
    a = cfg.audio or {}
    sr, ch, codec = int(a.get("sample_rate")), int(a.get("channels")), str(a.get("codec"))
    d = stage_dir(ctx, "audio")
    out_path = os.path.join(d, f"{AUDIO_NAME}.{codec}")
    tmp_path = os.path.join(d, f".{AUDIO_NAME}.tmp.{codec}")

    src, source_kind = ctx.get("video_path"), "video"
    if not (src and os.path.isfile(src)):
        fallback = ctx.get("audio_fallback")
        if not (fallback and os.path.isfile(fallback)):
            raise StageError(
                f"audio: no video at {src!r} and no usable audio_fallback "
                f"({fallback!r}); run --stages fetch first")
        src, source_kind = fallback, "audio_fallback"

    _fresh_dir(d)
    cmd = ["ffmpeg", "-v", "error", "-y", "-i", src,
           "-vn", "-ac", str(ch), "-ar", str(sr), "-c:a", codec, tmp_path]
    _run_ffmpeg(cmd, "audio")
    if not os.path.isfile(tmp_path) or os.path.getsize(tmp_path) == 0:
        raise StageError("audio: ffmpeg reported success but produced no output")
    os.replace(tmp_path, out_path)          # atomic: a truncated file is never named audio.flac

    info = probe(out_path, "audio")
    if info.get("sample_rate") != sr or info.get("channels") != ch:
        raise StageError(f"audio: asked for {sr} Hz / {ch} ch but produced "
                         f"{info.get('sample_rate')} Hz / {info.get('channels')} ch")
    payload = {
        "stage": "audio", "source_video": src, "source_kind": source_kind, "output": out_path,
        "command": " ".join(shlex.quote(c) for c in cmd),
        "requested": {"sample_rate": sr, "channels": ch, "codec": codec},
        "produced": info, "sha256": sha256_file(out_path),
        "written_at": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    _finish(ctx, "audio", payload, AUDIO_META)
    return {"status": "ok", "duration_s": info["duration_s"],
            "sample_rate": info.get("sample_rate"), "bytes": info["size_bytes"]}


# ----------------------------- frames (Phase 4) -----------------------------

_SHOWINFO = re.compile(r"\bn:\s*(\d+)\b.*?\bpts_time:\s*([0-9.]+)")


def _parse_showinfo_pts(stderr):
    """Presentation timestamps of the frames the fps filter emitted, in output order.

    Read from ffmpeg's own `showinfo` output, so the frame-to-time mapping is measured rather than
    inferred from the filename. Returns a list indexed by output frame number.
    """
    by_n = {}
    for line in (stderr or "").splitlines():
        m = _SHOWINFO.search(line)
        if m:
            by_n[int(m.group(1))] = float(m.group(2))
    if not by_n:
        raise StageError("frames: ffmpeg emitted no showinfo timestamps; cannot verify the "
                         "frame-to-time mapping, and guessing it would corrupt every slide interval")
    missing = set(range(max(by_n) + 1)) - set(by_n)
    if missing:
        raise StageError(f"frames: showinfo skipped frame numbers {sorted(missing)[:5]}")
    return [by_n[i] for i in range(max(by_n) + 1)]

def run_frames(ctx):
    """Sample frames at `frames.fps`, then write the index that maps each frame to its timestamp."""
    cfg = ctx["cfg"]
    fr = cfg.frames or {}
    fps, ext, quality = float(fr.get("fps")), str(fr.get("format")), int(fr.get("jpeg_quality"))
    d = stage_dir(ctx, "frames")

    _fresh_dir(d)
    pattern = os.path.join(d, f"%06d.{ext}")
    # `showinfo` makes ffmpeg print each emitted frame's real presentation timestamp, so the index
    # carries MEASURED times rather than the assumption that frame N sits at (N-1)/fps. Every slide
    # interval downstream is expressed in these timestamps, so an off-by-one here would shift every
    # boundary by a second and would not surface until Phase 9 disagreed with gold inexplicably.
    cmd = ["ffmpeg", "-v", "info", "-y", "-i", ctx["video_path"],
           "-vf", f"fps={fps:g},showinfo", "-q:v", str(quality), "-vsync", "0", pattern]
    out = _run_ffmpeg(cmd, "frames")

    names = sorted(n for n in os.listdir(d) if n.endswith(f".{ext}") and not n.startswith("."))
    if not names:
        raise StageError("frames: ffmpeg reported success but produced no frames")

    pts = _parse_showinfo_pts(out.stderr)
    if len(pts) != len(names):
        raise StageError(f"frames: ffmpeg emitted {len(names)} files but reported {len(pts)} "
                         f"frame timestamps; refusing to guess the mapping")

    total_bytes = 0
    frames = []
    for i, name in enumerate(names):
        size = os.path.getsize(os.path.join(d, name))
        total_bytes += size
        frames.append({"file": name, "t": round(pts[i], 3), "bytes": size})

    video = probe(ctx["video_path"], "frames")
    # Frames land at t = 0, 1/fps, ... up to the last whole interval inside the duration, so a
    # 948.93 s video at 1 fps yields 949 frames (t=0..948), not 948.
    expected = math.floor(video["duration_s"] * fps) + 1
    payload = {
        "stage": "frames", "source_video": ctx["video_path"],
        "command": " ".join(shlex.quote(c) for c in cmd),
        "fps": fps, "format": ext, "jpeg_quality": quality,
        "count": len(frames), "bytes": total_bytes,
        "video_duration_s": video["duration_s"], "expected_count": expected,
        "count_delta": len(frames) - expected,
        "written_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "frames": frames,
    }
    _finish(ctx, "frames", payload, FRAMES_INDEX)
    return {"status": "ok", "count": len(frames), "bytes": total_bytes,
            "count_delta": payload["count_delta"]}


# ----------------------------- ocr (Phase 6) -----------------------------
#
# PaddleOCR cannot be installed alongside this env's torch stack, so the stage crosses the conda
# boundary by SUBPROCESS. `pipeline.run` must stay import-light (Phase 1 non-negotiable), and
# `pipeline/ocr_worker.py` is the only module that imports paddleocr. Nothing below imports it.

ENGINE_KEYS = ("ocr_version", "lang", "device", "use_doc_orientation_classify",
               "use_doc_unwarping", "use_textline_orientation")


def _ocr_engine_spec(cfg):
    """The engine arguments, read from config with no defaults filled in.

    A missing key is an error rather than a silent default: the whole point of pinning
    `ocr_version` is that the library's own default moves between releases, so falling back to it
    here would defeat the pin exactly when someone forgot to set it.
    """
    o = cfg.ocr or {}
    missing = [k for k in ENGINE_KEYS if o.get(k) is None]
    if missing:
        raise StageError(
            f"ocr: config block `ocr:` is missing {', '.join(missing)}. "
            f"Every engine argument is explicit on purpose, see pipeline/config.yaml.")
    return {k: o[k] for k in ENGINE_KEYS}


def _check_ocr_interpreter(python, worker_cmd_base):
    """Verify the OCR interpreter exists and really has paddleocr, before any frame is processed.

    Failing here costs a second. Failing after 40 minutes of fan-out does not, and a silent
    fallback to the current interpreter would be worse than either: `m3av-a11y` has no paddleocr,
    so the fallback would either crash confusingly or, if one were ever installed there, quietly
    run a different engine than the one recorded.
    """
    if not python:
        raise StageError("ocr: config `ocr.python` is not set. It must name the interpreter of the "
                         "conda env that has paddleocr, for example "
                         "/root/miniconda3/envs/ocr-paddle/bin/python")
    if not (os.path.isfile(python) and os.access(python, os.X_OK)):
        raise StageError(
            f"ocr: `ocr.python` is not an executable file: {python}\n"
            f"Create the env if it is missing:\n"
            f"  conda create -n ocr-paddle python=3.10 -y && "
            f"conda run -n ocr-paddle pip install paddlepaddle==3.1.0 paddleocr==3.7.0")
    out = subprocess.run(worker_cmd_base + ["--probe"], capture_output=True, text=True, timeout=300)
    if out.returncode != 0:
        tail = (out.stderr or out.stdout or "").strip().splitlines()[-5:]
        raise StageError(
            f"ocr: {python} cannot run the worker (paddleocr missing or broken):\n  "
            + "\n  ".join(tail))
    try:
        return json.loads(out.stdout.strip().splitlines()[-1])
    except (json.JSONDecodeError, IndexError) as e:
        raise StageError(f"ocr: worker --probe returned unparseable output: {out.stdout!r}") from e


def _wait_for_workers(procs, part_paths, log_paths, total, log_every_s=60):
    """Wait for every worker, reporting progress from the part files as they grow.

    Progress is counted from lines already on disk rather than from anything the workers report, so
    it stays honest if one of them stalls. Worker output goes to log FILES, never to pipes: paddle
    prints a line per frame, and a full pipe buffer would deadlock every worker with no diagnosis.
    """
    started = time.time()
    last_report = 0.0
    while any(p.poll() is None for p in procs):
        elapsed = time.time() - started
        if elapsed - last_report >= log_every_s:
            last_report = elapsed
            written = sum(_count_lines(p) for p in part_paths if os.path.isfile(p))
            rate = written / elapsed if elapsed else 0
            eta = (total - written) / rate if rate else float("inf")
            print(f"  ocr: {written}/{total} frames, {rate:.1f} frames/s, "
                  f"eta {eta / 60:.1f} min", flush=True)
        if elapsed > OCR_TIMEOUT_S:
            for p in procs:
                p.kill()
            raise StageError(f"ocr: workers exceeded {OCR_TIMEOUT_S}s; killed")
        time.sleep(2)

    failures = []
    for i, p in enumerate(procs):
        if p.returncode == 0:
            continue
        tail = []
        if os.path.isfile(log_paths[i]):
            with open(log_paths[i], errors="replace") as f:
                tail = f.read().strip().splitlines()[-6:]
        failures.append(f"worker {i} exited {p.returncode}:\n    " + "\n    ".join(tail))
    if failures:
        raise StageError(f"ocr: {len(failures)} of {len(procs)} workers failed\n  "
                         + "\n  ".join(failures))


def _merge_shards(shard_paths, order, out_path):
    """Merge the shard files into one JSONL in frame order, and report per-frame timings.

    Sorting by the frame's position in `frames.index.json` is what makes the output independent of
    which worker finished first. Two runs with different worker counts must produce the same file,
    and a run whose output order depended on process scheduling would not be reproducible.
    """
    rank = {name: i for i, name in enumerate(order)}
    records, timings = [], []
    for path in shard_paths:
        if not os.path.isfile(path):
            raise StageError(f"ocr: worker shard missing after a successful run: {path}")
        with open(path) as f:
            for line_no, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError as e:
                    raise StageError(f"ocr: {path} line {line_no} is not valid JSON: {e}") from e
                if rec["file"] not in rank:
                    raise StageError(f"ocr: worker returned a frame not in the index: {rec['file']}")
                timings.append(rec.pop("ocr_s", None))
                records.append(rec)

    if len(records) != len(order):
        raise StageError(f"ocr: workers produced {len(records)} records for {len(order)} frames")
    seen = {r["file"] for r in records}
    if len(seen) != len(records):
        raise StageError("ocr: workers produced duplicate frames; the shard striding is wrong")
    records.sort(key=lambda r: rank[r["file"]])

    tmp = out_path + ".tmp"
    with open(tmp, "w") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    os.replace(tmp, out_path)
    return records, [t for t in timings if t is not None]


def _block_stats(records, timings):
    """The distribution Phase 7 needs to set minIB and maxIB, computed once while the data is here."""
    counts = sorted(r["n_blocks"] for r in records)
    confs = [b["conf"] for r in records for b in r["blocks"] if b.get("conf") is not None]
    n = len(counts)

    def pct(xs, p):
        return round(sorted(xs)[min(len(xs) - 1, int(p / 100 * len(xs)))], 4) if xs else None

    return {
        "frames": n,
        "blocks_total": sum(counts),
        "blocks_per_frame": {
            "mean": round(sum(counts) / n, 2) if n else 0,
            "min": counts[0] if n else 0, "max": counts[-1] if n else 0,
            "p05": pct(counts, 5), "p25": pct(counts, 25), "median": pct(counts, 50),
            "p75": pct(counts, 75), "p95": pct(counts, 95), "p99": pct(counts, 99),
        },
        "empty_frames": sum(1 for c in counts if c == 0),
        "empty_frame_rate": round(sum(1 for c in counts if c == 0) / n, 4) if n else 0,
        "confidence": {
            "n": len(confs),
            "mean": round(sum(confs) / len(confs), 4) if confs else None,
            "p05": pct(confs, 5), "median": pct(confs, 50), "p95": pct(confs, 95),
            "below_0.5": sum(1 for c in confs if c < 0.5),
            "below_0.8": sum(1 for c in confs if c < 0.8),
        },
        "per_frame_seconds": {
            "mean": round(sum(timings) / len(timings), 3) if timings else None,
            "median": pct(timings, 50), "p95": pct(timings, 95),
            "max": round(max(timings), 3) if timings else None,
        },
    }


def run_ocr(ctx):
    """Run PaddleOCR over every sampled frame, writing one unfiltered record per frame.

    Every detected block is written at full precision, including frames with no text at all. The
    OCR pass is the expensive step and Phase 7's filtering thresholds are still an open decision,
    so filtering here would make every threshold experiment cost another full pass.
    """
    cfg = ctx["cfg"]
    o = cfg.ocr or {}
    if str(o.get("engine")) != "paddleocr":
        raise StageError(f"ocr: config `ocr.engine` is {o.get('engine')!r}; this stage implements "
                         f"paddleocr only. Phase 10 adds the formula engine as a separate stage.")

    spec = _ocr_engine_spec(cfg)
    python = o.get("python")
    n_workers_cfg = int(o.get("workers") or 1)

    index = _read_frames_index(ctx["results_dir"])
    frames = index.get("frames") or []
    if not frames:
        raise StageError(f"ocr: {FRAMES_INDEX} lists no frames. Re-run the frames stage.")
    frames_dir = os.path.join(ctx["results_dir"], stages.BY_TOKEN["frames"].dirname)

    d = stage_dir(ctx, "ocr")
    _fresh_dir(d)
    shard_dir = os.path.join(d, OCR_SHARD_DIR)
    os.makedirs(shard_dir, exist_ok=True)

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cmd_base = [python, "-m", "pipeline.ocr_worker"]
    versions = _check_ocr_interpreter(python, cmd_base)

    n_workers = max(1, min(n_workers_cfg, len(frames)))
    engine_json = json.dumps(spec, sort_keys=True)
    env = dict(os.environ, PYTHONPATH=repo_root, OMP_NUM_THREADS="1")

    started = time.time()
    procs, shard_paths, part_paths, log_paths, log_handles = [], [], [], [], []
    for i in range(n_workers):
        shard = os.path.join(shard_dir, f"shard-{i:03d}.jsonl")
        log_path = os.path.join(shard_dir, f"shard-{i:03d}.log")
        shard_paths.append(shard)
        part_paths.append(shard + ".part")      # what the worker grows; renamed when complete
        log_paths.append(log_path)
        cmd = cmd_base + ["--index", os.path.join(frames_dir, FRAMES_INDEX),
                          "--frames-dir", frames_dir, "--out", shard,
                          "--shard", str(i), "--shards", str(n_workers),
                          "--engine", engine_json]
        handle = open(log_path, "w")
        log_handles.append(handle)
        procs.append(subprocess.Popen(cmd, cwd=repo_root, env=env,
                                      stdout=handle, stderr=subprocess.STDOUT))
    print(f"  ocr: {len(frames)} frames across {n_workers} workers ({spec['ocr_version']}, "
          f"{spec['device']})", flush=True)
    try:
        _wait_for_workers(procs, part_paths, log_paths, len(frames))
    finally:
        for handle in log_handles:
            handle.close()

    out_path = os.path.join(d, OCR_JSONL)
    records, timings = _merge_shards(shard_paths, [f["file"] for f in frames], out_path)
    wall = time.time() - started
    shutil.rmtree(shard_dir, ignore_errors=True)

    stats = _block_stats(records, timings)
    example_cmd = cmd_base + ["--index", "<frames.index.json>", "--frames-dir", "<01_frames>",
                              "--out", "<shard>", "--shard", "<i>", "--shards", str(n_workers),
                              "--engine", engine_json]
    payload = {
        "stage": "ocr", "engine": "paddleocr", "engine_spec": spec,
        "interpreter": python, "versions": versions, "workers": n_workers,
        "worker_command": " ".join(shlex.quote(c) for c in example_cmd),
        "count": len(records), "frames_index_count": index.get("count"),
        "wall_clock_s": round(wall, 1),
        "frames_per_s": round(len(records) / wall, 2) if wall else None,
        "filtering": "none: every block written, including zero-block frames. Phase 7 filters.",
        "stats": stats,
        "output": out_path, "bytes": os.path.getsize(out_path),
        "sha256": sha256_file(out_path),
        "written_at": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    _finish(ctx, "ocr", payload, OCR_META)
    return {"status": "ok", "frames": len(records), "blocks": stats["blocks_total"],
            "empty": stats["empty_frames"], "wall_s": round(wall, 1),
            "frames_per_s": payload["frames_per_s"]}


# --------------------------------------------------------------------------- asr (Phase 14)

ASR_JSONL = "words.jsonl"
ASR_META = "asr.meta.json"
ASR_ARMS_DIR = "arms"


def _asr_versions():
    import torch
    import transformers
    return {"transformers": transformers.__version__, "torch": torch.__version__,
            "cuda": torch.version.cuda}


def run_asr(ctx, config_name=None, out_dir=None):
    """Transcribe one lecture to words with timestamps.

    One pass, no biasing: contextual ASR is parked (specs/parked-components.md). The transcript this
    writes is what Stage D fuses formulas into and what every reported WER is computed on, so there
    is nothing downstream to repair its errors.

    `config_name` and `out_dir` exist so the baseline runs reuse this exact code path and land in the
    same schema under `arms/<config>/`. A single scorer then reads every configuration without a
    special case, which is what makes the comparison a comparison.
    """
    import numpy as np
    import soundfile as sf
    import torch

    from . import asr_models, chunker

    cfg = ctx["cfg"]
    a = cfg.asr or {}
    name = config_name or str(a.get("model") or "parakeet_tdt_v3")
    seed = int(a.get("seed") or 1234)

    audio_dir = os.path.join(ctx["results_dir"], stages.BY_TOKEN["audio"].dirname)
    audio_path = os.path.join(audio_dir, f"{AUDIO_NAME}.flac")
    if not os.path.isfile(audio_path):
        raise StageError(f"asr: {audio_path} is missing. Run the audio stage first.")

    dest = out_dir or stage_dir(ctx, "asr")
    os.makedirs(dest, exist_ok=True)

    chunks = chunker.plan_chunks(audio_path, {"asr": a})
    speech = chunker.speech_seconds(audio_path, float(a.get("silence_floor_ratio") or 0.02))

    torch.manual_seed(seed)
    backend = asr_models.load(name)

    samples, sr = sf.read(audio_path, dtype="float32", always_2d=False)
    if samples.ndim > 1:
        samples = samples.mean(axis=1)

    t_start = time.time()
    per_chunk = []
    for ch in chunks:
        lo, hi = int(ch.start_s * sr), int(ch.end_s * sr)
        per_chunk.append(backend.transcribe(np.ascontiguousarray(samples[lo:hi]), sr))

    words = chunker.rejoin(per_chunk, chunks)
    words, repairs = _repair_gaps(backend, samples, sr, words, audio_path, a, chunks)
    wall = time.time() - t_start
    out_path = os.path.join(dest, ASR_JSONL)
    with open(out_path, "w") as f:
        for w in words:
            f.write(json.dumps(w) + "\n")

    covered = _union_seconds([(w["t0"], w["t1"]) for w in words])
    payload = {
        "rec": ctx.get("rec") or os.path.basename(ctx["results_dir"]),
        "config": name,
        "model_id": backend.model_id,
        "model_revision": getattr(backend, "revision", None),
        "versions": _asr_versions(),
        "seed": seed,
        "decoding": {"strategy": "greedy", "num_beams": 1, "do_sample": False},
        "prompt": backend.prompt,
        "audio_duration_s": speech["duration_s"],
        "speech_s": speech["speech_s"],
        "silence_s": speech["silence_s"],
        "chunks": [c.as_dict() for c in chunks],
        "chunk_params": {k: a.get(k) for k in
                         ("chunk_max_s", "chunk_target_s", "chunk_search_s")},
        "n_words": len(words),
        "repairs": repairs,
        "covered_s": round(covered, 3),
        # The honest coverage number. The union of word spans is NOT it: words are short and the
        # pauses between them are real, so that ratio runs anywhere from 0.5 to above 1.0 and means
        # nothing. What matters is speech-bearing audio that no word explains, which is exactly what
        # the repair loop measures and leaves in `repairs.residual_s`.
        "unexplained_speech_s": repairs["residual_s"],
        "explained_frac_speech": (round(1 - repairs["residual_s"] / speech["speech_s"], 4)
                                  if speech["speech_s"] else None),
        "wall_clock_s": round(wall, 1),
        "rtfx": round(speech["duration_s"] / wall, 1) if wall else None,
        "output": out_path,
        "bytes": os.path.getsize(out_path),
        "sha256": sha256_file(out_path),
        "written_at": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    asr_models.unload(backend)

    if out_dir is None:
        _finish(ctx, "asr", payload, ASR_META)
    else:
        with open(os.path.join(dest, ASR_META), "w") as f:
            json.dump(payload, f, indent=1)
    return {"status": "ok", "config": name, "words": len(words), "chunks": len(chunks),
            "wall_s": round(wall, 1), "rtfx": payload["rtfx"]}


def _union_seconds(spans):
    """Total seconds covered by possibly-overlapping [t0, t1] spans, counted once."""
    if not spans:
        return 0.0
    spans = sorted(spans)
    total, cur0, cur1 = 0.0, *spans[0]
    for t0, t1 in spans[1:]:
        if t0 > cur1:
            total += cur1 - cur0
            cur0, cur1 = t0, t1
        else:
            cur1 = max(cur1, t1)
    return total + (cur1 - cur0)


def _chunk_of(chunks, t):
    """Index of the chunk containing time `t`. Repaired words keep a real chunk index rather than
    null, so the seam analysis in validation still sees every word."""
    for ch in chunks:
        if ch.start_s <= t < ch.end_s:
            return ch.i
    return chunks[-1].i


def _repair_gaps(backend, samples, sr, words, audio_path, a, chunks):
    """Re-transcribe speech the first pass left unexplained, and merge it in.

    Why this exists. `parakeet-tdt-0.6b-v3` sometimes **stops emitting words part way through an
    otherwise fine input**, consuming the rest of the audio while predicting only blanks. Measured on
    2026-10-02: `CHI-57172` transcribed whole gives words only to 67.4 s of 234 s, and the same file
    cut at 0..90 s and 0..180 s is fine while 0..120 s and 0..234 s both stop at that same 67.4 s. It
    is not a capacity limit (the ceiling is 2,600 s), not a dtype effect (float32 behaves
    identically), and not monotonic in input length, so it cannot be avoided by choosing a smaller
    chunk size.

    It fails **silently**, which is what makes it dangerous: nothing raises, and the stage would
    otherwise write a quarter of a lecture and report success. That is the same class of defect as
    the OCR engines in Phase 10, which emitted a single token hundreds of times without error.

    The repair is deterministic and bounded: find runs of speech-bearing audio that no word covers,
    re-transcribe exactly those ranges, merge, and repeat while progress is being made. Shrinking the
    input is what makes the retry likely to succeed, since the failure is input-dependent rather than
    size-dependent. Everything it does is recorded in `asr.meta.json` so a reader can see which parts
    of a transcript came from a second pass.
    """
    import numpy as np

    from . import chunker

    floor = float(a.get("silence_floor_ratio") or 0.02)
    min_run_s = float(a.get("repair_min_run_s") or 8.0)
    max_passes = int(a.get("repair_max_passes") or 3)

    times, speech, _ = chunker.speech_mask(audio_path, floor)
    dur = len(samples) / sr
    log = []
    for p in range(max_passes):
        gaps = chunker.unexplained_speech(times, speech, words, 0.0, dur, min_run_s=min_run_s)
        if not gaps:
            break
        before = len(words)
        added = 0
        for lo, hi in gaps:
            seg = np.ascontiguousarray(samples[int(lo * sr):int(hi * sr)])
            if len(seg) < sr:                       # under a second is not worth a pass
                continue
            got = backend.transcribe(seg, sr)
            for w in got:
                t0 = round(w["t0"] + lo, 3)
                words.append({"w": w["w"], "t0": t0, "t1": round(w["t1"] + lo, 3),
                              "chunk": _chunk_of(chunks, t0), "conf": w.get("conf")})
            added += len(got)
        words.sort(key=lambda w: (w["t0"], w["t1"]))
        log.append({"pass": p + 1, "gaps": [[round(x, 1), round(y, 1)] for x, y in gaps],
                    "gap_s": round(sum(y - x for x, y in gaps), 1),
                    "words_before": before, "words_added": added})
        if added == 0:                              # no progress: stop rather than loop
            break
    residual = chunker.unexplained_speech(times, speech, words, 0.0, dur, min_run_s=min_run_s)
    return words, {"passes": log,
                   "residual_gaps": [[round(x, 1), round(y, 1)] for x, y in residual],
                   "residual_s": round(sum(y - x for x, y in residual), 1)}


# --------------------------------------------------------------------------------------------------
# Phase 15: utterance segmentation. Cut the word stream into navigable units.
# --------------------------------------------------------------------------------------------------

UTT_JSONL = "utterances.jsonl"
UTT_META = "utterances.meta.json"
SLIDES_JSON = "slides.json"
SLIDES_META = "slides.meta.json"
SLIDES_BOUNDARIES = "boundaries.jsonl"
SLIDES_CACHE = "level3_cache.json"


def run_utterances(ctx):
    """Cut `04_asr/words.jsonl` into `05_utterances/utterances.jsonl`.

    CPU only, about a second per lecture, no model and no audio. The rules live in
    `pipeline/segmenter.py`; this function is I/O, reconciliation and the run record.

    It refuses to write a file that violates `validation.md`'s V1 to V5, because a malformed
    utterance file is worse than a missing one: Phase 25 would render it and nobody would know.
    """
    from pipeline import segmenter

    cfg = ctx["cfg"]
    u = cfg.utterances or {}
    if not u:
        raise StageError("config has no `utterances:` block; see "
                         "specs/2026-10-05-utterance-segmentation/plan.md task group 1")
    cap_s = float(u["cap_s"])

    asr_dir = os.path.join(ctx["results_dir"], stages.BY_TOKEN["asr"].dirname)
    words_path = os.path.join(asr_dir, ASR_JSONL)
    meta_path = os.path.join(asr_dir, ASR_META)
    if not os.path.isfile(words_path):
        raise StageError(f"no transcript at {words_path}; run --stages asr first")

    with open(words_path) as f:
        words = [json.loads(line) for line in f if line.strip()]

    # Reconcile against the ASR run record, the same check `is_complete` makes for that stage. A
    # transcript truncated by an interrupted write must not be silently segmented.
    asr_meta = {}
    if os.path.isfile(meta_path):
        try:
            with open(meta_path) as f:
                asr_meta = json.load(f)
        except (OSError, json.JSONDecodeError):
            asr_meta = {}
    if asr_meta.get("n_words") is not None and asr_meta["n_words"] != len(words):
        raise StageError(
            f"{ASR_JSONL} holds {len(words)} words but {ASR_META} records "
            f"{asr_meta['n_words']}. The transcript is incomplete; re-run --stages asr.")

    t_start = time.time()
    utterances = segmenter.plan_utterances(words, u)
    wall = time.time() - t_start

    bad = segmenter.check_invariants(words, utterances, cap_s)
    if bad:
        raise StageError("segmentation violated its own invariants, refusing to write:\n  "
                         + "\n  ".join(bad[:10]))

    dest = stage_dir(ctx, "utterances")
    _fresh_dir(dest)
    out_path = os.path.join(dest, UTT_JSONL)
    with open(out_path, "w") as f:
        for utt in utterances:
            f.write(json.dumps(utt.as_record(), ensure_ascii=False) + "\n")

    payload = {
        "rec": ctx.get("rec") or os.path.basename(ctx["results_dir"]),
        "config": {k: u.get(k) for k in ("cap_s", "sentence_enders", "strip_trailing")},
        "n_words": len(words),
        **segmenter.summarize(utterances, cap_s),
        # Copied forward from the ASR stage, not recomputed. This stage CANNOT detect a transcript
        # that is missing speech, because it never opens the audio: thirty seconds of lost words
        # look exactly like thirty seconds in which nobody spoke. Anyone judging whether these
        # utterances cover the lecture needs this number, so it travels with them.
        "asr_unexplained_speech_s": asr_meta.get("unexplained_speech_s"),
        "audio_duration_s": asr_meta.get("audio_duration_s"),
        "versions": {"python": platform.python_version(),
                     "segmenter_sha256": sha256_file(segmenter.__file__)},
        "seed": cfg.seed,
        "wall_clock_s": round(wall, 3),
        "output": out_path,
        "bytes": os.path.getsize(out_path),
        "sha256": sha256_file(out_path),
        "written_at": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    _finish(ctx, "utterances", payload, UTT_META)
    return {"status": "ok", "words": len(words), "utterances": len(utterances),
            "forced_frac": payload["forced_frac"], "wall_s": payload["wall_clock_s"]}


def _frames_for_slides(results_dir, ctx):
    """Load `02_ocr/frames_ocr.jsonl` in time order, with each frame's image path attached.

    The image path is needed only by level 3, which is shown the pictures, but it is attached here
    so the cascade never has to know how the results tree is laid out.
    """
    ocr_dir = os.path.join(results_dir, stages.BY_TOKEN["ocr"].dirname)
    frames_dir = os.path.join(results_dir, stages.BY_TOKEN["frames"].dirname)
    path = os.path.join(ocr_dir, OCR_JSONL)
    if not os.path.isfile(path):
        raise StageError(f"no OCR at {path}; run --stages ocr first")
    frames = []
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            row["path"] = os.path.join(frames_dir, row["file"])
            frames.append(row)
    frames.sort(key=lambda r: float(r["t"]))
    return frames


def run_align(ctx):
    """Phase 16: assign each word to the slide window containing its midpoint.

    Pure CPU and seconds of work, so it has no environment requirement of its own. The rule and
    the reasons live in `pipeline/window_speech.py`.
    """
    from pipeline import window_speech as WS

    out_dir = stage_dir(ctx, "align")
    _fresh_dir(out_dir)
    stats = WS.build(ctx["results_dir"], out_dir)
    _finish(ctx, "align", stats, "align.meta.json")
    return stats


def run_fusion(ctx):
    """Phase 21: select the discussed formulas, resolve each quotation, splice.

    The torch environment, and a GPU large enough for Qwen2.5-32B-Instruct:

        HF_HOME=/workspace/storage/hf-cache \\
        /root/miniconda3/envs/ocr-mineru-gpu/bin/python -m pipeline.run --video V \\
            --stages fusion

    The configuration is named by key in `pipeline/fusion_stage.py` and resolved through
    `eval_placement.CONFIGS`, so the framework runs the model and prompt the paper reports.
    """
    from pipeline import fusion_stage as FU

    out_dir = stage_dir(ctx, "fusion")
    _fresh_dir(out_dir)
    os.makedirs(os.path.join(out_dir, "raw_selector"), exist_ok=True)
    stats = FU.run(ctx["results_dir"], out_dir)
    _finish(ctx, "fusion", stats, "fusion.meta.json")
    return {k: stats[k] for k in ("n_windows_with_formulas", "n_candidates", "n_placed",
                                  "n_fabricated", "wall_s") if k in stats}


def run_formula_crops(ctx):
    """Phase 20, stage 1: crop formula regions from each slide window's keyframe.

    Must run in the paddle environment, because `PP-DocLayout_plus-L` has no GPU build here:

        PADDLE_PDX_CACHE_HOME=/workspace/storage/paddlex_cache \
        PADDLE_PDX_MODEL_SOURCE=huggingface PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True \
        /root/miniconda3/envs/ocr-paddlevl/bin/python -m pipeline.run --video V \
            --stages formula_crops

    The rule is the evaluation's, imported rather than restated; see `pipeline/formula_extract.py`.
    """
    from pipeline import formula_extract as F

    out_dir = stage_dir(ctx, "formula_crops")
    _fresh_dir(out_dir)
    rec = ctx.get("rec") or os.path.basename(ctx["results_dir"])
    payload = F.crops(ctx["results_dir"], rec, out_dir)
    _finish(ctx, "formula_crops", payload, "crops.meta.json")
    return {"windows": payload["n_windows"], "candidates": payload["n_candidates"],
            "fallback_windows": payload["n_fallback_windows"],
            "wall_s": payload["stage_crops_wall_s"]}


def run_formulas(ctx):
    """Phase 20, stage 2: read the crops to LaTeX with PaddleOCR-VL.

    Must run in the torch environment, which is why this is a separate stage from the crops:

        HF_HOME=/workspace/storage/hf-cache \
        /root/miniconda3/envs/ocr-mineru-gpu/bin/python -m pipeline.run --video V \
            --stages formulas
    """
    from pipeline import formula_extract as F

    out_dir = stage_dir(ctx, "formulas")
    _fresh_dir(out_dir)
    payload = F.recognize(stage_dir(ctx, "formula_crops"), out_dir)
    _finish(ctx, "formulas", payload, "formulas.meta.json")
    return {"windows": payload["n_windows"], "crops": payload["n_candidates"],
            "seconds_per_crop": payload["seconds_per_crop"],
            "wall_s": payload["stage_recognize_wall_s"]}


def run_slides(ctx):
    """Phase 8: cut `02_ocr/frames_ocr.jsonl` into slide windows that tile the lecture.

    Spec: `specs/2026-10-07-slide-windows/`. The rules live in `pipeline/windows.py`,
    `framehash.py`, `slidetext.py` and `vlm_boundary.py`; this function is I/O, reconciliation and
    the run record, exactly as `run_utterances` is for the segmenter.

    It refuses to write anything if `check_invariants` returns a violation, because a window set
    with a gap in it loses speech silently: `fusion/window_map.py` assigns utterances by temporal
    midpoint, and one that matches no window is simply absent from the released record.
    """
    import numpy as np                                   # noqa: F401 - used via framehash

    from pipeline import framehash, slidetext, vlm_boundary, windows as W

    cfg = ctx["cfg"]
    sl = cfg.slides or {}
    if not sl:
        raise StageError("config has no `slides:` block; see "
                         "specs/2026-10-07-slide-windows/plan.md task group 1")
    for key in ("slides.hash_threshold", "slides.text.containment_threshold",
                "slides.text.similarity_low", "slides.text.similarity_high"):
        pconfig.require(cfg, key, phase="task group 6, the mls-dev calibration")

    results_dir = ctx["results_dir"]
    rec = ctx.get("rec") or os.path.basename(results_dir)
    frames = _frames_for_slides(results_dir, ctx)

    # Reconcile against the OCR run record, the same check `is_complete` makes for that stage.
    ocr_meta = {}
    ocr_meta_path = os.path.join(results_dir, stages.BY_TOKEN["ocr"].dirname, OCR_META)
    if os.path.isfile(ocr_meta_path):
        try:
            with open(ocr_meta_path) as f:
                ocr_meta = json.load(f)
        except (OSError, json.JSONDecodeError):
            ocr_meta = {}
    if ocr_meta.get("count") is not None and ocr_meta["count"] != len(frames):
        raise StageError(
            f"{OCR_JSONL} holds {len(frames)} frames but {OCR_META} records {ocr_meta['count']}. "
            "The OCR pass is incomplete; re-run --stages ocr.")

    # The audio duration fixes the end of the last window, so a missing ASR run record is fatal
    # rather than something to guess around: a window ending at the last FRAME would leave the
    # closing seconds of the lecture uncovered, and those are the ones most often lost.
    asr_meta_path = os.path.join(results_dir, stages.BY_TOKEN["asr"].dirname, ASR_META)
    if not os.path.isfile(asr_meta_path):
        raise StageError(f"no {ASR_META}; the last window's end comes from audio_duration_s, so "
                         "run --stages asr first")
    with open(asr_meta_path) as f:
        asr_meta = json.load(f)
    audio_duration_s = asr_meta.get("audio_duration_s")
    if not audio_duration_s:
        raise StageError(f"{ASR_META} has no audio_duration_s")

    t_start = time.time()
    bits = [framehash.frame_bits(f["path"], int(sl["hash_grid"]),
                                 int(sl.get("hash_draft_divisor", 4))) for f in frames]
    hash_s = time.time() - t_start

    level3 = sl.get("level3") or {}
    adjudicator = None
    if level3.get("enabled"):
        model = pconfig.require(cfg, "slides.level3.model", phase="task group 4")
        adjudicator = vlm_boundary.Adjudicator(
            model, revision=level3.get("revision"), seed=int(level3.get("seed", 0)),
            cache_path=os.path.join(ctx["results_dir"],
                                    stages.BY_TOKEN["slides"].dirname, SLIDES_CACHE))

    cands, eligible, elig_info, timings = W.decide(frames, bits, sl, adjudicator=adjudicator)
    timings["level1"] += hash_s
    slides = W.build(rec, frames, cands, eligible, audio_duration_s)
    wall = time.time() - t_start

    bad = W.check_invariants(rec, slides, frames, audio_duration_s)
    if bad:
        raise StageError("the window set violated its own invariants, refusing to write:\n  "
                         + "\n  ".join(bad[:10]))

    guard, guard_reason, spm = W.degeneracy(slides, audio_duration_s, sl.get("guard"))
    if guard == "refused":
        raise StageError(f"degeneracy guard refused this lecture: {guard_reason}")

    dest = stage_dir(ctx, "slides")
    _fresh_dir(dest)
    if adjudicator is not None:
        adjudicator.cache.path = os.path.join(dest, SLIDES_CACHE)
        adjudicator.cache.dirty = True
        adjudicator.cache.save()

    out_path = os.path.join(dest, SLIDES_JSON)
    with open(out_path, "w") as f:
        json.dump({"rec": rec,
                   "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
                   "n_slides": len(slides),
                   "audio_duration_s": audio_duration_s,
                   "slides": slides}, f, indent=1, ensure_ascii=False)

    bpath = os.path.join(dest, SLIDES_BOUNDARIES)
    with open(bpath, "w") as f:
        for c in cands:
            f.write(json.dumps(c.as_record(frames), ensure_ascii=False) + "\n")

    # One image per window, 2026-10-11. `slide_imgs/` has existed since Phase 1 and nothing ever
    # wrote to it, so a run left only raw frames: no way to see what a window actually showed
    # without resolving its keyframe by hand. The frame is the last one strictly inside the
    # window, `windows.keyframe_index`, which is the same rule the formula detector reads.
    img_dir = os.path.join(dest, "slide_imgs")
    os.makedirs(img_dir, exist_ok=True)
    n_imgs = 0
    for sl_rec in slides:
        src = os.path.join(results_dir, stages.BY_TOKEN["frames"].dirname,
                           frames[W.keyframe_index(frames, sl_rec["end"])]["file"])
        if os.path.isfile(src):
            shutil.copyfile(src, os.path.join(img_dir, f"{sl_rec['name']}.jpg"))
            n_imgs += 1

    v3 = collections.Counter(c.level3_verdict for c in cands if c.level3_verdict)
    payload = {
        "rec": rec,
        "n_slides": len(slides),
        "n_slide_images": n_imgs,
        "n_frames": len(frames),
        "audio_duration_s": audio_duration_s,
        "config": {"hash_grid": sl["hash_grid"], "hash_threshold": sl["hash_threshold"],
                   **{k: v for k, v in (sl.get("text") or {}).items()},
                   "level3_enabled": bool(level3.get("enabled")),
                   "level3_model": level3.get("model") if level3.get("enabled") else None},
        "eligibility": elig_info,
        "candidates": {
            "level1": len(cands),
            "after_level2": sum(1 for c in cands if c.boundary or c.level3_verdict),
            "killed_no_text_change": sum(1 for c in cands if c.no_text_change),
            "ineligible": sum(1 for c in cands if not c.eligible),
            "to_level3": sum(1 for c in cands if c.level3_verdict),
            "level3_same": v3.get(vlm_boundary.SAME_SLIDE, 0),
            "level3_new": v3.get(vlm_boundary.NEW_SLIDE, 0),
            "level3_uncertain": v3.get(vlm_boundary.UNCERTAIN, 0),
        },
        "ineligible_frames": sum(1 for e in eligible if not e),
        "slides_per_minute": round(spm, 4),
        "guard": guard,
        "guard_reason": guard_reason,
        "timings_s": {k: round(v, 3) for k, v in timings.items()},
        "prompt": (adjudicator.prompt if adjudicator is not None else None),
        "versions": {"python": platform.python_version(),
                     "windows_sha256": sha256_file(W.__file__),
                     "framehash_sha256": sha256_file(framehash.__file__),
                     "slidetext_sha256": sha256_file(slidetext.__file__)},
        "seed": cfg.seed,
        "wall_clock_s": round(wall, 3),
        "output": out_path,
        "bytes": os.path.getsize(out_path),
        "sha256": sha256_file(out_path),
        "written_at": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    _finish(ctx, "slides", payload, SLIDES_META)
    return {"status": "ok", "frames": len(frames), "slides": len(slides),
            "to_level3": payload["candidates"]["to_level3"], "guard": guard,
            "wall_s": payload["wall_clock_s"]}
