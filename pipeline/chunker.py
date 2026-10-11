"""Split audio that is too long for the ASR model, and rejoin the resulting word lists.

Why this exists at all: `nvidia/parakeet-tdt-0.6b-v3` transcribes at most about 2,600 s of audio in
one call before a CUDA kernel hits a 32-bit indexing overflow. That is measured, not guessed, and the
measurement is in `pipeline/reports/phase-14-env.md`. `MLS-E9A6D` is 3,240 s, so some lectures must
be cut.

The rule, decided 2026-10-02 (`specs/2026-10-02-asr-pass/requirements.md` D2):

  * a file at or under `chunk_max_s` is one chunk and nothing else here runs;
  * otherwise place nominal boundaries every `chunk_target_s`, and move each one to the quietest
    instant within `chunk_search_s` either side of it.

Cutting at the quietest instant is what M3AV's word timestamps bought them for free, measured
straight off the waveform instead. **Chunks do not overlap**, so rejoining is addition and
concatenation: there is no alignment step, no duplicate to remove, and therefore no stitching
heuristic that could silently drop a word.

This module touches no model and needs no GPU, which is what makes it testable on its own.
"""
import dataclasses

import numpy as np
import soundfile as sf

FRAME_S = 0.020          # RMS window for the silence search; 20 ms is one speech frame


@dataclasses.dataclass(frozen=True)
class Chunk:
    """One piece of audio to transcribe, in seconds from the start of the lecture.

    `nominal_s` and `rms_at_cut` describe where the chunk's START came from, and are None for the
    first chunk, whose start is the file's own edge and was not chosen. A loud `rms_at_cut` means the
    quietest instant in the search band was not actually quiet, so the cut probably landed mid-word.
    It is recorded rather than acted on, so the run record shows it.
    """
    i: int
    start_s: float
    end_s: float
    nominal_s: float | None = None
    rms_at_cut: float | None = None

    def as_dict(self):
        return {"i": self.i, "start_s": round(self.start_s, 3), "end_s": round(self.end_s, 3),
                "nominal_s": self.nominal_s,
                "rms_at_cut": None if self.rms_at_cut is None else round(self.rms_at_cut, 8)}


def _rms_curve(samples, sr, t0, t1):
    """RMS energy per 20 ms frame over [t0, t1). Returns (times, rms), both 1-D."""
    a, b = int(t0 * sr), int(t1 * sr)
    seg = samples[a:b]
    n = max(int(FRAME_S * sr), 1)
    nframes = len(seg) // n
    if nframes == 0:
        return np.array([t0]), np.array([float(np.sqrt(np.mean(seg ** 2))) if len(seg) else 0.0])
    frames = seg[:nframes * n].reshape(nframes, n)
    rms = np.sqrt((frames.astype(np.float64) ** 2).mean(axis=1))
    times = t0 + np.arange(nframes) * FRAME_S
    return times, rms


def plan_chunks(audio_path, cfg) -> list[Chunk]:
    """Decide where to cut one lecture. Returns at least one Chunk covering the whole file."""
    asr = cfg["asr"] if isinstance(cfg, dict) else cfg.asr
    max_s = float(asr["chunk_max_s"])
    target_s = float(asr["chunk_target_s"])
    search_s = float(asr["chunk_search_s"])

    info = sf.info(str(audio_path))
    dur = float(info.duration)
    if dur <= max_s:
        return [Chunk(i=0, start_s=0.0, end_s=dur)]

    samples, sr = sf.read(str(audio_path), dtype="float32", always_2d=False)
    if samples.ndim > 1:                       # defensive: the pipeline writes mono
        samples = samples.mean(axis=1)

    # Nominal boundaries every target_s. The last piece absorbs the remainder rather than forming a
    # sliver, unless the remainder is itself longer than target_s.
    cuts = []
    t = target_s
    while dur - t > target_s * 0.5 and t < dur:
        lo, hi = max(t - search_s, 0.0), min(t + search_s, dur)
        times, rms = _rms_curve(samples, sr, lo, hi)
        k = int(np.argmin(rms))
        cuts.append((float(times[k]), t, float(rms[k])))
        t += target_s

    # A cut must not produce a piece longer than the hard ceiling. If the spacing ever allowed that,
    # the plan is wrong and silence is the wrong thing to optimise for.
    bounds = [0.0] + [c[0] for c in cuts] + [dur]
    for a, b in zip(bounds, bounds[1:]):
        assert b - a <= max_s + 1e-6, (
            f"chunk {a:.1f}-{b:.1f}s exceeds chunk_max_s={max_s}; "
            f"chunk_target_s must be <= chunk_max_s - chunk_search_s")

    chunks = [Chunk(i=0, start_s=0.0, end_s=bounds[1])]
    for i, (cut, nominal, rms) in enumerate(cuts, start=1):
        chunks.append(Chunk(i=i, start_s=cut, end_s=bounds[i + 1],
                            nominal_s=round(nominal, 3), rms_at_cut=rms))
    return chunks


def rejoin(per_chunk_words, chunks) -> list[dict]:
    """Shift each chunk's word times into lecture time and concatenate.

    `per_chunk_words[i]` holds dicts with `w`, `t0`, `t1` measured from that chunk's own start.
    Chunks do not overlap, so this is addition then concatenation. The assertion is the cheapest
    possible check that an offset was not forgotten, which is the most likely bug here.
    """
    assert len(per_chunk_words) == len(chunks), "one word list per chunk"
    out = []
    for words, ch in zip(per_chunk_words, chunks):
        for w in words:
            out.append({"w": w["w"],
                        "t0": round(w["t0"] + ch.start_s, 3),
                        "t1": round(w["t1"] + ch.start_s, 3),
                        "chunk": ch.i,
                        "conf": w.get("conf")})
    for a, b in zip(out, out[1:]):
        assert a["t0"] <= b["t0"] + 1e-6, (
            f"word times not monotonic across chunks at {a['w']!r} -> {b['w']!r} "
            f"({a['t0']} > {b['t0']}); a chunk offset was probably not applied")
    return out


def speech_mask(audio_path, floor_ratio=0.02):
    """Per-frame speech/no-speech decision for the whole file.

    Returns (times, speech, frame_s). The threshold is relative to the file's own median frame
    energy, because absolute levels differ per recording, and `floor_ratio` of the median is quiet
    by any reasonable reading.
    """
    samples, sr = sf.read(str(audio_path), dtype="float32", always_2d=False)
    if samples.ndim > 1:
        samples = samples.mean(axis=1)
    times, rms = _rms_curve(samples, sr, 0.0, len(samples) / sr)
    return times, rms > (float(np.median(rms)) * floor_ratio), FRAME_S


def unexplained_speech(times, speech, words, lo, hi, min_run_s=8.0, pad_s=0.5, close_gap_s=1.0):
    """Speech-bearing stretches inside [lo, hi) that no word accounts for.

    This is the measurement that separates the two things a naive coverage number conflates: a
    transcript that stops early, and a recording whose tail is genuinely silent. Only the first is a
    failure, and only the first produces a long run of speech frames with no word over them.

    `pad_s` forgives the half-second either side of a word, so ordinary timestamp slop does not
    manufacture tiny gaps. `close_gap_s` merges unexplained stretches separated by less than a second,
    which is essential rather than cosmetic: see the comment below. `min_run_s` is the shortest merged
    run worth reporting; below it the gap is more likely a pause than a loss.
    """
    covered = np.zeros(len(times), dtype=bool)
    for w in words:
        if w["t1"] < lo or w["t0"] > hi:
            continue
        a = np.searchsorted(times, w["t0"] - pad_s, side="left")
        b = np.searchsorted(times, w["t1"] + pad_s, side="right")
        covered[a:b] = True
    in_range = (times >= lo) & (times < hi)
    missing = speech & in_range & ~covered

    # Close short breaks BEFORE measuring runs. Without this the detector is useless: the pauses
    # between syllables are themselves below the speech threshold, so a genuinely untranscribed
    # stretch arrives as thousands of 20 ms fragments and no single run ever reaches `min_run_s`.
    # Measured on CHI-57172: 7,427 unexplained frames, longest contiguous run under 8 s, zero gaps
    # reported, while the transcript was in fact missing 167 of 234 seconds.
    raw = []
    start = None
    for i, m in enumerate(missing):
        if m and start is None:
            start = times[i]
        elif not m and start is not None:
            raw.append((float(start), float(times[i])))
            start = None
    if start is not None:
        raw.append((float(start), float(times[-1] + FRAME_S)))

    merged = []
    for lo_r, hi_r in raw:
        if merged and lo_r - merged[-1][1] <= close_gap_s:
            merged[-1] = (merged[-1][0], hi_r)
        else:
            merged.append((lo_r, hi_r))
    return [(a, b) for a, b in merged if b - a >= min_run_s]


def speech_seconds(audio_path, floor_ratio=0.02):
    """Seconds of audio carrying speech, and the non-speech intervals.

    Used for two things that both need a denominator that is not wall clock: the coverage check
    (a lecturer silent for two minutes has not caused a transcription failure) and the
    silence-hallucination probe (words emitted where there is no speech).

    The threshold is relative to the file's own median frame energy, because absolute levels differ
    per recording; `floor_ratio` of the median is quiet by any reasonable reading.
    """
    samples, sr = sf.read(str(audio_path), dtype="float32", always_2d=False)
    if samples.ndim > 1:
        samples = samples.mean(axis=1)
    dur = len(samples) / sr
    times, rms = _rms_curve(samples, sr, 0.0, dur)
    thresh = float(np.median(rms)) * floor_ratio
    speech = rms > thresh
    silent_s = float((~speech).sum()) * FRAME_S

    intervals, run = [], None
    for t, is_speech in zip(times, speech):
        if not is_speech and run is None:
            run = t
        elif is_speech and run is not None:
            intervals.append((round(run, 3), round(float(t), 3)))
            run = None
    if run is not None:
        intervals.append((round(run, 3), round(dur, 3)))
    return {"duration_s": round(dur, 3),
            "speech_s": round(dur - silent_s, 3),
            "silence_s": round(silent_s, 3),
            "threshold": thresh,
            "silent_intervals": intervals}
