"""Chunker tests. No GPU, no model, no network: this is why the chunker is a separate module.

Runs two ways. Under pytest if it is available, and as a plain script otherwise:

    python -m pipeline.tests.test_chunker

The script path exists because this machine's proxy blocks pip, so `m3av-a11y` has no pytest and
installing one is not currently possible. The assertions are the same either way.
"""
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np
import soundfile as sf

from pipeline.chunker import Chunk, plan_chunks, rejoin, speech_seconds

CFG = {"asr": {"chunk_max_s": 2400, "chunk_target_s": 1200, "chunk_search_s": 30}}
SR = 16000


def approx(a, b, abs_=1e-6):
    return abs(a - b) <= abs_


def _tone(seconds, amp=0.2, sr=SR):
    t = np.arange(int(seconds * sr)) / sr
    return (amp * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def _write(tmp_path, samples, name="a.wav"):
    p = Path(tmp_path) / name
    sf.write(p, samples, SR)
    return p


def test_short_file_is_one_chunk(tmp_path):
    p = _write(tmp_path, _tone(30))
    chunks = plan_chunks(p, CFG)
    assert len(chunks) == 1
    assert chunks[0].start_s == 0.0
    assert chunks[0].nominal_s is None, "the file's own edge is not a chosen cut"


def test_long_file_cuts_inside_the_search_band(tmp_path):
    p = _write(tmp_path, _tone(2600))        # over chunk_max_s, so it must be cut
    chunks = plan_chunks(p, CFG)
    assert len(chunks) >= 2
    for ch in chunks[1:]:
        assert abs(ch.start_s - ch.nominal_s) <= CFG["asr"]["chunk_search_s"]
    assert chunks[0].start_s == 0.0
    for a, b in zip(chunks, chunks[1:]):     # contiguous: no overlap and no gap
        assert approx(a.end_s, b.start_s)
    assert approx(chunks[-1].end_s, 2600, 0.1)


def test_cut_lands_in_a_known_silent_gap(tmp_path):
    """The whole point of the rule: a boundary should move to where nobody is speaking."""
    audio = _tone(2600)
    gap0, gap1 = 1215.0, 1217.0              # inside the 1170..1230 search band
    audio[int(gap0 * SR):int(gap1 * SR)] = 0.0
    p = _write(tmp_path, audio)
    chunks = plan_chunks(p, CFG)
    assert gap0 <= chunks[1].start_s < gap1, f"cut at {chunks[1].start_s}, not in the gap"
    assert approx(chunks[1].rms_at_cut, 0.0, 1e-6)


def test_no_chunk_exceeds_the_hard_ceiling(tmp_path):
    p = _write(tmp_path, _tone(5000))
    for ch in plan_chunks(p, CFG):
        assert ch.end_s - ch.start_s <= CFG["asr"]["chunk_max_s"] + 1e-6


def test_rejoin_shifts_times_into_lecture_time(tmp_path=None):
    chunks = [Chunk(0, 0.0, 100.0), Chunk(1, 100.0, 200.0, nominal_s=100.0, rms_at_cut=0.0)]
    per_chunk = [[{"w": "a", "t0": 1.0, "t1": 1.5}],
                 [{"w": "b", "t0": 2.0, "t1": 2.5}]]       # chunk-local times
    out = rejoin(per_chunk, chunks)
    assert [w["w"] for w in out] == ["a", "b"]
    assert out[1]["t0"] == 102.0 and out[1]["t1"] == 102.5
    assert [w["chunk"] for w in out] == [0, 1]
    assert out[0]["conf"] is None, "absent means null, never missing"


def test_rejoin_rejects_a_forgotten_offset(tmp_path=None):
    """The most likely bug in this module, caught rather than written to disk."""
    per_chunk = [[{"w": "a", "t0": 90.0, "t1": 95.0}],
                 [{"w": "b", "t0": 1.0, "t1": 2.0}]]
    bad = [Chunk(0, 0.0, 100.0), Chunk(1, 0.0, 200.0)]     # offset lost
    try:
        rejoin(per_chunk, bad)
    except AssertionError as e:
        assert "monotonic" in str(e)
        return
    raise AssertionError("rejoin accepted a word list whose chunk offset was not applied")


def test_speech_seconds_finds_a_silent_stretch(tmp_path):
    audio = _tone(60)
    audio[int(20 * SR):int(30 * SR)] = 0.0
    p = _write(tmp_path, audio)
    s = speech_seconds(p)
    assert approx(s["silence_s"], 10.0, 0.5), s["silence_s"]
    assert approx(s["speech_s"], 50.0, 0.5), s["speech_s"]
    assert any(a <= 20.5 and b >= 29.5 for a, b in s["silent_intervals"])


def test_unexplained_speech_closes_syllable_gaps(tmp_path=None):
    """The bug that made the first detector useless, pinned so it cannot come back.

    Speech frames are not contiguous: the pauses between syllables fall below the threshold. A
    genuinely untranscribed stretch therefore arrives as thousands of 20 ms fragments, and a detector
    that measures raw contiguous runs reports nothing at all.
    """
    from pipeline.chunker import unexplained_speech
    times = np.arange(0, 100, 0.02)
    speech = np.ones(len(times), dtype=bool)
    speech[::7] = False                       # a sub-threshold frame every 140 ms, as in real speech
    words = [{"w": "a", "t0": 0.0, "t1": 30.0}]      # only the first 30 s transcribed
    runs = unexplained_speech(times, speech, words, 0.0, 100.0, min_run_s=8.0)
    assert len(runs) == 1, f"expected one merged run, got {runs}"
    lo, hi = runs[0]
    assert 29.0 <= lo <= 32.0 and hi >= 99.0, runs


def test_unexplained_speech_ignores_a_genuinely_silent_tail(tmp_path=None):
    """The other half: real silence must NOT be reported as a loss."""
    from pipeline.chunker import unexplained_speech
    times = np.arange(0, 100, 0.02)
    speech = np.ones(len(times), dtype=bool)
    speech[times >= 30.0] = False             # nobody speaks after 30 s
    words = [{"w": "a", "t0": 0.0, "t1": 30.0}]
    assert unexplained_speech(times, speech, words, 0.0, 100.0, min_run_s=8.0) == []


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for t in tests:
        with tempfile.TemporaryDirectory() as d:
            try:
                t(d)
                print(f"PASS {t.__name__}")
            except Exception:
                failed += 1
                print(f"FAIL {t.__name__}")
                traceback.print_exc()
    print(f"\n{len(tests) - failed} passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
