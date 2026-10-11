"""Phase 8: turn a lecture's frames into slide windows that tile it end to end.

Spec: `specs/2026-10-07-slide-windows/`. This module runs the three levels in order and turns the
surviving boundaries into intervals. Levels 1 and 2 are pure (`pipeline/framehash.py`,
`pipeline/slidetext.py`); level 3 is injected (`pipeline/vlm_boundary.Adjudicator`) so this module
is testable and sweepable without a GPU.

THE INVARIANT THAT MATTERS MOST IS THAT THE INTERVALS TILE THE LECTURE. `fusion/window_map.py`
assigns each utterance to a window by temporal **midpoint**. An utterance whose midpoint falls in a
gap matches nothing and is simply absent from the released record, with no error anywhere. So the
window set is built as a partition by construction and then checked, rather than assembled from
boundaries and hoped over.

A FRAME IS NEVER REMOVED FROM THE TIMELINE. The eligibility guard marks a junk frame as unable to
**start** a window; its seconds still belong to the window containing it. The case is the lecturer
standing in front of the projection for four seconds: without the guard that emits one boundary
going in and another coming out, splitting one slide into three. The same flag has a **second and
separate** use, excluding that frame from supplying the window's text, and the two are deliberately
kept apart.

SLIDE TEXT COMES FROM THE LAST ELIGIBLE FRAME of the window, which is M3AV's own rule and holds the
most complete state of a progressive build. Pooling every frame would repeat the slide once per
second: frames 286, 287 and 288 of `MLS-A74A9` carry the identical 20 blocks.
"""
import dataclasses
import time

from . import framehash, slidetext, vlm_boundary

#: How a window's end was decided. `start` never appears: the first window begins the lecture.
BY_LEVEL1 = "level1"
BY_LEVEL2 = "level2"
BY_LEVEL3 = "level3"
BY_END = "end_of_lecture"


@dataclasses.dataclass
class Candidate:
    """One place level 1 thought the screen changed, and what each later level said about it."""
    i: int                      # index of the LATER frame of the pair
    t: float                    # that frame's timestamp, seconds
    hamming: int
    eligible: bool
    jaccard: float = None
    containment: float = None
    level2_verdict: str = None
    no_text_change: bool = None
    level3_verdict: str = None
    level3_reason: str = None
    level3_cached: bool = None
    compared_to: int = None     # the last ELIGIBLE frame before `i`, which level 2 actually used
    boundary: bool = False
    decided_by: str = None

    def as_record(self, frames):
        prev = self.compared_to if self.compared_to is not None else self.i - 1
        return {"t": self.t,
                "frame_prev": frames[prev]["file"],
                "frames_skipped": self.i - 1 - prev,
                "frame": frames[self.i]["file"],
                "hamming": self.hamming,
                "jaccard": None if self.jaccard is None else round(self.jaccard, 4),
                "containment": None if self.containment is None else round(self.containment, 4),
                "level2_verdict": self.level2_verdict,
                "no_text_change": self.no_text_change,
                "level3_verdict": self.level3_verdict,
                "level3_reason": self.level3_reason,
                "level3_cached": self.level3_cached,
                "eligible": self.eligible,
                "boundary": self.boundary,
                "decided_by": self.decided_by}


def keyframe_index(frames, end_s):
    """Index of the LAST frame strictly inside a window ending at `end_s`, or 0 if none is.

    One definition, used by the `slides` stage to save a window's image and by
    `pipeline.eval_formula_inventory.keyframe` to pick the frame the formula detector reads. The
    rule is M3AV's own: their deduplication keeps the last frame of each segment, which holds the
    most complete state of a slide built up line by line.
    """
    best = None
    for i, fr in enumerate(frames):
        t = float(fr["t"])
        if t < end_s and (best is None or t > float(frames[best]["t"])):
            best = i
    return 0 if best is None else best


def window_name(rec, end_s):
    """M3AV's id scheme, verified against all 494 of their MLS windows with zero exceptions.

    The recording id plus the window's **end** time in milliseconds, zero-padded to 7. Mirroring the
    format does not make our ids equal theirs: our boundaries are our own, so `MLS-A74A9-0391450`
    will not generally exist in our output. Our slides join to M3AV's by time overlap, never by id.
    """
    return f"{rec}-{round(end_s * 1000):07d}"


def decide(frames, bits, cfg_slides, *, adjudicator=None):
    """Run the cascade over one lecture. Returns the candidate list, already decided.

    `frames` is `frames_ocr.jsonl` parsed, in time order, each with `file`, `t` and `blocks`.
    `bits` is the parallel list of dHashes. `adjudicator` is a `vlm_boundary.Adjudicator` or None,
    in which case an undecided candidate falls back to being a boundary, which is the same
    over-segmenting default `uncertain` has.
    """
    text_cfg = cfg_slides["text"]
    elig_cfg = cfg_slides.get("eligibility") or {}
    eligible, elig_info = slidetext.eligibility(
        frames, min_blocks=int(elig_cfg.get("min_blocks", 1)),
        min_frac_of_median=float(elig_cfg.get("min_frac_of_median", 0.15)))

    timings = {"level1": 0.0, "level2": 0.0, "level3": 0.0}
    t0 = time.time()
    raw = framehash.candidates(bits, int(cfg_slides["hash_threshold"]))
    timings["level1"] = time.time() - t0

    cands = [Candidate(i=i, t=float(frames[i]["t"]), hamming=d, eligible=bool(eligible[i]))
             for i, d in raw]

    t0 = time.time()
    undecided = []
    for c in cands:
        if not c.eligible:
            # The guard wins over every level: a junk frame cannot start a window whatever the
            # pixels or the text say. Recorded so the report can count how often this fired.
            c.boundary, c.decided_by = False, "ineligible"
            continue
        # Compare against the last ELIGIBLE frame, not simply the previous one.
        #
        # Found by a unit test, and it is the half of the guard that was missing. The occlusion case
        # is the lecturer standing in front of the projection: frame i-1 is junk, so blocking it
        # from starting a window stops the boundary going IN, while the boundary coming OUT, frame i
        # against the junk frame i-1, still fired because an empty frame shares no text with a full
        # one. One slide still became two. Comparing against the last frame that actually showed
        # something makes the occlusion invisible from both sides, which is what was intended.
        j = c.i - 1
        while j > 0 and not eligible[j]:
            j -= 1
        c.compared_to = j
        v = slidetext.compare(frames[j].get("blocks"), frames[c.i].get("blocks"),
                              containment_threshold=float(text_cfg["containment_threshold"]),
                              similarity_low=float(text_cfg["similarity_low"]),
                              similarity_high=float(text_cfg["similarity_high"]))
        c.jaccard, c.containment = v.jaccard, v.containment
        c.level2_verdict, c.no_text_change = v.verdict, v.no_text_change
        if v.verdict == slidetext.SAME:
            c.boundary, c.decided_by = False, BY_LEVEL2
        elif v.verdict == slidetext.DIFFERENT:
            c.boundary, c.decided_by = True, BY_LEVEL2
        else:
            undecided.append(c)
    timings["level2"] = time.time() - t0

    t0 = time.time()
    if undecided and adjudicator is not None:
        pairs = [(frames[c.compared_to if c.compared_to is not None else c.i - 1]["path"],
                  frames[c.i]["path"]) for c in undecided]
        level3 = (cfg_slides.get("level3") or {})
        judgements = adjudicator.judge_many(
            pairs, max_pairs=level3.get("max_survivors_per_lecture"))
        uncertain_means = (vlm_boundary.NEW_SLIDE
                           if level3.get("uncertain_means", "new_slide") == "new_slide"
                           else vlm_boundary.SAME_SLIDE)
        for c, j in zip(undecided, judgements):
            c.level3_verdict, c.level3_reason, c.level3_cached = j.verdict, j.reason, j.cached
            c.boundary = vlm_boundary.is_boundary(j, uncertain_means)
            c.decided_by = BY_LEVEL3
    else:
        for c in undecided:
            # No adjudicator: fall to the over-segmenting side, the same direction `uncertain` takes.
            c.boundary, c.decided_by = True, BY_LEVEL2
    timings["level3"] = time.time() - t0

    return cands, eligible, elig_info, timings


def build(rec, frames, cands, eligible, audio_duration_s):
    """Turn decided candidates into windows that tile the lecture.

    Built as a partition rather than checked into one: the boundaries cut a single interval running
    from the first frame's timestamp to `audio_duration_s`, so gaps and overlaps are impossible by
    construction and `check_invariants` is a guard against a future edit, not against this code.
    """
    if not frames:
        return []
    starts = [float(frames[0]["t"])] + [c.t for c in cands if c.boundary]
    ends = starts[1:] + [float(audio_duration_s)]

    out = []
    for k, (s, e) in enumerate(zip(starts, ends)):
        if e <= s:
            # A boundary at or past the audio duration, which happens when the video runs slightly
            # longer than the audio. Fold it into the previous window rather than emit an empty one.
            continue
        idx = [i for i, f in enumerate(frames) if s <= float(f["t"]) < e]
        text_i = next((i for i in reversed(idx) if eligible[i] and (frames[i].get("blocks"))), None)
        blocks = frames[text_i].get("blocks") if text_i is not None else []
        out.append({
            "name": window_name(rec, e),
            "start": round(s, 3),
            "end": round(e, 3),
            "ocr_text": reading_order_text(blocks),
            "text_frame": frames[text_i]["file"] if text_i is not None else None,
            "text_frame_t": float(frames[text_i]["t"]) if text_i is not None else None,
            "n_frames": len(idx),
            "n_eligible_frames": sum(1 for i in idx if eligible[i]),
            "n_blocks": len(blocks or ()),
            "decided_by": (BY_END if k == len(starts) - 1
                           else next(c.decided_by for c in cands if c.boundary and c.t == ends[k])),
        })
    return out


def reading_order_text(blocks, row_tol=0.02, frame_h=720):
    """Join a frame's blocks into one string in reading order.

    PaddleOCR returns blocks unordered, and `ocr_text` concatenates them, so a wrong order scrambles
    the slide. Blocks are grouped into rows by the top edge of their `bbox`, with a tolerance so
    that two blocks side by side on the same line are not split into two rows, then sorted left to
    right within a row. The tolerance is a fraction of frame height rather than a pixel count,
    because `MLS-D7FE5` is 848x480 and the rest are 1280x720.
    """
    items = []
    for b in blocks or ():
        bb = b.get("bbox") or [0, 0, 0, 0]
        items.append((float(bb[1]), float(bb[0]), (b.get("text") or "").strip()))
    if not items:
        return ""
    items.sort()
    tol = row_tol * frame_h
    rows, cur, cur_top = [], [], items[0][0]
    for top, left, text in items:
        if top - cur_top > tol:
            rows.append(cur)
            cur, cur_top = [], top
        cur.append((left, text))
    rows.append(cur)
    out = []
    for row in rows:
        out.extend(t for _, t in sorted(row) if t)
    return " ".join(out)


def check_invariants(rec, windows, frames, audio_duration_s, tol=1e-6):
    """W1 to W7. Returns a list of violation strings, empty when the window set is sound.

    Returns rather than raises, like `pipeline/segmenter.py:check_invariants`, so the caller can
    report every problem at once instead of the first.
    """
    bad = []
    if not windows:
        return [f"{rec}: no windows produced"]
    for a, b in zip(windows, windows[1:]):
        if b["start"] < a["start"]:
            bad.append(f"W1 {rec}: windows not sorted at {a['name']} -> {b['name']}")
        if abs(b["start"] - a["end"]) > tol:
            gap = b["start"] - a["end"]
            bad.append(f"W{'2' if gap > 0 else '3'} {rec}: "
                       f"{'gap' if gap > 0 else 'overlap'} of {abs(gap):.3f}s "
                       f"between {a['name']} and {b['name']}")
    first_t = float(frames[0]["t"])
    if abs(windows[0]["start"] - first_t) > tol:
        bad.append(f"W4 {rec}: first window starts at {windows[0]['start']}, "
                   f"first frame is at {first_t}")
    if abs(windows[-1]["end"] - float(audio_duration_s)) > 1e-3:
        bad.append(f"W5 {rec}: last window ends at {windows[-1]['end']}, "
                   f"audio duration is {audio_duration_s}")
    for w in windows:
        if w["end"] <= w["start"]:
            bad.append(f"W6 {rec}: empty window {w['name']} ({w['start']} to {w['end']})")
        if w["name"] != window_name(rec, w["end"]):
            bad.append(f"W7 {rec}: {w['name']} does not match the id derived from its end "
                       f"({window_name(rec, w['end'])})")
    return bad


def degeneracy(windows, audio_duration_s, guard_cfg):
    """The run-time guard M3AV did not need, because they had a person checking for collapses.

    Reports rather than refuses, except for the one case that is unambiguous: a long lecture reduced
    to a handful of slides, which is the collapse the parked containment test could produce and this
    design is supposed to be incapable of.
    """
    g = guard_cfg or {}
    minutes = max(float(audio_duration_s) / 60.0, 1e-9)
    spm = len(windows) / minutes
    refuse_below = g.get("refuse_below_slides")
    min_dur = g.get("refuse_below_slides_min_duration_s")
    if (refuse_below is not None and min_dur is not None
            and float(audio_duration_s) >= float(min_dur) and len(windows) < int(refuse_below)):
        return "refused", (f"{len(windows)} windows for a {audio_duration_s / 60:.0f}-minute "
                           f"lecture: this is the degenerate collapse the guard exists to catch"), spm
    lo, hi = g.get("min_slides_per_minute"), g.get("max_slides_per_minute")
    if lo is not None and spm < float(lo):
        return "flagged", f"{spm:.2f} slides per minute, below the mls-dev band's {lo}", spm
    if hi is not None and spm > float(hi):
        return "flagged", f"{spm:.2f} slides per minute, above the mls-dev band's {hi}", spm
    return "ok", None, spm
