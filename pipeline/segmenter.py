"""Cut a word stream into utterances. Phase 15, Stage C.

An **utterance** here is one navigable unit of the finished transcript. The deliverable is read by a
screen reader, and a screen-reader user moves through a document in units: next sentence, next
paragraph. A transcript that is one unbroken list of twenty thousand words offers nothing to move
between, so this module supplies the units.

Pure by design: no file I/O, no audio, no model, no global state. It reads only the fields already
present in `04_asr/words.jsonl`, so every rule in it can be tested in milliseconds on a laptop. Same
shape and the same reason as `pipeline/chunker.py`.

THE RULES, in the order they are applied to each incoming word (full rationale and the measurements
behind each in `specs/2026-10-05-utterance-segmentation/requirements.md`):

  1. CAP. If the span from the buffer's first word to its last exceeds `cap_s`, cut, placing the cut
     at the largest silence inside the buffer rather than at the cap instant.
  2. SENTENCE BREAK. If the word's text ends in `.`, `?` or `!` (after stripping trailing quotes and
     brackets), close the utterance there.
  3. END. When the stream runs out, whatever is buffered becomes the last utterance, after being put
     through rule 1 so the bound binds there too.

The cap is deliberately checked BEFORE the sentence break. Measured over the 11 Phase 14 transcripts,
letting a sentence break win over the cap produces 62 over-cap units, the worst spanning 23.9 s.
Cap-first produces none, and it creates almost no fragments in exchange: only 8 of 2,593 units are a
one or two word sentence sitting immediately after a forced cut.

An **abbreviation list** in the config suppresses rule 2 for words whose final period is not a
sentence end (`et al.`, `etc.`, `i.e.`, `Fig.`, `Thm.` and so on). the author chose an explicit list on
2026-10-05; its known limit is that it is English while the model transcribes 25 languages. A single
letter is deliberately NOT on it: see `_word_ends_sentence`.

Silence is NOT a cutting trigger. M3AV splits on any silence over 0.2 s; we do not, because 0.2 s is
short enough that whether it fires depends on the recording's noise floor and microphone, and this
framework has to run on any lecture video. Silence is consulted only as the tie-breaker in rule 1.

There is no minimum duration, so a short sentence becomes a short unit: 2.9% of units are a single
word and 10.1% run under 2 s, things like "Right." or "Any questions?". M3AV's 8 s accumulate target
would have merged them. the author chose no floor on 2026-10-05 against the measurement: a 2 s floor moves
units-under-2-s only from 10.1% to 7.3% while raising forced cuts from 39.0% to 40.9%, because merged
short sentences then hit the cap. A third constant for almost no change.

ONE THING THIS MODULE CANNOT SEE. Phase 14's model sometimes stops transcribing part way through an
input, silently. The stage repairs what it can and records the remainder as `unexplained_speech_s`.
A transcript missing thirty seconds of speech is indistinguishable here from a lecture where nobody
spoke for thirty seconds, because this module never touches the audio. The handler copies that figure
into the run record; check it before trusting a transcript.
"""
import dataclasses

#: Values `cut` can take. `sentence`: the last word ended a sentence. `forced`: the cap fired, or the
#: utterance is a single word whose own span exceeds the cap. `end`: the word stream ran out.
CUT_SENTENCE = "sentence"
CUT_FORCED = "forced"
CUT_END = "end"
CUTS = (CUT_SENTENCE, CUT_FORCED, CUT_END)


@dataclasses.dataclass(frozen=True)
class Utterance:
    """One navigable unit. `w1` is exclusive, so the words are `words[w0:w1]`.

    `gap_s` is the silence at the cut point, and is set only for a forced cut where a split point
    existed: it is the evidence that the fallback found a real pause rather than cutting mid-phrase.
    `spans_seam` is true when the unit straddles one of Phase 14's coarse audio chunk boundaries,
    reported so that "chunk boundaries must not leak into utterance boundaries" is a measurement
    rather than an assertion.
    """

    i: int
    t0: float
    t1: float
    w0: int
    w1: int
    cut: str
    text: str
    gap_s: float | None = None
    spans_seam: bool = False

    def as_record(self):
        """The on-disk row, with the field order `utterances.jsonl` is specified in."""
        return {
            "i": self.i,
            "t0": round(self.t0, 3),
            "t1": round(self.t1, 3),
            "w0": self.w0,
            "w1": self.w1,
            "cut": self.cut,
            "gap_s": None if self.gap_s is None else round(self.gap_s, 3),
            "spans_seam": self.spans_seam,
            "text": self.text,
        }


def _word_ends_sentence(word_text, enders, strip_trailing, abbreviations=()):
    """Does this word close a sentence?

    The strip is what makes `beta."` and `(see Theorem 2.)` count. Without it a quoted or
    parenthesised sentence end is invisible and the cap ends up doing the work instead.

    `abbreviations` is the exception list: words whose final period is not a sentence end, matched
    case-insensitively against the whole stripped word. Measured over the first run's 1,581 sentence
    cuts, 8 utterances closed on one of these and about 5 of those were genuinely wrong cuts, such as
    "...especially Kunz et al." followed by "investigated a set of visual variables". It is 0.2% of
    units, so it moves no reported figure, but the rule was wrong rather than imprecise.

    A SINGLE LETTER IS NOT AN ABBREVIATION HERE. `t.`, `n.`, `P.`, `V.` are variables that happen to
    end a sentence, and they are frequent: 194 of 1,581 sentence cuts, 12.3%. Parakeet's own
    capitalization is the evidence, used as an independent second signal: 0 of those 194 are followed
    by a unit beginning with a lowercase word, against a 0.4% baseline over all sentence cuts. So a
    single-letter closer is, if anything, more reliably a sentence end than an average one, and
    suppressing it would destroy 194 correct boundaries to save 5 wrong ones.
    """
    stripped = word_text.rstrip(strip_trailing) if strip_trailing else word_text
    if not stripped or stripped[-1] not in enders:
        return False
    return stripped.lower() not in abbreviations


#: Decimal places the gap comparison is rounded to. Word times come from the model at 0.02 s
#: resolution, so six places is far finer than the data, and it exists only to stop floating-point
#: noise deciding a tie. Without it `1.4 - 0.4` is 0.9999999999999999 while `4.2 - 3.2` is exactly
#: 1.0, so two gaps that are equal in the audio compare unequal and the documented "earliest wins"
#: tie-break never fires. The output stays deterministic either way; what rounding buys is that the
#: rule in the docstring is the rule in the code.
GAP_PLACES = 6


def _gap_before(words, i):
    """Silence in seconds between word i-1 and word i, never negative.

    Clamped at zero because this subtraction is not guaranteed positive. Parakeet's
    token-and-duration transducer can let a word's end time absorb the pause that follows it, which
    is how the longest single word in our transcripts comes to span 10.96 s; adjacent words can end
    up touching or, in principle, crossing. A negative "gap" would make the argmax below meaningless.
    """
    return max(0.0, round(words[i]["t0"] - words[i - 1]["t1"], GAP_PLACES))


def _best_split(buffer):
    """Index to cut before, maximising the silence at the cut. Earliest index wins a tie.

    Returns an index in `[1, len(buffer))`, so both sides are non-empty. The caller must not invoke
    this with fewer than two words.

    The tie-break is explicit rather than incidental: two gaps of identical size must not produce
    run-dependent output, because `validation.md` V6 requires a byte-identical file on a re-run.

    Known limitation, measured and accepted. Where a word's duration absorbed the pause after it,
    this sees no gap where a listener hears one and cuts somewhere worse. It affects 5 words of
    40,512, and the forced-cut gap distribution in the run record is what makes it visible: only 3.3%
    of forced cuts have no gap wider than 0.2 s.
    """
    best_i, best_gap = 1, _gap_before(buffer, 1)
    for i in range(2, len(buffer)):
        gap = _gap_before(buffer, i)
        if gap > best_gap:                      # strict, so the earliest maximum is kept
            best_i, best_gap = i, gap
    return best_i, best_gap


def plan_utterances(words, cfg):
    """Cut `words` into utterances.

    `words` is the parsed contents of `04_asr/words.jsonl`: a list of dicts with `w`, `t0`, `t1` and
    `chunk`, in time order. `cfg` is the `utterances:` config block, or anything with
    `cap_s`, `sentence_enders` and `strip_trailing` keys.

    Returns a list of `Utterance`, in time order, whose word ranges tile `[0, len(words))` exactly.
    An empty input returns an empty list.
    """
    cfg = cfg["utterances"] if "utterances" in cfg else cfg
    cap_s = float(cfg["cap_s"])
    enders = cfg["sentence_enders"]
    strip_trailing = cfg.get("strip_trailing") or ""
    abbreviations = frozenset(a.lower() for a in (cfg.get("abbreviations") or ()))

    out = []
    buf = []            # the words accumulated so far
    base = 0            # index in `words` of buf[0]

    def emit(n, cut, gap_s=None):
        """Move the first `n` buffered words into an utterance. Mutates `buf` and `base`."""
        nonlocal base
        seg, rest = buf[:n], buf[n:]
        out.append(Utterance(
            i=len(out),
            t0=seg[0]["t0"],
            t1=seg[-1]["t1"],
            w0=base,
            w1=base + n,
            cut=cut,
            text=" ".join(w["w"] for w in seg),
            gap_s=gap_s,
            spans_seam=len({w.get("chunk") for w in seg}) > 1,
        ))
        base += n
        buf[:] = rest

    for word in words:
        buf.append(word)

        # Rule 1, the cap. A `while`, not an `if`: the remainder left by a forced cut can itself
        # still exceed the cap, for instance when a long word follows a long one. Every pass emits
        # at least one word, so this terminates.
        while buf[-1]["t1"] - buf[0]["t0"] > cap_s:
            if len(buf) == 1:
                # The single-word carve-out. One word is the smallest possible utterance, so when a
                # word's own timestamps span longer than the cap no rule can make it fit. Not
                # hypothetical: the longest word in our transcripts spans 10.96 s, which is why the
                # paper's 10 s cap would make the cap invariant unsatisfiable rather than merely
                # unmet. `validation.md` V3 exempts exactly this case and the run record counts it.
                emit(1, CUT_FORCED)
                break
            n, gap_s = _best_split(buf)
            emit(n, CUT_FORCED, gap_s)

        # Rule 2, the sentence break. Reached only when the buffer is within the cap. `buf` can be
        # empty here, when the carve-out above consumed the word that had just arrived.
        if buf and _word_ends_sentence(buf[-1]["w"], enders, strip_trailing, abbreviations):
            emit(len(buf), CUT_SENTENCE)

    # Rule 3, the tail. Put through the cap first, so the bound binds here too. A first version of
    # this logic let the tail skip the cap and produced a 15.6 s unit against a 12 s cap; the end of
    # the stream is not an exception to the rule.
    while buf:
        if buf[-1]["t1"] - buf[0]["t0"] > cap_s and len(buf) > 1:
            n, gap_s = _best_split(buf)
            emit(n, CUT_FORCED, gap_s)
        else:
            emit(len(buf), CUT_END)

    return out


def check_invariants(words, utterances, cap_s):
    """Return a list of human-readable violations. Empty means every invariant holds.

    These are `validation.md`'s V1 to V5, implemented here rather than in the validator so the
    segmenter's own tests can assert them and the stage handler can refuse to write a bad file. The
    validator reports them across lectures; this function decides them for one.
    """
    bad = []

    # V1: the word ranges tile [0, len(words)) exactly. No word dropped, none duplicated.
    if utterances:
        if utterances[0].w0 != 0:
            bad.append(f"V1: first utterance starts at word {utterances[0].w0}, not 0")
        if utterances[-1].w1 != len(words):
            bad.append(f"V1: last utterance ends at word {utterances[-1].w1}, not {len(words)}")
        for a, b in zip(utterances, utterances[1:]):
            if b.w0 != a.w1:
                bad.append(f"V1: gap or overlap between utterance {a.i} and {b.i}: "
                           f"{a.w1} then {b.w0}")
    elif words:
        bad.append(f"V1: {len(words)} words produced no utterances")

    for u in utterances:
        # V2: monotonic and non-overlapping.
        if u.t1 < u.t0:
            bad.append(f"V2: utterance {u.i} ends before it starts")
        # V3: the cap binds, with the single-word carve-out.
        if u.t1 - u.t0 > cap_s + 1e-6 and u.w1 - u.w0 > 1:
            bad.append(f"V3: utterance {u.i} spans {u.t1 - u.t0:.2f}s over a {cap_s}s cap "
                       f"with {u.w1 - u.w0} words")
        # V4: no empty utterance.
        if u.w1 <= u.w0 or not u.text.strip():
            bad.append(f"V4: utterance {u.i} is empty")
        if u.cut not in CUTS:
            bad.append(f"utterance {u.i} has cut={u.cut!r}, not one of {CUTS}")
    for a, b in zip(utterances, utterances[1:]):
        if b.t0 < a.t1 - 1e-6:
            bad.append(f"V2: utterance {b.i} starts at {b.t0:.2f}s before {a.i} ends at {a.t1:.2f}s")

    # V5: the text round-trips to the word stream, element for element. The strongest of the five:
    # V1 proves the index arithmetic partitions, V5 proves `text` was built from those very words.
    rejoined = [tok for u in utterances for tok in u.text.split(" ")]
    original = [w["w"] for w in words]
    if rejoined != original:
        where = next((i for i, (x, y) in enumerate(zip(rejoined, original)) if x != y),
                     min(len(rejoined), len(original)))
        bad.append(f"V5: text does not round-trip: {len(rejoined)} tokens against {len(original)} "
                   f"words, first difference at index {where}")
    return bad


def summarize(utterances, cap_s):
    """The reported, non-gated figures for one lecture's run record.

    Nothing here has a threshold attached. A gate on any of it would be a number invented after
    seeing the data, which `specs/evaluation.md` forbids.
    """
    n = len(utterances)
    cuts = {c: sum(1 for u in utterances if u.cut == c) for c in CUTS}
    durations = sorted(u.t1 - u.t0 for u in utterances)
    gaps = sorted(u.gap_s for u in utterances if u.gap_s is not None)

    def pct(sorted_vals, p):
        if not sorted_vals:
            return None
        return round(sorted_vals[min(len(sorted_vals) - 1, int(p * len(sorted_vals)))], 3)

    return {
        "n_utterances": n,
        "cuts": cuts,
        "forced_frac": round(cuts[CUT_FORCED] / n, 4) if n else None,
        "duration_s": {
            "median": pct(durations, 0.5),
            "p90": pct(durations, 0.9),
            "max": round(durations[-1], 3) if durations else None,
            "mean": round(sum(durations) / n, 3) if n else None,
        },
        "forced_gap_s": {
            "median": pct(gaps, 0.5),
            "p10": pct(gaps, 0.1),
            "p25": pct(gaps, 0.25),
            "p75": pct(gaps, 0.75),
            "frac_under_0_2": round(sum(1 for g in gaps if g < 0.2) / len(gaps), 4),
        } if gaps else None,
        "n_over_cap_single_word": sum(1 for u in utterances
                                      if u.t1 - u.t0 > cap_s + 1e-6 and u.w1 - u.w0 == 1),
        "n_spans_seam": sum(1 for u in utterances if u.spans_seam),
    }
