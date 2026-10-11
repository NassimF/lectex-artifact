"""Score every ASR configuration against M3AV's human-verified transcripts.

Three metrics, not two. Word error rate and character error rate say how often the model was wrong;
they cannot say whether it **invented** anything, because thirty-eight words of ordinary substitution
and a thirty-eight-word hallucinated passage score identically. The model for this stage was chosen
on the claim that a transducer cannot invent unboundedly, so a table without a third metric cannot
support the decision it is meant to justify
(`specs/2026-10-02-asr-pass/requirements.md` D6, `validation.md` V7).

The third metric has two halves:

  * **repetition**, an n-gram loop detector reusing Phase 10's rule, which was already audited once
    against ground truth on OCR output;
  * **silence**, words emitted where the waveform carries no speech, which is the failure Whisper is
    known for and the one the n-gram rule cannot see.

Ground truth and normalization are identical for every configuration, which is what makes this a
comparison. One asymmetry cannot be normalised away and is reported rather than hidden: M3AV built
its reference **from Microsoft STT and Whisper-large-v2 output**, corrected by annotators (paper
§4.2.1, §4.2.4), so the Whisper baseline is scored partly against its own family's phrasing. The
M3AV authors flag the same thing about their own Whisper row.

    python -m pipeline.score_asr
"""
import argparse
import collections
import datetime
import json
import os
import sys

import numpy as np

from . import chunker, pconfig, sample, stages

TIERS = ("smoke", "mls-dev")
NGRAM = 5
NGRAM_REPEATS = 5
DIGIT_RUN = 20
MIN_SILENCE_S = 5.0


# ----------------------------------------------------------------- ground truth

def reference_words(rec, split, m3av_root):
    """One lecture-level reference, built by concatenating M3AV's utterances in time order.

    M3AV ships per-utterance text; this phase emits one word stream per lecture, so the reference has
    to be flattened. Sorting by start time rather than trusting file order is deliberate: an
    out-of-order reference would inflate every word error rate identically and silently.
    """
    seg_path = os.path.join(m3av_root, "data", "kaldi", split, "segments")
    text_path = os.path.join(m3av_root, "data", "kaldi", split, "text")
    texts = {}
    with open(text_path) as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            utt, _, rest = line.partition(" ")
            texts[utt] = rest
    rows = []
    with open(seg_path) as f:
        for line in f:
            parts = line.split()
            if len(parts) != 4 or parts[1] != rec:
                continue
            rows.append((float(parts[2]), texts.get(parts[0], "")))
    rows.sort()
    return " ".join(t for _, t in rows if t).split()


# ----------------------------------------------------------------- detectors

def repetition_flags(words):
    """Phase 10's guard, applied to speech.

    A 5-gram repeated 5 or more times, or a digit run of 20 or more characters. **Fatal** means the
    repeated span dominates the output and cannot be real content; **partial** is a warning only.
    That split is not fussiness: the Phase 10 audit of this same rule found 5 of 10 partial flags
    were real repeated content, and a lecturer genuinely does say "we get x, we get x, we get x".
    """
    toks = [w["w"].lower() for w in words]
    fatal = partial = 0
    worst = None
    if len(toks) >= NGRAM:
        counts = collections.Counter(tuple(toks[i:i + NGRAM]) for i in range(len(toks) - NGRAM + 1))
        for gram, n in counts.items():
            if n < NGRAM_REPEATS:
                continue
            share = n * NGRAM / max(len(toks), 1)
            if share > 0.5:
                fatal += 1
            else:
                partial += 1
            if worst is None or n > worst[1]:
                worst = (" ".join(gram), n, round(share, 3))
    for w in words:
        digits = "".join(c for c in w["w"] if c.isdigit())
        if len(digits) >= DIGIT_RUN:
            fatal += 1
    return {"fatal": fatal, "partial": partial, "worst_ngram": worst}


def silence_words(words, audio_path, floor_ratio, min_silence_s=MIN_SILENCE_S, cache=None):
    """Words whose span falls inside audio carrying no speech.

    The direct measurement of the failure the model choice exists to prevent, and the one metric here
    that the n-gram rule cannot reach: an invented sentence over silence repeats nothing.

    Returns the count, the seconds of silence examined (the denominator, without which the count
    means nothing) and a few examples for the report.
    """
    # The silent runs are a property of the AUDIO, not of the configuration, so they are computed
    # once per lecture and shared. Without the cache every configuration re-reads the flac and
    # recomputes the RMS curve, which is the same answer at three times the cost.
    if cache is not None and audio_path in cache:
        runs = cache[audio_path]
    else:
        times, speech, _ = chunker.speech_mask(audio_path, floor_ratio)
        runs, start = [], None
        for t, sp in zip(times, speech):
            if not sp and start is None:
                start = float(t)
            elif sp and start is not None:
                if t - start >= min_silence_s:
                    runs.append((start, float(t)))
                start = None
        if start is not None and times[-1] - start >= min_silence_s:
            runs.append((start, float(times[-1])))
        if cache is not None:
            cache[audio_path] = runs

    examined = sum(b - a for a, b in runs)
    hits, examples = 0, []
    for w in words:
        for a, b in runs:
            if w["t0"] >= a and w["t1"] <= b:
                hits += 1
                if len(examples) < 10:
                    examples.append({"w": w["w"], "t0": w["t0"], "silence": [round(a, 1),
                                                                             round(b, 1)]})
                break
    return {"silence_words": hits, "silence_s": round(examined, 1),
            "n_silent_runs": len(runs), "examples": examples}


# ----------------------------------------------------------------- scoring

def _edits(ref, hyp):
    """Levenshtein edits between two sequences.

    `src/qa.py:edit` is a pure-Python O(n*m) DP, which is fine on an utterance and hopeless on a
    whole lecture: character-level on a 42-minute recording is roughly 18,000 x 18,000 cells per
    row, minutes each, times fourteen rows. `rapidfuzz` computes the same distance in C and is
    already a dependency of this repo, used by the fusion placement step. The fallback keeps the
    module working if it ever is not.
    """
    try:
        from rapidfuzz.distance import Levenshtein
        return Levenshtein.distance(ref, hyp)
    except ImportError:
        from src import qa
        return qa.edit(ref, hyp)


def score_one(rec, split, tier, config, words_path, meta_path, audio_path, m3av_root,
              normalize, floor_ratio, speech_cache):

    words = [json.loads(l) for l in open(words_path)]
    meta = json.load(open(meta_path))
    ref = reference_words(rec, split, m3av_root)

    ref_n = normalize(" ".join(ref)).split()
    hyp_n = normalize(" ".join(w["w"] for w in words)).split()
    wer_edits, wer_len = _edits(ref_n, hyp_n), len(ref_n)
    ref_c, hyp_c = " ".join(ref_n), " ".join(hyp_n)
    cer_edits, cer_len = _edits(list(ref_c), list(hyp_c)), len(ref_c)

    rep = repetition_flags(words)
    sil = silence_words(words, audio_path, floor_ratio, cache=speech_cache)

    seams = []
    chunks = meta.get("chunks") or []
    for a, b in zip(chunks, chunks[1:]):
        before = [w["t1"] for w in words if w["t1"] <= a["end_s"]]
        after = [w["t0"] for w in words if w["t0"] >= b["start_s"]]
        if before and after:
            seams.append(round(min(after) - max(before), 3))

    return {
        "rec": rec, "tier": tier, "split": split, "config": config,
        "wer": round(wer_edits / wer_len, 4) if wer_len else None,
        "cer": round(cer_edits / cer_len, 4) if cer_len else None,
        "wer_edits": wer_edits, "ref_words": wer_len,
        "cer_edits": cer_edits, "ref_chars": cer_len,
        "n_hyp_words": len(hyp_n),
        "rep_fatal": rep["fatal"], "rep_partial": rep["partial"],
        "worst_ngram": rep["worst_ngram"],
        "silence_words": sil["silence_words"], "silence_s": sil["silence_s"],
        "n_silent_runs": sil["n_silent_runs"], "silence_examples": sil["examples"],
        "unexplained_speech_s": meta.get("unexplained_speech_s"),
        "explained_frac_speech": meta.get("explained_frac_speech"),
        "seam_gaps": seams,
        "n_chunks": len(chunks),
        "repair_passes": len((meta.get("repairs") or {}).get("passes") or []),
        "wall_clock_s": meta.get("wall_clock_s"),
        "prompt": meta.get("prompt"),
    }


def aggregate(rows, tier):
    """Pool errors and reference lengths; never average per-lecture rates.

    Averaging rates would weight a 234 second lecture like a 2,556 second one, which is how an
    aggregate ends up disagreeing with every row above it.
    """
    out = []
    by_config = collections.defaultdict(list)
    for r in rows:
        by_config[r["config"]].append(r)
    for config, rs in sorted(by_config.items()):
        we, wl = sum(r["wer_edits"] for r in rs), sum(r["ref_words"] for r in rs)
        ce, cl = sum(r["cer_edits"] for r in rs), sum(r["ref_chars"] for r in rs)
        out.append({
            "rec": None, "tier": tier, "config": config, "n_lectures": len(rs),
            "wer": round(we / wl, 4) if wl else None,
            "cer": round(ce / cl, 4) if cl else None,
            "ref_words": wl, "n_hyp_words": sum(r["n_hyp_words"] for r in rs),
            "rep_fatal": sum(r["rep_fatal"] for r in rs),
            "rep_partial": sum(r["rep_partial"] for r in rs),
            "silence_words": sum(r["silence_words"] for r in rs),
            "silence_s": round(sum(r["silence_s"] for r in rs), 1),
            "unexplained_speech_s": round(sum(r["unexplained_speech_s"] or 0 for r in rs), 1),
            "wall_clock_s": round(sum(r["wall_clock_s"] or 0 for r in rs), 1),
        })
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--tiers", default=",".join(TIERS))
    ap.add_argument("--scoring-config", default="configs/audio_only.yaml",
                    help="supplies the m3av_raw normalizer settings and the M3AV repo root")
    ap.add_argument("--out", default="pipeline/reports/phase-14-asr-scores.json")
    args = ap.parse_args(argv)

    cfg = pconfig.load(args.config)
    from src import qa
    # The scoring block lives in configs/audio_only.yaml, which is where every earlier WER in this
    # repo was computed from: whisper_model, expand_contractions and numbers_to_digits together are
    # the `m3av_raw` convention. Reusing it rather than restating it is what keeps this phase's
    # numbers comparable with the project's existing ones.
    qa_cfg = qa.load_config(args.scoring_config)
    normalize = qa.build_normalizer(qa_cfg)
    m3av_root = qa_cfg.repo_root

    results_root = pconfig.resolve_path(cfg, (cfg.paths or {})["results_root"])
    floor_ratio = float((cfg.asr or {}).get("silence_floor_ratio") or 0.02)
    manifest = sample.load()
    asr_dir = stages.BY_TOKEN["asr"].dirname

    rows = []
    speech_cache = {}
    for tier in [t.strip() for t in args.tiers.split(",") if t.strip()]:
        for lec in sample.filter_lectures(manifest, tier=tier):
            rec, split = lec["rec"], lec["split"]
            base = os.path.join(results_root, rec, asr_dir)
            audio = os.path.join(results_root, rec, stages.BY_TOKEN["audio"].dirname, "audio.flac")
            candidates = [("parakeet_tdt_v3", base)]
            arms = os.path.join(base, "arms")
            if os.path.isdir(arms):
                candidates += [(c, os.path.join(arms, c)) for c in sorted(os.listdir(arms))]
            for config, d in candidates:
                wp, mp = os.path.join(d, "words.jsonl"), os.path.join(d, "asr.meta.json")
                if not (os.path.isfile(wp) and os.path.isfile(mp)):
                    continue
                if any(r["rec"] == rec and r["config"] == config for r in rows):
                    continue          # a lecture in two tiers is scored once
                rows.append(score_one(rec, split, tier, config, wp, mp, audio, m3av_root,
                                      normalize, floor_ratio, speech_cache))
                print(f"  scored {config:24} {rec}", flush=True)

    aggs = []
    for tier in [t.strip() for t in args.tiers.split(",") if t.strip()]:
        aggs += aggregate([r for r in rows if r["tier"] == tier], tier)
    # The aggregate the comparison is read from. `all` would pool the held-out tier, which only the
    # chosen configuration runs on, so an `all` row for Parakeet covers eleven lectures while the
    # baselines cover seven. Comparing those two numbers would be comparing different corpora.
    aggs += aggregate([r for r in rows if r["tier"] in TIERS], "comparison")
    aggs += aggregate(rows, "all")

    doc = {
        "generated": datetime.datetime.now().isoformat(timespec="seconds"),
        "normalizer": "whisper EnglishTextNormalizer via src/qa.py:build_normalizer, "
                      "applied symmetrically to reference and output",
        "normalizer_residual": "inverse text normalization is NOT removed: 'twenty five' against "
                               "'25' remains a real score difference driven by output convention",
        "ground_truth": "M3AV data/kaldi/<split>/{text,segments}, utterances concatenated in time "
                        "order. NOTE: M3AV built this reference from Microsoft STT and "
                        "Whisper-large-v2 output corrected by annotators (paper 4.2.1, 4.2.4), so "
                        "the whisper_large_v3 row is partly circular. The M3AV authors flag the "
                        "same about their own Whisper row.",
        "detector": {"ngram": NGRAM, "repeats": NGRAM_REPEATS, "digit_run": DIGIT_RUN,
                     "min_silence_s": MIN_SILENCE_S, "silence_floor_ratio": floor_ratio,
                     "fatal_rule": "repeated n-gram covers more than half the output"},
        "rows": sorted(rows, key=lambda r: (r["config"], r["rec"])),
        "aggregates": aggs,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(doc, f, indent=1)

    print(f"{'config':24} {'rec':12} {'WER':>7} {'CER':>7} {'repF':>5} {'repP':>5} "
          f"{'silW':>5} {'silS':>7}")
    for r in doc["rows"]:
        print(f"{r['config']:24} {r['rec']:12} {r['wer']:7.4f} {r['cer']:7.4f} "
              f"{r['rep_fatal']:5d} {r['rep_partial']:5d} {r['silence_words']:5d} "
              f"{r['silence_s']:7.1f}")
    print()
    for a in doc["aggregates"]:
        if a["tier"] == "all":
            print(f"ALL  {a['config']:24} WER {a['wer']:.4f}  CER {a['cer']:.4f}  "
                  f"fatal {a['rep_fatal']}  partial {a['rep_partial']}  "
                  f"silence_words {a['silence_words']} in {a['silence_s']}s")
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
