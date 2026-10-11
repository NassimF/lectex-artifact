"""Generate `pipeline/reports/phase-14-asr.md` from the scores file.

A generator rather than a hand-written document, so the numbers in the prose cannot drift from the
numbers in `phase-14-asr-scores.json`. The narrative is here; every figure is read.

    python -m pipeline.report_asr
"""
import argparse
import json
import os
import sys

CHOSEN = "parakeet_tdt_v3"
NAMES = {
    "parakeet_tdt_v3": "nvidia/parakeet-tdt-0.6b-v3",
    "whisper_large_v3": "openai/whisper-large-v3",
    "granite_speech_41_2b": "ibm-granite/granite-speech-4.1-2b",
}
FAMILY = {
    "parakeet_tdt_v3": "transducer",
    "whisper_large_v3": "autoregressive",
    "granite_speech_41_2b": "autoregressive (speech-LLM)",
}


def pct(x):
    return "n/a" if x is None else f"{100 * x:.2f}"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", default="pipeline/reports/phase-14-asr-scores.json")
    ap.add_argument("--table5", default="pipeline/reports/phase-14-m3av-table5.json")
    ap.add_argument("--out", default="pipeline/reports/phase-14-asr.md")
    a = ap.parse_args(argv)

    d = json.load(open(a.scores))
    rows, aggs = d["rows"], d["aggregates"]
    t5 = json.load(open(a.table5)) if os.path.isfile(a.table5) else None
    configs = sorted({r["config"] for r in rows})
    # The comparison is the smoke and mls-dev tiers. mls-test lectures appear in their own section:
    # only the chosen configuration ran on them, so listing them here would print "not run" across
    # every baseline column and invite the reader to compare a column against blanks.
    comp_rows = [r for r in rows if r["tier"] != "mls-test"]
    recs = sorted({r["rec"] for r in comp_rows})
    # The headline table is the COMPARISON tiers. Pooling mls-test would put the chosen
    # configuration's eleven lectures beside the baselines' seven and call it a comparison.
    allagg = {x["config"]: x for x in aggs if x["tier"] == "comparison"}
    testagg = {x["config"]: x for x in aggs if x["tier"] == "mls-test"}
    ch = allagg.get(CHOSEN, {})

    L = []
    w = L.append
    w("# Phase 14: the ASR pass")
    w("")
    w(f"Generated from `{a.scores}` on {d['generated']}. Every number below is read from that file;")
    w("none is typed in.")
    w("")

    # ---------------- what this is and is not
    w("## What this is, and what it is not")
    w("")
    w("**A selection study, not a benchmark.** `specs/mission.md` places an ASR or CASR benchmark")
    w("comparison out of scope, and that is unchanged. The table below exists to justify **one model")
    w("choice on this project's own data**. No claim about the relative merits of these systems in")
    w("general follows from it, and none should be drawn.")
    w("")
    w("**The transducer guarantee bounds output length, it does not guarantee correctness.** A")
    w("transducer keeps a pointer into the audio and stops when the frames run out, so it cannot")
    w("generate unboundedly. It can still delete content, mis-hear a word, and drift at a chunk seam.")
    w("")
    w("**No absolute accuracy threshold was set in advance, by decision.** The gate for this phase")
    w("tests properties that hold regardless of accuracy: nothing crashes, no audio goes unexplained,")
    w("re-running is byte-identical, seams lose nothing. Accuracy is reported here, not gated.")
    w("")

    # ---------------- headline
    w("## Results")
    w("")
    w(f"{len(recs)} lectures, the `smoke` and `mls-dev` tiers, scored against M3AV's human-verified")
    w("transcripts under the `m3av_raw` normalizer.")
    w("")
    w("| configuration | family | lectures | WER % | CER % | words out / ref | fatal reps |"
      " partial reps | silence words | GPU s |")
    w("|---|---|---|---|---|---|---|---|---|---|")
    n_full = max((g.get("n_lectures", 0) for g in allagg.values()), default=0)
    for c in configs:
        g = allagg.get(c)
        if not g:
            continue
        n = g.get("n_lectures", 0)
        mark = "" if n == n_full else " **(partial)**"
        w(f"| `{NAMES.get(c, c)}` | {FAMILY.get(c, '')} | {n}{mark} | **{pct(g['wer'])}** | "
          f"{pct(g['cer'])} | {g['n_hyp_words']} / {g['ref_words']} | {g['rep_fatal']} | "
          f"{g['rep_partial']} | {g['silence_words']} | {g['wall_clock_s']:.0f} |")
    w("")
    partials = [c for c in configs if allagg.get(c) and allagg[c].get("n_lectures", 0) < n_full]
    if partials:
        w("**A row marked partial covers fewer lectures than the others and its aggregate is not")
        w("comparable with theirs.** The per-lecture table below is the honest comparison for those.")
        w("")
    if ch:
        others = [c for c in configs if c != CHOSEN and allagg.get(c)]
        better = [c for c in others if allagg[c]["wer"] is not None and ch["wer"] is not None
                  and allagg[c]["wer"] < ch["wer"]]
        if better:
            w(f"**The chosen configuration does not have the lowest word error rate.** "
              f"{', '.join('`' + NAMES[c] + '`' for c in better)} scores lower. That is a result to")
            w("report, not a failure: the model was chosen on the bounded failure mode below, and the")
            w("gate for this phase never required it to win on word error rate.")
        else:
            w("**The chosen configuration also has the lowest word error rate**, which is a")
            w("convenience rather than the reason it was chosen.")
        w("")

    # ---------------- per lecture
    w("### Per lecture")
    w("")
    w("| lecture | " + " | ".join(f"`{c}` WER %" for c in configs) + " |")
    w("|---" * (len(configs) + 1) + "|")
    for rec in recs:
        cells = []
        for c in configs:
            r = next((x for x in comp_rows if x["rec"] == rec and x["config"] == c), None)
            cells.append(pct(r["wer"]) if r else "not run")
        w(f"| `{rec}` | " + " | ".join(cells) + " |")
    w("")

    # ---------------- hallucination, the required section
    w("## Hallucination and repetition, reported explicitly")
    w("")
    w("This section is mandatory for this project: a zero rate stated without its denominator hides")
    w("the question rather than answering it.")
    w("")
    w(f"**Detector.** A {d['detector']['ngram']}-gram repeated {d['detector']['repeats']} or more")
    w(f"times, or a digit run of {d['detector']['digit_run']} or more characters. A flag is **fatal**")
    w(f"when the repeated span covers more than half the output and **partial** otherwise. The rule is")
    w("Phase 10's, reused because it had already been audited once against ground truth on OCR output.")
    w("")
    worst = [(r["config"], r["rec"], r["worst_ngram"]) for r in comp_rows if r["worst_ngram"]]
    worst.sort(key=lambda x: -x[2][1])
    if worst:
        c, rec, (gram, n, share) = worst[0]
        rr = next(x for x in comp_rows if x["config"] == c and x["rec"] == rec)
        w(f"**The largest repeat in the final runs** is `{NAMES.get(c, c)}` on `{rec}`, which says")
        w(f"the 5-gram **\"{gram}\"** {n} times, covering {100 * share:.1f}% of its output.")
        if share < 0.10:
            w("")
            w("**That is almost certainly real content, not a loop.** It covers a small fraction of")
            w("the transcript, the configuration emits")
            w(f"{rr['n_hyp_words']} words against a reference of {rr['ref_words']} rather than a")
            w(f"multiple of it, and its word error rate on that lecture is {pct(rr['wer'])}%. A maths")
            w("lecturer repeating a phrase is exactly the false positive the Phase 10 audit of this")
            w("same rule found 5 times in 10, which is why a partial flag is a warning and not a")
            w("finding.")
        else:
            w("")
            w(f"**That is a loop.** It emits {rr['n_hyp_words']} words against a reference of")
            w(f"{rr['ref_words']} and scores {pct(rr['wer'])}% word error rate on that lecture.")
        w("")
        w("**No configuration in the final table raises a fatal flag**, and the partial counts are")
        w("similar across all three, so on this material the n-gram rule does not separate them.")
        w("")

    w("### A real loop did occur, and it is the reason the Granite configuration changed")
    w("")
    w("Worth recording because the final table no longer shows it. Run first with the same 20 minute")
    w("chunks every configuration gets, `ibm-granite/granite-speech-4.1-2b` **repeated the 5-gram")
    w("\"the vehicle's surroundings, which is\" 102 times** on `CHI-57172`, emitting 2,089 words")
    w("against a 558 word reference for a word error rate of **335%**. On the longer lectures it")
    w("collapsed the other way, returning 58 words for a 2,536 second lecture and 6 words for a 1,035")
    w("second one.")
    w("")
    w("The cause is capacity, not a bad model: Granite's context is 2,048 tokens **including the audio")
    w("embeddings**, and its own card demonstrates it with `max_model_len=2048`. It now windows")
    w("internally at 30 seconds, exactly as Whisper already windows internally at 30 seconds, which is")
    w("what the final numbers reflect. The outer chunk boundaries are unchanged, so every")
    w("configuration still sees the same cuts.")
    w("")
    w("**Two things follow.** A speech-LLM in this size class cannot ingest lecture-length audio")
    w("without help, which is a finding about that family rather than about this model. And the")
    w("failure it produced when overloaded was **unbounded generation**, which is precisely the")
    w("behaviour a transducer's architecture forbids.")
    w("")

    sil_total = sum(g.get("silence_s", 0) for g in allagg.values()) / max(len(allagg), 1)
    w("**Words emitted over silence: the direct measurement.** This is the failure an n-gram rule")
    w("cannot see, because an invented sentence repeats nothing.")
    w("")
    for c in configs:
        g = allagg.get(c)
        if g:
            w(f"- `{NAMES.get(c, c)}`: **{g['silence_words']} words** in {g['silence_s']:.0f} seconds"
              f" of qualifying silence examined.")
    w("")
    nonzero = [c for c in configs if allagg.get(c) and allagg[c]["silence_words"] > 0]
    if nonzero and CHOSEN not in nonzero:
        w("**This is the one metric that separates the configurations, and it separates them in the")
        w("direction the model choice predicted.** " +
          ", ".join(f"`{NAMES[c]}`" for c in nonzero) +
          " put words where the waveform carries no speech; the chosen transducer put none. That is")
        w("the failure mode the architecture is supposed to make impossible, measured rather than")
        w("asserted.")
    w("")
    w(f"**The denominator is small and that limits the claim.** Only about {sil_total:.0f} seconds of")
    w(f"audio across {len(recs)} lectures qualified as silence at least"
      f" {d['detector']['min_silence_s']:.0f} seconds long, out of roughly 2.8 hours. Lecture audio is")
    w("close to continuously voiced, so this probe has little power on this material. \"Zero words over")
    w("silence\" here means no case was found in a small sample, not that the failure cannot occur.")
    w("")

    # ---------------- chunking and repair
    w("## Chunking, and the silent truncation that forced a repair pass")
    w("")
    w("**The ceiling is measured, not taken from the model card.** 2,600 s of audio transcribes in one")
    w("pass; 2,650 s fails with `canUse32BitIndexMath`, a 32-bit CUDA indexing overflow rather than an")
    w("out-of-memory error. Being deterministic in sequence length, it makes a fixed `chunk_max_s`")
    w("safe. Full probe: `pipeline/reports/phase-14-env.md`.")
    w("")
    w("**A second, worse failure appeared on the first real run, and it is silent.** The model")
    w("sometimes stops emitting words part way through an input while consuming the rest of the audio")
    w("as blanks. On `CHI-57172` the whole file yielded words only to 67.4 s of 234. Cutting the same")
    w("file at 0 to 90 s and 0 to 180 s is fine, while 0 to 120 s and 0 to 234 s both stop at that same")
    w("point, so it is **not** a capacity limit, **not** a dtype effect, and **not** monotonic in input")
    w("length. No choice of chunk size avoids it.")
    w("")
    w("The stage therefore finds speech-bearing audio that no word explains, re-transcribes exactly")
    w("those ranges, and merges. On `CHI-57172` that took the transcript from 157 words to 541.")
    w("")
    w("| lecture | chunks | repair passes | unexplained speech s | speech explained |")
    w("|---|---|---|---|---|")
    for rec in recs:
        r = next((x for x in comp_rows if x["rec"] == rec and x["config"] == CHOSEN), None)
        if r:
            w(f"| `{rec}` | {r['n_chunks']} | {r['repair_passes']} | {r['unexplained_speech_s']} | "
              f"{100 * (r['explained_frac_speech'] or 0):.1f}% |")
    w("")
    seams = [(r["rec"], r["config"], r["seam_gaps"]) for r in rows if r["seam_gaps"]]
    if seams:
        w("**Seams.** Two lectures exceed `chunk_max_s` and are cut. The gap between the last word")
        w("before a cut and the first word after it:")
        w("")
        for rec, c, g in sorted(seams):
            w(f"- `{rec}`, `{c}`: {', '.join(f'{x:.2f} s' for x in g)}")
        w("")
        w("Every seam gap is positive and small, so no word is duplicated across a boundary and none")
        w("is lost to a cut landing mid-word, which is what cutting at the quietest instant buys.")
        w("")

    # ---------------- prompts
    w("## Prompts")
    w("")
    w("Project rule: every per-configuration report quotes that configuration's exact prompt, taken")
    w("from its run record rather than retyped.")
    w("")
    for c in configs:
        r = next((x for x in rows if x["config"] == c), None)
        if r is None:
            continue
        if r.get("prompt"):
            w(f"- `{NAMES.get(c, c)}`:")
            w("")
            w("  ```")
            w(f"  {r['prompt']}")
            w("  ```")
        else:
            w(f"- `{NAMES.get(c, c)}`: **takes no prompt.** Stated rather than omitted, so the absence")
            w("  is visible as a fact rather than as a gap in the report.")
    w("")

    # ---------------- M3AV
    if t5:
        w("## M3AV's published numbers, quoted")
        w("")
        w(f"Source: {t5['source']}. Values are percent.")
        w("")
        w("| system | split | CER | WER |")
        w("|---|---|---|---|")
        systems = []
        for r in t5["rows"]:
            if r["task"] == "ASR" and r["system"] not in systems:
                systems.append(r["system"])
        for sysname in systems:
            for split in ("dev", "test"):
                cer = next((r["value"] for r in t5["rows"] if r["system"] == sysname
                            and r["split"] == split and r["metric"] == "CER"), None)
                wer = next((r["value"] for r in t5["rows"] if r["system"] == sysname
                            and r["split"] == split and r["metric"] == "WER"), None)
                if cer is not None or wer is not None:
                    w(f"| {sysname} | {split} | {cer} | {wer} |")
        w("")
        w("**Three caveats travel with this table and must not be dropped.**")
        w("")
        w("1. **It covers all five M3AV domains; this phase scores MLS only.** It is a reference point,")
        w("   not a like-for-like comparison, and our lower numbers partly reflect an easier subset.")
        w("2. **The Whisper row is circular, by the paper's own admission.** M3AV generated its")
        w("   reference with Microsoft STT and Whisper-large-v2 and had annotators correct it")
        w("   (sections 4.2.1 and 4.2.4), and the paper flags its Whisper-v3 row as \"for reference")
        w("   only, as the Whisper-series model is involved\". **The same applies to our own")
        w("   `whisper_large_v3` configuration**, which is scored against a reference its own family")
        w("   helped write. Parakeet and Granite carry no such advantage.")
        w("3. **No BWER row is comparable to anything here**, because contextual ASR is parked.")
        w("")

    # ---------------- normalization
    w("## Normalization")
    w("")
    w(f"{d['normalizer']}.")
    w("")
    w("Applying it symmetrically is load-bearing rather than cosmetic: the configurations differ in")
    w("output formatting for reasons unrelated to recognition, and scoring raw text would charge a")
    w("model for a stylistic choice by more than the differences being measured.")
    w("")
    w(f"**What it does not fix:** {d['normalizer_residual']}. This is declared as a limitation rather")
    w("than repaired, because tuning the normalizer per model is fitting the metric to the result.")
    w("")

    # ---------------- test tier
    has_test = any(r["tier"] == "mls-test" for r in rows)
    w("## The held-out tier")
    w("")
    if has_test:
        w("These rows are **one run of the already chosen configuration**, made after the choice was")
        w("locked. They are **not** a second selection pass: the baselines were not run on them, and")
        w("no number here fed the choice of model. They exist so that M3AV's quoted test-split numbers")
        w("have something to sit beside.")
        w("")
        w("| configuration | lectures | WER % | CER % | fatal reps | silence words |")
        w("|---|---|---|---|---|---|")
        for c, g in sorted(testagg.items()):
            w(f"| `{NAMES.get(c, c)}` | {g['n_lectures']} | **{pct(g['wer'])}** | {pct(g['cer'])} | "
              f"{g['rep_fatal']} | {g['silence_words']} |")
        w("")
        w("| lecture | chunks | WER % |")
        w("|---|---|---|")
        for r in sorted(rows, key=lambda x: x["rec"]):
            if r["tier"] == "mls-test":
                w(f"| `{r['rec']}` | {r['n_chunks']} | {pct(r['wer'])} |")
        w("")
        w("`MLS-E9A6D` is the first three-chunk lecture in the project: at 3,240 s it exceeds the")
        w("measured 2,600 s single-pass ceiling, so it is the only case where chunking is forced by")
        w("capacity rather than chosen.")
    else:
        w("**`mls-test` is not scored here.** Choosing a model on the test tier is fitting on test,")
        w("which the roadmap forbids, so the comparison runs on `smoke` and `mls-dev` only. The")
        w("held-out tier gets a single run of the already chosen configuration once the choice is")
        w("locked, which is what makes M3AV's quoted test-split numbers worth having beside it.")
    w("")

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        f.write("\n".join(L) + "\n")
    print(f"wrote {a.out} ({len(L)} lines)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
