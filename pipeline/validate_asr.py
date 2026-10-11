"""Phase 14 automated gate: V1 to V6 and V8.

`specs/2026-10-02-asr-pass/validation.md` is the contract. This runs the checks that do not need a
human, and prints one line per check. V7 (the comparative repetition check) lives in the scorer's
output and is asserted here from the scores file.

    python -m pipeline.validate_asr
"""
import argparse
import glob
import json
import os
import subprocess
import sys

OK, BAD = "PASS", "FAIL"
CHOSEN = "parakeet_tdt_v3"


def check(name, ok, detail=""):
    print(f"{OK if ok else BAD}  {name}{'  ' + detail if detail else ''}")
    return ok


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", default="pipeline/reports/phase-14-asr-scores.json")
    ap.add_argument("--results", default="pipeline/results")
    a = ap.parse_args(argv)

    metas = sorted(glob.glob(os.path.join(a.results, "*", "04_asr", "asr.meta.json")))
    arms = sorted(glob.glob(os.path.join(a.results, "*", "04_asr", "arms", "*", "asr.meta.json")))
    allm = metas + arms
    results = []

    # V1: every run produced words, nothing crashed.
    empties = [m for m in allm if json.load(open(m)).get("n_words", 0) <= 0]
    results.append(check("V1 every run produced words", not empties,
                         f"{len(allm)} runs" + (f", empty: {empties}" if empties else "")))

    # V2: the audio is accounted for. Gated on unexplained speech, not on the union of word spans.
    worst = None
    for m in allm:
        d = json.load(open(m))
        f = d.get("explained_frac_speech")
        if f is not None and (worst is None or f < worst[1]):
            worst = (d["rec"] + "/" + d.get("config", "?"), f)
    results.append(check("V2 speech is accounted for", worst is not None and worst[1] >= 0.90,
                         f"worst {worst[0]} {100 * worst[1]:.1f}%" if worst else "no data"))

    # V5: word times monotonic, inside their chunk, inside the file.
    bad = []
    for m in allm:
        d = json.load(open(m))
        wp = os.path.join(os.path.dirname(m), "words.jsonl")
        ws = [json.loads(l) for l in open(wp)]
        chunks = {c["i"]: c for c in d["chunks"]}
        for i, wd in enumerate(ws):
            if wd["t1"] < wd["t0"] - 1e-6:
                bad.append((m, i, "t1 < t0")); break
            if i and ws[i - 1]["t0"] > wd["t0"] + 1e-6:
                bad.append((m, i, "not monotonic")); break
            c = chunks.get(wd["chunk"])
            if c and not (c["start_s"] - 1e-3 <= wd["t0"] <= c["end_s"] + 1e-3):
                bad.append((m, i, "outside its chunk")); break
        if ws and ws[-1]["t1"] > d["audio_duration_s"] + 1.0:
            bad.append((m, -1, "past end of audio"))
    results.append(check("V5 word times are sane", not bad, str(bad[:3]) if bad else
                         f"{sum(1 for _ in allm)} runs checked"))

    # V6: the schema is what plan.md says.
    schema_bad = []
    for m in allm:
        d = json.load(open(m))
        for k in ("rec", "model_id", "versions", "seed", "decoding", "prompt",
                  "audio_duration_s", "chunks", "n_words"):
            if k not in d:
                schema_bad.append((m, f"meta missing {k}"))
        for c in d["chunks"]:
            if (c["nominal_s"] is None) != (c["rms_at_cut"] is None):
                schema_bad.append((m, "nominal_s and rms_at_cut disagree on null"))
        wp = os.path.join(os.path.dirname(m), "words.jsonl")
        with open(wp) as f:
            first = json.loads(f.readline())
        for k in ("w", "t0", "t1", "chunk", "conf"):
            if k not in first:
                schema_bad.append((m, f"word row missing {k}"))
    results.append(check("V6 schemas match the plan", not schema_bad,
                         str(schema_bad[:3]) if schema_bad else f"{len(allm)} runs"))

    # V7: comparative repetition and silence, from the scores file.
    if os.path.isfile(a.scores):
        # The comparison tiers only. `all` pools mls-test, which only the chosen configuration runs,
        # so comparing an `all` row against a baseline's would compare different corpora.
        aggs = {x["config"]: x for x in json.load(open(a.scores))["aggregates"]
                if x["tier"] == "comparison"}
        ch = aggs.get(CHOSEN)
        others = [c for c in aggs if c != CHOSEN]
        if ch and others:
            worse = [c for c in others
                     if aggs[c]["rep_fatal"] < ch["rep_fatal"]
                     or aggs[c]["silence_words"] < ch["silence_words"]]
            results.append(check("V7 chosen config no worse on repetition/silence", not worse,
                                 f"fatal {ch['rep_fatal']}, silence {ch['silence_words']}; "
                                 f"beaten by {worse}" if worse else
                                 f"fatal {ch['rep_fatal']}, silence words {ch['silence_words']}"))
            results.append(check("V7a figures carry denominators",
                                 all(aggs[c].get("silence_s") is not None for c in aggs),
                                 f"silence examined {ch['silence_s']}s"))

    # V8: the stage graph is sound and the parked rows are gone.
    #
    # This check listed dependents("audio") as exactly ("asr", "fusion") until 2026-10-05, when
    # Phase 15's `utterances` stage was added and the list became three long. The check was testing
    # the graph's literal shape rather than the property it cares about, which is that no bias stage
    # sits between audio and fusion any more. Written as a containment test it survives a later phase
    # adding another stage, which is exactly how it broke.
    from pipeline import stages
    audio_deps = stages.dependents("audio")
    g_ok = ("bias" not in stages.BY_TOKEN and "asr_biased" not in stages.BY_TOKEN
            and stages.BY_TOKEN["fusion"].depends_on == ("formulas", "asr")
            and "asr" in audio_deps and "fusion" in audio_deps
            and not any(t in audio_deps for t in ("bias", "asr_biased")))
    results.append(check("V8 stage graph is sound", g_ok,
                         f"dependents(audio)={stages.dependents('audio')}"))

    # the chunker unit tests
    r = subprocess.run([sys.executable, "-m", "pipeline.tests.test_chunker"],
                       capture_output=True, text=True)
    results.append(check("chunker unit tests", r.returncode == 0,
                         r.stdout.strip().splitlines()[-1] if r.stdout else ""))

    print()
    print(f"{sum(results)}/{len(results)} checks pass")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
