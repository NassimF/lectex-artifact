"""Phase 21: fusion, on the framework's own windows, formulas and transcript.

The configuration is the one the paper reports as \\textsc{LecTeX}: `qwen32b_quote15`, which is
Qwen2.5-32B-Instruct at temperature 0 reading `fusion/prompt_b_edit_script_q15.txt`. It is named
here by key, never by value, so this stage cannot drift from the evaluation:

    PAPER_CONFIG -> pipeline.eval_placement.CONFIGS[...] -> model, protocol, prompt file, budget

Everything that decides an answer is imported from `pipeline.eval_placement`: the prompt (read
from the file it was frozen in, with its hash), the `INSERT n AFTER: "quote"` parser including its
first-directive-wins rule, the quote resolver with its exact-then-fuzzy search and its 0.85
fabrication floor, and the verbalizer that writes each formula's spoken-form hint. What is new
here is the orchestration and the one thing the evaluation never needed: the splice.

NOT `qwen32b_quote15ne`. The anti-echo variant is a separate row in Table 5, "Ours, 15 words,
anti-echo". Taking it here would mean the framework ran a configuration the paper does not
headline.

THE SPLICE IS THE NEW PART, AND IT IS DELIBERATELY DUMB. The evaluation stopped at a word index,
because a position is all a placement metric needs. A framework has to emit the transcript. The
first task constraint says the speech is verbatim, so this never regenerates text: it splits the
window's word list at the resolved index and rejoins it around the formula. No word is
paraphrased, reordered or dropped, and that holds by construction rather than by the model's
restraint. A formula whose quote does not resolve is left unplaced and counted; it never falls
back to a guess, because a formula in the wrong sentence is worse for a reader who cannot see the
board than a formula that is absent.

    <torch env> python -m pipeline.run --video V --stages fusion
"""
import datetime
import json
import os
import time

from pipeline import eval_placement as P

PAPER_CONFIG = "qwen32b_quote15"
ENRICHED = "enriched.jsonl"
BATCH = 4


def _load(results_dir):
    """This run's windows: speech words from `align`, formula candidates from `formulas`."""
    speech = {}
    with open(os.path.join(results_dir, "05b_window_speech", "window_speech.jsonl")) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                speech[r["window_id"]] = r
    formulas = {}
    path = os.path.join(results_dir, "07_formulas", "formulas.jsonl")
    with open(path) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                formulas[r["window_id"]] = [x["latex"] for x in r["formulas"] if x.get("latex")]
    missing = sorted(set(formulas) - set(speech))
    if missing:
        raise SystemExit(f"{len(missing)} windows have formulas but no speech record "
                         f"(first: {missing[0]}); re-run the align stage")
    return speech, formulas


def strip_delimiters(latex):
    r"""Return the formula body, without whatever math delimiters the recognizer wrapped it in.

    PaddleOCR-VL returns display math as `\[ ... \]`, so splicing it inside `$...$` produced
    `$\[y'(x)=f(x,y(x))\]$` in the first end-to-end run: valid to no renderer and read aloud as
    punctuation by a screen reader, which is the audience. The splice owns the delimiter, so the
    body is unwrapped here first.
    """
    t = (latex or "").strip()
    for lo, hi in (("\\[", "\\]"), ("\\(", "\\)"), ("$$", "$$"), ("$", "$")):
        if t.startswith(lo) and t.endswith(hi) and len(t) > len(lo) + len(hi):
            t = t[len(lo):-len(hi)].strip()
            break
    return t


def splice(words, placements):
    """Rejoin a window's words around each insertion. `placements` is [(word_index, latex)].

    `word_index` is the index AFTER which the formula belongs, counted the way `resolve_quote`
    returns it: the number of words up to and including the quoted span. Insertions are applied
    from the back so earlier indices stay valid, which is why this does not need to renumber.

    TIES KEEP THE CALLER'S ORDER. Two formulas on one slide routinely resolve to the same index,
    and inserting twice at one position reverses them unless the second key says otherwise: the
    last insertion lands first. So equal indices are also sorted by descending position in
    `placements`, which leaves the output reading in the order the caller passed. Without it the
    release's formula order silently disagreed with the order of the labels it came from.
    """
    out = list(words)
    for seq, (idx, latex) in sorted(enumerate(placements), key=lambda t: (-t[1][0], -t[0])):
        idx = max(0, min(idx, len(out)))
        out.insert(idx, f"${strip_delimiters(latex)}$")
    return " ".join(out)


def run(results_dir, out_dir, config=PAPER_CONFIG):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    P._fusion_on_path()
    import verbalize as V

    spec = P.CONFIGS[config]
    assert spec["protocol"] == "edit_script", f"{config} is not the quotation protocol"
    tpl, prompt_hash = P.frozen_prompt(config)
    speech, formulas = _load(results_dir)

    todo = [w for w in sorted(formulas) if formulas[w]]
    name = spec["model"]
    assert torch.cuda.is_available(), "no GPU visible; the CPU torch build reports this silently"
    print(f"loading {name} on {torch.cuda.device_count()} GPU(s)...", flush=True)
    tok = AutoTokenizer.from_pretrained(name)
    tok.padding_side = "left"          # decoder-only batching: right padding corrupts generation
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, device_map="auto")
    model.eval()

    def formula_list(wid):
        lines = []
        for i, latex in enumerate(formulas[wid]):
            hint = " ".join(V.verbalize(latex)[:18])
            lines.append(f'{i + 1}. {latex}   (spoken roughly as: "{hint}")')
        return "\n".join(lines)

    stats = {"n_windows": len(speech), "n_windows_with_formulas": len(todo),
             "n_candidates": sum(len(formulas[w]) for w in todo),
             "n_named": 0, "n_placed": 0, "n_exact": 0, "n_fuzzy": 0,
             "n_fabricated": 0, "bad_number": 0, "duplicate": 0,
             "no_answer": 0, "truncated": 0}
    results, t0 = {}, time.time()

    for i in range(0, len(todo), BATCH):
        batch = todo[i:i + BATCH]
        prompts = [tpl.replace("{formulas}", formula_list(w))
                      .replace("{transcript}", speech[w]["speech_text"]) for w in batch]
        texts = [tok.apply_chat_template([{"role": "user", "content": p}],
                                         add_generation_prompt=True, tokenize=False)
                 for p in prompts]
        enc = tok(texts, return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=spec["max_new_tokens"], do_sample=False,
                                 pad_token_id=tok.pad_token_id or tok.eos_token_id)
        new = gen[:, enc["input_ids"].shape[1]:]
        n_new = (new != (tok.pad_token_id or tok.eos_token_id)).sum(dim=1)

        for wid, seq, used in zip(batch, new, n_new):
            raw = tok.decode(seq, skip_special_tokens=True).strip()
            pairs, s = P.parse_edit_script(raw, len(formulas[wid]))
            transcript = speech[wid]["speech_text"]
            placed, unplaced = [], []
            for k, quote in pairs:
                idx, score, how = P.resolve_quote(quote, transcript)
                stats["n_" + how] += 1
                if idx is None:
                    unplaced.append({"formula": formulas[wid][k], "quote": quote,
                                     "score": round(score, 3), "why": how})
                    continue
                placed.append({"formula": formulas[wid][k], "quote": quote,
                               "word_index": idx, "score": round(score, 3), "how": how})
            for key in ("n_named", "bad_number", "duplicate", "no_answer"):
                stats[key] += s.get(key, 0)
            stats["n_placed"] += len(placed)
            stats["truncated"] += int(int(used) >= spec["max_new_tokens"])
            results[wid] = {"placed": placed, "unplaced": unplaced, "raw": raw}
        print(f"  {min(i + BATCH, len(todo))}/{len(todo)} windows, "
              f"{time.time() - t0:.0f}s", flush=True)

    out_path = os.path.join(out_dir, ENRICHED)
    with open(out_path, "w") as f:
        for wid in sorted(speech):
            rec = speech[wid]
            r = results.get(wid, {"placed": [], "unplaced": []})
            words = [x["w"] for x in rec["words"]]
            f.write(json.dumps({
                "window_id": wid, "start": rec["start"], "end": rec["end"],
                "n_words": rec["n_words"],
                "enriched_text": splice(words, [(p["word_index"], p["formula"])
                                                for p in r["placed"]]),
                "placements": r["placed"], "unplaced": r["unplaced"],
            }, ensure_ascii=False) + "\n")

    stats.update({"generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
                  "config": config, "model": name, "temperature": 0.0,
                  "protocol": spec["protocol"], "prompt_sha256_12": prompt_hash,
                  "wall_s": round(time.time() - t0, 1)})
    with open(os.path.join(out_dir, "raw_selector", "answers.json"), "w") as f:
        json.dump({"config": config, "prompt_sha256_12": prompt_hash,
                   "windows": {w: r["raw"] for w, r in results.items()}}, f,
                  indent=1, ensure_ascii=False)
    return stats
