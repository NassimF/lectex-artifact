"""Task group 2 of the end-to-end VLM baseline: run the model over the 93 evaluation windows.

Spec: `specs/2026-10-09-vlm-baseline/`. Two configurations, differing only in the frames the model
is shown:

  `vlm_keyframe`  the one keyframe our own OCR read, so the comparison isolates reading from frame
                  selection
  `vlm_sampled`   one frame every 30 s on a grid anchored at the window's last frame, so the model
                  has to find the slide's content itself among mid-build and superseded states

Both get the window's audio, the frozen prompt, and nothing else: no OCR output, no recognizer
output, no formula list. The call path here is the one `pipeline/eval_vlm_probe.py` verified on
2026-10-09, including the two things that had to be found by running it:

  * **cast the float32 features to the model's dtype.** The feature extractor returns float32 mel
    features and pixels, the weights are bfloat16, and the audio tower's first convolution raises
    instead of promoting.
  * **one GPU, not two.** `device_map="auto"` cannot hook this architecture's fused MoE expert
    parameters, leaves them unhooked on the second card, and every call dies with "two devices".

Usage:
    HF_HOME=/workspace/storage/hf-cache python -m pipeline.eval_vlm_run --config vlm_keyframe
    HF_HOME=/workspace/storage/hf-cache python -m pipeline.eval_vlm_run --config vlm_sampled
"""

import argparse
import datetime
import hashlib
import json
import os
import sys
import time

INPUT_ROOT = "results/eval/vlm_baseline/inputs"
RAW_ROOT = "results/eval/vlm_baseline/raw"
RUN_META = "results/eval/vlm_baseline/run.{config}.json"
PROMPT = "fusion/prompt_c_vlm_enriched.txt"
MODEL_ID = "Qwen/Qwen3-Omni-30B-A3B-Instruct"

MAX_NEW_TOKENS = 4096
SAMPLED_FPS = 1.0 / 30.0
SEED = 1234

CONFIGS = {
    "vlm_keyframe": {"frames_policy": "keyframe"},
    "vlm_sampled": {"frames_policy": "sampled_30s_end_anchored"},
}


def frozen_prompt():
    """The prompt, with the two assertions that stop the wrong file running silently."""
    with open(PROMPT) as f:
        text = f.read()
    assert "$" in text and "Transcribe" in text, "prompt file does not look like the VLM prompt"
    assert "\\frac" not in text, "the prompt must not contain a formula from any slide"
    return text, hashlib.sha256(text.encode()).hexdigest()[:12]


def load_windows():
    rows = []
    for wid in sorted(os.listdir(INPUT_ROOT)):
        p = os.path.join(INPUT_ROOT, wid, "inputs.json")
        if os.path.isfile(p):
            with open(p) as f:
                rows.append(json.load(f))
    assert len(rows) == 93, f"expected 93 window directories, found {len(rows)}"
    assert not any(r["window_id"].startswith("CHI") for r in rows), "a non-MLS window reached the run"
    return rows



#: The project's repetition rule, from Phase 10's OCR audit and reused in Phase 14: a 5-gram
#: repeated 5 times. Here it is applied to the TAIL of the generation as a stopping criterion.
#:
#: WHY THIS AND NOT A DECODING CHANGE. The probe showed both answers degenerating into a loop and
#: running to the cap: the 894 s window's transcript becomes ".com .com .com", the 1 s window's ends
#: in hundreds of blank lines. The model card states that every Qwen3-Omni **Instruct** benchmark
#: number the vendor publishes uses greedy decoding without sampling, and `generation_config.json`
#: configures only the Talker, so greedy IS the vendor's protocol and switching to sampling would be
#: tuning the baseline rather than measuring it. Stopping at the loop leaves the content greedy
#: produced before it untouched, and saves about four minutes per window.
LOOP_NGRAM = 5
LOOP_REPEATS = 5
#: The token period is searched rather than assumed, and the range is wide for a measured reason.
#: A period of 12 was not enough: in the first 26 windows of `vlm_keyframe`, three degenerated into
#: a loop that repeats a BLOCK of four formulas separated by the literal word "assistant", 58 times
#: in one window, which has a period near 40 tokens. Those windows ran the full 4,096 tokens and
#: produced 239 insertions of which only 10 were distinct. 64 covers that and still costs only 64
#: list comparisons per generated token.
LOOP_MAX_PERIOD = 64
LOOP_WINDOW = 120
LOOP_MIN_DISTINCT = 8


def loop_stopper(prompt_len):
    """Stop once the tail is one short pattern repeated `LOOP_REPEATS` times, at ANY period.

    The first version of this fixed the period at `LOOP_NGRAM` tokens and **did not fire** on the
    894 s window's `.com .com` loop, which repeats with a different token period: measured
    2026-10-09, it still ran the full 4,096 tokens. The period is therefore searched over 1 to
    `LOOP_MAX_PERIOD`, and a second, blunter condition catches near-loops that are not exactly
    periodic: a tail of `LOOP_WINDOW` tokens drawn from fewer than `LOOP_MIN_DISTINCT` distinct ids
    is degenerate whatever its structure, which is what a whitespace loop looks like.
    """
    from transformers import StoppingCriteria

    class LoopStop(StoppingCriteria):
        def __init__(self):
            self.fired = False
            self.reason = None

        def __call__(self, input_ids, scores, **kwargs):
            ids = input_ids[0, prompt_len:].tolist()
            for p in range(1, LOOP_MAX_PERIOD + 1):
                span = p * LOOP_REPEATS
                if len(ids) < span:
                    break
                tail = ids[-span:]
                pat = tail[:p]
                if all(tail[i * p:(i + 1) * p] == pat for i in range(LOOP_REPEATS)):
                    self.fired, self.reason = True, f"period_{p}"
                    return True
            if len(ids) >= LOOP_WINDOW:
                tail = ids[-LOOP_WINDOW:]
                if len(set(tail)) < LOOP_MIN_DISTINCT:
                    self.fired, self.reason = True, "low_entropy_tail"
                    return True
            return False

    return LoopStop()


def strip_loop_tail(text):
    """Remove a degenerate repeated tail, returning (text, n_chars_removed).

    The stopping criterion fires only after 25 tokens of loop, and a loop can also be made of
    whitespace that tokenises irregularly, so the tail is stripped again here. Left in place it
    would wreck both the alignment and the speech word error rate, and it carries no content.
    """
    words = text.split()
    for n in range(1, 9):
        if len(words) < n * LOOP_REPEATS:
            continue
        pat = words[-n:]
        k = 0
        while len(words) >= (k + 1) * n and words[len(words) - (k + 1) * n:len(words) - k * n] == pat:
            k += 1
        if k >= LOOP_REPEATS:
            kept = " ".join(words[:len(words) - (k - 1) * n])
            return kept, len(text) - len(kept)
    return text, 0

def count_modalities(tok, input_ids):
    out = {}
    for name, piece in (("audio", "<|audio_pad|>"), ("image", "<|image_pad|>"),
                        ("video", "<|video_pad|>")):
        tid = tok.convert_tokens_to_ids(piece)
        out[f"n_{name}_tokens"] = int((input_ids == tid).sum()) if tid is not None else 0
    out["n_prompt_tokens"] = int(input_ids.numel())
    return out


def load_model():
    import torch
    from transformers import AutoProcessor, Qwen3OmniMoeThinkerForConditionalGeneration

    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = Qwen3OmniMoeThinkerForConditionalGeneration.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa")
    model.eval()
    return processor, model


def one_window(model, processor, config, win, prompt_text):
    """One call. Returns (answer or None, record). A failure is recorded, never raised away."""
    import soundfile as sf
    import torch
    from PIL import Image

    wdir = os.path.join(INPUT_ROOT, win["window_id"])
    audio, sr = sf.read(os.path.join(wdir, win["audio"]["file"]), dtype="float32")
    # WHICH MODALITIES ARE DECLARED, and why it differs between the two configurations. The
    # template expands one pad placeholder per declared content item, and
    # `replace_multimodal_special_tokens` then consumes one entry per placeholder:
    #
    #   use_audio_in_video=False  the image and the audio placeholders expand independently, so
    #                             BOTH must be declared. Omitting the audio item drops the audio
    #                             silently: the probe's first run consumed 0 audio tokens,
    #                             described the slide from the image alone and hit the cap.
    #   use_audio_in_video=True   the VIDEO placeholder itself consumes one audio length and one
    #                             video grid, interleaving the two streams by time index inside a
    #                             single vision block. Declaring the audio as well makes the audio
    #                             placeholder consume the only audio length first, and the video
    #                             branch then raises StopIteration.
    content = [{"type": "text", "text": prompt_text}]
    kwargs = {}
    sampled = config == "vlm_sampled"

    if sampled:
        files = win["sampled_frames"]["files"]
        kwargs["videos"] = [[Image.open(os.path.join(wdir, f)).convert("RGB") for f in files]]
        kwargs["fps"] = SAMPLED_FPS
        content.insert(0, {"type": "video", "video": files})   # carries the audio with it
        asked = {"n_frames": len(files), "fps": SAMPLED_FPS,
                 "frame_t_s": win["sampled_frames"]["t_s"]}
    else:
        kwargs["images"] = [Image.open(os.path.join(wdir, "frame.jpg")).convert("RGB")]
        content.insert(0, {"type": "audio", "audio": "audio.flac"})
        content.insert(0, {"type": "image", "image": "frame.jpg"})
        asked = {"n_frames": 1, "frame_t_s": [win["keyframe"]["t_s"]]}

    text = processor.apply_chat_template([{"role": "user", "content": content}],
                                         tokenize=False, add_generation_prompt=True)
    rec = {"window_id": win["window_id"], "rec": win["rec"], "split": win["split"],
           "window_s": win["window_s"], "audio_s": win["audio"]["duration_s"], "asked": asked}
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    answer = None
    try:
        batch = processor(text=[text], audio=[audio], sampling_rate=sr,
                          use_audio_in_video=sampled, return_tensors="pt", padding=True, **kwargs)
        batch = batch.to(model.device)
        for k, v in list(batch.items()):
            if hasattr(v, "dtype") and v.dtype.is_floating_point:
                batch[k] = v.to(model.dtype)
        rec["consumed"] = count_modalities(processor.tokenizer, batch["input_ids"])
        for k in ("video_grid_thw", "image_grid_thw"):
            if k in batch:
                rec["consumed"][k] = batch[k].tolist()
        stopper = loop_stopper(batch["input_ids"].shape[1])
        with torch.no_grad():
            out = model.generate(**batch, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                                 stopping_criteria=[stopper],
                                 use_audio_in_video=sampled)
        gen = out[0][batch["input_ids"].shape[1]:]
        answer = processor.tokenizer.decode(gen, skip_special_tokens=True)
        answer, n_stripped = strip_loop_tail(answer)
        rec["consumed"]["n_generated_tokens"] = int(gen.numel())
        rec["truncated"] = int(gen.numel()) >= MAX_NEW_TOKENS
        rec["stopped_on_loop"] = bool(stopper.fired)
        rec["loop_reason"] = stopper.reason
        rec["loop_chars_stripped"] = n_stripped
        rec["ok"] = True
    except Exception as e:                                  # noqa: BLE001 - the class is the result
        rec["ok"] = False
        rec["truncated"] = False
        rec["error_class"] = type(e).__name__
        rec["error"] = str(e)[:500]
    rec["wall_clock_s"] = round(time.time() - t0, 1)
    rec["peak_gpu_bytes"] = int(torch.cuda.max_memory_allocated())
    return answer, rec


def main(argv=None):
    import torch

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", choices=tuple(CONFIGS), required=True)
    ap.add_argument("--limit", type=int, help="first N windows only, for a smoke run")
    a = ap.parse_args(argv)

    prompt_text, sha = frozen_prompt()
    windows = load_windows()
    if a.limit:
        windows = windows[:a.limit]
    raw_dir = os.path.join(RAW_ROOT, a.config)
    os.makedirs(raw_dir, exist_ok=True)

    torch.manual_seed(SEED)
    print(f"{a.config}: {len(windows)} windows, prompt {sha}")
    processor, model = load_model()
    print(f"model on cuda:0, {torch.cuda.memory_allocated(0) / 2**30:.1f} GiB", flush=True)

    rows, t_start = [], time.time()
    for i, win in enumerate(windows, 1):
        answer, rec = one_window(model, processor, a.config, win, prompt_text)
        if answer is not None:
            with open(os.path.join(raw_dir, f"{win['window_id']}.txt"), "w") as f:
                f.write(answer)
            rec["answer_chars"] = len(answer)
            rec["n_dollar_pairs"] = answer.count("$") // 2
        rows.append(rec)
        if i % 5 == 0 or i == len(windows) or not rec["ok"]:
            done = sum(1 for r in rows if r["ok"])
            print(f"  {i}/{len(windows)} windows, {done} ok, "
                  f"{(time.time() - t_start) / 60:.1f} min elapsed", flush=True)
            if not rec["ok"]:
                print(f"    {rec['window_id']}: {rec['error_class']} {rec['error'][:160]}",
                      flush=True)
        # Written every window, so a run killed part way through is not lost.
        payload = {
            "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
            "config": a.config,
            "frames_policy": CONFIGS[a.config]["frames_policy"],
            "model_id": MODEL_ID,
            "prompt_sha256_12": sha,
            "decoding": {"strategy": "greedy", "do_sample": False, "seed": SEED,
                         "max_new_tokens": MAX_NEW_TOKENS},
            "n_windows": len(windows),
            "n_ok": sum(1 for r in rows if r["ok"]),
            "n_truncated": sum(1 for r in rows if r.get("truncated")),
            "n_stopped_on_loop": sum(1 for r in rows if r.get("stopped_on_loop")),
            "wall_clock_s": round(time.time() - t_start, 1),
            "windows": rows,
        }
        with open(RUN_META.format(config=a.config), "w") as f:
            json.dump(payload, f, indent=1)

    trunc = [r["window_id"] for r in rows if r.get("truncated")]
    failed = [r["window_id"] for r in rows if not r["ok"]]
    print(f"done: {payload['n_ok']}/{len(windows)} ok, {len(trunc)} truncated, "
          f"{payload['n_stopped_on_loop']} stopped on a repetition loop, "
          f"{payload['wall_clock_s'] / 60:.1f} min")
    if trunc:
        # Counted and reported, not a refusal: with the loop stop in place a truncated window is one
        # where the model generated the whole budget WITHOUT stopping, which is the finding itself.
        # See the amended V13 in `specs/2026-10-09-vlm-baseline/validation.md`.
        print(f"ran to the cap without stopping ({len(trunc)}): {trunc}")
    if failed:
        print(f"FAILED: {failed}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
