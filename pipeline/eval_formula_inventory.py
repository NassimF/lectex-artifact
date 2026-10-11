"""Task group 1a: extract our own formula candidates for the 93 evaluation windows.

    # stage 1, CPU, the paddle env, writes crops to disk
    PADDLE_PDX_CACHE_HOME=/workspace/storage/paddlex_cache \
    PADDLE_PDX_MODEL_SOURCE=huggingface PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True \
    /root/miniconda3/envs/ocr-paddlevl/bin/python -m pipeline.eval_formula_inventory --stage crops

    # stage 2, GPU, the mineru env, reads those crops
    HF_HOME=/workspace/storage/hf-cache \
    /root/miniconda3/envs/ocr-mineru-gpu/bin/python -m pipeline.eval_formula_inventory --stage recognize

Spec: `specs/2026-10-07-fusion-isolating-eval/`. Two stages because the two models live in two
environments that cannot be loaded together: `PP-DocLayout_plus-L` needs paddle, which has no GPU
build available on this box, and UniMERNet-small needs torch. The crops on disk are the interface.

WHY ONE KEYFRAME PER WINDOW AND WHICH ONE. A window is an interval, not an instant, so there is no
frame "at" its timestamp. We take the **last frame strictly inside it**, which is M3AV's own rule
(their deduplication keeps the last frame of each segment) and holds the most complete state of a
slide built up line by line. Our frames sit on whole seconds while 254 of M3AV's 494 window ends
fall on a `.45` fraction, so the keyframe is typically 450 ms before their slide was captured. That
offset is recorded per window: it is normally under 1 s, and a window where it is large is one whose
keyframe is least representative.

WHY THERE IS A FALLBACK, AND WHY IT IS NOT OPTIONAL. The detector returned **zero formula regions on
4 of 10 handwritten frames** of `MLS-C00E5` in the 2026-10-07 probe, on frames where PaddleOCR had
found 15 to 21 text blocks each. The content was there; only the label was missing. Without a
fallback those slides contribute no candidates and score `no_crop` by construction, which measures
the layout model rather than this pipeline.

THE FALLBACK'S FIRST SHAPE FAILED, MEASURED 2026-10-08, AND THIS IS THE SECOND. Grouping OCR blocks
into row bands and cropping each **group** produced 153 of the 719 ground-truth formulas' windows and
matched **one**. The reason is visible in the output: a grouped crop is a whole multi-line board, and
UniMERNet returns a single garbled `\begin{array}` blob for it, which contains no individual formula
as a substring. The detector windows matched 15.5% over the same recognizer, so the difference was
not the material but how it was cut.

So the fallback now crops **per OCR block**, one text line at a time, which is the granularity the
detector gives on the frames it does handle. Two consequences, both recorded per crop. The crop count
rises, since a frame carries about 17 blocks where it used to produce one or two groups. And the
candidates are no longer filtered for being mathematics at all, so a **symbol-density** test drops
blocks that are plainly prose before they reach the recognizer: it is a cost filter, kept deliberately
permissive, because a wrongly dropped block is a formula lost while a wrongly kept one costs 0.93 s.
"""
import argparse
import datetime
import json
import os
import time

OUT_DIR = "results/eval/fusion_isolating"
CROPS_DIR = os.path.join(OUT_DIR, "crops")
#: Our chosen keyframe per window, saved as a slide image under M3AV's own slide-name scheme,
#: `<REC>-<end_ms:07d>.jpg`, which is exactly the window id. So our slide for a window carries the
#: same filename theirs does (`../m3av/experiments/ocr_bench/samples/MLS-C123F-0824500.jpg`), and
#: the two can be opened side by side without a lookup table. The pixels are ours, the name is
#: theirs, and that is the point: these are the images every figure in this evaluation rests on.
SLIDES_DIR = os.path.join(OUT_DIR, "slides")
INVENTORY = os.path.join(OUT_DIR, "formula_inventory.json")
#: One inventory per recognizer, so a switch is a comparison rather than an overwrite. The
#: unsuffixed path above stays as the ACTIVE inventory that the matcher reads.
INVENTORY_FOR = {"unimernet": os.path.join(OUT_DIR, "formula_inventory.unimernet.json"),
                 "paddleocrvl": os.path.join(OUT_DIR, "formula_inventory.paddleocrvl.json")}
CROPLIST = os.path.join(OUT_DIR, "crops.json")

DETECTOR = "PP-DocLayout_plus-L"
RECOGNIZER = "unimernet_hf_small_2503"
PVL_MODEL = "PaddlePaddle/PaddleOCR-VL-1.6"

#: PaddleOCR-VL's formula mode. `use_layout_detection=False` plus this label is the documented way
#: to say "this image is one formula", which is exactly what a crop is. The bake-off's settings are
#: reused verbatim so the two runs are comparable: greedy, repetition_penalty 1.05, and small images
#: upscaled 2x, which matters more here than it did there because a single OCR-block crop is often
#: only 40 pixels tall.
PVL_PROMPT = "Formula:"
PVL_MAX_NEW_TOKENS = 512
PVL_REPETITION_PENALTY = 1.05
PVL_UPSCALE_BELOW = 1500

#: Padding around a cropped OCR block, as a fraction of the frame, so a glyph's ascender or a
#: fraction bar just outside the detected box is not cut off.
PAD_FRAC = 0.010

#: The symbol-density test. A block passes if it carries any of these, which is deliberately
#: permissive: a wrongly dropped block is a ground-truth formula lost for good, while a wrongly kept
#: one costs 0.93 s of GPU. Tested against the block's raw OCR text, not its normalization.
MATH_CHARS = set("=+<>≤≥≠±∓×÷∞∫∑∏√∂∇αβγδεθλμνπρσστφχψωΓΔΘΛΞΠΣΦΨΩ^_/|{}[]()")
MIN_MATH_FRAC = 0.04        # at least this share of characters are mathematical
MIN_BLOCK_CHARS = 1


def looks_mathematical(text):
    """Whether an OCR block is worth sending to the formula recognizer.

    Permissive on purpose, and the asymmetry is the whole design: a formula wrongly dropped here can
    never be matched later, while a prose line wrongly kept costs one second and one junk candidate.
    A single-character block passes, because `\lambda` alone is a ground-truth formula in this corpus.
    """
    t = (text or "").strip()
    if len(t) < MIN_BLOCK_CHARS:
        return False
    if len(t) <= 3:
        return True                      # too short to judge; a bare symbol is often the formula
    n_math = sum(1 for ch in t if ch in MATH_CHARS)
    n_digit = sum(1 for ch in t if ch.isdigit())
    return (n_math + 0.5 * n_digit) / len(t) >= MIN_MATH_FRAC


def eval_windows():
    """The 93 evaluation windows with their intervals, from the answer key's own window list."""
    import collections
    ids = set()
    base = "results/fusion/step_03b_llm_anchors/llama33_70b"
    for p in ("anchors_llm.json", "dev_rest/anchors_llm.json", "test/anchors_llm.json"):
        with open(os.path.join(base, p)) as f:
            ids |= set(json.load(f))
    with open("results/fusion/step_01_gold/gold_windows.json") as f:
        windows = [w for w in json.load(f) if w["window_id"] in ids]
    assert len(windows) == len(ids) == 93, (len(windows), len(ids))
    # E1: MLS only. Checked here rather than trusted, because the Phase 14 headline was caught
    # pooling CHI-57172 with the MLS dev lectures and specs/evaluation.md §0 says to confirm the
    # lecture list behind a figure, not its tier name.
    bad = sorted({w["rec"] for w in windows if not w["rec"].startswith("MLS-")})
    assert not bad, f"non-MLS lectures in the evaluation set: {bad}"
    windows.sort(key=lambda w: (w["rec"], w["start"]))
    print(f"{len(windows)} windows over {len(collections.Counter(w['rec'] for w in windows))} "
          f"MLS lectures, {sum(w['n_gold'] for w in windows)} ground truth formulas")
    return windows


def keyframe(rec, end_s, root="pipeline/results", direct=False):
    """The last frame strictly inside the window. Returns (file, t, offset_from_window_end).

    `root` and `direct` exist so `pipeline.formula_extract` can reuse this rule on a framework
    run's own results directory without copying it. Defaults reproduce the evaluation exactly:
    `root/<rec>/01_frames`. With `direct=True` the frames live at `root/01_frames`, which is the
    layout `pipeline.run` writes for a single video.
    """
    from pipeline import windows as W

    base = root if direct else os.path.join(root, rec)
    with open(os.path.join(base, "01_frames", "frames.index.json")) as f:
        idx = json.load(f)
    fr = idx["frames"][W.keyframe_index(idx["frames"], end_s)]
    return fr["file"], float(fr["t"]), round(end_s - float(fr["t"]), 3)


def frame_blocks(rec, file_name, root="pipeline/results", direct=False):
    """That frame's OCR blocks. `root`/`direct` as in `keyframe`; defaults are the evaluation's."""
    base = root if direct else os.path.join(root, rec)
    with open(os.path.join(base, "02_ocr", "frames_ocr.jsonl")) as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                if row["file"] == file_name:
                    return row.get("blocks") or []
    return []


def block_crops(blocks, width, height):
    """One crop per OCR block, padded, for frames the detector declined.

    Replaced the row-band grouping on 2026-10-08 after it matched 1 of 153 formulas. See the module
    docstring. Returns `(boxes, n_blocks_seen, n_blocks_kept)` so the report can say how much the
    symbol-density test dropped.
    """
    pad_x, pad_y = PAD_FRAC * width, PAD_FRAC * height
    boxes, kept = [], 0
    for b in blocks or ():
        bb = b.get("bbox")
        if not bb:
            continue
        if not looks_mathematical(b.get("text")):
            continue
        kept += 1
        boxes.append([max(0, int(bb[0] - pad_x)), max(0, int(bb[1] - pad_y)),
                      min(width, int(bb[2] + pad_x)), min(height, int(bb[3] + pad_y))])
    return boxes, len(blocks or ()), kept


def stage_crops():
    """Detect formula regions, fall back to grouped OCR blocks, write the crops to disk."""
    from PIL import Image
    from paddleocr import LayoutDetection

    windows = eval_windows()
    det = LayoutDetection(model_name=DETECTOR, device="cpu")
    os.makedirs(CROPS_DIR, exist_ok=True)
    os.makedirs(SLIDES_DIR, exist_ok=True)

    rows, t0 = [], time.time()
    for n, w in enumerate(windows, 1):
        rec, wid = w["rec"], w["window_id"]
        fname, ft, offset = keyframe(rec, w["end"])
        fpath = f"pipeline/results/{rec}/01_frames/{fname}"
        img = Image.open(fpath).convert("RGB")
        width, height = img.size

        slide_name = f"{wid}.jpg"
        img.save(os.path.join(SLIDES_DIR, slide_name), quality=95)

        res = list(det.predict(fpath))
        d = res[0].json["res"] if hasattr(res[0], "json") else res[0]
        boxes = [[int(v) for v in b["coordinate"]]
                 for b in (d.get("boxes") or []) if b.get("label") == "formula"]
        source, n_seen, n_kept = "detector", None, None
        if not boxes:
            boxes, n_seen, n_kept = block_crops(frame_blocks(rec, fname), width, height)
            source = "ocr_blocks"

        cands = []
        for k, bb in enumerate(boxes):
            if bb[2] - bb[0] < 8 or bb[3] - bb[1] < 8:
                continue                      # a crop too small to hold a glyph
            name = f"{wid}_{k}.png"
            img.crop(tuple(bb)).save(os.path.join(CROPS_DIR, name))
            cands.append({"bbox": bb, "crop": name, "latex": None, "seconds": None})
        rows.append({"window_id": wid, "rec": rec, "split": w.get("split"),
                     "frame": fname, "frame_t": ft, "keyframe_offset_s": offset,
                     "slide_image": slide_name,
                     "source": source, "n_gold": w["n_gold"],
                     "n_blocks_seen": n_seen, "n_blocks_kept": n_kept,
                     "n_candidates": len(cands), "candidates": cands})
        print(f"[{n:3d}/93] {wid:22s} {source:10s} {len(cands):2d} crops  gold {w['n_gold']:2d}",
              flush=True)

    payload = {"generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
               "detector": DETECTOR, "model": None,
               "n_windows": len(rows),
               "n_fallback_windows": sum(1 for r in rows if r["source"] == "ocr_blocks"),
               "n_candidates": sum(r["n_candidates"] for r in rows),
               "slides_dir": SLIDES_DIR,
               "n_gold": sum(r["n_gold"] for r in rows),
               "stage_crops_wall_s": round(time.time() - t0, 1),
               "windows": rows}
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(CROPLIST, "w") as f:
        json.dump(payload, f, indent=1)
    print(f"\n{payload['n_candidates']} crops from {len(rows)} windows, "
          f"{payload['n_fallback_windows']} used the OCR-block fallback, "
          f"{payload['stage_crops_wall_s']:.0f}s")
    print(f"wrote {CROPLIST}")


def stage_recognize_pvl():
    """Run PaddleOCR-VL over every crop. The alternative recognizer, the author's call 2026-10-08.

    Chosen on the probe rather than on a bake-off: on the same nine crops it wrote handwritten prose
    as `\\text{If}~T=n` where PP-FormulaNet hallucinated it into `\\therefore\\tan d e p e n d e m t`,
    which is the failure mode that matters most on a corpus that is 31% handwritten tablet work. It
    costs about 5x UniMERNet-small per crop.
    """
    import torch
    from PIL import Image
    from transformers import AutoModelForCausalLM, AutoProcessor

    with open(CROPLIST) as f:
        payload = json.load(f)
    # trust_remote_code, added 2026-10-11: PaddleOCR-VL ships custom modelling code. Without it
    # transformers blocks on an interactive y/N prompt. It changes no output, only who answers.
    model = AutoModelForCausalLM.from_pretrained(
        PVL_MODEL, torch_dtype=torch.bfloat16, trust_remote_code=True).to("cuda").eval()
    proc = AutoProcessor.from_pretrained(PVL_MODEL, trust_remote_code=True)
    print(f"loaded {PVL_MODEL} on {torch.cuda.get_device_name(0)}")

    def read(path):
        img = Image.open(path).convert("RGB")
        w, h = img.size
        if w < PVL_UPSCALE_BELOW and h < PVL_UPSCALE_BELOW:
            img = img.resize((w * 2, h * 2), Image.Resampling.LANCZOS)
        msgs = [{"role": "user", "content": [{"type": "image", "image": img},
                                             {"type": "text", "text": PVL_PROMPT}]}]
        inp = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True,
                                       return_dict=True, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=PVL_MAX_NEW_TOKENS,
                                 repetition_penalty=PVL_REPETITION_PENALTY, do_sample=False)
        return proc.decode(out[0][inp["input_ids"].shape[-1]:-1]).strip()

    t0, n = time.time(), 0
    for i, win in enumerate(payload["windows"], 1):
        for c in win["candidates"]:
            t1 = time.time()
            c["latex"] = read(os.path.join(CROPS_DIR, c["crop"]))
            c["seconds"] = round(time.time() - t1, 2)
            n += 1
        print(f"[{i:3d}/93] {win['window_id']:22s} {win['n_candidates']:2d} crops", flush=True)

    payload["model"] = PVL_MODEL
    payload["prompt"] = PVL_PROMPT
    payload["generated_at"] = datetime.datetime.now().isoformat(timespec="seconds")
    payload["stage_recognize_wall_s"] = round(time.time() - t0, 1)
    payload["seconds_per_crop"] = round((time.time() - t0) / max(n, 1), 3)
    for path in (INVENTORY_FOR["paddleocrvl"], INVENTORY):
        with open(path, "w") as f:
            json.dump(payload, f, indent=1, ensure_ascii=False)
    print(f"\n{n} crops in {payload['stage_recognize_wall_s']:.0f}s "
          f"({payload['seconds_per_crop']:.2f}s each)")
    print(f"wrote {INVENTORY_FOR['paddleocrvl']} and {INVENTORY}")


def stage_recognize(batch_size=16):
    """Run UniMERNet-small over every crop and fill in the LaTeX."""
    import glob
    import numpy as np
    import torch
    from PIL import Image
    from mineru.model.mfr.unimernet.Unimernet import UnimernetModel

    with open(CROPLIST) as f:
        payload = json.load(f)
    weights = glob.glob("/workspace/storage/hf-cache/hub/"
                        "models--opendatalab--PDF-Extract-Kit-1.0/snapshots/*/models/MFR/"
                        + RECOGNIZER)[0]
    model = UnimernetModel(weight_dir=weights, _device_="cuda")
    print(f"loaded {RECOGNIZER} on {torch.cuda.get_device_name(0)}")

    def read(path):
        arr = np.array(Image.open(path).convert("RGB"))
        h, w = arr.shape[:2]
        out = model.predict([{"label": "display_formula", "bbox": [0, 0, w, h], "score": 1.0}],
                            arr, batch_size=1)
        return out[0].get("latex", "") if out else ""

    t0, n = time.time(), 0
    for i, win in enumerate(payload["windows"], 1):
        for c in win["candidates"]:
            t1 = time.time()
            c["latex"] = read(os.path.join(CROPS_DIR, c["crop"]))
            c["seconds"] = round(time.time() - t1, 2)
            n += 1
        print(f"[{i:3d}/93] {win['window_id']:22s} {win['n_candidates']:2d} crops", flush=True)

    payload["model"] = RECOGNIZER
    payload["generated_at"] = datetime.datetime.now().isoformat(timespec="seconds")
    payload["stage_recognize_wall_s"] = round(time.time() - t0, 1)
    payload["seconds_per_crop"] = round((time.time() - t0) / max(n, 1), 3)
    for path in (INVENTORY_FOR["unimernet"], INVENTORY):
        with open(path, "w") as f:
            json.dump(payload, f, indent=1, ensure_ascii=False)
    print(f"\n{n} crops in {payload['stage_recognize_wall_s']:.0f}s "
          f"({payload['seconds_per_crop']:.2f}s each)")
    print(f"wrote {INVENTORY}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m pipeline.eval_formula_inventory",
                                 description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=("crops", "recognize"), required=True)
    ap.add_argument("--recognizer", choices=("unimernet", "paddleocrvl"), default="unimernet",
                    help="which formula model reads the crops; each writes its own inventory so a "
                         "switch is a comparison rather than an overwrite")
    args = ap.parse_args(argv)
    if args.stage == "crops":
        stage_crops()
    elif args.recognizer == "paddleocrvl":
        stage_recognize_pvl()
    else:
        stage_recognize()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
