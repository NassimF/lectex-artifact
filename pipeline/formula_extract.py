"""Phases 20 and 11, together: formula candidates for the framework's own slide windows.

This is the recipe the fusion-isolating evaluation used, pointed at our own windows instead of
the corpus's. Nothing about the mechanism is re-decided or re-written here: the detector, the
OCR-block fallback, the symbol-density test, the crop padding, the keyframe rule, the recognizer
and its decoding settings are all imported from `pipeline.eval_formula_inventory`, which is where
they were measured. If a constant moves there, it moves here, and the framework cannot silently
drift away from the numbers in `pipeline/reports/eval-formula-coverage.md`.

What differs, and legitimately so, is only the orchestration: where the windows come from, where
the crops go, and the output schema.

    corpus windows  ->  eval_formula_inventory.stage_crops / stage_recognize_pvl
    our windows     ->  this module's crops() / recognize()

WHY THIS DELETES PHASE 11 RATHER THAN IMPLEMENTING IT. Phase 11 was going to route a subset of
frames to a formula engine and merge that engine's inline LaTeX back into the text pass. The
evaluation recipe needs no routing decision: every window's keyframe goes through the detector,
and a window the detector declines falls back to its own OCR blocks, so there is no frame that
must be classified in advance and no classifier to be wrong.

WHY TWO STAGES. `PP-DocLayout_plus-L` needs paddle, which has no GPU build on this box, and
PaddleOCR-VL needs torch. The two cannot be loaded in one interpreter, so the crops on disk are
the interface, exactly as in the evaluation:

    PADDLE_PDX_CACHE_HOME=... <paddle env python> -m pipeline.run --video V --stages formula_crops
    HF_HOME=...               <torch env python>  -m pipeline.run --video V --stages formulas
"""
import datetime
import json
import os
import time

from pipeline import eval_formula_inventory as E

CROPLIST = "crops.json"          # written by crops(), read by recognize()
CROPS_SUBDIR = "crops"
FORMULAS = "formulas.jsonl"      # the stage output the fusion stage consumes


def windows_from_slides(results_dir, rec):
    """Our own slide windows, from the `slides` stage, in the shape the crop loop wants.

    `slides.json` records carry `name`, `start` and `end`; the evaluation's records carry
    `window_id`, `rec`, `start`, `end` and `n_gold`. Only the first four are used downstream of
    this adapter, and `n_gold` has no meaning off the corpus, so it is absent rather than faked.
    """
    path = os.path.join(results_dir, "03_slides", "slides.json")
    with open(path) as f:
        doc = json.load(f)
    rows = doc.get("windows") or doc.get("slides") or (doc if isinstance(doc, list) else [])
    out = []
    for w in rows:
        out.append({"window_id": w.get("name") or w.get("window_id"),
                    "rec": w.get("rec") or rec,
                    "start": float(w["start"]), "end": float(w["end"])})
    if not out:
        raise SystemExit(f"{path} holds no windows; run the slides stage first")
    out.sort(key=lambda w: w["start"])
    return out


def crops(results_dir, rec, out_dir):
    """Detect formula regions on each window's keyframe and write one crop per region.

    The detector call, the fallback and the minimum crop size are the evaluation's, by import.
    """
    from PIL import Image
    from paddleocr import LayoutDetection

    windows = windows_from_slides(results_dir, rec)
    crops_dir = os.path.join(out_dir, CROPS_SUBDIR)
    os.makedirs(crops_dir, exist_ok=True)
    det = LayoutDetection(model_name=E.DETECTOR, device="cpu")

    rows, t0 = [], time.time()
    for n, w in enumerate(windows, 1):
        rec_id, wid = w["rec"], w["window_id"]
        fname, ft, offset = E.keyframe(rec_id, w["end"], root=results_dir, direct=True)
        fpath = os.path.join(results_dir, "01_frames", fname)
        img = Image.open(fpath).convert("RGB")
        width, height = img.size

        res = list(det.predict(fpath))
        d = res[0].json["res"] if hasattr(res[0], "json") else res[0]
        boxes = [[int(v) for v in b["coordinate"]]
                 for b in (d.get("boxes") or []) if b.get("label") == "formula"]
        source, n_seen, n_kept = "detector", None, None
        if not boxes:
            blocks = E.frame_blocks(rec_id, fname, root=results_dir, direct=True)
            boxes, n_seen, n_kept = E.block_crops(blocks, width, height)
            source = "ocr_blocks"

        cands = []
        for k, bb in enumerate(boxes):
            if bb[2] - bb[0] < 8 or bb[3] - bb[1] < 8:
                continue                      # a crop too small to hold a glyph
            name = f"{wid}_{k}.png"
            img.crop(tuple(bb)).save(os.path.join(crops_dir, name))
            cands.append({"bbox": bb, "crop": name, "latex": None, "seconds": None})
        rows.append({"window_id": wid, "rec": rec_id, "start": w["start"], "end": w["end"],
                     "frame": fname, "frame_t": ft, "keyframe_offset_s": offset,
                     "source": source, "n_blocks_seen": n_seen, "n_blocks_kept": n_kept,
                     "n_candidates": len(cands), "candidates": cands})
        print(f"[{n:3d}/{len(windows)}] {wid:22s} {source:10s} {len(cands):2d} crops", flush=True)

    payload = {"generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
               "detector": E.DETECTOR, "model": None, "rec": rec,
               "n_windows": len(rows),
               "n_fallback_windows": sum(1 for r in rows if r["source"] == "ocr_blocks"),
               "n_candidates": sum(r["n_candidates"] for r in rows),
               "stage_crops_wall_s": round(time.time() - t0, 1),
               "windows": rows}
    with open(os.path.join(out_dir, CROPLIST), "w") as f:
        json.dump(payload, f, indent=1)
    return payload


def _patch_create_causal_mask():
    """Accept the keyword PaddleOCR-VL's published code passes, which no transformers defines.

    `modeling_paddleocr_vl.py` calls `create_causal_mask(..., inputs_embeds=...)`. Every
    transformers from 4.53 to 5.13 names that parameter `input_embeds`, singular, so generation
    dies with "unexpected keyword argument 'inputs_embeds'". Checked against the Hub on
    2026-10-11: the cached revision IS the latest, so this is an upstream bug rather than a
    version mismatch, and pinning transformers does not fix it.

    The shim lives here rather than in the model's cached files because a cache is wiped on
    re-download and is not shared with anyone who clones this repo. It is a no-op once upstream
    renames the argument.
    """
    import transformers.masking_utils as M

    if getattr(M.create_causal_mask, "_accepts_inputs_embeds", False):
        return
    original = M.create_causal_mask

    def create_causal_mask(*args, **kw):
        if "inputs_embeds" in kw and "input_embeds" not in kw:
            kw["input_embeds"] = kw.pop("inputs_embeds")
        return original(*args, **kw)

    create_causal_mask._accepts_inputs_embeds = True
    M.create_causal_mask = create_causal_mask
    # The modelling module imported the name directly, so rebind it there too.
    import sys
    for name, mod in list(sys.modules.items()):
        if "modeling_paddleocr_vl" in name and hasattr(mod, "create_causal_mask"):
            mod.create_causal_mask = create_causal_mask


def recognize(crops_dir_parent, out_dir):
    """Read every crop to LaTeX with PaddleOCR-VL and emit one record per slide window.

    The model, prompt, upscaling rule and decoding settings come from the evaluation module, so
    this produces the same strings it did there for the same crop.
    """
    import torch
    from PIL import Image
    from transformers import AutoModelForCausalLM, AutoProcessor

    _patch_create_causal_mask()

    with open(os.path.join(crops_dir_parent, CROPLIST)) as f:
        payload = json.load(f)
    crops_dir = os.path.join(crops_dir_parent, CROPS_SUBDIR)

    # trust_remote_code: PaddleOCR-VL ships custom modelling code, and without this transformers
    # stops at an interactive y/N prompt, which in a delegated subprocess reads as a config error.
    model = AutoModelForCausalLM.from_pretrained(
        E.PVL_MODEL, torch_dtype=torch.bfloat16, trust_remote_code=True).to("cuda").eval()
    proc = AutoProcessor.from_pretrained(E.PVL_MODEL, trust_remote_code=True)
    print(f"loaded {E.PVL_MODEL} on {torch.cuda.get_device_name(0)}")

    def read(path):
        img = Image.open(path).convert("RGB")
        w, h = img.size
        if w < E.PVL_UPSCALE_BELOW and h < E.PVL_UPSCALE_BELOW:
            img = img.resize((w * 2, h * 2), Image.Resampling.LANCZOS)
        msgs = [{"role": "user", "content": [{"type": "image", "image": img},
                                             {"type": "text", "text": E.PVL_PROMPT}]}]
        inp = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True,
                                       return_dict=True, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=E.PVL_MAX_NEW_TOKENS,
                                 repetition_penalty=E.PVL_REPETITION_PENALTY, do_sample=False)
        return proc.decode(out[0][inp["input_ids"].shape[-1]:-1]).strip()

    t0, n = time.time(), 0
    out_path = os.path.join(out_dir, FORMULAS)
    with open(out_path, "w") as out:
        for i, win in enumerate(payload["windows"], 1):
            formulas = []
            for c in win["candidates"]:
                t1 = time.time()
                c["latex"] = read(os.path.join(crops_dir, c["crop"]))
                c["seconds"] = round(time.time() - t1, 2)
                n += 1
                if c["latex"]:
                    formulas.append({"latex": c["latex"], "bbox": c["bbox"], "crop": c["crop"]})
            out.write(json.dumps({"window_id": win["window_id"], "rec": win["rec"],
                                  "start": win["start"], "end": win["end"],
                                  "frame": win["frame"], "source": win["source"],
                                  "formulas": formulas}, ensure_ascii=False) + "\n")
            print(f"[{i:3d}/{len(payload['windows'])}] {win['window_id']:22s} "
                  f"{win['n_candidates']:2d} crops", flush=True)

    payload["model"] = E.PVL_MODEL
    payload["prompt"] = E.PVL_PROMPT
    payload["generated_at"] = datetime.datetime.now().isoformat(timespec="seconds")
    payload["stage_recognize_wall_s"] = round(time.time() - t0, 1)
    payload["seconds_per_crop"] = round((time.time() - t0) / max(n, 1), 3)
    payload["n_formulas"] = sum(1 for _ in open(out_path))
    with open(os.path.join(crops_dir_parent, CROPLIST), "w") as f:
        json.dump(payload, f, indent=1, ensure_ascii=False)
    return payload
