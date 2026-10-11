#!/usr/bin/env python3
"""One OCR worker process. Runs under the `ocr-paddle` interpreter, never under `m3av-a11y`.

This is the only module in `pipeline/` that imports paddleocr. It is invoked as a subprocess by
`handlers.run_ocr`, which lives in the base env and must stay import-light, so the two never share
an interpreter. Nothing here may be imported by `pipeline.run`.

  <ocr-paddle python> -m pipeline.ocr_worker --index .../frames.index.json --frames-dir ... \
      --out shard.jsonl --shard 3 --shards 16 --engine '{"ocr_version": "PP-OCRv6", ...}'
  <ocr-paddle python> -m pipeline.ocr_worker --probe

Frames are taken **strided** (`frames[shard::shards]`), not as a contiguous block, because per-frame
latency tracks the number of detected text blocks and a lecture's dense stretches are contiguous. A
contiguous split would hand one worker every busy slide and leave the others idle.

Output is one JSON object per line, in this worker's frame order. The parent merges shards and sorts
by frame index, so the final file never depends on which worker finished first.
"""
import argparse
import json
import os
import sys
import time

# One image at a time per process; parallelism is process-level, measured to be the only lever that
# helps. Set before paddle is imported, or it is ignored.
os.environ.setdefault("OMP_NUM_THREADS", "1")


def _plain(x):
    """numpy arrays and scalars to plain JSON-safe python. PaddleOCR mixes both freely."""
    if hasattr(x, "tolist"):
        return x.tolist()
    return x


def engine_versions():
    import paddle
    import paddleocr
    return {"paddleocr": paddleocr.__version__, "paddlepaddle": paddle.__version__,
            "python": sys.version.split()[0], "executable": sys.executable}


def build_engine(spec):
    """Construct PaddleOCR from the config spec. Every argument is explicit, none defaulted."""
    from paddleocr import PaddleOCR
    return PaddleOCR(
        ocr_version=spec["ocr_version"],
        lang=spec["lang"],
        device=spec["device"],
        use_doc_orientation_classify=bool(spec["use_doc_orientation_classify"]),
        use_doc_unwarping=bool(spec["use_doc_unwarping"]),
        use_textline_orientation=bool(spec["use_textline_orientation"]),
    )


def record(res, name, t):
    """One frame's OCR result, as the line written to the shard.

    Every detected block is kept, unfiltered: no confidence threshold, no minimum length, and a
    frame with no text at all becomes `n_blocks: 0` rather than being dropped. Phase 7 owns all
    filtering, and it can only calibrate its thresholds against the full population.
    """
    texts = list(res.get("rec_texts") or ())
    scores = list(res.get("rec_scores") or ())
    polys = [_plain(p) for p in (res.get("rec_polys") or ())]
    boxes = _plain(res.get("rec_boxes"))
    boxes = list(boxes) if boxes is not None else []

    blocks = []
    for i, text in enumerate(texts):
        block = {"text": text,
                 "conf": round(float(scores[i]), 4) if i < len(scores) else None}
        if i < len(polys):
            # The 4-point quadrilateral. Phase 8's rule-based merging needs the corners, not just
            # an axis-aligned box, since its similar-height and horizontal-overlap rules are
            # written over quadrilateral vertices.
            block["poly"] = [[int(round(v)) for v in pt] for pt in polys[i]]
        if i < len(boxes):
            block["bbox"] = [int(round(v)) for v in _plain(boxes[i])]
        blocks.append(block)
    return {"file": name, "t": t, "n_blocks": len(blocks), "blocks": blocks}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m pipeline.ocr_worker")
    ap.add_argument("--probe", action="store_true",
                    help="print engine versions as JSON and exit; used by the parent to verify "
                         "this interpreter really has paddleocr before any frame is processed")
    ap.add_argument("--index", help="path to 01_frames/frames.index.json")
    ap.add_argument("--frames-dir", help="directory holding the frame images")
    ap.add_argument("--out", help="shard file to write (JSON lines)")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--engine", help="JSON engine spec from the ocr: config block")
    args = ap.parse_args(argv)

    if args.probe:
        print(json.dumps(engine_versions()))
        return 0

    for required in ("index", "frames_dir", "out", "engine"):
        if not getattr(args, required):
            print(f"ocr_worker: --{required.replace('_', '-')} is required", file=sys.stderr)
            return 2

    with open(args.index) as f:
        index = json.load(f)
    frames = index["frames"][args.shard::args.shards]

    spec = json.loads(args.engine)
    engine = build_engine(spec)
    models = spec.get("ocr_version")

    tmp = args.out + ".part"
    with open(tmp, "w") as out:
        for fr in frames:
            path = os.path.join(args.frames_dir, fr["file"])
            t0 = time.time()
            res = engine.predict(path)
            if not res:
                raise RuntimeError(f"ocr_worker: PaddleOCR returned nothing for {path}")
            rec = record(res[0], fr["file"], fr["t"])
            rec["ocr_s"] = round(time.time() - t0, 3)
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
    os.replace(tmp, args.out)   # a shard only appears complete when it IS complete
    print(json.dumps({"shard": args.shard, "frames": len(frames), "models": models}))
    return 0


if __name__ == "__main__":
    if __package__ in (None, ""):
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        __package__ = "pipeline"
    sys.exit(main())
