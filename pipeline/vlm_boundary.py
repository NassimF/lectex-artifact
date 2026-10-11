"""Level 3 of the Phase 8 cascade: ask a vision model whether two frames are the same slide.

Spec: `specs/2026-10-07-slide-windows/`. Unlike levels 1 and 2 this one costs real money in GPU
time, so everything here is built around spending as little of it as possible and around being able
to show afterwards exactly what was asked and answered.

WHY THIS LEVEL EXISTS AT ALL. 31% of MLS is handwritten tablet work, where PaddleOCR reaches about
0.49 rare-word recall. Two consecutive frames of the *same* board therefore produce two different
garbles, and level 2 sees a large text difference where nothing changed. A model that looks at the
pictures can answer "same slide, one more line written on it", which no amount of comparing those
garbles can.

IT IS A JUDGE OF LAST RESORT, NOT A DETECTOR. It sees only pairs that survived levels 1 and 2.
Measured on the 6 `mls-dev` lectures with placeholder thresholds: 9,772 frames produced 485 level 1
candidates, of which 201 reached this level. Asking the model about every adjacent pair instead
would be 98,029 calls across the corpus to find roughly 500 boundaries.

THREE CHOICES WORTH KNOWING ABOUT.

- **`uncertain` counts as a new slide.** Over-segmentation is the failure direction this design
  chose, and it is recoverable downstream in a way a missed boundary is not: a slide wrongly split
  in two still has all its text and all its speech, while two slides wrongly merged lose the
  boundary for good.
- **The cache is keyed on the two frames and the prompt**, so re-running after a threshold change
  re-pays only for pairs never judged. A threshold sweep at this level would otherwise be
  unaffordable.
- **Greedy decoding and a fixed seed**, per the reproducibility non-negotiable in `specs/mission.md`.
  The prompt is recorded in the run record, per the standing rule that every per-configuration
  analysis quotes its exact prompt.

The model is loaded lazily and the parsing, caching and verdict logic are all usable without it,
which is what `pipeline/tests/test_vlm_boundary.py` exercises.
"""
import dataclasses
import hashlib
import json
import os
import time

SAME_SLIDE = "same_slide"
NEW_SLIDE = "new_slide"
UNCERTAIN = "uncertain"
VERDICTS = (SAME_SLIDE, NEW_SLIDE, UNCERTAIN)

#: Recorded verbatim in `slides.meta.json`. Changing it changes the cache key, on purpose: a verdict
#: produced by a different question is not the same verdict.
PROMPT = """You are shown two frames captured one second apart from a recorded lecture.

Decide whether the screen still shows THE SAME SLIDE, or a DIFFERENT one.

Treat these as the SAME slide:
- the same slide with one more line, bullet, or step written or revealed on it
- the same handwritten board with more writing added
- only a cursor, a pointer, a highlight, or a person in an inset having moved
- the same content that the camera or encoder rendered slightly differently

Treat these as a DIFFERENT slide:
- the board was wiped, erased, or cleared
- the page was turned, scrolled, or advanced to new content
- a different document, application, or view is now on screen

Answer with exactly one word on the first line: SAME, DIFFERENT, or UNSURE.
On the second line give a short reason, at most fifteen words."""

_WORD_TO_VERDICT = {"SAME": SAME_SLIDE, "DIFFERENT": NEW_SLIDE, "UNSURE": UNCERTAIN}


@dataclasses.dataclass(frozen=True)
class Judgement:
    verdict: str
    reason: str
    cached: bool
    seconds: float
    raw: str = ""

    def as_record(self):
        return {"level3_verdict": self.verdict,
                "level3_reason": self.reason or None,
                "level3_cached": self.cached,
                "level3_seconds": round(self.seconds, 3)}


def parse_response(text):
    """Turn the model's reply into a verdict and a reason.

    Deliberately forgiving about formatting and strict about meaning: an answer that does not begin
    with one of the three words is `uncertain`, never a guess. A model that rambles is a model
    declining to answer, and the count of those is a reported figure precisely so that a high rate
    is visible rather than silently folded into one of the two real verdicts.
    """
    raw = (text or "").strip()
    if not raw:
        return UNCERTAIN, ""
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    head = lines[0].upper().strip(" .:*#-")
    verdict = None
    for word, v in _WORD_TO_VERDICT.items():
        if head == word or head.startswith(word + " ") or head.startswith(word + ","):
            verdict = v
            break
    if verdict is None:
        return UNCERTAIN, lines[0][:120]
    reason = lines[1][:200] if len(lines) > 1 else ""
    return verdict, reason


def _tail(path, n=3):
    """The last `n` path components, so a key survives moving `results_root` but still names the
    recording. For a frame that is `<REC>/01_frames/000287.jpg`."""
    parts = os.path.normpath(path).split(os.sep)
    return "/".join(parts[-n:])


def cache_key(path_prev, path, prompt=PROMPT, model=""):
    """Key a judgement by the two frames, the prompt and the model.

    The frame *paths* are used rather than their bytes: frames are regenerated deterministically by
    ffmpeg from a video whose sha256 is recorded in the manifest, so the path identifies the content
    and hashing 2 MB of JPEG per lookup would cost more than the cache saves.

    **The recording id has to be in the key.** Every lecture has a `000001.jpg`, so an earlier
    version of this function, which used only the immediate parent directory, produced the same key
    for `MLS-C00E5/01_frames/000001.jpg` and `MLS-A74A9/01_frames/000001.jpg`, both of whose parent
    is `01_frames`. That serves one lecture's verdict for another's frames, which is a silent
    correctness failure rather than a performance one. Found by a unit test, not in a run.
    """
    h = hashlib.sha256()
    for part in (model, prompt, _tail(path_prev), _tail(path)):
        h.update(part.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()[:32]


class JudgementCache:
    """A JSON-file cache of verdicts, so a threshold sweep does not re-pay for the same pair."""

    def __init__(self, path):
        self.path = path
        self.data = {}
        self.dirty = False
        if path and os.path.isfile(path):
            try:
                with open(path) as f:
                    self.data = json.load(f)
            except (OSError, json.JSONDecodeError):
                self.data = {}        # a corrupt cache costs GPU time, never correctness

    def get(self, key):
        return self.data.get(key)

    def put(self, key, verdict, reason, raw):
        self.data[key] = {"verdict": verdict, "reason": reason, "raw": raw}
        self.dirty = True

    def save(self):
        if not (self.path and self.dirty):
            return
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.data, f, indent=1)
        os.replace(tmp, self.path)
        self.dirty = False


class Adjudicator:
    """Judges frame pairs. `generate` is injectable, which is what makes this testable without a GPU.

    `generate(path_prev, path, prompt) -> str` is the only thing that touches the model. The default
    loads Qwen2.5-VL lazily on first use.
    """

    def __init__(self, model_id, *, revision=None, cache_path=None, prompt=PROMPT, seed=0,
                 max_new_tokens=48, generate=None, device="cuda"):
        self.model_id = model_id
        self.revision = revision
        self.prompt = prompt
        self.seed = seed
        self.max_new_tokens = max_new_tokens
        self.device = device
        self.cache = JudgementCache(cache_path)
        self._generate = generate
        self._model = None
        self._proc = None

    # ---------------------------------------------------------------- the model

    def _load(self):
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        torch.manual_seed(self.seed)
        self._proc = AutoProcessor.from_pretrained(self.model_id, revision=self.revision)
        self._model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            self.model_id, revision=self.revision, torch_dtype=torch.bfloat16,
            device_map=self.device)
        self._model.eval()

    def _default_generate(self, path_prev, path, prompt):
        import torch
        from PIL import Image
        if self._model is None:
            self._load()
        msgs = [{"role": "user", "content": [
            {"type": "image"}, {"type": "image"}, {"type": "text", "text": prompt}]}]
        text = self._proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        images = [Image.open(path_prev).convert("RGB"), Image.open(path).convert("RGB")]
        inputs = self._proc(text=[text], images=images, return_tensors="pt").to(self._model.device)
        with torch.no_grad():
            out = self._model.generate(**inputs, max_new_tokens=self.max_new_tokens,
                                       do_sample=False)          # greedy, per the reproducibility rule
        gen = out[0][inputs["input_ids"].shape[1]:]
        return self._proc.decode(gen, skip_special_tokens=True)

    # ---------------------------------------------------------------- judging

    def judge(self, path_prev, path):
        key = cache_key(path_prev, path, self.prompt, self.model_id or "")
        hit = self.cache.get(key)
        if hit is not None:
            return Judgement(hit["verdict"], hit.get("reason", ""), True, 0.0, hit.get("raw", ""))
        gen = self._generate or self._default_generate
        t0 = time.time()
        raw = gen(path_prev, path, self.prompt)
        dt = time.time() - t0
        verdict, reason = parse_response(raw)
        self.cache.put(key, verdict, reason, raw)
        return Judgement(verdict, reason, False, dt, raw)

    def judge_many(self, pairs, *, max_pairs=None):
        """Judge a list of `(path_prev, path)`, refusing outright if there are too many.

        The refusal is the cost guard. A lecture producing thousands of survivors means levels 1 and
        2 are misconfigured, and spending GPU on that is spending it on a bug.
        """
        if max_pairs is not None and len(pairs) > max_pairs:
            raise TooManySurvivors(
                f"{len(pairs)} pairs reached level 3, above the ceiling of {max_pairs}. Levels 1 "
                "and 2 are probably misconfigured for this lecture; fix them rather than paying "
                "for this.")
        out = [self.judge(a, b) for a, b in pairs]
        self.cache.save()
        return out


class TooManySurvivors(RuntimeError):
    """Raised instead of spending GPU time on a lecture whose cheap levels are misconfigured."""


def is_boundary(judgement, uncertain_means=NEW_SLIDE):
    """Turn a verdict into a boundary decision. `uncertain` resolves to the configured side."""
    if judgement.verdict == SAME_SLIDE:
        return False
    if judgement.verdict == NEW_SLIDE:
        return True
    return uncertain_means == NEW_SLIDE
