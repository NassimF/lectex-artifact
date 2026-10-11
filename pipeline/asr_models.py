"""Transcription backends for the `asr` stage and its baselines.

One module, one environment. Unlike `pipeline/ocr_worker.py`, which crosses a conda boundary by
subprocess because PaddleOCR cannot share an interpreter with the rest of the pipeline, every model
here loads from `transformers` inside `m3av-a11y`. The ASR stage originally required NeMo; moving
from `parakeet-tdt-0.6b-v2` to `v3` on 2026-10-02 removed that, so the cross-env machinery has
nothing left to buy (`specs/2026-10-02-asr-pass/requirements.md` D3).

Every backend returns the same thing: a list of `{"w", "t0", "t1", "conf"}` with times in seconds
**from the start of the audio it was given**, which is a chunk, not the lecture. `pipeline.chunker`
shifts them into lecture time.

Three traps in the Parakeet API, all found by running it and all recorded in
`pipeline/reports/phase-14-env.md`:

  1. the feature extractor returns float32 while the model is bfloat16;
  2. `decode` leaks `<blank>` into the text unless `skip_special_tokens=True`;
  3. timestamps arrive per sub-word token, not per word.
"""
import gc

import numpy as np
import torch

PARAKEET = "nvidia/parakeet-tdt-0.6b-v3"
WHISPER = "openai/whisper-large-v3"
GRANITE = "ibm-granite/granite-speech-4.1-2b"

CONFIGS = {
    "parakeet_tdt_v3": PARAKEET,
    "whisper_large_v3": WHISPER,
    "granite_speech_41_2b": GRANITE,
}


def _to_device(inputs, device, dtype):
    """Move inputs to the device, casting FLOATS ONLY.

    Casting an integer attention mask to bfloat16 would stop it being a mask, so the test is on
    `is_floating_point()` rather than on the key name.
    """
    out = {}
    for k, v in inputs.items():
        if not hasattr(v, "to"):
            out[k] = v
        elif hasattr(v, "is_floating_point") and v.is_floating_point():
            out[k] = v.to(device, dtype)
        else:
            out[k] = v.to(device)
    return out


def _words_from_subword(tokens):
    """Merge sub-word tokens into words on the SentencePiece convention.

    Parakeet returns `" of"` then `"ten"` for "often", each with start and end already in seconds. A
    token beginning with a space opens a new word; anything else continues the current one.
    """
    words = []
    for t in tokens:
        piece = t["token"]
        if not piece.strip():
            continue
        if piece.startswith(" ") or not words:
            words.append({"w": piece.strip(), "t0": round(float(t["start"]), 3),
                          "t1": round(float(t["end"]), 3), "conf": None})
        else:
            words[-1]["w"] += piece
            words[-1]["t1"] = round(float(t["end"]), 3)
    return words


class ParakeetBackend:
    """The chosen configuration. A transducer, so its output length is bounded by the audio."""

    name = "parakeet_tdt_v3"
    model_id = PARAKEET
    prompt = None                      # takes none; recorded as null rather than omitted

    def __init__(self, device="cuda", dtype=torch.bfloat16):
        from transformers import ParakeetForTDT, ParakeetProcessor
        self.processor = ParakeetProcessor.from_pretrained(self.model_id)
        self.model = ParakeetForTDT.from_pretrained(self.model_id, dtype=dtype).to(device).eval()
        self.device, self.dtype = device, next(self.model.parameters()).dtype
        self.revision = getattr(self.model.config, "_commit_hash", None)

    def transcribe(self, audio: np.ndarray, sr: int) -> list[dict]:
        inputs = self.processor(audio, sampling_rate=sr, return_tensors="pt")
        inputs = _to_device(inputs, self.device, self.dtype)
        with torch.no_grad():
            gen = self.model.generate(**inputs)
        # decode wants the BATCHED tensors; passing the output object or a single row both fail.
        _, tstamps = self.processor.decode(gen.sequences, durations=gen.durations,
                                           skip_special_tokens=True)
        return _words_from_subword(tstamps[0])


class WhisperBackend:
    """Baseline, and the negative control for the repetition and silence claim.

    Its own long-form chunking is disabled: every configuration must see the chunk boundaries the
    chunker chose, or the comparison partly measures each model's chunker rather than each model.
    """

    name = "whisper_large_v3"
    model_id = WHISPER
    prompt = None

    def __init__(self, device="cuda", dtype=torch.float16):
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        self.processor = WhisperProcessor.from_pretrained(self.model_id)
        self.model = WhisperForConditionalGeneration.from_pretrained(
            self.model_id, dtype=dtype).to(device).eval()
        self.device, self.dtype = device, dtype
        self.revision = getattr(self.model.config, "_commit_hash", None)

    def transcribe(self, audio: np.ndarray, sr: int) -> list[dict]:
        # Whisper's encoder takes 30 s. `truncation=False` plus the long-form path lets it consume
        # the whole chunk; word timestamps come from cross-attention, not from a transducer, so they
        # are less reliable by construction and that belongs in the report.
        inputs = self.processor(audio, sampling_rate=sr, return_tensors="pt",
                                truncation=False, padding="longest",
                                return_attention_mask=True)
        inputs = _to_device(inputs, self.device, self.dtype)
        with torch.no_grad():
            out = self.model.generate(**inputs, return_timestamps=True,
                                      return_segments=True, language="en", task="transcribe",
                                      do_sample=False, num_beams=1)
        # Whisper pads its final 30 s window and reports timestamps into the padding: measured
        # 2026-10-02, overshoots of 21.0 s on MLS-2A8E1 and 28.5 s on MLS-C00E5, i.e. close to a
        # whole window. Left alone those times fall outside the chunk they came from, which breaks
        # the seam analysis and the silence probe and fails validation check V5. Clamping to the
        # audio actually supplied is the honest repair: no word can end after the sound does.
        return self._clamp(self._words(out), len(audio) / sr)

    @staticmethod
    def _clamp(words, duration_s):
        out = []
        for wd in words:
            t0 = min(max(wd["t0"], 0.0), duration_s)
            t1 = min(max(wd["t1"], t0), duration_s)
            out.append({**wd, "t0": round(t0, 3), "t1": round(t1, 3)})
        return out

    def _words(self, out):
        """Words from Whisper's long-form segments.

        **These are segment-interpolated, not measured per word, and that is declared rather than
        hidden.** `return_timestamps="word"` does not populate per-token times on the long-form
        path in transformers 5.13.0: each segment carries only `start`, `end` and `tokens`. Words are
        therefore spread across their own segment in proportion to length, which is roughly 6 second
        granularity rather than the whole chunk.

        Good enough for the silence probe and for word error rate, which ignores times entirely. NOT
        good enough to drive Phase 15, which is one reason this is a baseline and not a candidate.
        """
        words = []
        segs = out.get("segments") if isinstance(out, dict) else None
        if not segs:
            return words
        for seg in segs[0]:
            toks = [int(t) for t in seg["tokens"]]
            text = self.processor.tokenizer.decode(toks, skip_special_tokens=True).strip()
            if not text:
                continue
            t0, t1 = float(seg["start"]), float(seg["end"])
            pieces = text.split()
            total = sum(len(x) for x in pieces) or 1
            t = t0
            for piece in pieces:
                dt = (t1 - t0) * len(piece) / total
                words.append({"w": piece, "t0": round(t, 3), "t1": round(t + dt, 3), "conf": None})
                t += dt
        return words


class GraniteBackend:
    """Baseline representing the autoregressive speech-LLM family.

    It is prompted, so `prompt` is non-null and is recorded verbatim in `asr.meta.json`. The string
    is taken from the model card rather than invented, so the baseline runs as its authors intended.
    Granite emits no timestamps, so word times are **interpolated** within each 30 second window by
    character position. Good enough for the coverage and silence checks, and NOT good enough to drive
    Phase 15, which is one more reason it is a baseline rather than a candidate.
    """

    name = "granite_speech_41_2b"
    model_id = GRANITE
    prompt = "<|audio|>can you transcribe the speech into a written format?"

    def __init__(self, device="cuda", dtype=torch.bfloat16):
        from transformers import AutoProcessor, AutoModelForSpeechSeq2Seq
        self.processor = AutoProcessor.from_pretrained(self.model_id)
        self.tokenizer = self.processor.tokenizer
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
            self.model_id, device_map=device, dtype=dtype).eval()
        self.device, self.dtype = device, dtype
        self.revision = getattr(self.model.config, "_commit_hash", None)

    # Granite's context is 2048 tokens INCLUDING the audio embeddings, and its own card demonstrates
    # the model with `max_new_tokens=200` and `max_model_len=2048`. Handed a 20-minute chunk it
    # degenerates: measured 2026-10-02, 58 words for a 2,536 s lecture, 6 words for a 1,035 s one,
    # and a 102-times repetition loop on a 234 s one. So it windows internally, exactly as Whisper
    # does its own 30 s windowing. **The outer chunk boundaries are unchanged**, so the comparison
    # discipline holds: every configuration still sees the same cuts, and what differs inside is the
    # model's own business.
    window_s = 30.0
    max_new_tokens = 440           # roughly 30 s of speech at 150 wpm, with headroom

    def transcribe(self, audio: np.ndarray, sr: int) -> list[dict]:
        words, n = [], int(self.window_s * sr)
        for start in range(0, len(audio), n):
            seg = np.ascontiguousarray(audio[start:start + n])
            if len(seg) < 0.2 * sr:
                continue
            text = self._one(seg, sr)
            offset = start / sr
            for wd in self._interpolate(text, len(seg) / sr):
                words.append({"w": wd["w"], "t0": round(wd["t0"] + offset, 3),
                              "t1": round(wd["t1"] + offset, 3), "conf": None})
        return words

    def _one(self, audio: np.ndarray, sr: int) -> str:
        chat = [{"role": "user", "content": self.prompt}]
        text = self.tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
        wav = torch.from_numpy(audio).unsqueeze(0)
        inputs = self.processor(text, wav, device=self.device, return_tensors="pt")
        inputs = _to_device(inputs, self.device, self.dtype)
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens,
                                      do_sample=False, num_beams=1)
        new = out[0, inputs["input_ids"].shape[-1]:]
        return self.tokenizer.decode(new, skip_special_tokens=True).strip()

    @staticmethod
    def _interpolate(transcript, duration_s):
        """Spread words evenly across the chunk, weighted by length.

        Declared rather than hidden: these are not measured timestamps. They support the coverage and
        silence diagnostics and must not be used for segmentation.
        """
        toks = transcript.split()
        if not toks:
            return []
        total = sum(len(t) for t in toks)
        words, t = [], 0.0
        for tok in toks:
            dt = duration_s * len(tok) / total
            words.append({"w": tok, "t0": round(t, 3), "t1": round(t + dt, 3), "conf": None})
            t += dt
        return words


BACKENDS = {
    "parakeet_tdt_v3": ParakeetBackend,
    "whisper_large_v3": WhisperBackend,
    "granite_speech_41_2b": GraniteBackend,
}


def load(name, **kw):
    if name not in BACKENDS:
        raise KeyError(f"unknown ASR configuration {name!r}; have {sorted(BACKENDS)}")
    return BACKENDS[name](**kw)


def unload(backend):
    """Free the GPU between configurations so they can run back to back in one process."""
    del backend
    gc.collect()
    torch.cuda.empty_cache()
