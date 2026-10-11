"""Text-only chat adapter, so the anchor key can be written by any HF instruct model.

Spec: ./spec/ (symlink to specs/2026-09-03-llm-ground-truth-anchors/)

Why this exists rather than reusing src/qa.py. That module's `load_model` knows
exactly two families, `qwen2_audio` and `qwen2_5_omni`, and both are AUDIO
adapters built for the ASR stage: `transcribe_batch` puts an audio clip in every
conversation. This step sends text and nothing else, so pointing it at qa.py
meant reaching for an audio loader to do a text job, and it made the model
unswappable. Naming a different model in the config raised
`unknown model.family` (src/qa.py:170).

Two families here:

  causal_lm         any HF instruct model behind AutoModelForCausalLM, for
                    example meta-llama/Llama-3.3-70B-Instruct. Swapping models
                    is then a config edit or a --model flag.
  qwen2_5_omni      Qwen2.5-Omni, which is not an AutoModelForCausalLM. Loaded
                    with enable_audio_output=False so only the thinker (text)
                    path is built and the talker weights are skipped, matching
                    src/qa.py's treatment.
  mistral3          Mistral-Small-3.x, whose architecture is
                    Mistral3ForConditionalGeneration: a Pixtral vision tower
                    bolted to a Mistral text model, so AutoModelForCausalLM
                    refuses it. Only the text path is exercised here; the
                    processor returns input_ids and attention_mask and no image
                    keys when called with text alone, so chat() below needs no
                    branch of its own.

Two traps with the Mistral checkpoints, both silent if missed.

  1. The `mistralai/...` repos ship only `tekken.json`, no HF tokenizer config,
     so AutoTokenizer cannot load them without `mistral_common` and a tokenizer
     class transformers 5.13 does not expose. Use a full-HF-format mirror; this
     project uses `unsloth/Mistral-Small-3.2-24B-Instruct-2506`, the same
     weights, which ships tokenizer_config.json and chat_template.jinja.
  2. Those mirrors carry a wrong tokenizer regex, which transformers warns about
     and which changes how text splits. `fix_mistral_regex=True` is therefore
     passed on load, and it must also be passed anywhere else the same
     tokenizer is built, or two token counts of one string disagree.

Conventions copied from src/qa.py deliberately, so numbers stay comparable:
dtype from config, greedy whenever temperature is 0, seeded otherwise.

`device_map: auto` shards a model across both GPUs, which is what a 70B in
bfloat16 needs: 141 GB against 160 GB of A100. A single "cuda:0" is fine for
anything up to roughly 35B.
"""

import torch

FAMILIES = ("causal_lm", "qwen2_5_omni", "mistral3")


def load(mcfg: dict):
    """Return (processor_or_tokenizer, model), both ready for chat()."""
    fam = mcfg.get("family", "causal_lm")
    assert fam in FAMILIES, f"unknown family {fam!r}, expected one of {FAMILIES}"
    # `dtype=`, not `torch_dtype=`: the latter is deprecated in transformers 5.x
    # and warns on every load. src/qa.py still uses the old name.
    dtype = getattr(torch, mcfg.get("dtype", "bfloat16"))
    device_map = mcfg.get("device_map", "auto")

    if fam == "causal_lm":
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(mcfg["name"])
        if tok.pad_token_id is None:            # most instruct models ship none
            tok.pad_token = tok.eos_token
        tok.padding_side = "left"               # required for batched generation
        model = AutoModelForCausalLM.from_pretrained(
            mcfg["name"], dtype=dtype, device_map=device_map).eval()
        return tok, model

    if fam == "mistral3":
        from transformers import AutoModelForImageTextToText, AutoProcessor
        proc = AutoProcessor.from_pretrained(mcfg["name"], fix_mistral_regex=True)
        tok = proc.tokenizer
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        tok.padding_side = "left"
        model = AutoModelForImageTextToText.from_pretrained(
            mcfg["name"], dtype=dtype, device_map=device_map).eval()
        return proc, model

    from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor
    proc = Qwen2_5OmniProcessor.from_pretrained(mcfg["name"])
    model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
        mcfg["name"], dtype=dtype, device_map=device_map,
        enable_audio_output=False).eval()
    return proc, model


def chat(mcfg: dict, dcfg: dict, proc, model, prompts: list[str]) -> list[str]:
    """One user turn per prompt; returns the reply text, prompt echo stripped."""
    fam = mcfg.get("family", "causal_lm")
    texts = [
        proc.apply_chat_template([{"role": "user", "content": p}],
                                 add_generation_prompt=True, tokenize=False)
        for p in prompts
    ]
    inp = proc(text=texts, return_tensors="pt", padding=True)
    dev = next(model.parameters()).device      # correct under device_map="auto"
    inp = {k: (v.to(dev) if hasattr(v, "to") else v) for k, v in inp.items()}

    gen = {"max_new_tokens": int(dcfg["max_new_tokens"])}
    if float(dcfg["temperature"]) == 0.0:
        gen["do_sample"] = False                                    # greedy
    else:
        torch.manual_seed(int(dcfg.get("seed", 1234)))
        gen.update(do_sample=True, temperature=float(dcfg["temperature"]))
    if fam == "qwen2_5_omni":
        gen["return_audio"] = False            # text-only decoding

    with torch.no_grad():
        out = model.generate(**inp, **gen)
    if isinstance(out, (tuple, list)):         # some omni paths return (ids, audio)
        out = out[0]
    # slice off the prompt: decoding the whole sequence would return it verbatim
    new = out[:, inp["input_ids"].size(1):]
    decode = proc.batch_decode if hasattr(proc, "batch_decode") else proc.tokenizer.batch_decode
    # A reasoning model marks its inner monologue with SPECIAL tokens, and
    # skip_special_tokens=True deletes the markers while leaving the monologue
    # itself in the text, where a parser cannot tell it from the answer. So
    # callers that must strip a think block ask to keep the markers.
    keep = bool(dcfg.get("keep_special"))
    return [t.strip() for t in decode(new, skip_special_tokens=not keep)]
