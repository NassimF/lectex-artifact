"""Shared library for the Qwen2-Audio slide-biasing experiments.

Everything configurable (temperature, model, batch size, paths, prompts,
normalization) is read from a YAML config -- see configs/. Heavy deps
(torch/transformers/librosa) are imported lazily so the scoring scripts can run
in a CPU/base environment without loading the model.
"""
import os, re, json
import yaml

# ----------------------------- config -----------------------------
class Cfg(dict):
    """Attribute-access dict (cfg.decoding.temperature)."""
    __getattr__ = dict.get

def _wrap(o):
    if isinstance(o, dict):  return Cfg({k: _wrap(v) for k, v in o.items()})
    if isinstance(o, list):  return [_wrap(x) for x in o]
    return o

def _looks_like_root(d):
    return (os.path.exists(os.path.join(d, "data", "biasing_lists", "all_rare_words.txt"))
            or os.path.isdir(os.path.join(d, "data", "kaldi")))

def _autodetect_root(start):
    d = os.path.abspath(start)
    for _ in range(8):
        if _looks_like_root(d): return d
        parent = os.path.dirname(d)
        if parent == d: break
        d = parent
    return None

def load_config(path, repo_root=None):
    """Load YAML and resolve repo_root so it works on any machine with no edits.

    Precedence: explicit repo_root arg (e.g. --repo-root) > $M3AV_ROOT env var >
    auto-detect (walk up from the config file to the folder containing data/) >
    the config's repo_root value.
    """
    with open(path) as f:
        cfg = _wrap(yaml.safe_load(f))
    root = (repo_root or os.environ.get("M3AV_ROOT")
            or _autodetect_root(os.path.dirname(os.path.abspath(path)))
            or cfg.get("repo_root"))
    if not root or not os.path.isdir(root):
        raise ValueError("Could not resolve the M3AV repo root. Set the M3AV_ROOT "
                         "environment variable (export M3AV_ROOT=/path/to/m3av), pass "
                         "--repo-root, or set repo_root in the config.")
    if not _looks_like_root(root):
        print(f"[warning] {root} does not contain data/kaldi or data/biasing_lists; check M3AV_ROOT")
    cfg["repo_root"] = root
    return cfg

def rp(cfg, *parts):
    """Resolve a path relative to repo_root."""
    return os.path.join(cfg.repo_root, *parts)

# ----------------------------- data I/O -----------------------------
def load_segments(cfg, split):
    """utt_id -> (recording, start_s, end_s), preserving file (recording) order."""
    seg = {}
    for ln in open(rp(cfg, cfg.data.kaldi_subdir, split, "segments")):
        u, r, s, e = ln.split(); seg[u] = (r, float(s), float(e))
    return seg

def load_text(cfg, split):
    """utt_id -> final_spoken reference (the authors' scoring ground truth)."""
    d = {}
    for ln in open(rp(cfg, cfg.data.kaldi_subdir, split, "text")):
        p = ln.rstrip("\n").split(" ", 1); d[p[0]] = p[1] if len(p) > 1 else ""
    return d

def load_rare_words(cfg):
    return set(w.strip().lower() for w in open(rp(cfg, cfg.data.rare_words)) if w.strip())

def slide_bias(cfg, rec, s, e, rare):
    """Rare words on the slide(s) overlapping [s,e]; also the best slide image path."""
    p = rp(cfg, cfg.data.noaudio_subdir, rec, "ocr", "seg_speech_ocr.json")
    try:    slides = json.load(open(p))
    except Exception: return [], None
    bias, img, best = set(), None, 0.0
    for sl in slides:
        ss, se = float(sl["start"]), float(sl["end"])
        if ss < e and se > s:
            w = re.sub(r"\\[a-zA-Z]+", " ", sl.get("ocr_text") or "")
            bias |= set(re.findall(r"[a-z]{2,}", w.lower())) & rare
            ov = min(e, se) - max(s, ss)
            ip = rp(cfg, cfg.data.noaudio_subdir, rec, "ocr", "seg_imgs", sl["name"])
            if ov >= best and os.path.exists(ip): best, img = ov, ip
    return sorted(bias), img

def written_gt(cfg, rec, s, e, _cache={}):
    """final_written (original, punctuated) ground truth overlapping [s,e]."""
    if rec not in _cache:
        try: _cache[rec] = json.load(open(rp(cfg, cfg.data.noaudio_subdir, rec, "speech", "final+timestamps.json")))
        except Exception: _cache[rec] = []
    best, bov = None, 0.0
    for it in _cache[rec]:
        t = it.get("timestr", "")
        if "_" not in t: continue
        try: a, b = (int(x) / 1000.0 for x in t.split("_"))
        except Exception: continue
        ov = min(e, b) - max(s, a)
        if ov > bov: bov, best = ov, it
    return (best or {}).get("final_written", "")

# ----------------------------- normalization -----------------------------
def build_normalizer(cfg):
    """Return normalize(str)->str per the scoring config.

    Whisper EnglishTextNormalizer, applied symmetrically to ref and hyp.
    Toggles: scoring.expand_contractions, scoring.numbers_to_digits.
    """
    from transformers import WhisperTokenizer
    from transformers.models.whisper.english_normalizer import EnglishTextNormalizer
    tok = WhisperTokenizer.from_pretrained(cfg.scoring.whisper_model)
    n = EnglishTextNormalizer(tok.english_spelling_normalizer)
    if not cfg.scoring.get("numbers_to_digits", False):
        n.standardize_numbers = lambda s: s          # keep spoken-form numbers as words
    if not cfg.scoring.get("expand_contractions", True):
        n.replacers = {}                             # keep contractions as-is
    return n

def clean(t):
    """Strip Qwen meta-preambles ('The transcript is:', 'Sure, here is:') before scoring."""
    t = t.strip()
    t = re.sub(r"^\s*[^:]{0,90}?(transcript|transcription|content|wording|spoken)\b[^:]{0,40}:\s*", "", t, flags=re.I)
    t = re.sub(r"^(sure[,.!]?\s*|here\s+is[^:]{0,40}:\s*)", "", t, flags=re.I)
    return t.strip().strip("'\"“”").strip()

# ----------------------------- metrics -----------------------------
def edit(a, b):
    m, n = len(a), len(b); prev = list(range(n + 1))
    for i in range(1, m + 1):
        cur = [i] + [0] * n
        for j in range(1, n + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] != b[j - 1]))
        prev = cur
    return prev[n]

def wer_parts(rt, ht): return edit(rt, ht), len(rt)
def cer_parts(rs, hs): return edit(list(rs), list(hs)), len(rs)
def bwer_parts(rt, ht, rare):
    r = [t for t in rt if t in rare]; h = [t for t in ht if t in rare]
    return (edit(r, h), len(r)) if r else (0, 0)

# ----------------------------- model -----------------------------
# model.family selects the adapter (load + transcribe). Default "qwen2_audio"
# keeps the original behavior; add branches here for new model families.
def load_model(cfg):
    import torch
    fam = cfg.model.get("family", "qwen2_audio")
    dtype = getattr(torch, cfg.model.get("dtype", "float16"))
    dev = cfg.model.get("device", "cuda:0")
    if fam == "qwen2_audio":
        from transformers import Qwen2AudioForConditionalGeneration, AutoProcessor
        proc = AutoProcessor.from_pretrained(cfg.model.name)
        model = Qwen2AudioForConditionalGeneration.from_pretrained(
            cfg.model.name, torch_dtype=dtype, device_map=dev).eval()
        return proc, model
    if fam == "qwen2_5_omni":
        # omni model can emit speech; enable_audio_output=False loads only the text
        # ("thinker") path so generate() returns token ids, and skips the talker weights.
        from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor
        proc = Qwen2_5OmniProcessor.from_pretrained(cfg.model.name)
        model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
            cfg.model.name, torch_dtype=dtype, device_map=dev, enable_audio_output=False).eval()
        return proc, model
    raise ValueError(f"unknown model.family: {fam!r} (expected qwen2_audio | qwen2_5_omni)")

def _gen_kwargs(cfg):
    import torch
    dec = cfg.decoding
    kw = dict(max_new_tokens=int(dec.max_new_tokens))
    if float(dec.temperature) == 0.0:
        kw.update(do_sample=False)                                   # greedy
    else:
        torch.manual_seed(int(dec.get("seed", 1234)))
        kw.update(do_sample=True, temperature=float(dec.temperature),
                  top_k=int(dec.get("top_k", 0)), top_p=float(dec.get("top_p", 1.0)))
    return kw

def transcribe_batch(cfg, proc, model, audios, prompts, sr=16000):
    """prompts: a single string (broadcast to all clips) OR a list, one prompt per clip.
    Per-clip prompts let the audio+bias scenario batch even though each utterance's
    bias-word prompt differs."""
    import torch
    fam = cfg.model.get("family", "qwen2_audio")
    if isinstance(prompts, str):
        prompts = [prompts] * len(audios)
    dev = cfg.model.get("device", "cuda:0")
    audio_key = "audio_url" if fam == "qwen2_audio" else "audio"   # omni uses {"type":"audio","audio":...}
    texts = []
    for p in prompts:
        conv = [{"role": "user", "content": [{"type": "audio", audio_key: "clip.wav"},
                                             {"type": "text", "text": p}]}]
        texts.append(proc.apply_chat_template(conv, add_generation_prompt=True, tokenize=False))
    inp = proc(text=texts, audio=audios, sampling_rate=sr, return_tensors="pt", padding=True)
    inp = {k: (v.to(dev) if hasattr(v, "to") else v) for k, v in inp.items()}
    gen = dict(_gen_kwargs(cfg))
    if fam == "qwen2_5_omni":
        gen["return_audio"] = False                               # text-only decoding
    with torch.no_grad():
        g = model.generate(**inp, **gen)
    if isinstance(g, (tuple, list)):                              # some omni paths return (text_ids, audio)
        g = g[0]
    return [o.strip() for o in proc.batch_decode(g[:, inp["input_ids"].size(1):], skip_special_tokens=True)]
