"""Tests for pipeline/pconfig.py, the pipeline's config loader.

Runs under pytest if it is installed and ALSO as a plain script:

    python -m pipeline.tests.test_pconfig

The second form exists because the proxy in this environment blocks installing pytest, and a test
that cannot be run is not a test. Same convention as pipeline/tests/test_chunker.py.

The subject here is the duplicate-key guard added in Phase 15 task group 1. `pipeline/config.yaml`
carried two top-level `asr:` blocks between 2026-10-02 and 2026-10-05; PyYAML keeps the last of two
identical keys without a word, so the earlier block had no effect and editing it changed nothing.
"""
import os
import tempfile

import yaml

from pipeline import pconfig


def _write(text):
    """Write a config to a temp file and return its path. Caller is inside a tempdir context."""
    fd, path = tempfile.mkstemp(suffix=".yaml")
    with os.fdopen(fd, "w") as f:
        f.write(text)
    return path


def test_duplicate_top_level_key_is_rejected():
    path = _write("paths:\n  results_root: a\nasr:\n  model: x\nasr:\n  model: y\n")
    try:
        try:
            pconfig.load(path)
        except ValueError as e:
            assert "duplicate key 'asr'" in str(e), str(e)
        else:
            raise AssertionError("a config with two top-level `asr:` keys loaded without error")
    finally:
        os.unlink(path)


def test_duplicate_nested_key_is_rejected():
    """The guard must reach inside a block, not only scan the top level.

    This is the case a line-scan implementation would miss: `cap_s` appears twice within one
    `utterances:` block, so the first value is silently discarded.
    """
    path = _write("utterances:\n  cap_s: 12\n  sentence_enders: '.?!'\n  cap_s: 30\n")
    try:
        try:
            pconfig.load(path)
        except ValueError as e:
            assert "duplicate key 'cap_s'" in str(e), str(e)
        else:
            raise AssertionError("a config with a repeated key inside a block loaded without error")
    finally:
        os.unlink(path)


def test_the_error_names_the_line():
    """A guard that says only "duplicate key" sends the reader hunting. It must give a position."""
    path = _write("a: 1\nb: 2\nc: 3\nb: 4\n")
    try:
        try:
            pconfig.load(path)
        except ValueError as e:
            assert "line 4" in str(e), str(e)
        else:
            raise AssertionError("expected a failure")
    finally:
        os.unlink(path)


def test_a_clean_config_still_loads():
    """The guard must not reject repeated keys in DIFFERENT mappings, which are not duplicates."""
    path = _write("audio:\n  sr: 16000\nframes:\n  sr: 1\n")
    try:
        cfg = pconfig.load(path)
        assert cfg.audio["sr"] == 16000 and cfg.frames["sr"] == 1
    finally:
        os.unlink(path)


def test_the_shipped_config_loads_and_has_one_asr_block():
    """The regression this guard was written for: pipeline/config.yaml itself must be clean."""
    cfg = pconfig.load()
    assert "asr" in cfg and "utterances" in cfg
    # The dead block's keys must be gone, not merely shadowed.
    for gone in ("biased_model", "first_pass_model", "batch_size"):
        assert gone not in cfg.asr, f"{gone} is still in the asr block"
    assert "segmentation" not in cfg, "the stale segmentation: block is still present"


def test_the_utterances_block_holds_the_two_constants():
    cfg = pconfig.load()
    u = cfg.utterances
    assert u["cap_s"] == 12
    assert u["sentence_enders"] == ".?!"
    # `beta."` must register as a sentence end, which is what strip_trailing is for.
    assert '"' in u["strip_trailing"]
    word = 'beta."'
    assert word.rstrip(u["strip_trailing"]).endswith(tuple(u["sentence_enders"]))


def test_still_valid_yaml_under_a_plain_loader():
    """A config the strict loader accepts must also be loadable by anything else reading the file."""
    with open(pconfig.default_config_path()) as f:
        raw = yaml.safe_load(f)
    assert isinstance(raw, dict) and "utterances" in raw


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    passed = failed = 0
    for t in tests:
        try:
            t()
        except Exception as e:                       # noqa: BLE001 - a test runner reports anything
            failed += 1
            print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
        else:
            passed += 1
            print(f"PASS {t.__name__}")
    print(f"\n{passed} passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
