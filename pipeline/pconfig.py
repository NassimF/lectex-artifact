"""Config loading for the video-to-enriched-transcript pipeline.

Deliberately NOT `src/qa.py`'s `load_config`. That one resolves an M3AV `repo_root` by probing for
`data/kaldi` or `data/biasing_lists` and raises when it finds neither, which is correct for an M3AV
experiment config and fatal for a framework that must run on any lecture video (see
`specs/mission.md`, "Runs on any video"). The two loaders coexist: `qa.load_config` stays in use by
`scripts/run.py`, `fusion_demo/demo.py`, and Stage E validation, all of which genuinely need the
corpus resolved.

The `Cfg` / `_wrap` attribute-access helpers below are copied from `src/qa.py` on purpose, so a
pipeline config reads the same way as an experiment config (`cfg.frames.fps`). `src/qa.py` is not
modified.

Override precedence, highest first:
  1. an explicit CLI flag
  2. the config file named by `--config`
  3. the built-in default in `pipeline/config.yaml`
"""
import os

import yaml

CONFIG_NAME = "config.yaml"


class DuplicateKeyError(yaml.YAMLError):
    """A config mapping repeated a key. Raised by `_StrictLoader`, reported by `load`."""


class _StrictLoader(yaml.SafeLoader):
    """SafeLoader that refuses a mapping with a repeated key, at any nesting level.

    PyYAML silently keeps the LAST of two identical keys. That is not a theoretical hazard here:
    `pipeline/config.yaml` carried two top-level `asr:` blocks from 2026-10-02 to 2026-10-05, the
    first left over from the parked contextual ASR stage. The live config was the second one, so the
    pipeline behaved correctly and anyone editing the first block saw no effect whatsoever, which is
    the worst shape a config bug can take. Raising is consistent with the rest of this module, which
    fails loudly rather than guessing.
    """

    def construct_mapping(self, node, deep=False):
        seen = set()
        for key_node, _ in node.value:
            key = self.construct_object(key_node, deep=deep)
            try:
                dup = key in seen
            except TypeError:                  # unhashable key; yaml itself will complain
                dup = False
            else:
                seen.add(key)
            if dup:
                mark = key_node.start_mark
                raise DuplicateKeyError(
                    f"duplicate key {key!r} in mapping at line {mark.line + 1}, "
                    f"column {mark.column + 1}. YAML would silently keep the last one, so the "
                    f"earlier block would have no effect. Remove or rename one of them.")
        return super().construct_mapping(node, deep=deep)


class Cfg(dict):
    """Attribute-access dict, so `cfg.frames.fps` works (copied from src/qa.py)."""

    __getattr__ = dict.get


def _wrap(o):
    if isinstance(o, dict):
        return Cfg({k: _wrap(v) for k, v in o.items()})
    if isinstance(o, list):
        return [_wrap(x) for x in o]
    return o


def _unwrap(o):
    """Back to plain containers, for a yaml.safe_dump that emits no python tags."""
    if isinstance(o, dict):
        return {k: _unwrap(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_unwrap(x) for x in o]
    return o


def default_config_path():
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), CONFIG_NAME)


def load(path=None, overrides=None):
    """Load a pipeline config. Fails loudly; never guesses a fallback.

    `overrides` is a flat mapping of dotted key to value, e.g. {"frames.fps": 2}. An override
    naming a key the config does not define is an error, not a new key: a typo must not silently
    become config.
    """
    path = os.path.abspath(path or default_config_path())
    if not os.path.isfile(path):
        raise FileNotFoundError(f"config file not found: {path}")
    try:
        with open(path) as f:
            raw = yaml.load(f, Loader=_StrictLoader)   # rejects duplicate keys; see _StrictLoader
    except DuplicateKeyError as e:
        raise ValueError(f"config file has a duplicate key: {path}\n{e}") from e
    except yaml.YAMLError as e:
        raise ValueError(f"config file is not valid YAML: {path}\n{e}") from e
    if not isinstance(raw, dict):
        raise ValueError(f"config file must contain a YAML mapping at the top level: {path}")

    cfg = _wrap(raw)
    cfg["config_path"] = path
    cfg["config_dir"] = os.path.dirname(path)
    for dotted, value in (overrides or {}).items():
        if value is None:
            continue
        _apply_override(cfg, dotted, value)
    return cfg


def _apply_override(cfg, dotted, value):
    parts = dotted.split(".")
    node = cfg
    for p in parts[:-1]:
        if not isinstance(node, dict) or p not in node:
            raise KeyError(f"cannot override '{dotted}': the config has no section '{p}'")
        node = node[p]
    leaf = parts[-1]
    if not isinstance(node, dict) or leaf not in node:
        raise KeyError(f"cannot override '{dotted}': the config has no key '{leaf}'")
    node[leaf] = value


def resolve_path(cfg, value):
    """Resolve a config path relative to the config file's directory, not the cwd.

    An absolute value is returned unchanged, so a user can point results anywhere.
    """
    if value is None:
        return None
    value = os.path.expanduser(str(value))
    if os.path.isabs(value):
        return os.path.normpath(value)
    return os.path.normpath(os.path.join(cfg.config_dir, value))


def to_yaml(cfg):
    return yaml.safe_dump(_unwrap(cfg), sort_keys=False, default_flow_style=False)


class UncalibratedError(ValueError):
    """A threshold the config leaves null was read before it was calibrated."""


def require(cfg, dotted, phase=None):
    """Read a dotted config key and refuse to proceed if it is null.

    Added 2026-10-07 for Phase 8. Several `slides:` thresholds ship as `null` on purpose: they are
    calibrated on the `mls-dev` tier and writing a plausible-looking placeholder is how an
    uncalibrated value silently reaches a published result. Reading one through this helper turns
    that into a loud failure naming the key and the phase that sets it.

        require(cfg, "slides.hash_threshold", phase="task group 6")
    """
    node = cfg
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            raise KeyError(f"the config has no key '{dotted}' (stopped at '{part}')")
        node = node[part]
    if node is None:
        where = f"; it is set in {phase}" if phase else ""
        raise UncalibratedError(
            f"config key '{dotted}' is null, which means it has not been calibrated yet{where}. "
            "Phase 8 ships these as null on purpose rather than as a default, so that an "
            "uncalibrated threshold cannot reach a result unnoticed.")
    return node
