"""Shared helpers for the fusion experiment steps: config, logging, atomic I/O."""

import json
import logging
import sys
import time
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = Path(__file__).resolve().parent / "config.yaml"


def load_config() -> dict:
    with open(CONFIG_PATH) as f:
        cfg = yaml.safe_load(f)
    for key in ("seed", "data", "output"):
        assert key in cfg, f"config.yaml missing required key: {key!r}"
    return cfg


def repo_path(relative: str) -> Path:
    return REPO_ROOT / relative


def setup_logging(cfg: dict, step_name: str) -> logging.Logger:
    """Log to console and to a timestamped file under output.log_dir."""
    log_dir = repo_path(cfg["output"]["log_dir"])
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    log_file = log_dir / f"{step_name}_{stamp}.log"

    logger = logging.getLogger(step_name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for handler in (logging.StreamHandler(sys.stdout), logging.FileHandler(log_file)):
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    logger.info("log file: %s", log_file)
    return logger


def step_dir(cfg: dict, step_name: str) -> Path:
    out = repo_path(cfg["output"]["root"]) / step_name
    out.mkdir(parents=True, exist_ok=True)
    return out


def atomic_write_json(obj, path: Path) -> None:
    """Write via a temp file + rename so a re-run can never leave a truncated file."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)
    tmp.replace(path)
