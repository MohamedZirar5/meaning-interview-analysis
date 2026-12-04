"""Load study configs and LLM settings, and resolve local paths.

Paths:
    configs   <repo>/configs
    data      $INTERVIEW_DATA_ROOT, else <repo>/data        (gitignored)
    outputs   $INTERVIEW_OUTPUTS_ROOT, else <repo>/outputs  (gitignored)
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs"


def data_root() -> Path:
    return Path(os.environ.get("INTERVIEW_DATA_ROOT", REPO_ROOT / "data"))


def outputs_root() -> Path:
    return Path(os.environ.get("INTERVIEW_OUTPUTS_ROOT", REPO_ROOT / "outputs"))


def inside_repo(path: str | Path, suffixes: tuple[str, ...] | None = None) -> Path:
    """Check a path given on the command line: it has to stay inside the repo.

    ".." is removed but symlinks are not followed, so data/ can still be a link to the
    lab's folder. suffixes: allowed file extensions, None for any (e.g. a folder).
    """
    path = Path(os.path.abspath(path))
    if not path.is_relative_to(REPO_ROOT):
        raise ValueError(f"{path}: has to be inside the repo ({REPO_ROOT})")
    if suffixes is not None and path.suffix not in suffixes:
        raise ValueError(f"{path}: has to be a {' or '.join(suffixes)} file")
    return path


def _read_yaml(path: Path) -> dict[str, Any]:
    path = inside_repo(path, (".yaml", ".yml"))
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_study(name_or_path: str | Path) -> dict[str, Any]:
    """Load configs/studies/<name>.yaml (or a yaml path) as a plain dict."""
    path = Path(name_or_path)
    if path.suffix not in (".yaml", ".yml"):
        path = CONFIG_DIR / "studies" / f"{name_or_path}.yaml"
    cfg = _read_yaml(path)
    for key in ("name", "data_dir", "conditions"):
        if key not in cfg:
            raise KeyError(f"study config {path} is missing '{key}'")
    return cfg


def load_llm_config(path: str | Path | None = None) -> dict[str, Any]:
    return _read_yaml(Path(path) if path else CONFIG_DIR / "llm.yaml")


def study_data_dir(study: dict[str, Any]) -> Path:
    return data_root() / study["data_dir"]


def study_outputs_dir(study: dict[str, Any]) -> Path:
    out = outputs_root() / study["name"]
    out.mkdir(parents=True, exist_ok=True)
    return out
