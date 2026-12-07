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


def _read_yaml(path: Path) -> dict[str, Any]:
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


def with_experiment(llm_cfg: dict[str, Any], name: str | None) -> dict[str, Any]:
    """The LLM settings with the overrides of one entry of `experiments` merged in."""
    if not name:
        return llm_cfg
    experiments = llm_cfg.get("experiments") or {}
    if name not in experiments:
        raise KeyError(f"no experiment '{name}' in the LLM config, known: {sorted(experiments)}")

    def merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
        out = dict(base)
        for k, v in over.items():
            out[k] = merge(base.get(k) or {}, v) if isinstance(v, dict) else v
        return out

    return merge(llm_cfg, experiments[name])


def study_data_dir(study: dict[str, Any]) -> Path:
    return data_root() / study["data_dir"]


def study_outputs_dir(study: dict[str, Any]) -> Path:
    out = outputs_root() / study["name"]
    out.mkdir(parents=True, exist_ok=True)
    return out
