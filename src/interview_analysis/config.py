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
    repo = os.path.abspath(REPO_ROOT)
    full = os.path.normpath(os.path.abspath(path))
    if not full.startswith(repo + os.sep):
        raise ValueError(f"{full}: has to be inside the repo ({repo})")
    if suffixes is not None and os.path.splitext(full)[1] not in suffixes:
        raise ValueError(f"{full}: has to be a {' or '.join(suffixes)} file")
    return Path(full)


def _read_yaml(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _pick_config(folder: Path, name: str | Path) -> Path:
    """The yaml file of `folder` called `name` (with or without .yaml, or as a path to it).

    Only files that are really in the folder can be picked, so a name from the command
    line can't make us open anything else.
    """
    available = {p.stem: p for p in sorted(folder.glob("*.yaml"))}
    stem, parent = Path(name).stem, Path(name).parent
    if parent != Path(".") and os.path.abspath(parent) != os.path.abspath(folder):
        raise ValueError(f"{name}: configs are read from {folder} only")
    if stem not in available or Path(name).suffix not in ("", ".yaml"):
        raise ValueError(f"no config '{name}' in {folder}, available: {sorted(available)}")
    return available[stem]


def load_study(name: str | Path) -> dict[str, Any]:
    """Load configs/studies/<name>.yaml as a plain dict."""
    path = _pick_config(CONFIG_DIR / "studies", name)
    cfg = _read_yaml(path)
    for key in ("name", "data_dir", "conditions"):
        if key not in cfg:
            raise KeyError(f"study config {path} is missing '{key}'")
    return cfg


def load_llm_config(name: str | Path | None = None) -> dict[str, Any]:
    """Load configs/<name>.yaml (default configs/llm.yaml)."""
    return _read_yaml(_pick_config(CONFIG_DIR, name or "llm"))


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


def match_interview_ids(ids: list[str], pairs: list[dict[str, Any]]) -> list[str]:
    """The interview ids of the study yaml, spelled as in the data.

    The ids come from the file names, which are not written the same on every machine
    (VM05-1-Sync on one, VM05-1-sync on another), so the case is ignored. An id that matches
    nothing stops the command, else a typo would silently select (or leave out) nothing.
    """
    known = {p["interview_id"].lower(): p["interview_id"] for p in pairs}
    unknown = [i for i in ids if i.lower() not in known]
    if unknown:
        example = min(known.values()) if known else "run prepare first"
        raise SystemExit(f"not in the data: {unknown} (e.g. {example})")
    return [known[i.lower()] for i in ids]


def study_data_dir(study: dict[str, Any]) -> Path:
    return data_root() / study["data_dir"]


def study_outputs_dir(study: dict[str, Any]) -> Path:
    out = outputs_root() / study["name"]
    out.mkdir(parents=True, exist_ok=True)
    return out
