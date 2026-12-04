"""Minimal study-config loader.

`load_study("meditation_sync_async")` reads configs/studies/meditation_sync_async.yaml.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs" / "studies"


def load_study(name: str, config_dir: Path | str = CONFIG_DIR) -> dict[str, Any]:
    with open(Path(config_dir) / f"{name}.yaml", encoding="utf-8") as f:
        study = yaml.safe_load(f)
    study.setdefault("conditions", {})
    return study
