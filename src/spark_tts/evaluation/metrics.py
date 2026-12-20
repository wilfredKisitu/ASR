"""Evaluation result serialization."""

import json
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf


def save_metrics(metrics: dict[str, Any], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.suffix.lower() == ".json":
        with output_path.open("w", encoding="utf-8") as file:
            json.dump(metrics, file, indent=2, default=float)
    else:
        OmegaConf.save(config=OmegaConf.create(metrics), f=str(output_path))
