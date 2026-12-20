"""Trainer callbacks."""

import json
import time
from pathlib import Path

from transformers import TrainerCallback


class ProgressLogCallback(TrainerCallback):
    """Append Trainer metrics as JSON lines."""

    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs:
            record = {"step": int(state.global_step), "time": time.time(), **logs}
            with self.path.open("a", encoding="utf-8") as file:
                file.write(json.dumps(record, default=float) + "\n")
        return control
