from pathlib import Path

import pytest

from spark_tts.training.checkpoint_manager import (
    latest_checkpoint,
    resolve_resume_checkpoint,
)


def test_latest_checkpoint_uses_highest_numeric_step(tmp_path: Path):
    for name in ("checkpoint-4", "checkpoint-20", "checkpoint-3", "checkpoint-bad"):
        (tmp_path / name).mkdir()
    assert latest_checkpoint(tmp_path) == tmp_path / "checkpoint-20"


def test_resume_modes_and_missing_explicit_checkpoint(tmp_path: Path):
    checkpoint_dir = tmp_path / "latest"
    checkpoint_dir.mkdir()
    (checkpoint_dir / "checkpoint-2").mkdir()
    assert resolve_resume_checkpoint("auto", checkpoint_dir) == str(
        checkpoint_dir / "checkpoint-2"
    )
    assert resolve_resume_checkpoint("none", checkpoint_dir) is None
    with pytest.raises(FileNotFoundError):
        resolve_resume_checkpoint(str(tmp_path / "missing"), checkpoint_dir)
