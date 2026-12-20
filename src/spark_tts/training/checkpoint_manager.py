"""Checkpoint discovery and model export."""

import re
from pathlib import Path


def latest_checkpoint(directory: Path) -> Path | None:
    if not directory.exists():
        return None
    candidates: list[tuple[int, Path]] = []
    for path in directory.glob("checkpoint-*"):
        match = re.fullmatch(r"checkpoint-(\d+)", path.name)
        if match and path.is_dir():
            candidates.append((int(match.group(1)), path))
    return max(candidates, key=lambda item: item[0])[1] if candidates else None


def resolve_resume_checkpoint(resume: str, checkpoint_dir: Path) -> str | None:
    if resume == "auto":
        checkpoint = latest_checkpoint(checkpoint_dir)
        return str(checkpoint) if checkpoint else None
    if resume.lower() in ("none", "false", ""):
        return None
    checkpoint = Path(resume).expanduser()
    if not checkpoint.is_dir():
        raise FileNotFoundError(f"Checkpoint directory does not exist: {checkpoint}")
    return str(checkpoint)
