"""Write generated waveforms to disk."""

from pathlib import Path

import numpy as np
import soundfile as sf


def save_audio(waveform: np.ndarray, sample_rate: int, output_path: Path) -> None:
    if sample_rate <= 0:
        raise ValueError("Sample rate must be positive.")
    if waveform.size == 0:
        raise ValueError("Cannot write an empty waveform.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output_path), waveform, sample_rate)
