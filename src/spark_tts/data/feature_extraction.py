"""Wav2Vec2 feature extraction used by Spark-TTS."""

import torch


def extract_wav2vec2_features(wavs: torch.Tensor, audio_tokenizer) -> torch.Tensor:
    if wavs.ndim != 2 or wavs.shape[0] != 1:
        raise ValueError(f"Expected waveform shape [1, samples], got {tuple(wavs.shape)}")

    processed = audio_tokenizer.processor(
        wavs.squeeze(0).detach().cpu().numpy(),
        sampling_rate=16000,
        return_tensors="pt",
        padding=True,
    )
    feature_device = next(audio_tokenizer.feature_extractor.parameters()).device
    input_values = processed.input_values.to(feature_device)
    with torch.inference_mode():
        try:
            output = audio_tokenizer.feature_extractor(
                input_values,
                output_hidden_states=True,
            )
        except TypeError:
            output = audio_tokenizer.feature_extractor(input_values)

    hidden = getattr(output, "hidden_states", None)
    if hidden is None:
        raise RuntimeError(
            "Wav2Vec2 feature extractor returned no hidden_states. "
            "Check the Spark-TTS/Wav2Vec2 model version."
        )
    if len(hidden) <= 16:
        raise RuntimeError(
            f"Expected Wav2Vec2 hidden states through index 16; received {len(hidden)}."
        )
    return (hidden[11] + hidden[14] + hidden[16]) / 3.0
