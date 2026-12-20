import numpy as np

from spark_tts.data.audio_preprocessing import preprocess_audio


def test_preprocess_audio_downmixes_and_normalizes():
    stereo = np.array([[1.0, 3.0], [3.0, 5.0]], dtype=np.float32)
    result = preprocess_audio(
        stereo,
        sampling_rate=16000,
        target_sampling_rate=16000,
        volume_normalize=True,
        normalize=lambda audio: audio / 2,
    )
    np.testing.assert_allclose(result, np.array([1.0, 2.0], dtype=np.float32))
