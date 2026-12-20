from spark_tts.data.dataset_formatter import make_formatting_function


def test_formatting_function_binds_tokenizer_and_normalizer():
    expected = {"text": "tokenized"}

    class FakeTokenizer:
        pass

    def fake_tokenize(example, tokenizer, normalize):
        assert example == {"text": "hello"}
        assert tokenizer is audio_tokenizer
        assert normalize is audio_normalize
        return expected

    audio_tokenizer = FakeTokenizer()
    audio_normalize = lambda audio: audio
    formatter = make_formatting_function(audio_tokenizer, audio_normalize)
    assert formatter({"text": "hello"}) == expected
