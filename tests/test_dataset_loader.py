import math

from spark_tts.data import dataset_loader


def test_prepare_dataset_loads_default_config_and_casts_audio_to_16khz(monkeypatch):
    class FakeDataset:
        column_names = ["audio", "text", "speaker_id"]

        def cast_column(self, name, feature):
            assert name == "audio"
            assert feature.sampling_rate == 16_000
            return self

        def rename_column(self, old, new):
            assert (old, new) == ("speaker_id", "source")
            return self

        def map(self, formatting_function, **kwargs):
            assert kwargs["remove_columns"] == ["audio"]
            return self

        def __len__(self):
            return 1

    class FakeComponent:
        def cpu(self):
            pass

    class FakeTokenizer:
        model = FakeComponent()
        feature_extractor = FakeComponent()

    dataset = FakeDataset()
    load_args = {}

    def fake_load_dataset(repository, *, name, split):
        load_args.update(repository=repository, name=name, split=split)
        return dataset

    monkeypatch.setattr(dataset_loader, "load_dataset", fake_load_dataset)
    monkeypatch.setattr(dataset_loader, "clear_cuda_cache", lambda: None)
    split_args = {}

    def fake_split_dataset(dataset, split, validation_fraction, test_fraction, seed):
        split_args.update(
            split=split,
            validation_fraction=validation_fraction,
            test_fraction=test_fraction,
            seed=seed,
        )
        return dataset

    monkeypatch.setattr(dataset_loader, "split_dataset", fake_split_dataset)
    monkeypatch.setattr(
        dataset_loader,
        "make_formatting_function",
        lambda tokenizer, normalize: lambda example: example,
    )

    result = dataset_loader.prepare_dataset(
        FakeTokenizer(),
        lambda audio: audio,
        "Bateesa/buaiir_voice_jap",
        None,
        "train",
        1,
    )

    assert result is dataset
    assert load_args == {
        "repository": "Bateesa/buaiir_voice_jap",
        "name": None,
        "split": "train",
    }
    assert split_args == {
        "split": "train",
        "validation_fraction": 0.1,
        "test_fraction": 0.1,
        "seed": 3407,
    }


def test_split_dataset_creates_disjoint_reproducible_80_10_10_partitions():
    class FakeDataset:
        def __init__(self, examples):
            self.examples = examples

        def train_test_split(self, test_size, seed):
            test_count = math.ceil(len(self.examples) * test_size)
            return {
                "train": FakeDataset(self.examples[:-test_count]),
                "test": FakeDataset(self.examples[-test_count:]),
            }

    dataset = FakeDataset(list(range(1000)))
    partitions = {
        split: dataset_loader.split_dataset(dataset, split, 0.1, 0.1, 3407)
        for split in ("train", "validation", "test")
    }

    assert {split: len(partition.examples) for split, partition in partitions.items()} == {
        "train": 800,
        "validation": 100,
        "test": 100,
    }
    assert set(partitions["train"].examples).isdisjoint(partitions["validation"].examples)
    assert set(partitions["train"].examples).isdisjoint(partitions["test"].examples)
    assert set(partitions["validation"].examples).isdisjoint(partitions["test"].examples)
