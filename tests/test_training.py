import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from training.device import select_device
from training.loops import evaluate
from training.normalization import Normalizer
from training.sliding_windows import SlidingWindowDataset
from training.splits import split_signals


def test_sliding_window_length_and_items() -> None:
    clean = np.arange(10, dtype=np.float32).reshape(2, 5)
    noisy = clean + 100
    dataset = SlidingWindowDataset(clean, noisy, window_size=3)
    assert len(dataset) == 6

    for index, (signal, start) in enumerate(np.ndindex(2, 3)):
        window, target = dataset[index]
        expected_window = torch.from_numpy(noisy[signal, start : start + 3, None])
        torch.testing.assert_close(window, expected_window)
        assert target.item() == clean[signal, start + 2]


def test_subject_split_keeps_all_channels_of_a_subject_together() -> None:
    subjects = np.array([2, 7, 2, 42, 10, 42, 2, 20, 20])
    split = split_signals(subjects, train_fraction=0.8, val_fraction=0.1, seed=5)
    seen = set()
    for rows, subset in (
        (split.train, split.train_subjects),
        (split.validation, split.validation_subjects),
        (split.test, split.test_subjects),
    ):
        assert subset.size > 0
        assert seen.isdisjoint(subset)
        np.testing.assert_array_equal(rows, np.flatnonzero(np.isin(subjects, subset)))
        seen.update(subset)
    assert seen == set(subjects)


def test_subject_split_requires_at_least_three_subjects() -> None:
    with pytest.raises(ValueError, match="at least three subjects"):
        split_signals(np.array([2, 5, 2, 5]), 0.8, 0.1, 42)


@pytest.mark.parametrize("mean, std", [(np.nan, 1), (np.inf, 1), (0, 0), (0, -1), (0, np.inf)])
def test_normalizer_validates_statistics(mean: float, std: float) -> None:
    with pytest.raises(ValueError, match="finite, positive standard deviation"):
        Normalizer(mean, std)


def test_normalizer_rejects_constant_training_signals() -> None:
    with pytest.raises(ValueError, match="positive standard deviation"):
        Normalizer.fit(np.ones((3, 6)))


def test_evaluate_weights_a_short_last_batch_by_sample_count() -> None:
    inputs = torch.tensor([1.0, 1.0, 3.0])
    loader = DataLoader(TensorDataset(inputs, torch.zeros(3)), batch_size=2)
    mse = evaluate(nn.Identity(), loader, nn.MSELoss(), torch.device("cpu"))
    assert mse == pytest.approx(11 / 3)


def test_select_device_checks_cuda_architecture(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (5, 2))
    monkeypatch.setattr(torch.cuda, "get_arch_list", lambda: ["sm_75"])
    assert select_device().type == "cpu"
    assert "sm_52" in capsys.readouterr().out
    with pytest.raises(ValueError, match="sm_52"):
        select_device("cuda")

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (7, 5))
    assert select_device().type == "cuda"
    assert select_device("cuda").type == "cuda"
    assert select_device("cpu").type == "cpu"
