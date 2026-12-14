"""Guard opt-in training transforms and deterministic validation preprocessing."""

import sys

import cv2
import numpy as np
import pytest
import torch

from classify.train import parse_opt
from utils import dataloaders
from utils.augmentations import classify_transforms


@pytest.fixture
def sample(tmp_path):
    folder = tmp_path / "example"
    folder.mkdir()
    y, x = np.indices((240, 300))
    bgr = np.stack((x % 30, y // 2, 150 + x // 3), axis=2).astype(np.uint8)
    assert cv2.imwrite(str(folder / "photo.png"), bgr)
    return tmp_path, bgr


def test_cli_requires_explicit_opt_in(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["train.py"])
    assert not parse_opt().breed_augment
    monkeypatch.setattr(sys, "argv", ["train.py", "--breed-augment"])
    assert parse_opt().breed_augment


def test_training_repeats_a_sequence_without_freezing_it(sample, monkeypatch):
    root, _ = sample

    def unexpected_backend(*args, **kwargs):
        pytest.fail("The breed transform must be independent of optional packages")

    monkeypatch.setattr(dataloaders, "classify_albumentations", unexpected_backend)

    def batches():
        torch.manual_seed(0)
        loader = dataloaders.create_classification_dataloader(
            root, imgsz=224, batch_size=1, workers=0, augment=True, breed_augment=True
        )
        return torch.cat([next(iter(loader))[0] for _ in range(3)])

    with torch.random.fork_rng(devices=[]):
        first = batches()
        second = batches()
    assert first.shape == (3, 3, 224, 224)
    assert first.dtype == torch.float32 and torch.isfinite(first).all()
    assert torch.equal(first, second)
    assert not torch.equal(first[0], first[1])
    # The red-dominant OpenCV input must remain red-dominant in RGB order.
    assert (first[:, 0].mean(dim=(1, 2)) > first[:, 2].mean(dim=(1, 2))).all()


@pytest.mark.parametrize("enabled", [True, False])
def test_validation_keeps_the_original_center_crop_and_rng(sample, enabled):
    root, bgr = sample
    dataset = dataloaders.ClassificationDataset(
        root, imgsz=224, augment=False, breed_augment=enabled
    )
    before = torch.random.get_rng_state()
    expected = classify_transforms(224)(bgr)
    for _ in range(2):
        image, label = dataset[0]
        assert label == 0 and torch.equal(image, expected)
    assert torch.equal(before, torch.random.get_rng_state())


def test_default_training_retains_original_fallback(sample, monkeypatch):
    root, bgr = sample
    monkeypatch.setattr(dataloaders, "classify_albumentations", lambda *args: None)
    dataset = dataloaders.ClassificationDataset(root, imgsz=224, augment=True)
    assert torch.equal(dataset[0][0], classify_transforms(224)(bgr))
