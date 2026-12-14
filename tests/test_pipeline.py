import numpy as np
import pytest
import torch

from classify.train import validation_directory
from detect_and_classify import (
    BREEDS,
    CLASSIFIER,
    DETECTOR,
    ROOT,
    BreedClassifier,
    analyze,
    load_model,
    read_image,
)
from evaluate_breeds import metrics


def test_selection_never_uses_test(tmp_path):
    (tmp_path / "test").mkdir()
    with pytest.raises(FileNotFoundError):
        validation_directory(tmp_path)
    (tmp_path / "val").mkdir()
    assert validation_directory(tmp_path) == tmp_path / "val"


def test_confusion_matrix_axes_and_missing_predictions():
    labels = list(range(7))
    scores = np.eye(7)
    scores[1] = scores[0]
    result = metrics(labels, scores)
    assert result["correct"] == 6
    assert result["confusion_matrix"][1][0] == 1
    assert result["per_class"][BREEDS[1]]["f1"] == 0
    assert result["macro_f1"] == pytest.approx((5 + 2 / 3) / 7)


class FakeClassifier:
    def __init__(self):
        self.names = dict(enumerate(BREEDS))
        self.batches = []

    def __call__(self, batch):
        self.batches.append(len(batch))
        return torch.zeros(len(batch), 7)


class FakeDetector:
    def __init__(self):
        self.names = {17: "horse"}

    def __call__(self, x):
        # Model input has shape [1, 3, 64, 96] after 2x scaling and 8px vertical padding.
        assert tuple(x.shape) == (1, 3, 64, 96)
        output = torch.zeros(1, 84, 4)
        output[0, :4] = torch.tensor(
            [[48, 32, 56, 24], [48, 32, 56, 24], [5, 5, 8, 6], [16, 24, 4, 6]]
        ).T
        output[0, 4 + 17, :3] = torch.tensor([0.9, 0.8, 0.7])
        output[0, 4, 3] = 0.88
        return output


def test_coordinates_nms_empty_padding_wrong_class_and_abstention():
    classifier = BreedClassifier(FakeClassifier(), "cpu")
    result = analyze(
        np.zeros((24, 48, 3), dtype=np.uint8),
        FakeDetector(),
        classifier,
        size=96,
        abstain=0.5,
    )
    assert len(result) == 1
    assert result[0]["box_xyxy"] == [10, 6, 38, 18]
    assert result[0]["breed"] is None
    assert len(result[0]["top3"]) == 3
    assert classifier.model.batches == [1]


def test_empty_detections_and_bounded_batches():
    model = FakeClassifier()
    classifier = BreedClassifier(model, "cpu", 2)
    assert classifier.predict([]).shape == (0, 7)
    assert not model.batches
    samples = [np.zeros((20, 30, 3), np.uint8)] * 5
    assert classifier.predict(samples).shape == (5, 7)
    assert model.batches == [2, 2, 1]


def test_class_mapping_is_checked():
    model = FakeClassifier()
    model.names = {0: "wrong"}
    with pytest.raises(ValueError, match="labels"):
        BreedClassifier(model, "cpu")


def test_repository_checkpoints_and_crop_batch_parity():
    model = load_model(CLASSIFIER, "cpu")
    classifier = BreedClassifier(model, "cpu")
    source = read_image(ROOT / "data/images/combined_7_horses.png")
    detector = load_model(DETECTOR, "cpu")
    horses = analyze(source, detector, classifier)
    assert len(horses) == 7
    crops = []
    for horse in horses:
        x1, y1, x2, y2 = horse["box_xyxy"]
        assert 0 <= x1 < x2 <= source.shape[1] and 0 <= y1 < y2 <= source.shape[0]
        crops.append(source[y1:y2, x1:x2])
    singles = BreedClassifier(model, "cpu", 1).predict(crops)
    np.testing.assert_allclose(classifier.predict(crops), singles, atol=1e-5)
    single = read_image(ROOT / "data/images/test_horse1.png")
    assert len(analyze(single, detector, classifier)) == 1
