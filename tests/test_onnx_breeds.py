"""Numerical and release checks for the two-stage CPU engine."""

import json
import subprocess
import sys

import numpy as np
import pytest

from equine import BREEDS

pytest.importorskip("onnxruntime")
from equine.onnx_engine import OnnxEngine, _center_crop, _horses, _letterbox


def _exporter():
    pytest.importorskip("onnx")
    pytest.importorskip("torch")
    import export_breeds

    return export_breeds


@pytest.mark.parametrize("height,width", [(183, 317), (283, 144), (93, 93), (1, 4096)])
def test_transforms_match_reference(height, width):
    _exporter()
    from utils.augmentations import classify_transforms, letterbox

    image = np.random.default_rng(42).integers(0, 256, (height, width, 3), np.uint8)
    reference, (ratio, _), padding = letterbox(image, 640, stride=32)
    tensor, gain, pad = _letterbox(image)
    expected = reference.transpose(2, 0, 1)[::-1].astype(np.float32) / 255
    np.testing.assert_array_equal(tensor[0], expected)
    assert gain == ratio and pad == padding
    np.testing.assert_array_equal(
        _center_crop(image), classify_transforms(224)(image).numpy()
    )


def test_filter_winning_class_nms_clipping_and_confidence_boundary():
    raw = np.zeros((1, 84, 5), np.float32)
    raw[0, :4] = np.array(
        [
            [48, 32, 56, 24],
            [48, 32, 56, 24],
            [5, 4, 8, 4],
            [16, 24, 4, 6],
            [80, 45, 4, 4],
        ]
    ).T
    raw[0, 4 + 17] = [0.9, 0.8, 0.7, 0.6, 0.25]
    raw[0, 4, 3] = 0.8
    found = _horses(raw, 0.25, 0.45, 2.0, (0, 8), (24, 48, 3))
    assert found == [
        {"box_xyxy": [10, 6, 38, 18], "detection_score": pytest.approx(0.9)}
    ]
    assert _horses(raw, 1.0, 0.45, 2.0, (0, 8), (24, 48, 3)) == []
    raw[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="detector output"):
        _horses(raw, 0.25, 0.45, 2.0, (0, 8), (24, 48, 3))


def test_preflight_checks_no_overwrite_or_unverified_checkpoint(tmp_path):
    exporter = _exporter()
    with pytest.raises(FileExistsError):
        exporter.export_release(tmp_path)
    target = tmp_path / "release"
    with pytest.raises(ValueError, match="SHA-256"):
        exporter.export_release(target, detector_sha256="0" * 64)
    assert not target.exists()


def test_parity_gate_rejects_score_drift_and_changed_order():
    exporter = _exporter()
    horse = {
        "box_xyxy": [1, 2, 3, 4],
        "breed": BREEDS[0],
        "detection_score": 0.8,
        "top3": [
            {"breed": name, "score": 0.5 - 0.1 * i} for i, name in enumerate(BREEDS[:3])
        ],
    }
    with pytest.raises(ValueError, match="score difference"):
        exporter._compare("sample", [horse], [{**horse, "detection_score": 0.82}])
    with pytest.raises(ValueError, match="top-three"):
        exporter._compare("sample", [horse], [{**horse, "top3": horse["top3"][::-1]}])


def test_real_export_and_isolated_runtime(tmp_path):
    exporter = _exporter()
    target = tmp_path / "release"
    report = exporter.export_release(target)
    assert [row["horses"] for row in report["samples"]] == [7, 5, 1]
    assert json.loads((target / "parity.json").read_text()) == report
    # The training test process already imports torch. Start a clean interpreter.
    script = """
import sys
from pathlib import Path
import cv2
from equine.onnx_engine import OnnxEngine
engine = OnnxEngine(Path(sys.argv[1]), threads=1)
assert engine.metadata["split_sha256"] == "3e79cc91d0204bf6c67d520730859d0ff6b5fa330ab66cbc49e75a28158e1d0a"
image = cv2.imread("data/images/test_horse1.png")
horse, = engine.analyze(image, abstain=1.0)
assert horse["breed"] is None and len(horse["top3"]) == 3
assert not {"torch", "torchvision", "onnx"}.intersection(sys.modules)
"""
    subprocess.run(
        [sys.executable, "-c", script, str(target)], cwd=exporter.ROOT, check=True
    )
    (target / "classifier.onnx").write_bytes(b"truncated")
    with pytest.raises(ValueError, match="SHA-256 mismatch for classifier"):
        OnnxEngine(target)
    manifest = target / "manifest.json"
    data = json.loads(manifest.read_text())
    data["metadata"]["path"] = "/local/private"
    manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="release metadata"):
        OnnxEngine(target)
    data["breeds"].reverse()
    manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="breed order"):
        OnnxEngine(target)
