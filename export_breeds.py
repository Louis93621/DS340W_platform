"""Export trusted local horse models and verify both stages before publication."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import onnx
import onnxruntime
import torch

from detect_and_classify import (
    CLASSIFIER,
    CLASSIFIER_SHA256,
    LEGACY_CLASSIFIER,
    DETECTOR,
    ROOT,
    BreedClassifier,
    analyze,
    load_model,
    read_image,
)
from equine import BREEDS
from equine.onnx_engine import OPSET, SIZE, OnnxEngine

ATOL = 1e-4
SAMPLES = ("combined_7_horses.png", "horses.jpg", "test_horse1.png")
SMALL_DETECTOR = ROOT / "yolov9-s-converted.pt"
BUNDLED = {
    DETECTOR: "39b6b490b1e4034b4fefdcdac81380155e0a30ba6c938a9751e2c351f81a517f",
    SMALL_DETECTOR: "09bf9ca4adef37944f4406455b5b81b451c1e67307916e4702da68cda4d3e46d",
    CLASSIFIER: CLASSIFIER_SHA256,
    LEGACY_CLASSIFIER: "744b72c24c965c3c8dce1e3a290e063ae38e4e1495461dcd84ba37d44fa8c8ea",
}


def _sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _source_hash(path, expected):
    digest = _sha256(path)
    pinned = BUNDLED.get(path.absolute()) or BUNDLED.get(path.resolve())
    for known in (pinned, expected):
        if known is not None and known != digest:
            raise ValueError(f"Source SHA-256 mismatch for {path.name}")
    return digest


def _write(path, data):
    path.write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def _graph(model, size, target, output, input_axes, output_axes):
    torch.onnx.export(
        model.eval(),
        torch.zeros(1, 3, size, size),
        target,
        input_names=["images"],
        output_names=[output],
        dynamic_axes={"images": input_axes, output: output_axes},
        opset_version=OPSET,
        dynamo=False,
    )
    onnx.checker.check_model(str(target))


def _compare(name, reference, actual):
    if len(reference) != len(actual):
        raise ValueError(f"{name} detection count changed")
    detection_delta = breed_delta = 0.0
    for expected, result in zip(reference, actual, strict=True):
        if expected["box_xyxy"] != result["box_xyxy"]:
            raise ValueError(f"{name} box coordinates or order changed")
        if expected["breed"] != result["breed"]:
            raise ValueError(f"{name} winning breed changed")
        delta = abs(expected["detection_score"] - result["detection_score"])
        detection_delta = max(detection_delta, delta)
        for a, b in zip(expected["top3"], result["top3"], strict=True):
            if a["breed"] != b["breed"]:
                raise ValueError(f"{name} top-three order changed")
            breed_delta = max(breed_delta, abs(a["score"] - b["score"]))
    if max(detection_delta, breed_delta) > ATOL:
        raise ValueError(f"{name} score difference exceeds {ATOL}")
    return {
        "image": name,
        "horses": len(actual),
        "max_detection_delta": detection_delta,
        "max_top3_delta": breed_delta,
    }


def export_release(
    output,
    detector=DETECTOR,
    classifier=CLASSIFIER,
    detector_sha256=None,
    classifier_sha256=None,
):
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Use a new release directory: {output}")
    detector_hash = _source_hash(detector, detector_sha256)
    classifier_hash = _source_hash(classifier, classifier_sha256)
    torch.set_num_threads(2)
    model = load_model(detector, "cpu")
    breeds = BreedClassifier(load_model(classifier, "cpu"), "cpu")
    # Save the untouched reference outputs before enabling the export-only head.
    images = {name: read_image(ROOT / "data/images" / name) for name in SAMPLES}
    reference = {name: analyze(image, model, breeds) for name, image in images.items()}
    if not any(len(items) > 1 for items in reference.values()):
        raise ValueError("No multi-horse example to verify batched classification")

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".export-", dir=output.parent) as temporary:
        stage = Path(temporary) / "release"
        stage.mkdir()
        head = model.model[-1]
        head.dynamic = True
        head.export = True
        _graph(
            model,
            SIZE,
            stage / "detector.onnx",
            "predictions",
            {2: "height", 3: "width"},
            {2: "anchors"},
        )
        _graph(
            breeds.model,
            224,
            stage / "classifier.onnx",
            "logits",
            {0: "batch"},
            {0: "batch"},
        )
        manifest = {
            "schema": 1,
            "opset": OPSET,
            "breeds": list(BREEDS),
            "metadata": {
                "detector": detector.name,
                "classifier": classifier.name,
                "detector_sha256": detector_hash,
                "classifier_sha256": classifier_hash,
                "size": SIZE,
                "split_sha256": breeds.model.split_sha256,
            },
            "sha256": {
                path.name: _sha256(path) for path in sorted(stage.glob("*.onnx"))
            },
        }
        _write(stage / "manifest.json", manifest)
        engine = OnnxEngine(stage)
        report = {
            "torch": torch.__version__,
            "onnx": onnx.__version__,
            "onnxruntime": onnxruntime.__version__,
            "score_atol": ATOL,
            "samples": [
                _compare(name, reference[name], engine.analyze(image))
                for name, image in images.items()
            ],
        }
        _write(stage / "parity.json", report)
        stage.rename(output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--detector", type=Path, default=DETECTOR)
    parser.add_argument("--classifier", type=Path, default=CLASSIFIER)
    parser.add_argument(
        "--detector-sha256", help="Expected digest of a trusted custom checkpoint"
    )
    parser.add_argument(
        "--classifier-sha256", help="Expected digest of a trusted custom checkpoint"
    )
    args = parser.parse_args()
    try:
        report = export_release(**vars(args))
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
