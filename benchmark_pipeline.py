"""Pair CPU inference on decoded photos from detection through breed ranking."""

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime
import torch

from detect_and_classify import CLASSIFIER, DETECTOR, ROOT, read_image
from equine.onnx_engine import OnnxEngine
from equine.torch_engine import TorchEngine

PHOTOS = ("test_horse1.png", "horses.jpg", "combined_7_horses.png")
OPTIONS = {"confidence": 0.25, "iou": 0.45, "abstain": 0.0}
ATOL = 1e-4
WARMUP = 3


def compare(reference, actual):
    if not reference or len(reference) != len(actual):
        raise ValueError("Expected matching, nonempty detections")
    deltas = []
    for a, b in zip(reference, actual, strict=True):
        if a["box_xyxy"] != b["box_xyxy"] or a["breed"] != b["breed"]:
            raise ValueError("Box coordinates, order or breed changed")
        deltas.append(abs(a["detection_score"] - b["detection_score"]))
        for left, right in zip(a["top3"], b["top3"], strict=True):
            if left["breed"] != right["breed"]:
                raise ValueError("Top-three order changed")
            deltas.append(abs(left["score"] - right["score"]))
    if not np.isfinite(deltas).all() or max(deltas) > ATOL:
        raise ValueError("Detector or classifier score mismatch")
    return max(deltas)


def summarize(values):
    return {
        "p50_ms": round(float(np.median(values)), 2),
        "p95_ms": round(float(np.percentile(values, 95)), 2),
        "samples_ms": [round(t, 4) for t in values],
    }


def measure(path, engines, runs):
    image = read_image(path)
    image.flags.writeable = False
    timings = {name: [] for name in engines}
    reference = None
    max_delta = 0.0
    for i in range(-WARMUP, runs):
        outputs = {}
        order = list(engines) if i % 2 == 0 else list(reversed(engines))
        for name in order:
            engine = engines[name]
            start = time.perf_counter_ns()
            result = engine.analyze(image, **OPTIONS)
            elapsed = (time.perf_counter_ns() - start) / 1e6
            outputs[name] = result
            if i >= 0:
                timings[name].append(elapsed)
        if reference is None:
            reference = outputs["pytorch"]
        for result in outputs.values():
            max_delta = max(max_delta, compare(reference, result))
    return {
        "image": path.name,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "width": image.shape[1],
        "height": image.shape[0],
        "horses": len(reference),
        "max_score_delta": max_delta,
        **{name: summarize(values) for name, values in timings.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--detector", type=Path, default=DETECTOR)
    parser.add_argument("--classifier", type=Path, default=CLASSIFIER)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument(
        "--runs", type=int, default=12, help="Even number of measured pairs per photo"
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.threads < 1 or args.runs < 2 or args.runs % 2:
        parser.error("Use positive threads and a positive even run count")
    cv2.setNumThreads(1)
    torch.set_num_interop_threads(1)
    engines = {
        "pytorch": TorchEngine(args.detector, args.classifier, args.threads),
        "onnxruntime": OnnxEngine(args.release, args.threads),
    }
    metadata = engines["onnxruntime"].metadata
    for key in ("detector_sha256", "classifier_sha256", "split_sha256", "size"):
        if metadata[key] != engines["pytorch"].metadata[key]:
            parser.error(f"Different {key} in the two engines")
    report = {
        "scope": "decoded BGR image to ranked detections",
        "model": metadata,
        "settings": OPTIONS,
        "score_atol": ATOL,
        "warmup_pairs_per_photo": WARMUP,
        "measured_pairs_per_photo": args.runs,
        "first_engine": "pytorch on even measured pairs, counting from zero",
        "threads": args.threads,
        "opencv_threads": cv2.getNumThreads(),
        "system": platform.system(),
        "architecture": platform.machine(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "onnxruntime": onnxruntime.__version__,
        "opencv": cv2.__version__,
        "numpy": np.__version__,
        "photos": [
            measure(ROOT / "data/images" / name, engines, args.runs) for name in PHOTOS
        ],
    }
    result = json.dumps(report, allow_nan=False, indent=2)
    if args.output:
        args.output.write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
