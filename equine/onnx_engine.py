"""CPU horse detection and breed classification with OpenCV, NumPy and ONNX Runtime."""

import hashlib
import json
import re
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from equine import BREEDS

OPSET = 17
SIZE = 640
HORSE = 17
MEAN = np.array([0.485, 0.456, 0.406], np.float32)[:, None, None]
STD = np.array([0.229, 0.224, 0.225], np.float32)[:, None, None]


def _digest(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value)


def _read_release(directory):
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if (
        not isinstance(manifest, dict)
        or manifest.get("schema") != 1
        or manifest.get("opset") != OPSET
        or manifest.get("breeds") != list(BREEDS)
        or not isinstance(manifest.get("sha256"), dict)
        or not isinstance(manifest.get("metadata"), dict)
    ):
        raise ValueError("Unsupported manifest or breed order")
    info = manifest["metadata"]
    # The HTTP adapter returns this object to the client. Only expose known fields.
    fields = {
        "detector",
        "classifier",
        "detector_sha256",
        "classifier_sha256",
        "size",
        "split_sha256",
    }
    if set(info) != fields or info["size"] != SIZE:
        raise ValueError("Invalid release metadata")
    if info["split_sha256"] is not None and not _digest(info["split_sha256"]):
        raise ValueError("Invalid split SHA-256")
    models = []
    for stage in ("detector", "classifier"):
        source = info.get(stage)
        if (
            not isinstance(source, str)
            or source in ("", ".", "..")
            or "/" in source
            or "\\" in source
            or not _digest(info.get(stage + "_sha256"))
        ):
            raise ValueError(f"Invalid {stage} source metadata")
        # Hash the bytes passed to the runtime. Never resolve a path from the manifest.
        filename = stage + ".onnx"
        data = (directory / filename).read_bytes()
        if hashlib.sha256(data).hexdigest() != manifest["sha256"].get(filename):
            raise ValueError(f"SHA-256 mismatch for {filename}")
        models.append(data)
    return info, models


def _tensor(image):
    return np.ascontiguousarray(image.transpose(2, 0, 1)[::-1], np.float32) / 255.0


def _letterbox(image):
    """Use the smallest stride-32 rectangle and preserve fractional padding."""
    height, width = image.shape[:2]
    gain = SIZE / max(width, height)
    w, h = max(1, round(width * gain)), max(1, round(height * gain))
    dw, dh = (SIZE - w) % 32, (SIZE - h) % 32
    if (w, h) != (width, height):
        image = cv2.resize(image, (w, h), interpolation=cv2.INTER_LINEAR)
    padded = cv2.copyMakeBorder(
        image,
        dh // 2,
        dh - dh // 2,
        dw // 2,
        dw - dw // 2,
        cv2.BORDER_CONSTANT,
        value=(114, 114, 114),
    )
    return _tensor(padded)[None], gain, (dw / 2, dh / 2)


def _center_crop(image):
    h, w = image.shape[:2]
    side = min(h, w)
    y, x = (h - side) // 2, (w - side) // 2
    square = image[y : y + side, x : x + side]
    return (_tensor(cv2.resize(square, (224, 224))) - MEAN) / STD


def _nms(boxes, scores, iou):
    # Reproduce the reference's float32 class offset for overlap calculations.
    shifted = boxes + HORSE * 7680.0
    areas = np.prod(shifted[:, 2:] - shifted[:, :2], axis=1)
    order = np.argsort(-scores, kind="stable")
    keep = []
    while len(order) and len(keep) < 300:
        index, rest = order[0], order[1:]
        keep.append(index)
        left = np.maximum(shifted[index, :2], shifted[rest, :2])
        right = np.minimum(shifted[index, 2:], shifted[rest, 2:])
        intersection = np.prod(np.maximum(right - left, 0), axis=1)
        union = areas[index] + areas[rest] - intersection
        overlaps = np.divide(
            intersection, union, out=np.zeros_like(union), where=union > 0
        )
        order = rest[overlaps <= iou]
    return keep


def _horses(raw, confidence, iou, gain, pad, shape):
    if raw.ndim != 3 or raw.shape[:2] != (1, 84) or not np.isfinite(raw).all():
        raise ValueError("Invalid COCO detector output")
    predictions = raw[0].T
    candidates = predictions[predictions[:, 4 + HORSE] > confidence]
    # A high horse score alone is insufficient when a different class wins.
    candidates = candidates[candidates[:, 4:].argmax(axis=1) == HORSE]
    scores = candidates[:, 4 + HORSE]
    centers, half = candidates[:, :2], candidates[:, 2:4] / 2
    boxes = np.concatenate((centers - half, centers + half), axis=1)
    kept = _nms(boxes, scores, iou)
    boxes = boxes[kept]
    boxes -= np.array(pad * 2, dtype=np.float32)
    boxes /= gain
    height, width = shape[:2]
    boxes = np.clip(boxes, 0, [width, height, width, height])
    horses = []
    for box, score in zip(
        np.rint(boxes).astype(int).tolist(), scores[kept], strict=True
    ):
        if box[0] < box[2] and box[1] < box[3]:
            horses.append({"box_xyxy": box, "detection_score": float(score)})
    return horses


class OnnxEngine:
    """Reusable CPU sessions. Each call processes a single BGR uint8 image."""

    def __init__(self, directory: Path, threads=2):
        if type(threads) is not int or threads < 1:
            raise ValueError("threads must be a positive integer")
        self.metadata, models = _read_release(Path(directory))
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self.detector, self.classifier = (
            ort.InferenceSession(model, options, providers=["CPUExecutionProvider"])
            for model in models
        )

    def analyze(self, image, *, confidence=0.25, iou=0.45, abstain=0.0):
        if (
            not isinstance(image, np.ndarray)
            or image.ndim != 3
            or image.shape[2] != 3
            or not image.size
            or image.dtype != np.uint8
        ):
            raise ValueError("Expected a nonempty BGR uint8 image")
        if not all(0 <= x <= 1 for x in (confidence, iou, abstain)):
            raise ValueError("Thresholds must be in [0, 1]")
        tensor, gain, pad = _letterbox(image)
        (raw,) = self.detector.run(None, {"images": tensor})
        horses = _horses(raw, confidence, iou, gain, pad, image.shape)
        for start in range(0, len(horses), 16):
            batch = horses[start : start + 16]
            crops = []
            for horse in batch:
                x1, y1, x2, y2 = horse["box_xyxy"]
                crops.append(_center_crop(image[y1:y2, x1:x2]))
            (logits,) = self.classifier.run(None, {"images": np.stack(crops)})
            if (
                logits.shape != (len(batch), len(BREEDS))
                or not np.isfinite(logits).all()
            ):
                raise ValueError("Invalid breed model output")
            probs = np.exp(logits - logits.max(axis=1, keepdims=True))
            probs /= probs.sum(axis=1, keepdims=True)
            for horse, scores in zip(batch, probs, strict=True):
                order = np.argsort(-scores)[:3]
                horse["top3"] = [
                    {"breed": BREEDS[i], "score": float(scores[i])} for i in order
                ]
                horse["breed"] = (
                    BREEDS[order[0]] if scores[order[0]] >= abstain else None
                )
        return horses
