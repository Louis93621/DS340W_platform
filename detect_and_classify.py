"""Detect COCO horses and classify their crops in memory. No temporary crop directory."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from models.experimental import attempt_load
from utils.augmentations import classify_transforms, letterbox
from utils.general import non_max_suppression, scale_boxes

from equine import BREEDS

ROOT = Path(__file__).resolve().parent
DETECTOR = ROOT / "yolov9-c-converted.pt"
LEGACY_CLASSIFIER = ROOT / "runs/train-cls/exp/weights/best.pt"
CLASSIFIER = ROOT / "weights/horse-breeds-v2.pt"
CLASSIFIER_SHA256 = "92d1c5b36ab19818ad9a1ac6171c9c0890fdb3c0340b7a1b30237bac4586c05c"


def load_model(path, device):
    if not path.is_file():
        raise FileNotFoundError(f"Missing local checkpoint: {path}")
    if path.resolve() == CLASSIFIER.resolve():
        with path.open("rb") as data:
            if hashlib.file_digest(data, "sha256").hexdigest() != CLASSIFIER_SHA256:
                raise ValueError("Unexpected bytes in the bundled breed classifier")
    return attempt_load(str(path), device=device, fuse=False)


def read_image(path):
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Unable to decode image: {path}")
    return image


class BreedClassifier:
    def __init__(self, model, device, batch_size=16):
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        if model.names != dict(enumerate(BREEDS)):
            raise ValueError("Expected the seven breed labels in ImageFolder order")
        self.model, self.device = model, device
        self.transform = classify_transforms(224)
        self.batch_size = batch_size

    @torch.inference_mode()
    def _forward(self, crops, raw):
        """Accept BGR crops. The training transform handles RGB conversion."""
        batches = []
        for start in range(0, len(crops), self.batch_size):
            batch = torch.stack(
                [self.transform(c) for c in crops[start : start + self.batch_size]]
            )
            logits = self.model(batch.to(self.device))
            if logits.shape != (len(batch), len(BREEDS)) or not logits.isfinite().all():
                raise ValueError("Invalid breed model output")
            batches.append((logits if raw else logits.softmax(dim=1)).cpu().numpy())
        return (
            np.concatenate(batches)
            if batches
            else np.empty((0, len(BREEDS)), dtype=np.float32)
        )

    def logits(self, crops):
        return self._forward(crops, raw=True)

    def predict(self, crops):
        return self._forward(crops, raw=False)


@torch.inference_mode()
def analyze(
    image, detector, classifier, *, size=640, confidence=0.25, iou=0.45, abstain=0.0
):
    if size <= 0 or size % 32:
        raise ValueError("Detector size must be a positive multiple of 32")
    if not all(0 <= x <= 1 for x in (confidence, iou, abstain)):
        raise ValueError("Thresholds must be in [0, 1]")
    if detector.names.get(17) != "horse":
        raise ValueError("Expected a COCO detector with horse at index 17")

    padded, ratio, pad = letterbox(image, new_shape=size, stride=32)
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    tensor = (
        torch.from_numpy(rgb)
        .permute(2, 0, 1)
        .unsqueeze(0)
        .to(classifier.device)
        .float()
        / 255
    )
    detections = non_max_suppression(detector(tensor), confidence, iou, classes=[17])[0]
    scale_boxes(padded.shape[:2], detections[:, :4], image.shape, (ratio, pad))
    horses, crops = [], []
    for x1, y1, x2, y2, score, _ in detections.cpu().tolist():
        box = left, top, right, bottom = list(map(round, (x1, y1, x2, y2)))
        if right <= left or bottom <= top:
            continue
        crops.append(image[top:bottom, left:right])
        horses.append({"box_xyxy": box, "detection_score": score})

    for horse, scores in zip(horses, classifier.predict(crops), strict=True):
        order = np.argsort(-scores)[:3]
        horse["top3"] = [{"breed": BREEDS[i], "score": float(scores[i])} for i in order]
        horse["breed"] = BREEDS[order[0]] if scores[order[0]] >= abstain else None
    return horses


def annotate(image, horses):
    canvas = image.copy()
    scale = max(0.4, min(image.shape[:2]) / 1350)
    thickness = max(1, round(scale * 2))
    for horse in horses:
        x, y, right, bottom = horse["box_xyxy"]
        label = f"{horse['breed'] or 'Uncertain'} {horse['top3'][0]['score']:.0%}"
        color = (116, 215, 129) if horse["breed"] else (65, 185, 255)
        cv2.rectangle(canvas, (x, y), (right - 1, bottom - 1), color, thickness)
        font = cv2.FONT_HERSHEY_SIMPLEX
        (w, h), baseline = cv2.getTextSize(label, font, scale, thickness)
        x = max(0, min(x, image.shape[1] - w - 8))
        y = max(y, h + baseline + 8)
        cv2.rectangle(canvas, (x, y - h - baseline - 8), (x + w + 8, y), color, -1)
        cv2.putText(
            canvas,
            label,
            (x + 4, y - baseline - 4),
            font,
            scale,
            (24, 29, 24),
            thickness,
            cv2.LINE_AA,
        )
    return canvas


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--source", type=Path, default=ROOT / "data/images/combined_7_horses.png"
    )
    p.add_argument("--output", type=Path, default=Path("runs/breeds"))
    p.add_argument("--detector", type=Path, default=DETECTOR)
    p.add_argument("--classifier", type=Path, default=CLASSIFIER)
    p.add_argument("--device", default="cpu", help="cpu or cuda:0")
    p.add_argument("--size", type=int, default=640)
    p.add_argument("--threads", type=int, default=2, help="CPU inference threads")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--confidence", type=float, default=0.25)
    p.add_argument("--iou", type=float, default=0.45)
    p.add_argument(
        "--abstain",
        type=float,
        default=0.0,
        help="Withhold breed below this softmax score",
    )
    args = p.parse_args()
    if args.threads < 1:
        p.error("threads must be positive")
    if args.device == "cpu":
        torch.set_num_threads(args.threads)
        cv2.setNumThreads(1)

    sources = (
        [args.source]
        if args.source.is_file()
        else sorted(
            path
            for path in args.source.iterdir()
            if path.is_file()
            and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
        )
    )
    if not sources:
        p.error("No supported images found")
    if args.source.is_dir() and args.output.resolve() == args.source.resolve():
        p.error("Use a separate output directory")
    detector = load_model(args.detector, args.device)
    classifier = BreedClassifier(
        load_model(args.classifier, args.device), args.device, args.batch_size
    )
    args.output.mkdir(parents=True, exist_ok=True)
    for path in sources:
        image = read_image(path)
        start = time.perf_counter()
        horses = analyze(
            image,
            detector,
            classifier,
            size=args.size,
            confidence=args.confidence,
            iou=args.iou,
            abstain=args.abstain,
        )
        report = {
            "source": path.name,
            "width": image.shape[1],
            "height": image.shape[0],
            "pipeline_ms": round((time.perf_counter() - start) * 1000, 2),
            "detector": args.detector.name,
            "classifier": args.classifier.name,
            "abstain": args.abstain,
            "confidence": args.confidence,
            "iou": args.iou,
            "size": args.size,
            "horses": horses,
        }
        target = args.output / f"{path.name}.annotated.jpg"
        if not cv2.imwrite(str(target), annotate(image, horses)):
            raise OSError(f"Could not write {target}")
        (args.output / f"{path.name}.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
        print(f"{path.name}: {len(horses)} horses in {report['pipeline_ms']} ms")


if __name__ == "__main__":
    main()
