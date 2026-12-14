"""Compare whole-image breed predictions with the highest-scoring horse crop."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from detect_and_classify import (
    BREEDS,
    DETECTOR,
    ROOT,
    BreedClassifier,
    analyze,
    load_model,
    read_image,
)
from tools.horsebreed_prepare import audit


def compare_image(path, shape, probabilities, horses):
    """Count one prediction per image. The breed label never selects the crop."""
    expected = path.parent.name
    whole_index = int(np.argmax(probabilities))
    whole_breed = BREEDS[whole_index]
    # max() retains the first detection on a tie.
    selected = max(horses, key=lambda horse: horse["detection_score"], default=None)
    crop = selected["top3"][0] if selected is not None else None
    crop_breed = crop["breed"] if crop is not None else None
    whole_correct = whole_breed == expected
    pipeline_correct = crop_breed == expected
    return {
        "image": path.name,
        "expected": expected,
        "width": shape[1],
        "height": shape[0],
        "n_detections": len(horses),
        "ambiguous": len(horses) > 1,
        "missed": selected is None,
        "box_xyxy": selected["box_xyxy"] if selected else None,
        "detection_score": selected["detection_score"] if selected else None,
        "whole_breed": whole_breed,
        "whole_score": float(probabilities[whole_index]),
        "crop_breed": crop_breed,
        "crop_score": crop["score"] if crop else None,
        "whole_correct": whole_correct,
        "pipeline_correct": pipeline_correct,
        "changed": crop is not None and whole_breed != crop_breed,
        "corrected": not whole_correct and pipeline_correct,
        "regressed": whole_correct and not pipeline_correct,
    }


def summarize(rows):
    """Both top-1 rates use the same denominator, including unserved images."""
    if not rows:
        raise ValueError("Expected at least one labeled image")
    flags = (
        "missed",
        "ambiguous",
        "whole_correct",
        "pipeline_correct",
        "changed",
        "corrected",
        "regressed",
    )
    n = len(rows)
    counts = {flag: sum(row[flag] for row in rows) for flag in flags}
    served = n - counts["missed"]
    return {
        "n": n,
        "served": served,
        **counts,
        "coverage": served / n,
        "whole_top1": counts["whole_correct"] / n,
        "pipeline_top1": counts["pipeline_correct"] / n,
    }


def run(args):
    inventory = audit(args.source, args.data)
    if inventory["group_overlaps"]:
        raise ValueError(
            "Reviewed groups overlap. Prepare and train on a grouped split."
        )
    model = load_model(args.weights, args.device)
    if getattr(model, "split_sha256", None) != inventory["split_sha256"]:
        raise ValueError("Missing or different checkpoint split fingerprint")
    classifier = BreedClassifier(model, args.device, args.batch_size)
    detector = load_model(args.detector, args.device)
    config = {
        "size": args.size,
        "confidence": args.confidence,
        "iou": args.iou,
        "abstain": 0.0,
    }
    paths = sorted((args.data / args.split).glob("*/*.png"))
    rows = []
    for start in range(0, len(paths), args.batch_size):
        batch = paths[start : start + args.batch_size]
        images = [read_image(path) for path in batch]
        whole = classifier.predict(images)
        for path, image, scores in zip(batch, images, whole, strict=True):
            horses = analyze(image, detector, classifier, **config)
            rows.append(compare_image(path, image.shape, scores, horses))

    return {
        "split": args.split,
        "split_sha256": inventory["split_sha256"],
        "weights_sha256": hashlib.sha256(args.weights.read_bytes()).hexdigest(),
        "detector_sha256": hashlib.sha256(args.detector.read_bytes()).hexdigest(),
        "detector": args.detector.name,
        "device": args.device,
        "torch_version": str(torch.__version__),
        "opencv_version": cv2.__version__,
        "config": {**config, "batch_size": args.batch_size},
        "selection": "highest_detection_score",
        "label_scope": "image",
        "classes": list(BREEDS),
        "summary": summarize(rows),
        "rows": rows,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--detector", default=DETECTOR, type=Path)
    parser.add_argument("--source", default=ROOT / "data/raw_images", type=Path)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--size", type=int, default=640)
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    args = parser.parse_args(argv)
    if args.output.suffix.lower() != ".json":
        parser.error("Choose a JSON output file")
    if any(
        p.resolve() in args.output.resolve().parents for p in (args.data, args.source)
    ):
        parser.error("Keep the report outside the audited data trees")
    try:
        report = run(args)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
