"""Fit a classifier confidence policy on validation images. Test scoring is opt-in."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from detect_and_classify import ROOT, BreedClassifier, load_model, read_image
from equine import BREEDS
from equine.calibration import (
    ECE_BINS,
    TARGET_COVERAGE,
    coverage_threshold,
    evaluate,
    fit_temperature,
    probabilities,
)
from tools.horsebreed_prepare import audit


def _infer(classifier, folder):
    paths = sorted(folder.glob("*/*.png"))
    if not paths:
        raise ValueError(f"No labeled images in {folder}")
    labels = np.array([BREEDS.index(p.parent.name) for p in paths])
    size = classifier.batch_size
    chunks = [
        classifier.logits([read_image(p) for p in paths[i : i + size]])
        for i in range(0, len(paths), size)
    ]
    return paths, np.concatenate(chunks), labels


def _predictions(paths, logits, labels, temperature, threshold):
    raw, scores = probabilities(logits), probabilities(logits, temperature)
    rows = []
    for path, unscaled, scaled, label in zip(paths, raw, scores, labels, strict=True):
        prediction = int(scaled.argmax())
        confidence = float(scaled[prediction])
        rows.append(
            {
                "image": path.name,
                "expected": BREEDS[label],
                "predicted": BREEDS[prediction],
                "correct": bool(label == prediction),
                "accepted": confidence >= threshold,
                "confidence": confidence,
                "scores": scaled.tolist(),
                "raw_scores": unscaled.tolist(),
            }
        )
    return rows


def build_report(data, classifier, *, include_test=False):
    _, logits, labels = _infer(classifier, data / "val")
    temperature = fit_temperature(logits, labels)
    threshold = coverage_threshold(probabilities(logits, temperature).max(axis=1))
    report = {
        "schema_version": 1,
        "scope": "labeled_breed_images",
        "classes": list(BREEDS),
        "fit_split": "val",
        "temperature": temperature,
        "threshold": threshold,
        "target_coverage": TARGET_COVERAGE,
        "ece_bins": ECE_BINS,
        "validation": evaluate(logits, labels, BREEDS, temperature, threshold),
    }
    if include_test:
        # The policy is fixed before loading any test image for inference.
        paths, test_logits, truth = _infer(classifier, data / "test")
        report["test"] = evaluate(test_logits, truth, BREEDS, temperature, threshold)
        report["test"]["predictions"] = _predictions(
            paths, test_logits, truth, temperature, threshold
        )
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, required=True, help="Grouped ImageFolder root"
    )
    parser.add_argument("--source", type=Path, default=ROOT / "data/raw_images")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--include-test", action="store_true", help="Score test after freezing the rule"
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args(argv)
    if args.output.suffix != ".json" or args.threads < 1 or args.batch_size < 1:
        parser.error("Use a .json output path and positive threads and batch size")
    torch.set_num_threads(args.threads)
    inventory = audit(args.source, args.data)
    if inventory["group_overlaps"]:
        parser.error("Reviewed groups overlap. Use a grouped split.")
    digest = hashlib.sha256(args.weights.read_bytes()).hexdigest()
    model = load_model(args.weights, "cpu")
    if getattr(model, "split_sha256", None) != inventory["split_sha256"]:
        parser.error(
            "The checkpoint and audited split must have matching fingerprints."
        )
    report = build_report(
        args.data,
        BreedClassifier(model, "cpu", args.batch_size),
        include_test=args.include_test,
    )
    report.update(
        split_sha256=inventory["split_sha256"],
        weights_sha256=digest,
        torch_version=str(torch.__version__),
        numpy_version=np.__version__,
        device="cpu",
        threads=args.threads,
        batch_size=args.batch_size,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(
        f"Validation temperature {report['temperature']:.6f}, inclusive cutoff {report['threshold']:.6f}"
    )
    for split in ("validation", "test"):
        if split in report:
            row = report[split]["selective"]
            print(
                f"{split} accepted {row['accepted']}/{row['n']}, errors among accepted {row['errors']}"
            )


if __name__ == "__main__":
    main()
