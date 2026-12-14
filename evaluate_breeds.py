"""Evaluate uncropped, labeled breed images independently of the detector."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from detect_and_classify import BREEDS, ROOT, BreedClassifier, load_model, read_image
from tools.horsebreed_prepare import audit


def metrics(targets, probabilities):
    """Rows are true classes. Keep zero-hit classes in macro F1."""
    y = np.asarray(targets)
    scores = np.asarray(probabilities)
    if len(y) == 0 or scores.shape != (len(y), len(BREEDS)):
        raise ValueError("Expected one score per breed for each labeled image")
    ranked = np.argsort(-scores, axis=1, kind="stable")
    cm = np.zeros((len(BREEDS), len(BREEDS)), dtype=int)
    np.add.at(cm, (y, ranked[:, 0]), 1)
    per_class = {}
    for k, name in enumerate(BREEDS):
        tp = int(cm[k, k])
        total = int(cm[k].sum())
        predicted = int(cm[:, k].sum())
        per_class[name] = {
            "support": total,
            "correct": tp,
            "precision": tp / max(1, predicted),
            "recall": tp / max(1, total),
            "f1": 2 * tp / max(1, predicted + total),
        }
    return {
        "n": len(y),
        "correct": int(cm.trace()),
        "top1": float(cm.trace() / len(y)),
        "top3": float((ranked[:, :3] == y[:, None]).any(axis=1).mean()),
        "macro_f1": float(np.mean([row["f1"] for row in per_class.values()])),
        "classes": list(BREEDS),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--weights", required=True, type=Path)
    p.add_argument("--split", choices=("val", "test"), default="val")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--source", type=Path, default=ROOT / "data/raw_images")
    args = p.parse_args()
    inventory = audit(args.source, args.data)
    if inventory["group_overlaps"]:
        p.error(
            "Reviewed groups overlap. Prepare a new split and train from ImageNet weights."
        )
    model = load_model(args.weights, args.device)
    if model.split_sha256 != inventory["split_sha256"]:
        p.error(
            "The checkpoint has a different or missing split fingerprint. Retrain with --breed-source."
        )
    classifier = BreedClassifier(model, args.device, args.batch_size)
    paths = sorted((args.data / args.split).glob("*/*.png"))
    targets = [BREEDS.index(path.parent.name) for path in paths]
    chunks = []
    for i in range(0, len(paths), args.batch_size):
        images = [read_image(path) for path in paths[i : i + args.batch_size]]
        chunks.append(classifier.predict(images))
    scores = np.concatenate(chunks)
    report = metrics(targets, scores)
    report.update(
        split=args.split,
        split_sha256=inventory["split_sha256"],
        weights_sha256=hashlib.sha256(args.weights.read_bytes()).hexdigest(),
        torch_version=str(torch.__version__),
        device=args.device,
    )
    report["errors"] = [
        {
            "image": path.name,
            "expected": path.parent.name,
            "predicted": BREEDS[row.argmax()],
            "score": float(row.max()),
        }
        for path, row, y in zip(paths, scores, targets, strict=True)
        if row.argmax() != y
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(
        f"{args.split} top-1 {report['correct']}/{report['n']}, macro F1 {report['macro_f1']:.4f}"
    )


if __name__ == "__main__":
    main()
