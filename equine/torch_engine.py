"""Reusable PyTorch adapter for the CLI-compatible local photo service."""

import hashlib
from pathlib import Path

import torch

from detect_and_classify import (
    CLASSIFIER,
    DETECTOR,
    BreedClassifier,
    analyze,
    load_model,
)


class TorchEngine:
    def __init__(self, detector=DETECTOR, classifier=CLASSIFIER, threads=2):
        if threads < 1:
            raise ValueError("threads must be positive")
        torch.set_num_threads(threads)
        detector, classifier = Path(detector), Path(classifier)
        self.detector = load_model(detector, "cpu")
        model = load_model(classifier, "cpu")
        self.classifier = BreedClassifier(model, "cpu")
        self.metadata = {
            "detector": detector.name,
            "classifier": classifier.name,
            "detector_sha256": hashlib.sha256(detector.read_bytes()).hexdigest(),
            "classifier_sha256": hashlib.sha256(classifier.read_bytes()).hexdigest(),
            "split_sha256": getattr(model, "split_sha256", None),
            "size": 640,
            "runtime": "pytorch",
        }

    def analyze(self, image, **options):
        return analyze(image, self.detector, self.classifier, **options)
