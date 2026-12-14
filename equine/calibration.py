"""Temperature scaling and selective classification for multiclass logits."""

import math

import numpy as np

MIN_TEMPERATURE = 0.05
MAX_TEMPERATURE = 20.0
TARGET_COVERAGE = 0.8
ECE_BINS = 10


def _logits(values):
    z = np.asarray(values, dtype=np.float64)
    if z.ndim != 2 or z.shape[1] < 2 or not np.isfinite(z).all():
        raise ValueError("Expected finite logits with shape (samples, classes)")
    return z


def _labeled(values, labels):
    z, y = _logits(values), np.asarray(labels)
    if not len(z) or y.shape != (len(z),) or y.dtype.kind not in "iu":
        raise ValueError("Expected one integer label per row and at least one sample")
    if (y < 0).any() or (y >= z.shape[1]).any():
        raise ValueError("Label outside the class range")
    return z, y


def probabilities(logits, temperature=1.0):
    """Apply one positive scalar temperature to every row, preserving class order."""
    z = _logits(logits)
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be finite and positive")
    weights = np.exp((z - z.max(axis=1, keepdims=True)) / temperature)
    return weights / weights.sum(axis=1, keepdims=True)


def fit_temperature(logits, labels):
    """Minimize validation NLL by bisecting its derivative in inverse temperature."""
    z, y = _labeled(logits, labels)
    z = z - z.max(axis=1, keepdims=True)
    if not z.any():
        return 1.0
    truth = z[np.arange(len(y)), y]

    def slope(beta):
        weights = np.exp(beta * z)
        expected = (z * weights).sum(axis=1) / weights.sum(axis=1)
        return (expected - truth).mean()

    # The second derivative is the average within-row variance of the logits.
    lo, hi = 1 / MAX_TEMPERATURE, 1 / MIN_TEMPERATURE
    if slope(lo) >= 0:
        return MAX_TEMPERATURE
    if slope(hi) <= 0:
        return MIN_TEMPERATURE
    for _ in range(60):
        mid = (lo + hi) / 2
        if slope(mid) < 0:
            lo = mid
        else:
            hi = mid
    return 2 / (lo + hi)


def coverage_threshold(confidences, target=TARGET_COVERAGE):
    """Highest inclusive cutoff retaining at least the target validation fraction."""
    x = np.asarray(confidences, dtype=np.float64)
    if (
        x.ndim != 1
        or not len(x)
        or not np.isfinite(x).all()
        or (x < 0).any()
        or (x > 1).any()
    ):
        raise ValueError("Expected a nonempty vector of confidences in [0, 1]")
    if not 0 < target <= 1:
        raise ValueError("Coverage target must be in (0, 1]")
    return float(np.sort(x)[-math.ceil(target * len(x))])


def _metrics(z, y, scores, temperature):
    """Use log-sum-exp for finite NLL even when a true-class score underflows."""
    shifted = (z - z.max(axis=1, keepdims=True)) / temperature
    nll = np.log(np.exp(shifted).sum(axis=1)) - shifted[np.arange(len(y)), y]
    residual = scores.copy()
    residual[np.arange(len(y)), y] -= 1
    confidence = scores.max(axis=1)
    hits = scores.argmax(axis=1) == y
    indices = np.minimum((confidence * ECE_BINS).astype(int), ECE_BINS - 1)
    gaps = np.bincount(indices, weights=confidence - hits, minlength=ECE_BINS)
    return {
        "nll": float(nll.mean()),
        "brier": float(np.square(residual).sum(axis=1).mean()),
        "ece": float(np.abs(gaps).sum() / len(y)),
        "mean_confidence": float(confidence.mean()),
    }


def _selection(accepted, correct):
    n, kept = len(accepted), int(accepted.sum())
    errors = int((accepted & ~correct).sum())
    return {
        "n": n,
        "accepted": kept,
        "deferred": n - kept,
        "errors": errors,
        "coverage": kept / n,
        "risk": errors / kept if kept else None,
    }


def evaluate(logits, labels, classes, temperature, threshold):
    """Measure a frozen policy, including per-breed coverage by ground-truth label."""
    z, y = _labeled(logits, labels)
    if len(classes) != z.shape[1] or len(set(classes)) != len(classes):
        raise ValueError("Expected a unique class name for each column")
    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be in [0, 1]")
    raw = probabilities(z)
    scores = probabilities(z, temperature)
    correct = z.argmax(axis=1) == y
    accepted = scores.max(axis=1) >= threshold
    return {
        "n": len(y),
        "correct": int(correct.sum()),
        "accuracy": float(correct.mean()),
        "raw": _metrics(z, y, raw, 1.0),
        "calibrated": _metrics(z, y, scores, temperature),
        "selective": _selection(accepted, correct),
        "by_class": {
            name: _selection(accepted[y == k], correct[y == k])
            for k, name in enumerate(classes)
            if (y == k).any()
        },
    }
