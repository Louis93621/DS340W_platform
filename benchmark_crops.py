"""Compare sequential and batched crop inference on the same CPU tensors."""

import argparse
import json
import time

import numpy as np
import torch

from detect_and_classify import (
    LEGACY_CLASSIFIER,
    DETECTOR,
    ROOT,
    BreedClassifier,
    analyze,
    load_model,
    read_image,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if min(args.threads, args.runs) < 1:
        parser.error("runs and threads must be positive")
    torch.set_num_threads(args.threads)
    image = read_image(ROOT / "data/images/combined_7_horses.png")
    model = load_model(LEGACY_CLASSIFIER, "cpu")
    batch = BreedClassifier(model, "cpu")
    horses = analyze(image, load_model(DETECTOR, "cpu"), batch)
    if not horses:
        raise RuntimeError("Cannot benchmark an empty set of crops")
    crops = []
    for horse in horses:
        x1, y1, x2, y2 = horse["box_xyxy"]
        crops.append(image[y1:y2, x1:x2])
    engines = {"sequential": BreedClassifier(model, "cpu", 1), "batched": batch}
    times = {name: [] for name in engines}
    scores = {}
    for i in range(args.runs + 3):
        order = list(engines) if i % 2 == 0 else list(reversed(engines))
        for name in order:
            start = time.perf_counter_ns()
            scores[name] = engines[name].predict(crops)
            elapsed = (time.perf_counter_ns() - start) / 1e6
            if i >= 3:
                times[name].append(elapsed)
        np.testing.assert_allclose(scores["sequential"], scores["batched"], atol=1e-5)
    report = {
        "runs": args.runs,
        "threads": args.threads,
        "crops": len(crops),
        "torch": str(torch.__version__),
    }
    for name, values in times.items():
        report[name] = {
            "p50_ms": round(float(np.median(values)), 2),
            "p95_ms": round(float(np.percentile(values, 95)), 2),
        }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
