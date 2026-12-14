"""Refresh the three static sample predictions with the bundled checkpoints."""

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from detect_and_classify import read_image
from equine.torch_engine import TorchEngine


def snapshot():
    engine = TorchEngine()
    samples = []
    for name in ("horses.jpg", "test_horse1.png", "combined_7_horses.png"):
        source = ROOT / "data/images" / name
        image = read_image(source)
        samples.append(
            {
                "source": name,
                "width": image.shape[1],
                "height": image.shape[0],
                "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "confidence": 0.25,
                "iou": 0.45,
                "abstain": 0.0,
                "horses": engine.analyze(image),
            }
        )
    return {"model": engine.metadata, "samples": samples}


if __name__ == "__main__":
    path = ROOT / "docs/samples.json"
    path.write_text(
        json.dumps(snapshot(), indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
