# Two-stage inference on CPU

The release contains a YOLOv9 detector and a seven-class crop classifier. After export, the Python engine needs only NumPy, OpenCV and ONNX Runtime. Both graphs run with the CPU execution provider.

## Build a release

Use Python 3.12 from the repository root, a fresh output directory and trusted local checkpoints. The default is the bundled ten-epoch classifier. See [the training procedure](finetuning.md) to build another checkpoint.

```bash
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-studio.txt
python export_breeds.py --output artifacts/onnx
python -m pytest -q tests/test_onnx_breeds.py
```

For the smaller detector and a newly trained classifier, use a separate destination.

```bash
python export_breeds.py --output artifacts/onnx-small-grouped \
  --detector yolov9-s-converted.pt --classifier artifacts/grouped/weights/best.pt
```

The exporter checks the bundled checkpoints against pinned SHA-256 values before loading them. Supply `--classifier-sha256` or `--detector-sha256` with a digest obtained independently to pin a custom checkpoint. The classifier's split fingerprint is copied when available. A null fingerprint indicates missing provenance, including the historical model.

## Run without PyTorch

Use a clean environment for the following example. For deployment, copy the release directory and the two files `equine/__init__.py` and `equine/onnx_engine.py`. The example reads one local test photo.

```bash
python -m pip install numpy==1.26.4 opencv-python-headless==4.11.0.86 onnxruntime==1.23.2
python - <<'PY'
from pathlib import Path
import cv2
from equine.onnx_engine import OnnxEngine

engine = OnnxEngine(Path("artifacts/onnx"), threads=2)
image = cv2.imread("data/images/test_horse1.png")
print(engine.analyze(image, confidence=0.25, iou=0.45, abstain=0.5))
PY
```

Reuse the engine across images. Input is a BGR uint8 array. Detection scales the longer edge to 640 and pads to the next stride of 32. A candidate must exceed the confidence cutoff and have COCO horse as its highest scoring class. Non-maximum suppression runs before reversing padding and clipping to the source image. Output boxes use integer pixels with exclusive right and bottom edges.

Each crop is centered on its largest inscribed square, resized to 224 pixels, converted to RGB and normalized with ImageNet statistics. The classifier processes up to 16 crops per batch. Results include the detection score, the top three breed softmax scores and a breed label. Below the abstention threshold the label is null. A high score does not establish breed identity or exclude a breed outside the seven classes.

## Verification and limits

The exporter stages both opset 17 graphs beside the destination and checks each graph with the ONNX checker. It then loads the staged release with the CPU engine and compares it against the original models on all three sample images. Publication requires matching box coordinates, detection counts and order, identical top-three breed rankings and absolute score differences at most 0.0001. A failed check discards the staged files. Use a new destination for each release.

PyTorch can emit tracing warnings for the fixed inference flags and the three detector strides. Input height and width remain dynamic. The verification run exercises three distinct image shapes.

The reference CPU run used PyTorch 2.6.0, ONNX 1.17.0 and ONNX Runtime 1.23.2 with the default detector and grouped ten-epoch classifier.

| Input | Detections | Largest detector score difference | Largest top-three score difference |
| --- | ---: | ---: | ---: |
| combined_7_horses.png | 7 | 3.58e-7 | 3.87e-7 |
| horses.jpg | 5 | 8.05e-7 | 4.47e-7 |
| test_horse1.png | 1 | 0 | 5.96e-8 |

These checks test export fidelity on three inputs. They do not estimate breed accuracy or detection recall. Other inputs near a score, overlap or rounding boundary can yield different decisions.

- `parity.json` records the library versions and per-image differences for that release.
- `manifest.json` records source filenames, source and graph hashes, breed order and split fingerprint. At startup the engine checks the label order and SHA-256 of the exact bytes used to create both sessions.
- Hash verification detects accidental damage or mixed artifacts. Someone who can replace both graphs and the manifest can change the hashes. Obtain the entire release from a trusted source.
