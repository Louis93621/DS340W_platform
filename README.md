# Equine Atlas · Horse breed recognition

Inspect a photograph one horse at a time. YOLOv9 finds horse regions, a seven-class YOLOv5 classifier ranks each crop, and a local reviewer shows the detection score and three most likely breeds. The default [ten-epoch model](weights/horse-breeds-v2.pt) is included.

![Breed inspector in sample mode: a plate of five numbered horses with figure 1 framed, Orlov-Trotter at 50.1% accepted against the 50% crop review cutoff, and figure 5 marked for review](docs/inspector.png)

[Model study](#what-the-evaluation-measures) · [Training](docs/finetuning.md) · [CPU deployment](docs/runtime.md) · [Photo API](docs/service.md) · [ONNX verification](docs/onnx.md) · [Latency](docs/latency.md)

## Try the inspector

For a quick tour, download **equine-atlas** from a successful [workflow run](https://github.com/Louis93621/equine-atlas/actions/workflows/breeds.yml), extract it and open `index.html`. The offline study includes three examples and 72 held-out photos. It contains no model. To run on your own photos, extract **equine-atlas-runtime** instead and run `docker compose up -d --build --wait` in that folder. See the [bundle instructions](docs/runtime.md).

From a checkout, you can build the offline study with Python 3.12 and no dependencies.

```bash
python scripts/build_studio.py
python -m http.server 8080 --bind 127.0.0.1 --directory artifacts/studio
```

Visit [the offline study](http://127.0.0.1:8080/). Choose a horse from the thumbnails, toggle the boxes, adjust the cutoff and export the results as JSON. A withheld breed becomes `null`. **Model study** lets you switch training runs, filter on a confusion matrix cell, inspect errors and explore coverage at different review cutoffs.

## Analyze a local photo

For the full source workflow, use Python 3.12 on Linux x86-64 from the repository root. This setup installs CPU builds of PyTorch and torchvision.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-studio.txt
python serve_breeds.py
```

Open [Equine Atlas](http://127.0.0.1:8020/). Drop a still image on the photo area or use **Open photo**. Uploads stay on this computer and are processed in memory. A new request is rejected while the worker is busy. Check [health and model fingerprints](http://127.0.0.1:8020/api/health) or [aggregate metrics](http://127.0.0.1:8020/metrics). Keep the service private. It has no authentication.

The example photos use recorded predictions from the bundled ten-epoch model. Uploads use the loaded model. **Model and image details** gives the exact source hashes. The two-stage pipeline accepts only seven known breed labels. Scores cannot determine ancestry or establish whether a breed is outside this set.

### Batch CLI and ONNX

```bash
python detect_and_classify.py --source data/images --output runs/breeds --abstain 0.50
python export_breeds.py --output artifacts/onnx
python serve_breeds.py --release artifacts/onnx
```

The CLI accepts a file or directory. It loads the models once, batches crops in memory and writes an annotated JPEG and JSON for each photo. Empty detections return an empty list. Boxes are original pixel coordinates `[left, top, right, bottom]` with exclusive right and bottom edges. The detector uses COCO class 17 and a longest edge of 640 pixels. The smaller detector can be selected with `--detector yolov9-s-converted.pt`.

The exporter verifies source hashes, checks both graphs and compares detections and breed scores on all three example photos. Using the bundled weights, both engines returned identical box coordinates and top-three rankings for 13 detections. The maximum absolute score difference was 8.05 × 10⁻⁷. A failed check prevents publication. Load only trusted checkpoints and releases.

## What the evaluation measures

| Training run | Validation top 1 | Test top 1 | Test top 3 | Macro F1 | Top crop matches |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Five epochs](docs/grouped-test.json) | 111/132 | 58/72 (80.6%) | 71/72 | 0.805 | [57/72](docs/grouped-crops.json) |
| [Ten epochs](docs/augmented-test.json) | 119/132 | **66/72 (91.7%)** | 72/72 | 0.902 | [66/72](docs/augmented-crops.json) |

The first three accuracy columns and macro F1 use whole labeled images with the classifier's standard center crop. The last column checks the breed of the **highest detector score** region against the single image label. Three photos had multiple candidates. There are no annotated boxes or per-horse labels, so this comparison cannot establish detector precision or recall.

![Model study in the dark theme: four headline results, the ten-epoch confusion matrix, the whole-image review cutoff at 82.9% and the six incorrect test photos with their scores](docs/study.png)

- The ten-epoch run corrected nine of the baseline's errors and introduced one. It still missed two of five Vladimir-Heavy-Draft photos. A single test image moves overall accuracy by 1.39 percentage points.
- With the new checkpoint, six predictions changed after detection. Three became correct and three became incorrect. Inspect [the paired examples](docs/crop-audit.md).
- A [validation-fitted temperature and cutoff](docs/calibration.md) on whole images accepted 57 of 72 test photos with three mistakes. The remaining 15 included three more mistakes. The inspector uses a separate cutoff for raw breed scores on detected crops.
- Both runs reuse the same small grouped test set. The recipe changed augmentation, optimizer, learning rate and training duration together. The study cannot isolate their individual effects or estimate performance on a new collection.

## Reproduce the evaluation

The original training procedure used the test directory for checkpoint selection. Six of ten reviewed image groups crossed historical partitions. The [split tool](docs/dataset.md) changes 11 of 670 assignments, keeps reviewed variants together and preserves 466 training, 132 validation and 72 test images. The source lacks reliable horse and session identifiers. Other overlap can remain.

```bash
python tools/horsebreed_prepare.py prepare --output artifacts/horse-clean --seed 42
python tools/horsebreed_prepare.py audit --dataset artifacts/horse-clean --strict
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python evaluate_breeds.py --data artifacts/horse-clean --weights weights/horse-breeds-v2.pt \
  --split test --output artifacts/ten-epoch-test.json
python calibrate_breeds.py --data artifacts/horse-clean --weights weights/horse-breeds-v2.pt \
  --include-test --output artifacts/ten-epoch-calibration.json
python audit_crops.py --data artifacts/horse-clean --weights weights/horse-breeds-v2.pt \
  --split test --output artifacts/ten-epoch-crops.json
```

For new experiments, omit the explicit test switches until the model and decision rule are fixed. The evaluator checks the full split fingerprint. Its default partition is validation. The historical course checkpoint remains available at `runs/train-cls/exp/weights/best.pt` for reproduction only. Start training from the included ImageNet initializer because some former training images now belong to test.

Follow the [ten-epoch recipe and selection rule](docs/finetuning.md) to retrain the default model. A manual workflow run also retrains it and saves the resulting checkpoint, validation metrics and training history. To reconstruct the five-epoch reference in the same environment without optional Albumentations, use the following command.

```bash
python classify/train.py --model yolov5s-cls.pt --data artifacts/horse-clean --breed-source data/raw_images \
  --epochs 5 --img 224 --batch-size 16 --device cpu --workers 0 --seed 0 \
  --project artifacts --name grouped
```

Use fresh output directories. Training metadata can change the byte hash of a new checkpoint. The distributed ten-epoch checkpoint has SHA-256 `92d1c5b36ab19818ad9a1ac6171c9c0890fdb3c0340b7a1b30237bac4586c05c`. Its original training options include relative paths from that run. The commands above use a fresh checkout layout.

## Regression checks

```bash
python -m pytest -q tests
python benchmark_pipeline.py --release artifacts/onnx --threads 2 --runs 12
```

On a shared two-thread CPU run with the ten-epoch model, ONNX Runtime reduced median processing time by **33.9% to 36.3%** across three photos. For the five-horse photo the median fell from 1,099.81 to 727.05 ms. Each photo had 12 timed pairs.

To refresh the two screenshots in this README, serve a built study on loopback and run `node scripts/capture_studio.cjs` with `playwright-core@1.56.1` installed and `CHROME_PATH` set; the comment at the top of the script lists the commands.

The [workflow](.github/workflows/breeds.yml) audits the dataset, checks validation predictions, exports both models, starts a non-root CPU container and exercises the browser UI against a real upload. The [timing protocol](docs/latency.md) includes detection and classification. It excludes model loading, image decoding, HTTP and rendering.

## Historical crop benchmark

```bash
python benchmark_crops.py --threads 2 --runs 100
python -m pip install pytest
python -m pytest -q tests
```

The benchmark uses the seven crops detected in the composite example and the historical classifier. After three warm-up pairs it alternates execution order and checks numerical agreement on every pair. Time includes preprocessing and classification of all seven crops. File I/O and detection are excluded.

| CPU mode | Median | P95 |
| --- | ---: | ---: |
| Sequential | 116.21 ms | 157.34 ms |
| One batch | 99.59 ms | 171.55 ms |

On the shared CPU the batch reduced median latency by 14.3% while P95 increased by 9.0%. A shorter 30-pair run showed the same direction. Choose a batch size using measurements on the target machine. The reported values describe one environment.

## Project structure

- [Integrated inference](detect_and_classify.py) uses [the existing YOLO modules](models/) and the same classifier transform as validation.
- [Training](classify/train.py) and [evaluation](evaluate_breeds.py) use separate partitions.
- [Dataset utilities](tools/horsebreed_prepare.py) check image bytes, label folders, duplicate pixels, coverage and reviewed groups.
- `data/raw_images/`, `horsebreed/` and the checked-in weights preserve the course dataset and original experiments. The source project identifies the images as a Kaggle horse breed dataset. Verify image and model permissions before redistribution or commercial use.

Built on [YOLOv9](https://github.com/WongKinYiu/yolov9) and [YOLOv5](https://github.com/ultralytics/yolov5). See [LICENSE.md](LICENSE.md).
