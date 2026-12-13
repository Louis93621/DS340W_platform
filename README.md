# Horse breed recognition · YOLOv9 and YOLOv5-cls

This project detects horses in a photo, maps each bounding box back to the original pixels and classifies each crop into one of seven breeds. A single command returns annotated images and structured predictions. The evaluation below measures the **classifier on labeled images**. Measuring end-to-end detection and breed accuracy would also require labeled boxes.

| Grouped split | Correct | Top-1 | Top-3 | Macro F1 |
| --- | ---: | ---: | ---: | ---: |
| 72 test images | 58 | 80.6% | 98.6% | 0.805 |

[Split audit](docs/dataset.md) · [Confusion matrix, class metrics and all 14 errors](docs/grouped-test.json) · [Training history](docs/grouped-training.csv)

## Run the two-stage demo

Use Python 3.12 from the repository root. These commands install a CPU environment on Linux. On a GPU host, choose matching PyTorch and torchvision wheels first and pass `--device cuda:0` to inference.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-breeds.txt
python detect_and_classify.py --source data/images --output runs/breeds --abstain 0.50
```

The demo uses the existing YOLOv9-C detector and **historical** seven-class classifier. It needs no additional model downloads. Use the retraining instructions below to obtain a grouped checkpoint. Only load trusted checkpoints. The PyTorch loader explicitly allows the module types needed by the bundled models.

- Pass one image or a directory. Models load once. The pipeline filters COCO class 17, clips coordinates, removes empty boxes and classifies crops in bounded batches. No crop files are needed.
- Each input produces `<filename>.annotated.jpg` and `<filename>.json`. A box uses pixel coordinates `[left, top, right, bottom]` with exclusive right and bottom edges. Empty detections produce an empty list.
- Detection scores are separate from the three highest breed softmax scores. The optional abstention threshold sets `breed` to null when the top score is low. It does not calibrate confidence or identify unknown breeds.
- The default detector size is 640. The composite example yields seven detections and the single-horse example yields one in the tested environment. The small detector can be selected with `--detector yolov9-s-converted.pt`.

## Reproduce the evaluation

The original trainer picked checkpoints on `test/` whenever it existed. Its log records `test/loss` at every epoch. Six of ten manually reviewed image groups also crossed historical split boundaries. This makes the original scores unsuitable as independent test estimates.

The new split keeps reviewed variants together, changing 11 of 670 assignments. It contains 466 training, 132 validation and 72 test images. Two old training images now belong to test, so start from the supplied ImageNet classifier. Never initialize this experiment from a previous horse classifier.

```bash
python tools/horsebreed_prepare.py audit
python tools/horsebreed_prepare.py prepare --output artifacts/horse-clean --seed 42
python tools/horsebreed_prepare.py audit --dataset artifacts/horse-clean --strict
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python classify/train.py \\
  --model yolov5s-cls.pt --data artifacts/horse-clean --breed-source data/raw_images \\
  --epochs 5 --img 224 --batch-size 16 --device cpu --workers 0 --seed 0 \\
  --project artifacts --name grouped
python evaluate_breeds.py --data artifacts/horse-clean \\
  --weights artifacts/grouped/weights/best.pt --split test --output artifacts/test.json
python detect_and_classify.py --classifier artifacts/grouped/weights/best.pt \\
  --source data/images --output runs/grouped
```

Use a fresh output path for each dataset and run. These commands assume the first run. A manual run of [the workflow](.github/workflows/breeds.yml) also builds the classifier and makes the checkpoint and reports available as a workflow artifact.

Training uses the validation split exclusively for model selection. Ties favor the latest epoch. The evaluator defaults to validation, requires an explicit test request and checks the split fingerprint stored during training. It cannot verify the pretraining history of arbitrary weights.

The reference run used two CPU threads, PyTorch 2.6, Adam, 224-pixel center crops and the focused dependencies above without optional Albumentations. Epochs four and five both reached 84.09% validation top-1. Two separate fits produced the same test confusion matrix and errors. Checkpoint file hashes can differ because the files also contain run metadata.

### Where the classifier struggles

| Breed | Correct | Test images | Recall |
| --- | ---: | ---: | ---: |
| Akhal-Teke | 10 | 13 | 76.9% |
| Appaloosa | 11 | 11 | 100% |
| Arabian | 11 | 13 | 84.6% |
| Friesian | 12 | 12 | 100% |
| Orlov-Trotter | 7 | 12 | 58.3% |
| Percheron | 3 | 6 | 50.0% |
| Vladimir-Heavy-Draft | 4 | 5 | 80.0% |

All three missed Percherons were classified as Orlov-Trotters. Collecting additional independently labeled examples of these two breeds would help test whether the pattern holds. A single decision changes overall accuracy by 1.39 percentage points. The source has no reliable horse or session IDs, so undiscovered overlap remains possible. See [the reviewed groups and prefix mapping](docs/dataset.md).

## Measure crop inference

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
