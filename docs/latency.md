# Two-stage CPU latency

[Current timings and model hashes](augmented-latency.json) · [Benchmark code](../benchmark_pipeline.py) · [Model export](onnx.md)

The timer starts with one decoded BGR photo in memory. It covers resizing and padding, YOLOv9-C detection, overlap suppression, crop extraction, batched classification and construction of the ranked breed results. Model loading, image decoding, HTTP handling, rendering and file writes are outside the timer.

## Ten-epoch classifier on a shared Linux CPU

The [current measurements](augmented-latency.json) use the default YOLOv9-C detector and the bundled ten-epoch model. Across these three photos, median latency fell by **33.9% to 36.3%** with ONNX Runtime. Both engines agreed on box coordinates and the top three breed rankings in all measured pairs. The figures describe a shared AMD EPYC 9V74 with a four-CPU quota. Each engine uses two threads.

| Photo | Horses | PyTorch P50 / P95 (ms) | ONNX Runtime P50 / P95 (ms) |
| --- | ---: | ---: | ---: |
| test_horse1.png | 1 | 1566.78 / 1658.12 | 997.82 / 1127.24 |
| horses.jpg | 5 | 1099.81 / 1265.34 | 727.05 / 844.23 |
| combined_7_horses.png | 7 | 361.83 / 412.26 | 236.71 / 322.07 |

Run from the repository root in the [export environment](onnx.md). Use an unused release directory and avoid other CPU-heavy workloads.

```bash
python export_breeds.py --output artifacts/onnx
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 \
  python benchmark_pipeline.py --release artifacts/onnx --threads 2 --runs 12 \
  --output artifacts/augmented-latency.json
```

## Historical classifier

A separate [run with the course checkpoint](pipeline-benchmark.json) used the same protocol. Machine load can differ across runs, so compare engines within a run.

Median latency with ONNX Runtime was 17.9% to 25.1% lower across these three inputs. The largest absolute score difference was 8.05e-7. All detected boxes and ordered top-three breeds matched on every pass.

| Photo | Horses | Detector input (width × height) | PyTorch P50 / P95 (ms) | ONNX Runtime P50 / P95 (ms) |
| --- | ---: | ---: | ---: | ---: |
| test_horse1.png | 1 | 640 × 640 | 1493.81 / 1791.75 | 1127.15 / 1221.79 |
| horses.jpg | 5 | 640 × 448 | 958.75 / 1074.10 | 787.18 / 839.86 |
| combined_7_horses.png | 7 | 640 × 128 | 373.48 / 390.65 | 279.90 / 331.24 |

The wide composite has the most horses and the smallest detector input. Letterboxing uses a minimum stride-aligned rectangle, so its detector processes one fifth as many pixels as the square example. Horse count alone cannot predict latency.

These figures describe a single shared AMD EPYC 9V74 environment with no concurrent benchmark requests. P95 uses linear interpolation over just 12 samples per photo and engine, making it sensitive to scheduling and outliers. Repeat with a larger even run count on the deployment hardware before setting a latency target.

### Reproduce the historical run

Use the [export environment](onnx.md) to export YOLOv9-C and the historical classifier into a fresh directory. The paired measurements here used these checkpoints even if the application's default classifier changes. Run without other CPU-heavy jobs.

```bash
python export_breeds.py --detector yolov9-c-converted.pt \
  --classifier runs/train-cls/exp/weights/best.pt --output artifacts/onnx-historical
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 \
  python benchmark_pipeline.py --release artifacts/onnx-historical \
  --detector yolov9-c-converted.pt --classifier runs/train-cls/exp/weights/best.pt \
  --threads 2 --runs 12 \
  --output artifacts/pipeline-benchmark.json
```

For each photo, the script discards three warm-up pairs and times 12 calls per engine. The engines take turns going first. The same read-only pixels feed both engines. Both use two CPU threads and OpenCV uses one. The script checks the source checkpoint hashes, split fingerprint and detector size before measurement. Every result must reproduce the first PyTorch result's boxes and breed rankings in order, with detector and top-three scores within 0.0001 in absolute value. These checks run outside the timed interval.
