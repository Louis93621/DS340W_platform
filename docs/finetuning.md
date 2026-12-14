# Fine-tuning on the grouped horse breed split

The reference [five-epoch run](grouped-training.csv) classified 111 of 132 validation images correctly (84.09%). This experiment tests one alternative training recipe on the same seven classes. The split, initial ImageNet weights and inference preprocessing stay fixed.

## Results

Epochs 9 and 10 both reached **119/132 (90.15%)** on validation, eight more correct images than the reference. The trainer selected epoch 10. The selected checkpoint gave **66/72 (91.67%)** top-1 accuracy.

| Run | Best validation top-1 | Test top-1 | Test top-3 | Test macro F1 |
| --- | ---: | ---: | ---: | ---: |
| [Five-epoch reference](grouped-test.json) | 111/132 | 58/72 | 71/72 | 0.8047 |
| [Ten-epoch alternative](augmented-test.json) | 119/132 | 66/72 | 72/72 | 0.9020 |

Comparing filenames in the two reports, the alternative corrected nine previous errors, introduced one and shared five with the reference. Its six mistakes all assigned a horse to Friesian or Orlov-Trotter. Only three of the five Vladimir-Heavy-Draft images were correct. With 72 images, one decision changes overall accuracy by 1.39 percentage points. This comparison reuses the same grouped test partition and provides no external validation.

## Comparison protocol

The [grouped split](dataset.md) contains 466 training, 132 validation and 72 test images. The split uses seed 42. Training uses seed 0. The trainer audits the entire file inventory to verify group separation and bind the checkpoint to the split fingerprint. Only training images contribute gradients. Validation top-1 selects the checkpoint from the moving-average weights. Ties favor the latest epoch.

The rule for this run was to evaluate the selected checkpoint on test once **only if validation exceeded 111 correct images**. A tie counts as no improvement. The application loads the selected ten-epoch checkpoint by default. The five-epoch reports remain available for comparison.

| Setting | Reference | Alternative |
| --- | --- | --- |
| Epochs | 5 | 10 |
| Optimizer | Adam | AdamW with AMSGrad |
| Initial learning rate | 0.001 | 0.0005 |
| Training images | 224 px center crop | Random crop, horizontal flip and color jitter |
| Validation images | 224 px center crop | 224 px center crop |

The alternative changes three aspects of training at once. A difference between the runs cannot establish the effect of augmentation alone. The images represent a small sample with unverified horse identities. Results apply to full-image breed classification. Detector crops can have a different distribution.

## What the flag changes

With `--breed-augment`, the training loader takes the largest centered square, resizes it to 240 × 240 and selects a random 224 × 224 crop. This retains 87.1% of the **center square**. Content near the edges of a wide photo may still be lost. The transform flips horizontally with probability 0.5, varies brightness and contrast by up to 10% and varies saturation by up to 8%. It converts OpenCV's BGR input to RGB before adjusting colors and applies ImageNet normalization at the end.

Random choices use PyTorch's seeded random stream. Repeating the same run reproduces the transform sequence in the tested CPU environment. Repeated visits to an image can yield different views. This path bypasses optional Albumentations. The flag defaults to off. Validation and the preprocessing attached to saved models retain the original deterministic center crop.

## Reproduce

Use the [CPU dependencies](../README.md) and run from the repository root. The recorded configuration used Python 3.12, PyTorch 2.6.0 and torchvision 0.21.0. Start with a fresh output directory. Skip the first command if the grouped split already exists.

```bash
python tools/horsebreed_prepare.py prepare --output artifacts/horse-clean --seed 42
python tools/horsebreed_prepare.py audit --dataset artifacts/horse-clean --strict
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python classify/train.py \
  --model yolov5s-cls.pt --data artifacts/horse-clean --breed-source data/raw_images \
  --breed-augment --epochs 10 --img 224 --batch-size 16 --device cpu --workers 0 \
  --seed 0 --optimizer AdamW --lr0 0.0005 --project artifacts --name augmented
```

| Input | SHA-256 |
| --- | --- |
| Grouped split | `3e79cc91d0204bf6c67d520730859d0ff6b5fa330ab66cbc49e75a28158e1d0a` |
| Initial `yolov5s-cls.pt` | `53ebfe1c19d60bea82c821b93b52bf58d81d5a06b693668e516fd8d44769881e` |

The trainer saves settings in `opt.yaml` and metrics in `results.csv` under the run directory. The [recorded training log](augmented-training.csv) retains the original numeric fields and zero-based epoch indices. The logged learning rate follows each scheduler step. The checkpoint is stored under `weights/best.pt`. Run metadata can change its file hash across retraining runs.

After all ten epochs, compare the best validation row with the 111/132 reference. This run passed the threshold for a single evaluation on the reserved partition.

```bash
python evaluate_breeds.py --data artifacts/horse-clean \
  --weights artifacts/augmented/weights/best.pt --split test \
  --output artifacts/augmented-test.json
```

Run `python -m pytest -q tests/test_augmentation.py` to verify the seeded transform sequence, validation invariance, RGB channel order and behavior when the option is off.
