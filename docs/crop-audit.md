# How does the selected horse crop affect the breed prediction?

Each photograph has one breed label. Each paired report compares two ways to predict that label using the same validation-selected classifier. Every photograph gets one vote, including images without a usable crop.

## Ten-epoch classifier

The [current report](augmented-crops.json) includes 72 photos. The whole-photo and highest-scoring crop strategies both matched **66 of 72 labels (91.7%)**. The two strategies disagree on six photographs. Having the same aggregate result can hide different failures.

| Image | Expected | Whole photo | Top crop |
| --- | --- | --- | --- |
| 01_120.png | Akhal-Teke | Akhal-Teke | Orlov-Trotter |
| 06_100.png | Arabian | Arabian | Akhal-Teke |
| 03_032.png | Orlov-Trotter | Orlov-Trotter | Arabian |
| 03_053.png | Orlov-Trotter | Friesian | Orlov-Trotter |
| 05_007.png | Percheron | Orlov-Trotter | Percheron |
| 04_016.png | Vladimir-Heavy-Draft | Orlov-Trotter | Vladimir-Heavy-Draft |

There were detections in every photo. The same three multi-horse cases described below occur in both reports. A match tests the breed of the chosen region against the image-level label. We cannot tell whether the box belongs to the labeled horse.

To reproduce with the current classifier, prepare the grouped tree and run the following command.

```bash
python audit_crops.py --data artifacts/horse-clean --weights weights/horse-breeds-v2.pt \
  --split test --output artifacts/augmented-crops.json
```

## Five-epoch reference

See the [original paired report](grouped-crops.json).

The whole-image classifier matched **58 of 72 labels (80.6%)**. The selected crop matched **57 of 72 (79.2%)**. The difference is one photograph, or 1.39 percentage points. The sample is too small to establish which approach would perform better on new photos.

| Whole-image outcome | Crop matches | Crop differs | Unserved | Total |
| --- | ---: | ---: | ---: | ---: |
| Matches the label | 56 | 2 | 0 | 58 |
| Differs from the label | 1 | 13 | 0 | 14 |
| Total | 57 | 15 | 0 | 72 |

Seven predictions changed breed. Cropping corrected `05_017.png` from Orlov-Trotter to Percheron and introduced errors on `01_095.png` and `03_028.png`. The other four changes replaced one incorrect breed with another. On `03_103.png`, for example, the selected box had a detection score of 0.957 and the classifier gave Vladimir-Heavy-Draft a score of 0.901. The image label was Orlov-Trotter. Even high scores at both stages can accompany an incorrect prediction.

All 72 photos produced a crop. Three had multiple candidate boxes. Both `05_009.png` and `05_055.png` had two, and `04_016.png` had four. The selected crops agreed with the image label on two of the three. None of the seven prediction changes came from these ambiguous cases.

## Decision rule

1. Pass the full photograph to the classifier's standard 224-pixel evaluation transform, exactly as in [the whole-image evaluation](../evaluate_breeds.py).
2. Run [the two-stage pipeline](../detect_and_classify.py) with YOLOv9-C at size 640, detector threshold 0.25 and a non-maximum suppression overlap threshold of 0.45. Keep only valid COCO horse boxes. The pipeline clips each box to the original image and classifies its crop with the same transform. Breed abstention is disabled.
3. Choose the crop with the highest **detection score**. Ties retain the first returned box. The image label and breed scores never influence selection. Compare the chosen breed to the image label.
4. Keep images with multiple candidate boxes in the denominator and mark them `ambiguous`. The dataset cannot identify which candidate the label describes. If no valid box survives, mark the image `missed` and count the pipeline result as incorrect.

## Reading the report

- `whole_top1` and `pipeline_top1` divide the number of label matches by all images. `coverage` is the fraction with at least one usable candidate.
- `changed` counts different breed names when a crop exists. This includes changes from one incorrect prediction to another. `corrected` counts a wrong whole-image prediction becoming a match. `regressed` counts a match becoming incorrect or unserved.
- Each row includes the source filename, image dimensions and label. The selected `box_xyxy` uses original pixels with exclusive right and bottom edges. `detection_score` comes from YOLOv9-C. `whole_score` and `crop_score` are the classifier's raw top-1 softmax scores. Missing boxes, scores and crop predictions are null.
- The data contain no reference boxes, per-horse labels or counts. These results cannot measure localization quality, missed animals, detector precision or recall. Multiple boxes may represent one animal. A crop can also exclude useful context or change the amount of the horse visible after resizing.

The [temperature and acceptance policy](calibration.md) was fitted to whole-image scores. This crop diagnostic uses raw scores throughout. Validating an acceptance rule for detected crops would require a separate study. These 72 photos were also used in the original grouped test report. Use fresh labeled images for any later comparison informed by these results.

## Reproduce

Use the [grouped split](dataset.md) and a checkpoint trained on it with the repository's documented five-epoch procedure. Run from the repository root. The historical horse checkpoint does not carry the required split fingerprint.

```bash
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1
python audit_crops.py --data artifacts/horse-clean \
  --weights artifacts/grouped/weights/best.pt --device cpu \
  --split test --output artifacts/grouped-crops.json
python -m pytest -q tests/test_crop_audit.py
```

The command defaults to validation. Reserve the explicit test option for a fixed protocol. The script audits source files, rejects overlap among reviewed groups and requires the checkpoint's split fingerprint to match the partition. The JSON records SHA-256 hashes of the split, classifier and detector, library versions and thresholds. A retrained checkpoint may serialize different run metadata. Keep the exact originating checkpoint for byte-level comparisons.
