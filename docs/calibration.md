# Calibrating seven breed scores

## Current ten-epoch model

The [current calibration study](augmented-calibration.json) uses the same policy as the five-epoch baseline below. A temperature of 0.596795 and cutoff of 0.829204 (rounded for display) were fitted on the 132 validation images. At full precision, the policy accepted 106 of 132 validation images, including three mistakes.

On the same 72 held-out whole photos used in the [ten-epoch evaluation](augmented-test.json), log loss fell from 0.391 to 0.295, Brier score from 0.176 to 0.155 and ten-bin ECE from 0.164 to 0.060. The ranking was unchanged. The frozen rule accepted 57 images, 54 correctly, and deferred 15 images, including three errors. This is 79.2% coverage with 5.3% error among accepted cases. The small sample makes the rates imprecise.

```bash
python calibrate_breeds.py --data artifacts/horse-clean --weights weights/horse-breeds-v2.pt \
  --include-test --output artifacts/augmented-calibration.json
```

The **Model study** tab displays this whole-image analysis. The **Inspector** applies a separate user-selected cutoff to uncalibrated scores on detected crops. It never applies the whole-image temperature to a crop.

## Five-epoch reference

The [reference report](grouped-calibration.json) measures the grouped classifier
on **whole, labeled images** with the same 224-pixel center crop used for validation.
It uses the same checkpoint and split as [the classification results](grouped-test.json).
The detector never runs in this experiment. A box cropped from a new photograph
can have different framing, breed frequencies and image quality. Evaluate those
crops separately before using this cutoff in a detection workflow.

## Reproduction

Use Python 3.12, the CPU dependencies and the [grouped training procedure](../README.md)
with the [audited split](dataset.md). Run from the repository root. The default
command estimates the policy using validation images only.

```bash
python calibrate_breeds.py --data artifacts/horse-clean \
  --weights artifacts/grouped/weights/best.pt --output artifacts/validation-policy.json
```

For the held-out evaluation, keep the same weights, data and rule and request
test scoring explicitly.

```bash
python calibrate_breeds.py --data artifacts/horse-clean \
  --weights artifacts/grouped/weights/best.pt --include-test \
  --output artifacts/grouped-calibration.json
```

Both commands first verify bytes, labels and group separation across the full tree
against `data/raw_images`. They reject a missing or mismatched checkpoint split
fingerprint. Neither command trains the classifier. The second command repeats
the deterministic validation fit and freezes both parameters before running the
model on any test image. It reports every test image, including deferred cases.

Check `weights_sha256`, `split_sha256` and `classes` before pairing results with a
model. A fresh training run can produce different checkpoint bytes. Refit the
policy for that checkpoint. The reference used PyTorch 2.6.0 CPU, two threads,
NumPy 1.26.4 and batches of 16.

## Validation rule

For logits `z`, the score vector is `softmax(z / T)`. Positive temperature
scaling preserves the ranking. The implementation minimizes mean negative
log-likelihood (NLL) on 132 validation images over temperatures from 0.05 to 20.
NLL is convex in inverse temperature. Its derivative is the average difference
between the score-weighted logit and the true-class logit. Bisection finds its
zero, with the nearest endpoint used for a boundary optimum.

Before test inference, fix the target at **at least 80% validation coverage**.
Choose the 106th highest calibrated maximum score, rounding 0.80 × 132 up.
Accept a prediction if its score reaches the cutoff, including ties. Retain
full precision from the report. The fitted temperature was **0.736929** and
the cutoff was **0.630640**, rounded here for readability.

## Observed scores

| Partition | Scores | NLL | Brier | ECE | Mean confidence | Correct |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Validation | Raw | 0.5655 | 0.2515 | 0.0997 | 74.9% | 111/132 |
| Validation | Scaled | 0.5282 | 0.2440 | 0.0705 | 83.2% | 111/132 |
| Test | Raw | 0.5600 | 0.2676 | 0.0903 | 74.1% | 58/72 |
| Test | Scaled | 0.5107 | 0.2655 | 0.0713 | 83.2% | 58/72 |

NLL uses natural logarithms. The multiclass Brier score averages the sum of
squared errors across the seven classes per image. Expected calibration error
(ECE) uses ten equal-width bins of maximum confidence, left-inclusive with 1
in the last bin. It averages the absolute confidence–accuracy gap in each bin,
weighted by bin frequency. Lower values indicate better scores on these metrics.
Although test ECE fell, mean confidence after scaling exceeded accuracy by about
2.6 percentage points.

## Selective risk

Coverage is the fraction accepted. Risk is the error fraction among accepted
images, recorded as `null` when there are no accepted images.

| Partition | Accepted | Coverage | Errors accepted | Risk | Deferred | Errors deferred |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Validation | 106/132 | 80.3% | 10 | 9.4% | 26 | 11 |
| Test | 60/72 | 83.3% | 7 | 11.7% | 12 | 7 |

On test, accepting every prediction gives 14 errors in 72 images (19.4%).
The validation rule deferred seven of those mistakes and also withheld five
correct predictions. Performance varied by breed. It accepted only three of
six Percherons and misclassified two of those three. See `test.by_class` for
the breakdown by true breed. Each entry in `test.predictions` has a filename
relative to `data/raw_images`, both class names, correctness, acceptance, the
maximum calibrated confidence and two probability arrays. Both `raw_scores`
and `scores` use the top-level `classes` order.

The same validation examples served checkpoint selection and calibration, so
validation numbers are in-sample. The test set was previously used to report
the baseline. These comparisons reuse that holdout. With 60 accepted test
images, one extra error changes risk by 1.67 percentage points at fixed
coverage. Small bins make ECE unstable. Missing horse and capture-session IDs
limit independence even after grouping reviewed variants. The observed risk
and coverage provide no guarantee for new images. Reserve new independent
labeled examples for any subsequent policy changes.
