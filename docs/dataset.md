# Horse breed split audit

Run from the repository root with Python 3.10+ and Pillow. The audit has no model,
GPU or network dependency. Keep the original `horsebreed/` for historical evaluation.

```bash
python tools/horsebreed_prepare.py audit
python tools/horsebreed_prepare.py prepare --output artifacts/horse-clean --seed 42
python tools/horsebreed_prepare.py audit --dataset artifacts/horse-clean --strict
python -m unittest discover -s tests -p test_dataset.py
```

Both commands read `data/raw_images` by default. Use `--source` for a copy with the
same naming scheme. Generate a fresh output path for each build. The tool refuses
to reuse an existing destination, stages copies alongside the destination, checks
them and renames the completed tree. Keep caches, reports and runs outside it.

## Audit results

The repository contains **670** source PNGs with distinct decoded RGB content.
Every source file has one byte-identical copy under its expected breed in the
original split. Six visually reviewed groups span partitions there. The seed 42
build keeps all ten reviewed groups together and changes 11 assignments while
preserving the following counts. ImageFolder indices use alphabetical order.

| Index | Breed | Source prefix | Train | Validation | Test |
| ---: | --- | --- | ---: | ---: | ---: |
| 0 | Akhal-Teke | 01 | 86 | 24 | 13 |
| 1 | Appaloosa | 02 | 73 | 21 | 11 |
| 2 | Arabian | 06 | 85 | 24 | 13 |
| 3 | Friesian | 07 | 84 | 24 | 12 |
| 4 | Orlov-Trotter | 03 | 74 | 21 | 12 |
| 5 | Percheron | 05 | 39 | 11 | 6 |
| 6 | Vladimir-Heavy-Draft | 04 | 25 | 7 | 5 |
| | **Total** | | **466** | **132** | **72** |

The JSON field `split_sha256` identifies the partition, labels, filenames and bytes.
Compute SHA-256 over each relative POSIX path, tab, lowercase file SHA-256 and LF,
concatenated in train, val, test order, sorting folders and filenames within each.
Reference values measured with Python 3.12 follow.

| Data | split_sha256 |
| --- | --- |
| Checked in | `9f63d4eb101545b29ef00ebc8523afa0250ab6553b4ba13312c53e093aff048e` |
| Grouped, seed 42 | `3e79cc91d0204bf6c67d520730859d0ff6b5fa330ab66cbc49e75a28158e1d0a` |

Audit checks source names, single-frame PNG decoding, duplicate RGB pixels at the
same dimensions, seven nonempty breed folders in every split, source coverage,
breed mapping and byte identity. It rejects unexpected entries and symlinks,
ignoring only regular `.DS_Store` files. Coverage refers to the supplied source.
Compare fingerprints to detect coordinated changes to both copies.

Exit status 0 means these checks passed. Review `group_overlaps` in the JSON or
use `--strict` to return 1 when a reviewed group crosses splits. The original
split intentionally returns 1 in strict mode. Invalid inputs return 2.

## Why group these photos?

A one-time search for shared local features using SIFT descriptors and nearest
neighbors surfaced candidate pairs. Visual inspection of the original PNGs
determined the following conservative groups. Compare the listed stems under
[`data/raw_images/`](../data/raw_images/). The grouping records visible similarity.
Animal identity and provenance are unverified.

| Source stems | Visible evidence | Original partitions |
| --- | --- | --- |
| 01_001, 01_003 | Matching raised leg, mane, tail contour and stance against different backgrounds | val, train |
| 01_036, 01_115 | Same airborne outline and flowing tail, different background and framing | test |
| 02_004, 02_009 | Red spots, pale mane and matching grass and brush in apparent action sequence | train, val |
| 02_018, 02_052 | Distinctive black neck and belly spots, flowing white mane and yellow flowers | test, train |
| 02_036, 02_074, 02_085, 02_090, 02_092 | Matching flank spot pattern, dark neck, white legs and black fence | train |
| 02_065, 02_084 | Distinctive dense black shoulder markings and matching flank spots | train |
| 02_076, 02_083 | Matching pale speckled coat and field in apparent action sequence | train, val |
| 07_005, 07_067 | Same pose and tree trunks with a different crop | train |
| 07_010, 07_049 | Same mane and leg contours, grayscale and color variants | val, train |
| 07_026, 07_097 | Same pose, mane, grass and horizon with a different crop | val, test |

The audit uses this explicit list in `REVIEWED_GROUPS`. It does not discover new
near-duplicates. Unseen overlaps may remain. Re-review the list whenever images
are replaced or renamed. Keep subject and capture-session IDs in future datasets
so that splits can be verified at the subject level.

## Rebuilding and evaluating

A local seeded RNG shuffles sorted filenames per prefix in prefix order.
Per class, training receives floor(0.7 × n) images, validation floor(0.2 × n)
and test the remainder. Each class needs at least five images. The builder places
larger groups first, favoring the partition containing most members in the initial
shuffle. Ties follow train, val, test order. Singletons retain their initial
assignments where capacity allows and fill remaining slots in shuffled order.

Train afresh on the new train partition using independent initialization or an
external pretrained model. Two images from historical training now appear in
the grouped test set. Historical training also preferred test over validation
for checkpoint selection when both existed. Keep its results separate. Select
checkpoints and thresholds on validation and reserve test for final reporting.
With only 72 test images, one decision changes overall accuracy by 1.39 percentage
points. Report class support and errors alongside accuracy.
