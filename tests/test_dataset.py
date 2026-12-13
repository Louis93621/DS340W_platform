"""Small, generated PNG fixtures. No training stack or network required."""

import io
import json
import random
import shutil
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from PIL import Image

from tools.horsebreed_prepare import BREEDS, audit, main, prepare


class DatasetTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / "originals"
        self.output = self.root / "split"
        self.source.mkdir()
        for code in BREEDS:
            for i in range(1, 11):
                image = Image.new("RGB", (8, 8), (int(code), i, 0))
                image.save(self.source / f"{code}_{i:03}.png")

    def test_reproducible_grouped_split(self):
        state = random.getstate()
        report = prepare(self.source, self.output)
        self.assertEqual(state, random.getstate())
        self.assertEqual(report["images"], 70)
        self.assertEqual(report["reviewed_groups"], 2)
        self.assertEqual(report["group_overlaps"], [])
        for split, size in (("train", 7), ("val", 2), ("test", 1)):
            self.assertEqual(
                report["counts"][split], dict.fromkeys(BREEDS.values(), size)
            )
        self.assertEqual(report, prepare(self.source, self.root / "same"))
        other = prepare(self.source, self.root / "other", seed=13)
        self.assertNotEqual(other["split_sha256"], report["split_sha256"])
        self.assertEqual(other["group_overlaps"], [])
        self.assertEqual(report, dict(audit(self.source, self.output), seed=42))

    def test_strict_reports_overlaps(self):
        prepare(self.source, self.output)
        image = next(self.output.rglob("01_001.png"))
        image.rename(self.output / "test" / BREEDS["01"] / image.name)
        args = ["audit", "--source", str(self.source), "--dataset", str(self.output)]
        with redirect_stdout(io.StringIO()) as stream:
            self.assertEqual(main(args + ["--strict"]), 1)
        overlaps = json.loads(stream.getvalue())["group_overlaps"]
        self.assertEqual(len(overlaps), 1)
        self.assertEqual(overlaps[0]["01_001.png"], "test")
        with redirect_stdout(io.StringIO()):
            self.assertEqual(main(args), 0)

    def test_rejects_reencoded_pixels(self):
        duplicate = self.source / "01_001.png"
        with Image.open(duplicate) as image:
            image.convert("RGBA").save(self.source / "02_002.png")
        with self.assertRaisesRegex(ValueError, "Duplicate RGB"):
            prepare(self.source, self.output)
        self.assertFalse(self.output.exists())

    def test_detects_changed_missing_repeated_and_mislabeled_images(self):
        prepare(self.source, self.output)
        file = next((self.output / "train" / BREEDS["01"]).glob("*.png"))
        other = self.output / "val" / BREEDS["01"] / file.name
        shutil.copyfile(file, other)
        with self.assertRaisesRegex(ValueError, "appears in both"):
            audit(self.source, self.output)
        other.unlink()
        wrong = self.output / "train" / BREEDS["02"] / file.name
        file.rename(wrong)
        with self.assertRaisesRegex(ValueError, "Wrong breed"):
            audit(self.source, self.output)
        wrong.unlink()
        with self.assertRaisesRegex(ValueError, "Missing"):
            audit(self.source, self.output)
        file.write_bytes(b"broken")
        with self.assertRaisesRegex(ValueError, "Different bytes"):
            audit(self.source, self.output)

    def test_no_overwrite_and_no_partial_split(self):
        self.output.mkdir()
        with self.assertRaises(FileExistsError):
            prepare(self.source, self.output)
        with self.assertRaisesRegex(ValueError, "outside"):
            prepare(self.source, self.source / "child")
        for file in self.source.glob("07_*.png"):
            file.unlink()
        with self.assertRaisesRegex(ValueError, "five"):
            prepare(self.source, self.root / "failed")
        self.assertEqual(set(self.root.iterdir()), {self.source, self.output})

    def test_invalid_source(self):
        invalid = self.source / "08_001.png"
        invalid.write_bytes(b"unknown class")
        with self.assertRaisesRegex(ValueError, "Unexpected source"):
            prepare(self.source, self.output)
        invalid.rename(self.source / "01_011.png")
        with self.assertRaises(OSError):
            prepare(self.source, self.output)


if __name__ == "__main__":
    unittest.main()
