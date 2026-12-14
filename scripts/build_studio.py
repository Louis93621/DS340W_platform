"""Assemble a stand-alone, offline explorer from the committed study and local photos."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def study_report(version):
    def read(name):
        return json.loads((ROOT / "docs" / name).read_text(encoding="utf-8"))

    summary = read(f"{version}-test.json")
    calibration = read(f"{version}-calibration.json")
    crops = read(f"{version}-crops.json")
    for field in ("split_sha256", "weights_sha256", "classes"):
        if not (calibration[field] == crops[field] == summary[field]):
            raise ValueError(f"Inconsistent reference study: {field}")
    rows = calibration["test"]["predictions"]
    if len(rows) != summary["n"] or len(set(r["image"] for r in rows)) != len(rows):
        raise ValueError("Incomplete test predictions")
    by_name = {row["image"]: row for row in crops["rows"]}
    if (
        crops["split"] != "test"
        or len(by_name) != len(rows)
        or len(crops["rows"]) != len(rows)
    ):
        raise ValueError("Incomplete crop comparisons")
    for row in rows:
        crop = by_name[row["image"]]
        if (row["expected"], row["predicted"]) != (
            crop["expected"],
            crop["whole_breed"],
        ):
            raise ValueError("Mismatched image and crop labels")
        row["crop"] = crop
    return {
        "calibration": calibration,
        "summary": summary,
        "crops": crops["summary"],
    }


def reports():
    samples = json.loads((ROOT / "docs/samples.json").read_text(encoding="utf-8"))
    latest, baseline = study_report("augmented"), study_report("grouped")
    if latest["summary"]["weights_sha256"] != samples["model"]["classifier_sha256"]:
        raise ValueError("The sample classifier differs from the current study")
    if (
        not latest["summary"]["split_sha256"]
        == baseline["summary"]["split_sha256"]
        == samples["model"]["split_sha256"]
    ):
        raise ValueError("The recorded studies need the same grouped split")

    def examples(report):
        return [
            (row["image"], row["expected"])
            for row in report["calibration"]["test"]["predictions"]
        ]

    if examples(latest) != examples(baseline):
        raise ValueError("The studies contain different photos")
    return {**samples, "latest": latest, "baseline": baseline}


def build(output):
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Choose an unused output directory: {output}")
    study = reports()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "studio"
        shutil.copytree(ROOT / "studio", stage)
        images = stage / "photos"
        images.mkdir()
        for case in study["samples"]:
            name = case["source"]
            if Path(name).name != name:
                raise ValueError("Expected a sample filename")
            source = ROOT / "data/images" / name
            if hashlib.sha256(source.read_bytes()).hexdigest() != case["sha256"]:
                raise ValueError(f"Stale prediction for {name}")
            shutil.copyfile(source, images / name)
        for record in study["latest"]["calibration"]["test"]["predictions"]:
            name = record["image"]
            if Path(name).name != name or not name.endswith(".png"):
                raise ValueError("Expected a PNG filename")
            shutil.copyfile(ROOT / "data/raw_images" / name, images / name)
        payload = json.dumps(study, allow_nan=False, separators=(",", ":"))
        (stage / "study-data.js").write_text(
            "const atlas = " + payload + ";\n", encoding="utf-8"
        )
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/studio")
    args = parser.parse_args()
    build(args.output)
    print(
        f"Open {args.output / 'index.html'} or pass --site {args.output} to serve_breeds.py"
    )
