"""Keep the downloadable study consistent with the bundled checkpoints and audit."""

import hashlib
import json
from pathlib import Path

import pytest

from scripts.build_studio import build, reports

ROOT = Path(__file__).resolve().parents[1]


def test_study_inventory_and_provenance(tmp_path):
    site = tmp_path / "study"
    build(site)
    raw = (site / "study-data.js").read_text(encoding="utf-8")
    data = json.loads(raw.removeprefix("const atlas = ").removesuffix(";\n"))
    assert len(list((site / "photos").iterdir())) == 75
    assert len(list((site / "fonts").glob("*.woff2"))) == 3
    assert all(not list(site.rglob(glob)) for glob in ("*.pt", "*.onnx", "*.py"))
    assert data == reports()
    for path, role in (
        (ROOT / "weights/horse-breeds-v2.pt", "classifier"),
        (ROOT / "yolov9-c-converted.pt", "detector"),
    ):
        with path.open("rb") as stream:
            assert (
                hashlib.file_digest(stream, "sha256").hexdigest()
                == data["model"][role + "_sha256"]
            )
    assert [len(sample["horses"]) for sample in data["samples"]] == [5, 1, 7]
    assert data["latest"]["summary"]["correct"] == 66
    assert data["baseline"]["summary"]["correct"] == 58
    with pytest.raises(FileExistsError):
        build(site)


def test_mixed_model_reports_rejected(tmp_path, monkeypatch):
    from scripts import build_studio

    docs = tmp_path / "docs"
    docs.mkdir()
    for name in (
        "samples",
        "augmented-test",
        "augmented-calibration",
        "augmented-crops",
    ):
        file = name + ".json"
        data = json.loads((ROOT / "docs" / file).read_text())
        if name == "augmented-crops":
            data["weights_sha256"] = "0" * 64
        (docs / file).write_text(json.dumps(data))
    monkeypatch.setattr(build_studio, "ROOT", tmp_path)
    with pytest.raises(ValueError, match="weights_sha256"):
        build(tmp_path / "bad")
    assert not (tmp_path / "bad").exists()
