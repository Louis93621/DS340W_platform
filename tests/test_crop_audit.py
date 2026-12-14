"""Regression checks for the paired image-level crop diagnostic."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import audit_crops as crops

ROOT = Path(__file__).resolve().parents[1]
A, B, C = crops.BREEDS[:3]


def horse(breed, detection, score, left=0):
    return {
        "box_xyxy": [left, 10, 100, 70],
        "detection_score": detection,
        "top3": [{"breed": breed, "score": score}],
    }


def compare(whole, detections):
    probs = np.eye(len(crops.BREEDS))[crops.BREEDS.index(whole)]
    return crops.compare_image(Path(A) / "01_001.png", (80, 160, 3), probs, detections)


def test_crop_is_selected_by_detection_score_only():
    # An oracle using either breed confidence or ground truth would choose A.
    row = compare(A, [horse(A, 0.50, 0.97), horse(B, 0.80, 0.45, left=12)])
    assert row["ambiguous"] and row["n_detections"] == 2
    assert row["box_xyxy"] == [12, 10, 100, 70]
    assert row["crop_breed"] == B
    assert row["crop_score"] == 0.45
    assert row["detection_score"] == 0.80
    assert row["changed"] and row["regressed"] and not row["corrected"]
    tied = compare(B, [horse(A, 0.8, 0.5), horse(C, 0.8, 0.9)])
    assert tied["crop_breed"] == A and tied["corrected"]


def test_unserved_images_stay_in_both_denominators():
    missed = compare(A, [])
    assert missed["missed"] and not missed["pipeline_correct"]
    assert missed["regressed"] and not missed["changed"]
    for key in ("box_xyxy", "detection_score", "crop_breed", "crop_score"):
        assert missed[key] is None
    rows = [
        missed,
        compare(B, []),
        compare(A, [horse(A, 0.90, 0.8)]),
        compare(B, [horse(A, 0.91, 0.5)]),
        compare(B, [horse(C, 0.50, 0.8)]),
    ]
    summary = crops.summarize(rows)
    assert summary["n"] == 5 and summary["missed"] == 2 and summary["served"] == 3
    assert summary["coverage"] == 3 / 5
    assert summary["whole_top1"] == summary["pipeline_top1"] == 2 / 5
    assert summary["corrected"] == summary["regressed"] == 1
    assert summary["changed"] == 2
    assert crops.summarize([missed])["pipeline_top1"] == 0
    with pytest.raises(ValueError, match="labeled image"):
        crops.summarize([])


def test_validation_default_and_explicit_test(monkeypatch, tmp_path):
    observed = []

    def record(args):
        observed.append(args.split)
        return {"summary": {"n": 1}}

    monkeypatch.setattr(crops, "run", record)
    args = [
        "--data",
        "split",
        "--weights",
        "model.pt",
        "--output",
        str(tmp_path / "report.json"),
    ]
    crops.main(args)
    crops.main([*args, "--split", "test"])
    assert observed == ["val", "test"]


@pytest.mark.parametrize(
    "overlaps,fingerprint,reason",
    [
        ([{"a": "test"}], "ok", "overlap"),
        ([], None, "fingerprint"),
        ([], "old", "fingerprint"),
    ],
)
def test_split_guards_precede_inference(monkeypatch, overlaps, fingerprint, reason):
    inventory = {"group_overlaps": overlaps, "split_sha256": "ok"}
    monkeypatch.setattr(crops, "audit", lambda *_: inventory)
    model = (
        SimpleNamespace()
        if fingerprint is None
        else SimpleNamespace(split_sha256=fingerprint)
    )
    monkeypatch.setattr(crops, "load_model", lambda *_: model)
    args = SimpleNamespace(source=None, data=None, device="cpu", weights=None)
    with pytest.raises(ValueError, match=reason):
        crops.run(args)


@pytest.mark.parametrize("name", ["grouped", "augmented"])
def test_checked_report_matches_whole_image_evaluation(name):
    report = json.loads((ROOT / f"docs/{name}-crops.json").read_text())
    reference = json.loads((ROOT / f"docs/{name}-test.json").read_text())
    for key in ("weights_sha256", "split_sha256", "split", "classes"):
        assert report[key] == reference[key]
    rows = report["rows"]
    assert len({row["image"] for row in rows}) == len(rows) == reference["n"]
    assert crops.summarize(rows) == report["summary"]
    assert report["summary"]["whole_correct"] == reference["correct"]
    assert {
        (row["image"], row["expected"], row["whole_breed"])
        for row in rows
        if not row["whole_correct"]
    } == {
        (row["image"], row["expected"], row["predicted"]) for row in reference["errors"]
    }
    for row in rows:
        assert row["ambiguous"] == (row["n_detections"] > 1)
        assert row["missed"] == (row["n_detections"] == 0)
        assert row["whole_correct"] == (row["whole_breed"] == row["expected"])
        assert row["pipeline_correct"] == (row["crop_breed"] == row["expected"])
        assert row["corrected"] == (
            not row["whole_correct"] and row["pipeline_correct"]
        )
        assert row["regressed"] == (
            row["whole_correct"] and not row["pipeline_correct"]
        )
        assert row["changed"] == (
            not row["missed"] and row["crop_breed"] != row["whole_breed"]
        )
        assert 0 <= row["whole_score"] <= 1
        if row["missed"]:
            assert row["box_xyxy"] is None and row["crop_breed"] is None
        else:
            left, top, right, bottom = row["box_xyxy"]
            assert 0 <= left < right <= row["width"]
            assert 0 <= top < bottom <= row["height"]
            assert 0 <= row["crop_score"] <= 1
            assert report["config"]["confidence"] <= row["detection_score"] <= 1
