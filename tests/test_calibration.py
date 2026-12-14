"""Numerical, data-separation and reference-report checks for classifier calibration."""

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import calibrate_breeds as app
from equine.calibration import (
    MAX_TEMPERATURE,
    MIN_TEMPERATURE,
    coverage_threshold,
    evaluate,
    fit_temperature,
    probabilities,
)


def test_temperature_recovers_known_log_odds_and_preserves_rank():
    # Identical margins with four hits and one miss have an optimum at p = 4/5.
    logits = np.tile([1.0, 0.0], (5, 1))
    labels = [0, 0, 0, 0, 1]
    temperature = fit_temperature(logits, labels)
    assert temperature == pytest.approx(1 / math.log(4))
    scores = probabilities(logits + 10000, temperature)
    np.testing.assert_allclose(scores[:, 0], 0.8)
    np.testing.assert_array_equal(scores.argmax(1), logits.argmax(1))
    assert fit_temperature(logits, [0] * 5) == MIN_TEMPERATURE
    assert fit_temperature(logits, [1] * 5) == MAX_TEMPERATURE
    assert fit_temperature(np.zeros_like(logits), labels) == 1
    assert probabilities(np.empty((0, 7))).shape == (0, 7)


def test_ties_and_finite_nll_for_confident_mistakes():
    assert coverage_threshold([0.4, 0.5, 0.5, 0.7], target=0.5) == 0.5
    report = evaluate([[0, 0], [0, 0]], [0, 1], ["a", "b"], 1, 0.5)
    assert report["selective"]["accepted"] == 2
    assert report["selective"]["risk"] == 0.5
    assert report["raw"]["nll"] == pytest.approx(math.log(2))
    assert report["raw"]["brier"] == 0.5
    assert report["raw"]["ece"] == 0
    report = evaluate([[1000, -1000]], [1], ["a", "b"], 1, 1)
    assert report["raw"]["nll"] == 2000
    assert report["raw"]["ece"] == 1
    assert report["raw"]["brier"] == 2


@pytest.mark.parametrize("invalid", [0, -1, math.inf, math.nan])
def test_invalid_policy_inputs(invalid):
    with pytest.raises(ValueError):
        probabilities([[0, 1]], invalid)
    with pytest.raises(ValueError):
        coverage_threshold([0.6], target=invalid)


def test_invalid_dataset_and_no_acceptances():
    for z, y in (([[0, math.nan]], [0]), ([[0, 1]], [2]), ([[1, 2]], [1.0]), ([], [])):
        with pytest.raises(ValueError):
            fit_temperature(z, y)
    report = evaluate([[1, 1]], [0], ["a", "b"], 1, 0.9)
    assert report["selective"]["coverage"] == 0
    assert report["selective"]["risk"] is None


def test_test_rows_cannot_influence_policy(monkeypatch, tmp_path):
    calls = []

    def infer(_, folder):
        calls.append(folder.name)
        if folder.name == "val":
            return [], np.tile([1, 0, 0, 0, 0, 0, 0], (5, 1)), np.array([0, 0, 0, 0, 1])
        return [Path("02_001.png")], np.array([[8, 0, 0, 0, 0, 0, 0]]), np.array([1])

    monkeypatch.setattr(app, "_infer", infer)
    validation = app.build_report(tmp_path, None)
    assert calls == ["val"] and "test" not in validation
    full = app.build_report(tmp_path, None, include_test=True)
    assert calls == ["val", "val", "test"]
    assert full.pop("test")["selective"]["risk"] == 1
    assert full == validation


def test_mismatched_checkpoint_stops_before_inference(monkeypatch, tmp_path):
    weights = tmp_path / "wrong.pt"
    weights.write_bytes(b"fixture")
    monkeypatch.setattr(app.torch, "set_num_threads", lambda _: None)
    monkeypatch.setattr(
        app, "audit", lambda *_: {"group_overlaps": [], "split_sha256": "aaa"}
    )
    monkeypatch.setattr(
        app, "load_model", lambda *_: SimpleNamespace(split_sha256="bbb")
    )
    output = tmp_path / "report.json"
    with pytest.raises(SystemExit) as exc:
        app.main(
            [
                "--data",
                str(tmp_path),
                "--weights",
                str(weights),
                "--output",
                str(output),
            ]
        )
    assert exc.value.code == 2
    assert not output.exists()


@pytest.mark.parametrize("name", ["grouped", "augmented"])
def test_reference_report_matches_raw_evaluation_and_selection_counts(name):
    docs = Path(__file__).resolve().parents[1] / "docs"
    report = json.loads((docs / f"{name}-calibration.json").read_text())
    baseline = json.loads((docs / f"{name}-test.json").read_text())
    for key in ("split_sha256", "weights_sha256", "classes"):
        assert report[key] == baseline[key]
    test = report["test"]
    rows = test["predictions"]
    assert len({r["image"] for r in rows}) == len(rows) == baseline["n"]
    assert {r["image"] for r in rows if not r["correct"]} == {
        r["image"] for r in baseline["errors"]
    }
    for row in rows:
        raw = np.array(row["raw_scores"])
        scores = probabilities(np.log(raw[None, :]), report["temperature"])[0]
        np.testing.assert_allclose(scores, row["scores"], rtol=1e-10)
        assert row["predicted"] == report["classes"][scores.argmax()]
        assert row["correct"] == (row["predicted"] == row["expected"])
        assert row["confidence"] == pytest.approx(scores.max())
        assert row["accepted"] == (row["confidence"] >= report["threshold"])
    kept = [r for r in rows if r["accepted"]]
    assert len(kept) == test["selective"]["accepted"]
    assert test["selective"]["errors"] == sum(not r["correct"] for r in kept)
