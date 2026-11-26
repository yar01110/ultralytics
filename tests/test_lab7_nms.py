# Lab #7 (Software Quality and Metrics) - behavioral checks for YOLO detection post-processing (non_max_suppression).
#
# Two kinds of checks on the fixed fixture in lab7/nms_case.py:
#   * VERSION-SPECIFIC: the behavior this version is supposed to have (this is what distinguishes old vs new).
#   * INVARIANTS: behavior that must stay identical across versions (NMS still suppresses duplicates, the confidence
#     threshold still applies, valid boxes keep exact coordinates, output stays sorted by confidence).

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

LAB7 = Path(__file__).resolve().parents[1] / "lab7"
sys.path.insert(0, str(LAB7))
import nms_case  # noqa: E402

EXPECTED_BASELINE = json.loads((LAB7 / "expected_baseline.json").read_text())


@pytest.fixture(scope="module")
def case():
    detections, kept, _, _ = nms_case.run_case()
    return {"detections": detections, "kept": [nms_case.CANDIDATES[i][0] for i in kept]}


# ----------------------------------------------------------------------------------------------------------------
# VERSION-SPECIFIC (baseline contract): every candidate that passes the confidence threshold and survives IoU
# suppression is returned, whatever its size - including the degenerate 1.5 x 1.5 px box E.
# ----------------------------------------------------------------------------------------------------------------
def test_baseline_keeps_degenerate_box(case):
    """Baseline: the 1.5 x 1.5 px person (E) is returned as a detection."""
    assert "E person, degenerate 1.5x1.5 px box" in case["kept"]
    assert len(case["detections"]) == 4


def test_matches_recorded_baseline_output(case):
    """Baseline: output equals the recorded expectation lab7/expected_baseline.json exactly."""
    assert case["kept"] == EXPECTED_BASELINE["kept_candidates"]
    assert case["detections"] == EXPECTED_BASELINE["detections"]


# ----------------------------------------------------------------------------------------------------------------
# INVARIANTS: must hold for the baseline AND for the changed version.
# ----------------------------------------------------------------------------------------------------------------
def test_invariant_duplicate_suppressed(case):
    """IoU suppression still works: the near-duplicate car B is removed, the higher-scoring car A is kept."""
    assert "A car" in case["kept"]
    assert "B car, near-duplicate of A" not in case["kept"]


def test_invariant_confidence_threshold(case):
    """Candidates below conf_thres=0.25 (D at 0.10, G at 0.01) are never returned."""
    assert "D dog, low confidence" not in case["kept"]
    assert "G background, all scores low" not in case["kept"]
    assert all(d["confidence"] > nms_case.CONF_THRES for d in case["detections"])


def test_invariant_valid_boxes_unchanged(case):
    """Normal-sized detections keep their exact class, confidence and xyxy coordinates."""
    expected = [d for d in EXPECTED_BASELINE["detections"] if d["box"]["x2"] - d["box"]["x1"] >= 2]
    got = [d for d in case["detections"] if d["box"]["x2"] - d["box"]["x1"] >= 2]
    assert got == expected
    assert [d["name"] for d in got] == ["car", "person", "dog"]


def test_invariant_sorted_by_confidence(case):
    """Detections are ordered by descending confidence."""
    confs = [d["confidence"] for d in case["detections"]]
    assert confs == sorted(confs, reverse=True)
