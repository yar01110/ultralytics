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
# VERSION-SPECIFIC (changed contract, min_wh rule): candidates narrower or shorter than min_wh = 2 px are discarded,
# so the degenerate 1.5 x 1.5 px box E is no longer returned. The baseline expectations ("E is kept", "output equals
# lab7/expected_baseline.json") no longer describe this version and were replaced by the checks below.
# ----------------------------------------------------------------------------------------------------------------
def test_changed_drops_degenerate_box(case):
    """Changed: the 1.5 x 1.5 px person (E) is removed; 3 detections remain."""
    assert "E person, degenerate 1.5x1.5 px box" not in case["kept"]
    assert len(case["detections"]) == 3


def test_changed_differs_from_baseline_only_by_degenerate_box(case):
    """Changed: compared with the recorded baseline output, exactly one detection (E) is gone and nothing is added."""
    base_kept = EXPECTED_BASELINE["kept_candidates"]
    assert [c for c in base_kept if c not in case["kept"]] == ["E person, degenerate 1.5x1.5 px box"]
    assert [c for c in case["kept"] if c not in base_kept] == []
    assert case["detections"] == [d for d in EXPECTED_BASELINE["detections"] if d["box"]["x2"] - d["box"]["x1"] >= 2]


def test_changed_min_wh_zero_restores_baseline():
    """Changed: min_wh=0 switches the new rule off and reproduces the recorded baseline output exactly."""
    from ultralytics.engine.results import Results
    from ultralytics.utils.nms import non_max_suppression

    out, keep = non_max_suppression(
        nms_case.raw_predictions(), nms_case.CONF_THRES, nms_case.IOU_THRES, return_idxs=True, min_wh=0
    )
    img = nms_case.np.zeros((nms_case.IMG_H, nms_case.IMG_W, 3), dtype=nms_case.np.uint8)
    detections = Results(img, path="lab7-fixture.jpg", names=nms_case.NAMES, boxes=out[0]).summary(decimals=2)
    assert [nms_case.CANDIDATES[i][0] for i in keep[0].tolist()] == EXPECTED_BASELINE["kept_candidates"]
    assert detections == EXPECTED_BASELINE["detections"]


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
