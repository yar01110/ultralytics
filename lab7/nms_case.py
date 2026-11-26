# Lab #7 (Software Quality and Metrics) - functional case for YOLO detection post-processing.
#
# Runs the fork's `ultralytics.utils.nms.non_max_suppression` on a fixed, synthetic raw-prediction fixture (the same
# tensor layout a YOLOv8/YOLO11 detection head produces), wraps the result in the fork's `Results` object exactly as
# `DetectionPredictor` does, and records:
#   - the final detections (class, confidence, box) as JSON,
#   - an annotated image of the detections,
#   - provenance proving which code ran (git commit, module path, SHA-256 of nms.py),
#   - the NMS execution time.
# No model weights, datasets or network access are needed.
#
# Usage: python lab7/nms_case.py --out lab7-output [--source-root <repo checkout>]

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

import ultralytics
from ultralytics.engine.results import Results
from ultralytics.utils.nms import non_max_suppression

IMG_H, IMG_W = 480, 640
NAMES = {0: "person", 1: "car", 2: "dog"}
CONF_THRES, IOU_THRES = 0.25, 0.7

# Raw candidates: (label, cx, cy, w, h, score_person, score_car, score_dog) in pixels of a 640x480 image.
CANDIDATES = [
    ("A car", 320.0, 240.0, 200.0, 100.0, 0.05, 0.90, 0.02),
    ("B car, near-duplicate of A", 326.0, 244.0, 196.0, 100.0, 0.04, 0.80, 0.03),
    ("C person", 100.0, 200.0, 50.0, 120.0, 0.60, 0.05, 0.01),
    ("D dog, low confidence", 520.0, 380.0, 80.0, 60.0, 0.02, 0.03, 0.10),
    ("E person, degenerate 1.5x1.5 px box", 450.0, 90.0, 1.5, 1.5, 0.70, 0.01, 0.01),
    ("F dog", 540.0, 150.0, 60.0, 40.0, 0.01, 0.02, 0.30),
    ("G background, all scores low", 200.0, 400.0, 30.0, 30.0, 0.01, 0.01, 0.01),
]
# NOTE: the number of candidates must not be 6. non_max_suppression treats any tensor whose last dimension is 6 as an
# end-to-end model output (`prediction.shape[-1] == 6`) and skips NMS - found while building this fixture.
assert len(CANDIDATES) != 6


def raw_predictions() -> torch.Tensor:
    """Return the fixture in YOLO detection-head layout: shape (batch=1, 4 + num_classes, num_candidates)."""
    rows = torch.tensor([c[1:] for c in CANDIDATES], dtype=torch.float32)  # (N, 4 + nc)
    return rows.T.unsqueeze(0).contiguous()


def run_case() -> tuple[list[dict], list[int], float, Results]:
    """Run NMS on the fixture and return (detections, kept candidate indices, NMS seconds, Results object)."""
    t0 = time.perf_counter()
    out, keep = non_max_suppression(raw_predictions(), CONF_THRES, IOU_THRES, return_idxs=True)
    seconds = time.perf_counter() - t0
    result = Results(np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8), path="lab7-fixture.jpg", names=NAMES, boxes=out[0])
    return result.summary(decimals=2), keep[0].tolist(), seconds, result


def provenance(source_root: str | None) -> dict:
    """Identify the code that actually executed."""
    module_file = Path(ultralytics.__file__).resolve()
    nms_file = module_file.parent / "utils" / "nms.py"
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=module_file.parent, check=True
        ).stdout.strip()
    except Exception:
        commit = "unknown"
    github_sha = os.environ.get("GITHUB_SHA")
    info = {
        "git_commit": commit,
        "github_sha_env": github_sha,
        "ultralytics_version": ultralytics.__version__,
        "ultralytics_module": str(module_file),
        "nms_py_sha256": hashlib.sha256(nms_file.read_bytes()).hexdigest(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
    }
    # Provenance assertions - the run stops if the executed code is not the pushed commit.
    if github_sha:  # on GitHub Actions: the repository the module came from must be at the pushed commit
        info["commit_matches_github_sha"] = commit == github_sha
        if not info["commit_matches_github_sha"]:
            raise SystemExit(f"ERROR: executed code is at commit {commit}, but the pushed commit is {github_sha}")
    if source_root:
        root = Path(source_root).resolve()
        info["executed_from_checkout"] = root in module_file.parents
        if not info["executed_from_checkout"]:
            raise SystemExit(f"ERROR: ultralytics imported from {module_file}, not from the checkout {root}")
        checkout_nms = root / "ultralytics" / "utils" / "nms.py"
        info["nms_py_matches_checkout"] = hashlib.sha256(checkout_nms.read_bytes()).hexdigest() == info["nms_py_sha256"]
        if not info["nms_py_matches_checkout"]:
            raise SystemExit(f"ERROR: imported nms.py differs from the checkout's {checkout_nms}")
    return info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="lab7-output")
    ap.add_argument("--source-root", default=None, help="fail unless ultralytics is imported from this checkout")
    ap.add_argument("--compare", default=None, help="JSON of recorded baseline detections to compare against")
    ap.add_argument("--write-expected", default=None, help="write the detections as a new expectation file")
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    prov = provenance(args.source_root)
    detections, kept, seconds, result = run_case()
    report = {
        "case": {
            "image_size": [IMG_W, IMG_H],
            "conf_thres": CONF_THRES,
            "iou_thres": IOU_THRES,
            "candidates": [c[0] for c in CANDIDATES],
        },
        "kept_candidates": [CANDIDATES[i][0] for i in kept],
        "detections": detections,
        "num_detections": len(detections),
        "nms_seconds": round(seconds, 6),
        "provenance": prov,
    }
    (out_dir / "detections.json").write_text(json.dumps(report, indent=2))
    import cv2

    cv2.imwrite(str(out_dir / "detections.jpg"), result.plot(line_width=2))

    print(json.dumps(report["provenance"], indent=2))
    print(f"\nInput: {len(CANDIDATES)} raw candidates, conf_thres={CONF_THRES}, iou_thres={IOU_THRES}")
    print(f"Output: {len(detections)} detections (NMS {seconds * 1000:.2f} ms)")
    for d in detections:
        b = d["box"]
        print(f"  {d['name']:<7} conf={d['confidence']:.2f}  box=({b['x1']}, {b['y1']}, {b['x2']}, {b['y2']})")
    print("Kept candidates:", ", ".join(report["kept_candidates"]))

    if args.write_expected:
        expected = {"kept_candidates": report["kept_candidates"], "detections": detections}
        Path(args.write_expected).write_text(json.dumps(expected, indent=2) + "\n")
    if args.compare:
        # Informational: shows whether this version's behavior differs from the recorded baseline (never fails here;
        # pass/fail decisions are made by tests/test_lab7_nms.py).
        base = json.loads(Path(args.compare).read_text())
        old, new = base["kept_candidates"], report["kept_candidates"]
        diff = {"removed": [c for c in old if c not in new], "added": [c for c in new if c not in old]}
        report["compared_with_baseline"] = {"same": old == new and base["detections"] == detections, **diff}
        (out_dir / "detections.json").write_text(json.dumps(report, indent=2))
        print(
            "\nComparison with recorded baseline:", "SAME" if report["compared_with_baseline"]["same"] else "DIFFERENT"
        )
        print("  removed:", diff["removed"] or "-", "| added:", diff["added"] or "-")


if __name__ == "__main__":
    main()
