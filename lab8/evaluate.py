# Lab #8 (Software Quality and Metrics) - evaluate YOLO detection quality on a held-out COCO val2017 subset.
#
# Runs the fork's validator (`model.val`) with pretrained YOLO11n COCO weights on the subset built by
# lab8/prepare_coco_subset.py, for these configurations on the SAME images and scoring rules:
#   A  imgsz=640, default NMS (min_wh=2, the fork's Lab #7 rule)       - baseline (the model's training resolution)
#   B  imgsz=320, default NMS                                          - controlled comparison (faster CPU input)
#   C  imgsz=640, NMS with min_wh=0 (rule switched off)                 - checks the Lab #7 change on real labels
# Primary metric: mAP50 (Ultralytics/COCO-style 101-point AP at IoU 0.5, mean over classes present in the labels).
# Complementary: precision and recall (at the confidence maximising mean F1), mAP50-95, CPU ms/image, and recall per
# COCO object-size bucket at conf 0.25 (from our own IoU>=0.5 same-class matching) to explain WHERE quality changes.
#
# Usage: python lab8/evaluate.py --data <subset>/coco_val2017_subset.yaml --out lab8-output [--source-root <checkout>]

from __future__ import annotations

import argparse
import contextlib
import functools
import hashlib
import json
import os
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

import ultralytics
from ultralytics import YOLO
from ultralytics.utils import YAML
from ultralytics.utils import nms as nms_module
from ultralytics.utils.metrics import box_iou

WEIGHTS = "yolo11n.pt"  # official Ultralytics COCO-pretrained weights (trained on train2017)
SIZE_BUCKETS = {"small": (0, 32**2), "medium": (32**2, 96**2), "large": (96**2, float("inf"))}  # COCO area rules


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def provenance(source_root: str | None, weights: Path) -> dict:
    """Identify the executed code and weights; stop if the code is not the checkout / pushed commit."""
    module_file = Path(ultralytics.__file__).resolve()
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
        "weights": weights.name,
        "weights_sha256": sha256(weights),
        "weights_bytes": weights.stat().st_size,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cpu": platform.processor() or platform.machine(),
        "cpu_count": os.cpu_count(),
    }
    if github_sha and commit != github_sha:
        raise SystemExit(f"ERROR: executed code is at commit {commit}, pushed commit is {github_sha}")
    if source_root and Path(source_root).resolve() not in module_file.parents:
        raise SystemExit(f"ERROR: ultralytics imported from {module_file}, not from the checkout {source_root}")
    info["commit_matches_github_sha"] = None if not github_sha else commit == github_sha
    info["executed_from_checkout"] = None if not source_root else True
    return info


@contextlib.contextmanager
def nms_min_wh(value: float | None):
    """Temporarily change the default min_wh used by the fork's non_max_suppression (None = leave unchanged)."""
    original = nms_module.non_max_suppression
    if value is not None:
        nms_module.non_max_suppression = functools.partial(original, min_wh=value)
    try:
        yield
    finally:
        nms_module.non_max_suppression = original


def read_labels(data: dict) -> list[tuple[Path, np.ndarray]]:
    """Return (image path, labels[n, 5] = cls, cx, cy, w, h normalized) for every evaluation image."""
    root = Path(data["path"])
    out = []
    for img in sorted((root / data["val"]).glob("*.jpg")):
        lbl = root / "labels" / "val2017" / f"{img.stem}.txt"
        arr = np.loadtxt(lbl, ndmin=2) if lbl.exists() and lbl.stat().st_size else np.zeros((0, 5))
        out.append((img, arr))
    return out


def size_bucket_recall(model, items, imgsz: int, conf: float = 0.25, iou_match: float = 0.5) -> dict:
    """Recall per COCO size bucket and overall precision at a deployment-like confidence threshold."""
    found = {k: 0 for k in SIZE_BUCKETS}
    total = {k: 0 for k in SIZE_BUCKETS}
    n_pred = n_tp = 0
    per_image = []
    for img, lab in items:
        r = model.predict(str(img), imgsz=imgsz, conf=conf, device="cpu", verbose=False)[0]
        h, w = r.orig_shape
        gt = torch.tensor(lab, dtype=torch.float32).reshape(-1, 5)
        gt_xyxy = torch.stack(
            [
                (gt[:, 1] - gt[:, 3] / 2) * w,
                (gt[:, 2] - gt[:, 4] / 2) * h,
                (gt[:, 1] + gt[:, 3] / 2) * w,
                (gt[:, 2] + gt[:, 4] / 2) * h,
            ],
            1,
        )
        gt_area = (gt[:, 3] * w) * (gt[:, 4] * h)
        pb, pc, ps = r.boxes.xyxy.cpu(), r.boxes.cls.cpu(), r.boxes.conf.cpu()
        matched = torch.zeros(len(gt), dtype=torch.bool)
        tp = 0
        if len(gt) and len(pb):
            ious = box_iou(pb, gt_xyxy)  # (n_pred, n_gt)
            for p in ps.argsort(descending=True).tolist():  # greedy, highest confidence first
                cand = (ious[p] >= iou_match) & (gt[:, 0] == pc[p]) & ~matched
                if cand.any():
                    g = int(torch.where(cand, ious[p], torch.tensor(-1.0)).argmax())
                    matched[g] = True
                    tp += 1
        for k, (lo, hi) in SIZE_BUCKETS.items():
            sel = (gt_area >= lo) & (gt_area < hi)
            total[k] += int(sel.sum())
            found[k] += int((matched & sel).sum())
        n_pred += len(pb)
        n_tp += tp
        per_image.append({"image": img.name, "gt": len(gt), "pred": len(pb), "tp": tp})
    recall = {k: (found[k] / total[k] if total[k] else None) for k in SIZE_BUCKETS}
    missed = sorted(per_image, key=lambda d: d["gt"] - d["tp"], reverse=True)[:5]
    return {
        "conf": conf,
        "iou_match": iou_match,
        "objects_per_bucket": total,
        "found_per_bucket": found,
        "recall_per_bucket": recall,
        "recall_all": sum(found.values()) / max(sum(total.values()), 1),
        "precision_all": n_tp / max(n_pred, 1),
        "predictions": n_pred,
        "true_positives": n_tp,
        "images_with_most_missed": missed,
    }


def run_config(model, data_yaml: str, items, name: str, imgsz: int, min_wh: float | None, out: Path) -> dict:
    with nms_min_wh(min_wh):
        t0 = time.perf_counter()
        m = model.val(
            data=data_yaml,
            imgsz=imgsz,
            batch=8,
            device="cpu",
            workers=0,
            plots=True,
            project=str(out / "runs"),
            name=name,
            exist_ok=True,
            verbose=False,
        )
        val_seconds = time.perf_counter() - t0
        sizes = size_bucket_recall(model, items, imgsz)
    names = m.names
    per_class = {names[c]: round(float(ap), 4) for c, ap in zip(m.ap_class_index, m.box.ap50)}
    p, r, map50, map5095 = (float(x) for x in m.mean_results())
    return {
        "name": name,
        "imgsz": imgsz,
        "nms_min_wh": 2.0 if min_wh is None else min_wh,
        "images": len(items),
        "instances": int(m.nt_per_class.sum()),
        "classes_scored": len(m.ap_class_index),
        "precision": round(p, 4),
        "recall": round(r, 4),
        "mAP50": round(map50, 4),
        "mAP50-95": round(map5095, 4),
        "speed_ms_per_image": {k: round(v, 2) for k, v in m.speed.items()},
        "val_wall_seconds": round(val_seconds, 1),
        "ap50_per_class": per_class,
        "conf_0.25_analysis": sizes,
    }


def to_markdown(res: dict) -> str:
    cfgs = res["configs"]
    lines = ["## Lab 8 - YOLO11n on COCO val2017 subset\n"]
    p, d = res["provenance"], res["dataset"]
    lines.append(
        f"- Commit `{p['git_commit']}`, ultralytics {p['ultralytics_version']} from `{p['ultralytics_module']}`"
    )
    lines.append(
        f"- Weights `{p['weights']}` sha256 `{p['weights_sha256'][:16]}...`, torch {p['torch']}, {p['cpu_count']} CPUs"
    )
    lines.append(
        f"- Data: {d['images']} images, {d['instances']} instances, {d['classes_present']} classes "
        f"(seed {d['seed']}, {d['crowd_annotations_excluded']} crowd boxes excluded)\n"
    )
    lines.append(
        "| Config | imgsz | NMS min_wh | Images | Instances | mAP50 | mAP50-95 | Precision | Recall | Inference ms/img |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for c in cfgs:
        lines.append(
            f"| {c['name']} | {c['imgsz']} | {c['nms_min_wh']} | {c['images']} | {c['instances']} | **{c['mAP50']:.3f}** | "
            f"{c['mAP50-95']:.3f} | {c['precision']:.3f} | {c['recall']:.3f} | {c['speed_ms_per_image']['inference']:.1f} |"
        )
    lines.append("\n**Recall by object size at conf 0.25 (IoU >= 0.5, same class):**\n")
    lines.append("| Config | small (<32 px^2) | medium | large | all | precision@0.25 |")
    lines.append("|---|---|---|---|---|---|")

    def cell(s: dict, k: str) -> str:
        return f"{s['recall_per_bucket'][k]:.3f} ({s['found_per_bucket'][k]}/{s['objects_per_bucket'][k]})"

    for c in cfgs:
        s = c["conf_0.25_analysis"]
        lines.append(
            f"| {c['name']} | {cell(s, 'small')} | {cell(s, 'medium')} | {cell(s, 'large')} | {s['recall_all']:.3f} | {s['precision_all']:.3f} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="lab8-output")
    ap.add_argument("--source-root", default=None)
    ap.add_argument("--configs", default="A,B,C")
    args = ap.parse_args()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    model = YOLO(WEIGHTS)  # downloads the official weights from the ultralytics/assets GitHub release if absent
    prov = provenance(args.source_root, Path(model.ckpt_path))
    data = YAML.load(args.data)
    items = read_labels(data)
    manifest = json.loads((Path(data["path"]) / "manifest.json").read_text())

    plan = {"A": ("A_640", 640, None), "B": ("B_320", 320, None), "C": ("C_640_minwh0", 640, 0.0)}
    configs = [run_config(model, args.data, items, *plan[k], out) for k in args.configs.split(",")]
    res = {
        "provenance": prov,
        "dataset": {k: v for k, v in manifest.items() if k != "image_ids"},
        "configs": configs,
    }
    (out / "results.json").write_text(json.dumps(res, indent=2))
    md = to_markdown(res)
    (out / "results.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
