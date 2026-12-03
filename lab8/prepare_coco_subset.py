# Lab #8 (Software Quality and Metrics) - build a small, held-out COCO val2017 evaluation subset.
#
# Reference outcomes: the OFFICIAL COCO 2017 validation annotations (instances_val2017.json, CC BY 4.0) from
# https://cocodataset.org. COCO val2017 is not used to train the official Ultralytics COCO weights (they are trained on
# train2017), so it is held out for a pretrained detector.
#
# What this script does (deterministic):
#   1. selects N images from all 5,000 val2017 images with a fixed random seed (background images included);
#   2. converts their non-crowd boxes to YOLO label files, mapping COCO category ids to the 80 YOLO classes with the
#      fork's own coco91_to_coco80_class(), and verifies every mapped name against the fork's coco.yaml;
#   3. downloads ONLY those images from images.cocodataset.org and checks each image's size against the annotation
#      (image/annotation correspondence);
#   4. writes a dataset YAML for `model.val()` and a manifest with counts and checksums.
# Images are never committed (Flickr terms); they are fetched at evaluation time.
#
# Usage: python lab8/prepare_coco_subset.py --ann instances_val2017.json --out <dir> [--n 200] [--seed 2026]

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
import urllib.request
from collections import Counter
from pathlib import Path

from PIL import Image

from ultralytics.data.converter import coco91_to_coco80_class
from ultralytics.utils import ROOT, YAML

IMAGE_URL = "http://images.cocodataset.org/val2017/{}"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path, tries: int = 4) -> None:
    for attempt in range(tries):
        try:
            urllib.request.urlretrieve(url, dest)
            return
        except Exception as e:  # network hiccup: retry with backoff
            if attempt == tries - 1:
                raise RuntimeError(f"failed to download {url}: {e}") from e
            time.sleep(2 * (attempt + 1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann", required=True, help="path to instances_val2017.json")
    ap.add_argument("--out", required=True, help="output dataset directory (outside the repository)")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--ids-out", default=None, help="optional: write the selected image ids to this file")
    args = ap.parse_args()

    ann_path, out = Path(args.ann), Path(args.out).resolve()
    coco = json.loads(ann_path.read_text())
    images = {im["id"]: im for im in coco["images"]}
    cats = {c["id"]: c["name"] for c in coco["categories"]}

    # Class mapping check: fork mapping (91-index -> 80-index) vs fork coco.yaml names vs official category names.
    to80 = coco91_to_coco80_class()
    yaml_names = YAML.load(ROOT / "cfg" / "datasets" / "coco.yaml")["names"]
    mismatches = [
        (cid, name, yaml_names[to80[cid - 1]]) for cid, name in cats.items() if yaml_names[to80[cid - 1]] != name
    ]
    if mismatches:
        raise SystemExit(f"ERROR: class mapping mismatch: {mismatches}")

    # Deterministic selection over ALL val2017 images (images without objects are kept as background images).
    selected = sorted(random.Random(args.seed).sample(sorted(images), args.n))

    by_image: dict[int, list] = {i: [] for i in selected}
    for a in coco["annotations"]:
        if a["image_id"] in by_image:
            by_image[a["image_id"]].append(a)

    img_dir, lbl_dir = out / "images" / "val2017", out / "labels" / "val2017"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    n_inst = n_crowd = n_degenerate = n_background = 0
    per_class, size_mismatch = Counter(), []
    for i in selected:
        im = images[i]
        w, h = im["width"], im["height"]
        lines = []
        for a in by_image[i]:
            if a.get("iscrowd", 0):
                n_crowd += 1  # crowd regions are not individual objects; excluded like Ultralytics' converter does
                continue
            x, y, bw, bh = a["bbox"]  # COCO: top-left x, y, width, height in pixels
            if bw <= 0 or bh <= 0:
                n_degenerate += 1
                continue
            c = to80[a["category_id"] - 1]
            lines.append(f"{c} {(x + bw / 2) / w:.6f} {(y + bh / 2) / h:.6f} {bw / w:.6f} {bh / h:.6f}")
            per_class[yaml_names[c]] += 1
        n_inst += len(lines)
        n_background += not lines
        stem = Path(im["file_name"]).stem
        (lbl_dir / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))

        dest = img_dir / im["file_name"]
        if not dest.exists():
            download(IMAGE_URL.format(im["file_name"]), dest)
        with Image.open(dest) as pil:
            if pil.size != (w, h):  # image/annotation correspondence check
                size_mismatch.append((im["file_name"], pil.size, (w, h)))
    if size_mismatch:
        raise SystemExit(f"ERROR: image size does not match annotation for {size_mismatch}")

    # Ultralytics requires a 'train' key in every data YAML; it is never used here (no training: the pretrained weights
    # are evaluated as-is), so it points at the same held-out images instead of any training data.
    data_yaml = {"path": str(out), "train": "images/val2017", "val": "images/val2017", "names": yaml_names}
    YAML.save(out / "coco_val2017_subset.yaml", data_yaml)

    manifest = {
        "source_annotations": str(ann_path.name),
        "source_annotations_sha256": sha256(ann_path),
        "split": "COCO 2017 val (held out from the train2017 data used for the official weights)",
        "seed": args.seed,
        "images": len(selected),
        "background_images": n_background,
        "instances": n_inst,
        "crowd_annotations_excluded": n_crowd,
        "degenerate_boxes_excluded": n_degenerate,
        "classes_present": len(per_class),
        "instances_per_class": dict(per_class.most_common()),
        "class_mapping_verified": True,
        "image_size_matches_annotation": True,
        "image_ids": selected,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    if args.ids_out:
        Path(args.ids_out).write_text("\n".join(map(str, selected)) + "\n")
    print(json.dumps({k: v for k, v in manifest.items() if k != "image_ids"}, indent=2))


if __name__ == "__main__":
    main()
