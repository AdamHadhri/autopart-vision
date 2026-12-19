"""Prepare a real local VW dataset organized as data/real_cars/<model>/<generation>/."""

from __future__ import annotations

import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
from PIL import Image

from src.taxonomy import (
    BODY_TYPES,
    MODEL_FAMILIES,
    VALID_BODY_FOR_MODEL,
    VALID_GENS_FOR_MODEL,
)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def estimate_car_color(image_path: Path, detector=None) -> str:
    """Estimate exterior paint color from the car-body panel band using K-Means in HSV."""
    img = Image.open(image_path).convert("RGB")
    if detector is not None:
        img = detector.detect_and_crop(img).cropped_image

    arr = np.array(img.resize((128, 128)))
    # Lower-middle body band: avoids sky/windshield at top and tires/road at bottom
    crop = arr[58:96, 26:102]
    pixels_rgb = crop.reshape(-1, 3).astype(np.float32)

    # 3-cluster K-Means to separate paint from trim/shadow/reflections
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 15, 1.0)
    _, labels, centers = cv2.kmeans(
        pixels_rgb, 3, None, criteria, 3, cv2.KMEANS_PP_CENTERS
    )
    counts = np.bincount(labels.flatten(), minlength=3)

    # Convert cluster centers to HSV (H: 0..179, S: 0..255, V: 0..255)
    centers_u8 = np.uint8(np.clip(centers, 0, 255)).reshape(1, 3, 3)
    centers_hsv = cv2.cvtColor(centers_u8, cv2.COLOR_RGB2HSV)[0]

    # Prefer the largest non-shadow cluster; fall back to largest if all dark (black car)
    order = np.argsort(-counts)
    chosen_hsv = centers_hsv[order[0]]
    for idx in order:
        if centers_hsv[idx][2] >= 42 and counts[idx] >= 0.22 * len(pixels_rgb):
            chosen_hsv = centers_hsv[idx]
            break

    h, s, v = int(chosen_hsv[0]), int(chosen_hsv[1]), int(chosen_hsv[2])

    # Chromatic paint requires clear saturation so sky reflections don't turn white/silver into blue
    if s >= 75 and v >= 45:
        if h <= 10 or h >= 165:
            return "red"
        if 95 <= h <= 132:
            return "blue"

    # Achromatic paint groups by brightness V
    if v >= 175:
        return "white"
    if v >= 125:
        return "silver"
    if v >= 60:
        return "grey"
    return "black"


def init_folder_skeleton(root_dir: str | Path = "data/real_cars") -> int:
    """Create empty <model_family>/<generation>/ folders for all valid VW combinations."""
    root = Path(root_dir)
    created = 0
    for model in MODEL_FAMILIES:
        for gen in VALID_GENS_FOR_MODEL[model]:
            target = root / model / gen
            target.mkdir(parents=True, exist_ok=True)
            created += 1
    return created


def build_manifest(
    root_dir: str | Path = "data/real_cars",
    output_csv: str | Path = "data/real_cars/dataset.csv",
    seed: int = 42,
    estimate_color: bool = False,
) -> Path:
    """Scan <root>/<model>/<generation>/[optional_body_type/]*.jpg and create 70/15/15 split CSV."""
    root = Path(root_dir)
    if not root.exists():
        raise FileNotFoundError(f"Dataset root not found: {root}")

    grouped: Dict[tuple, List[Dict[str, str]]] = defaultdict(list)

    for model_dir in sorted(root.iterdir()):
        if not model_dir.is_dir() or model_dir.name not in MODEL_FAMILIES:
            continue
        model = model_dir.name
        default_bodies = VALID_BODY_FOR_MODEL[model]

        for gen_dir in sorted(model_dir.iterdir()):
            if not gen_dir.is_dir() or gen_dir.name not in VALID_GENS_FOR_MODEL[model]:
                continue
            gen = gen_dir.name

            for img_path in sorted(gen_dir.rglob("*")):
                if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTS:
                    continue

                # Optional subfolder for body_type (e.g. golf/mk7_2013_2017/variant_wagon/img.jpg)
                rel_parts = img_path.relative_to(gen_dir).parts
                if len(rel_parts) >= 2 and rel_parts[0] in BODY_TYPES:
                    body = rel_parts[0]
                elif len(default_bodies) == 1:
                    body = default_bodies[0]
                else:
                    body = "unknown"

                color_label = estimate_car_color(img_path) if estimate_color else "unknown"
                grouped[(model, gen)].append(
                    {
                        "image_path": str(img_path.as_posix()),
                        "model_family": model,
                        "generation": gen,
                        "body_type": body,
                        "color": color_label,
                        "viewpoint": "unknown",
                    }
                )

    if not grouped:
        raise RuntimeError(
            f"No images found under {root}/<model_family>/<generation>/. "
            "Supported extensions: .jpg, .jpeg, .png, .webp"
        )

    rng = random.Random(seed)
    records: List[Dict[str, str]] = []
    for (model, gen), items in sorted(grouped.items()):
        rng.shuffle(items)
        n = len(items)
        n_train = max(1, int(round(0.70 * n)))
        n_val = max(1, int(round(0.15 * n))) if n >= 3 else 0
        if n_train + n_val >= n and n >= 3:
            n_train = n - 2
            n_val = 1

        for idx, item in enumerate(items):
            if idx < n_train:
                split = "train"
            elif idx < n_train + n_val:
                split = "val"
            else:
                split = "test"
            item["split"] = split
            records.append(item)
        print(f"  {model:10s} | {gen:25s} | total={n:4d} (train={n_train}, val={n_val}, test={n - n_train - n_val})")

    out_csv = Path(output_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["image_path", "model_family", "generation", "body_type", "color", "viewpoint", "split"],
        )
        writer.writeheader()
        writer.writerows(records)

    print(f"Wrote {len(records)} records to {out_csv}")
    return out_csv


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare real local VW dataset for AutoPart-Vision")
    parser.add_argument("--root", type=str, default="data/real_cars")
    parser.add_argument("--output", type=str, default="data/real_cars/dataset.csv")
    parser.add_argument("--init-folders", action="store_true", help="Create empty model/generation folders")
    parser.add_argument("--estimate-color", action="store_true", help="Auto-estimate paint color via HSV heuristic")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.init_folders:
        n = init_folder_skeleton(args.root)
        print(f"Created {n} model/generation folders under {args.root}")
    else:
        build_manifest(args.root, args.output, seed=args.seed, estimate_color=args.estimate_color)


if __name__ == "__main__":
    main()
