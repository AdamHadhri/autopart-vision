"""Dataset, Project-1-aligned 260x260 augmentations, and synthetic demo generator."""

from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw
from torch.utils.data import Dataset
from torchvision import transforms

from src.taxonomy import (
    BODY_TYPES,
    COLOR_HEX,
    HEAD_SPECS,
    MODEL_FAMILIES,
    PAINT_COLORS,
    VALID_BODY_FOR_MODEL,
    VALID_GENS_FOR_MODEL,
    VIEWPOINTS,
)

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
IMG_SIZE = 260


def get_train_transforms(img_size: int = IMG_SIZE) -> transforms.Compose:
    """Project-1-inspired 260x260 training augmentations."""
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(img_size, scale=(0.75, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            transforms.RandomErasing(p=0.25),
        ]
    )


def get_eval_transforms(img_size: int = IMG_SIZE) -> transforms.Compose:
    """Validation / Test / Inference transforms (260x260)."""
    return transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


class MultiTaskVehicleDataset(Dataset):
    """Loads vehicle images and 5-head attribute labels from a DataFrame."""

    def __init__(
        self,
        df: pd.DataFrame,
        root_dir: str | Path = ".",
        transform: Optional[transforms.Compose] = None,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.root_dir = Path(root_dir)
        self.transform = transform or get_eval_transforms()
        self.label_to_idx: Dict[str, Dict[str, int]] = {
            head: {cls: idx for idx, cls in enumerate(classes)}
            for head, classes in HEAD_SPECS.items()
        }

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        row = self.df.iloc[idx]
        img_path = Path(row["image_path"])
        if not img_path.is_absolute():
            img_path = self.root_dir / img_path
        image = Image.open(img_path).convert("RGB")
        tensor = self.transform(image)

        targets = {}
        for head in HEAD_SPECS:
            val = row.get(head, "unknown") if hasattr(row, "get") else row[head]
            if pd.isna(val) or str(val) not in self.label_to_idx[head]:
                targets[head] = torch.tensor(-100, dtype=torch.long)
            else:
                targets[head] = torch.tensor(self.label_to_idx[head][str(val)], dtype=torch.long)
        return tensor, targets


def _hex_to_rgb(hex_str: str) -> Tuple[int, int, int]:
    hex_str = hex_str.lstrip("#")
    return tuple(int(hex_str[i : i + 2], 16) for i in (0, 2, 4))  # type: ignore[return-value]


def _render_synthetic_car(
    model_family: str,
    generation: str,
    body_type: str,
    color: str,
    viewpoint: str,
    rng: random.Random,
    size: int = 280,
) -> Image.Image:
    """Render a structured synthetic vehicle image encoding visual cues for all 5 heads."""
    bg_shade = rng.randint(185, 225)
    img = Image.new("RGB", (size, size), (bg_shade, bg_shade, bg_shade - 5))
    draw = ImageDraw.Draw(img)

    # Road / floor strip
    draw.rectangle([0, int(size * 0.72), size, size], fill=(65, 68, 75))

    body_rgb = _hex_to_rgb(COLOR_HEX[color])
    # Slight lighting jitter
    body_rgb = tuple(max(0, min(255, c + rng.randint(-12, 12))) for c in body_rgb)  # type: ignore[assignment]

    # Body proportions encoded by body_type
    if body_type == "pickup":
        x1, y1, x2, y2 = 36, 118, 244, 198
        cabin = [55, 84, 165, 122]
    elif body_type == "suv":
        x1, y1, x2, y2 = 42, 110, 238, 198
        cabin = [64, 72, 212, 116]
    elif body_type == "variant_wagon":
        x1, y1, x2, y2 = 34, 122, 246, 196
        cabin = [60, 86, 226, 124]
    elif body_type == "sedan":
        x1, y1, x2, y2 = 38, 124, 242, 196
        cabin = [76, 86, 198, 126]
    else:  # hatchback
        x1, y1, x2, y2 = 46, 124, 234, 196
        cabin = [74, 86, 206, 126]

    # Viewpoint horizontal shift / perspective cue
    shift = {"front": 0, "rear": 0, "side": 6, "three_quarter_front": -8, "three_quarter_rear": 8}[viewpoint]
    draw.rectangle([x1 + shift, y1, x2 + shift, y2], fill=body_rgb, outline=(30, 30, 30), width=2)
    draw.rectangle([cabin[0] + shift, cabin[1], cabin[2] + shift, cabin[3]], fill=body_rgb, outline=(30, 30, 30), width=2)
    # Windshield / windows
    draw.rectangle([cabin[0] + 8 + shift, cabin[1] + 6, cabin[2] - 8 + shift, cabin[3] - 4], fill=(120, 150, 175))

    # Generation-specific grille & headlight signature
    gen_idx = HEAD_SPECS["generation"].index(generation) % 5
    light_color = (255, 245, 190) if viewpoint in ("front", "three_quarter_front") else (220, 35, 35)
    grille_y = y1 + 12 + gen_idx * 4
    draw.rectangle([x1 + 12 + shift, grille_y, x1 + 36 + shift, grille_y + 12], fill=light_color)
    draw.rectangle([x2 - 36 + shift, grille_y, x2 - 12 + shift, grille_y + 12], fill=light_color)
    # Center grille bars encoding generation era
    for b in range(gen_idx + 1):
        gy = y1 + 10 + b * 6
        draw.line([(x1 + 45 + shift, gy), (x2 - 45 + shift, gy)], fill=(35, 35, 40), width=2)

    # Model-family badge / accent pattern
    m_idx = MODEL_FAMILIES.index(model_family)
    badge_x = (x1 + x2) // 2 + shift + (m_idx - 5) * 4
    draw.ellipse([badge_x - 7, y1 + 20, badge_x + 7, y1 + 34], fill=(220, 225, 230), outline=(25, 25, 25))

    # Wheels
    for wx in (x1 + 38 + shift, x2 - 38 + shift):
        draw.ellipse([wx - 22, y2 - 18, wx + 22, y2 + 22], fill=(25, 25, 28))
        draw.ellipse([wx - 11, y2 - 7, wx + 11, y2 + 11], fill=(175, 180, 188))

    return img


def generate_synthetic_dataset(
    output_dir: str | Path = "data/synthetic_cars",
    samples_per_model: int = 30,
    seed: int = 42,
) -> Path:
    """Create a stratified synthetic multi-attribute dataset + manifest CSV."""
    out_path = Path(output_dir)
    img_dir = out_path / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_path / "dataset.csv"

    rng = random.Random(seed)
    records: List[Dict[str, str]] = []
    idx = 0

    for model in MODEL_FAMILIES:
        gens = VALID_GENS_FOR_MODEL[model]
        bodies = VALID_BODY_FOR_MODEL[model]
        for i in range(samples_per_model):
            gen = gens[i % len(gens)]
            body = bodies[i % len(bodies)]
            color = PAINT_COLORS[(i + idx) % len(PAINT_COLORS)]
            viewpoint = VIEWPOINTS[(i * 2 + idx) % len(VIEWPOINTS)]

            # 70 / 15 / 15 stratified split matching Project 1
            mod = i % 20
            if mod < 14:
                split = "train"
            elif mod < 17:
                split = "val"
            else:
                split = "test"

            fname = f"{model}_{idx:04d}.jpg"
            img = _render_synthetic_car(model, gen, body, color, viewpoint, rng)
            img.save(img_dir / fname, quality=92)

            records.append(
                {
                    "image_path": str((img_dir / fname).as_posix()),
                    "model_family": model,
                    "generation": gen,
                    "body_type": body,
                    "color": color,
                    "viewpoint": viewpoint,
                    "split": split,
                }
            )
            idx += 1

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["image_path", "model_family", "generation", "body_type", "color", "viewpoint", "split"],
        )
        writer.writeheader()
        writer.writerows(records)

    return csv_path
