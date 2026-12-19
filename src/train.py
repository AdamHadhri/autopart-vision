"""Two-stage transfer learning pipeline for AutoPart-Vision (EfficientNet-B2 MTL)."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from src.database import evaluate_part_lookup_precision_at_k, init_and_seed_database
from src.dataset import (
    MultiTaskVehicleDataset,
    generate_synthetic_dataset,
    get_eval_transforms,
    get_train_transforms,
)
from src.model import AutoPartMultiTaskNet, UncertaintyWeightedMTLLoss
from src.taxonomy import HEAD_SPECS


def set_seed(seed: int = 42) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


@torch.no_grad()
def evaluate_model(
    model: AutoPartMultiTaskNet,
    loader: DataLoader,
    device: torch.device,
    active_heads: List[str],
    eval_precision_at_k: int = 5,
) -> Dict[str, float]:
    model.eval()
    all_preds: Dict[str, List[int]] = {h: [] for h in active_heads}
    all_targets: Dict[str, List[int]] = {h: [] for h in active_heads}

    for images, targets in loader:
        images = images.to(device)
        logits_dict = model(images)
        for h in active_heads:
            preds = torch.argmax(logits_dict[h], dim=1).cpu().tolist()
            all_preds[h].extend(preds)
            all_targets[h].extend(targets[h].tolist())

    metrics: Dict[str, float] = {}
    accs = []
    for h in active_heads:
        y_true_raw = np.array(all_targets[h])
        y_pred_raw = np.array(all_preds[h])
        mask = y_true_raw != -100
        if mask.sum() == 0:
            metrics[f"{h}_acc"] = 0.0
            metrics[f"{h}_f1"] = 0.0
            continue
        y_true = y_true_raw[mask]
        y_pred = y_pred_raw[mask]
        acc = float((y_true == y_pred).mean())
        f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
        metrics[f"{h}_acc"] = acc
        metrics[f"{h}_f1"] = f1
        accs.append(acc)

    metrics["mean_acc"] = float(np.mean(accs))

    # Hierarchical Part Lookup Precision@K when all 4 catalog heads are active
    required_catalog_heads = {"model_family", "generation", "body_type", "color"}
    if required_catalog_heads.issubset(set(active_heads)):
        pred_dicts = []
        gt_dicts = []
        n = len(all_preds["model_family"])
        for i in range(n):
            if all_targets["model_family"][i] == -100 or all_targets["generation"][i] == -100:
                continue
            pred_dicts.append(
                {h: HEAD_SPECS[h][all_preds[h][i]] for h in required_catalog_heads}
            )
            gt_dicts.append(
                {
                    h: (
                        "ANY"
                        if all_targets[h][i] == -100
                        else HEAD_SPECS[h][all_targets[h][i]]
                    )
                    for h in required_catalog_heads
                }
            )
        metrics[f"part_precision_at_{eval_precision_at_k}"] = evaluate_part_lookup_precision_at_k(
            pred_dicts, gt_dicts, k=eval_precision_at_k
        )

    return metrics


def train_one_epoch(
    model: AutoPartMultiTaskNet,
    criterion: UncertaintyWeightedMTLLoss,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    steps = 0

    for images, targets in loader:
        images = images.to(device)
        targets_dev = {k: v.to(device) for k, v in targets.items()}

        optimizer.zero_grad(set_to_none=True)
        logits_dict = model(images)
        loss, _ = criterion(logits_dict, targets_dev)
        loss.backward()
        optimizer.step()

        total_loss += float(loss.item())
        steps += 1

    return total_loss / max(steps, 1)


def run_training(
    csv_path: str | Path = "data/synthetic_cars/dataset.csv",
    checkpoint_path: str | Path = "checkpoints/autopart_efficientnet_b2.pth",
    stage1_epochs: int = 8,
    stage2_epochs: int = 15,
    batch_size: int = 16,
    active_heads: Optional[List[str]] = None,
    pretrained: bool = True,
    seed: int = 42,
) -> Dict[str, object]:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    init_and_seed_database()

    csv_path = Path(csv_path)
    if not csv_path.exists():
        csv_path = generate_synthetic_dataset(csv_path.parent, samples_per_model=30, seed=seed)

    df = pd.read_csv(csv_path)
    train_df = df[df["split"] == "train"]
    val_df = df[df["split"] == "val"]
    test_df = df[df["split"] == "test"]

    train_ds = MultiTaskVehicleDataset(train_df, transform=get_train_transforms())
    val_ds = MultiTaskVehicleDataset(val_df, transform=get_eval_transforms())
    test_ds = MultiTaskVehicleDataset(test_df, transform=get_eval_transforms())

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    heads = active_heads or list(HEAD_SPECS.keys())
    model = AutoPartMultiTaskNet(pretrained=pretrained, dropout_p=0.3, active_heads=heads).to(device)
    criterion = UncertaintyWeightedMTLLoss(head_names=heads, label_smoothing=0.05).to(device)

    history: List[Dict[str, float]] = []
    best_val_acc = -1.0
    best_state = copy.deepcopy(model.state_dict())

    # Stage 1: Feature Extraction (Frozen Backbone)
    model.freeze_backbone()
    s1_trainable, total_params = model.count_parameters()
    print(f"[Stage 1] Trainable params: {s1_trainable:,} / {total_params:,} ({100*s1_trainable/total_params:.2f}%)")

    opt_s1 = AdamW(
        list(filter(lambda p: p.requires_grad, model.parameters())) + list(criterion.parameters()),
        lr=1e-3,
        weight_decay=1e-4,
    )
    sched_s1 = CosineAnnealingLR(opt_s1, T_max=max(stage1_epochs, 1))

    for epoch in range(1, stage1_epochs + 1):
        train_loss = train_one_epoch(model, criterion, train_loader, opt_s1, device)
        sched_s1.step()
        val_metrics = evaluate_model(model, val_loader, device, heads)
        val_metrics["epoch"] = epoch
        val_metrics["stage"] = 1
        val_metrics["train_loss"] = train_loss
        history.append(val_metrics)
        print(
            f"  S1 Epoch {epoch}/{stage1_epochs} | loss={train_loss:.4f} | "
            f"val_mean_acc={val_metrics['mean_acc']:.2%} | "
            f"model={val_metrics['model_family_acc']:.2%}"
        )
        if val_metrics["mean_acc"] > best_val_acc:
            best_val_acc = val_metrics["mean_acc"]
            best_state = copy.deepcopy(model.state_dict())

    # Stage 2: Full Fine-Tuning (All parameters unfrozen)
    model.unfreeze_backbone()
    s2_trainable, _ = model.count_parameters()
    print(f"[Stage 2] Trainable params: {s2_trainable:,} / {total_params:,} ({100*s2_trainable/total_params:.2f}%)")

    opt_s2 = AdamW(
        list(model.parameters()) + list(criterion.parameters()),
        lr=2e-4,
        weight_decay=1e-4,
    )
    sched_s2 = CosineAnnealingLR(opt_s2, T_max=max(stage2_epochs, 1))

    for epoch in range(1, stage2_epochs + 1):
        train_loss = train_one_epoch(model, criterion, train_loader, opt_s2, device)
        sched_s2.step()
        val_metrics = evaluate_model(model, val_loader, device, heads)
        val_metrics["epoch"] = stage1_epochs + epoch
        val_metrics["stage"] = 2
        val_metrics["train_loss"] = train_loss
        history.append(val_metrics)
        print(
            f"  S2 Epoch {epoch}/{stage2_epochs} | loss={train_loss:.4f} | "
            f"val_mean_acc={val_metrics['mean_acc']:.2%} | "
            f"model={val_metrics['model_family_acc']:.2%}"
        )
        if val_metrics["mean_acc"] > best_val_acc:
            best_val_acc = val_metrics["mean_acc"]
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    test_metrics = evaluate_model(model, test_loader, device, heads)
    print(f"[Test Best] {json.dumps({k: round(v, 4) for k, v in test_metrics.items()})}")

    ckpt_path = Path(checkpoint_path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "head_specs": {h: HEAD_SPECS[h] for h in heads},
            "active_heads": heads,
            "best_val_mean_acc": best_val_acc,
            "test_metrics": test_metrics,
            "history": history,
        },
        ckpt_path,
    )
    print(f"Saved checkpoint to {ckpt_path}")

    return {
        "checkpoint": str(ckpt_path),
        "best_val_mean_acc": best_val_acc,
        "test_metrics": test_metrics,
        "history": history,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train AutoPart-Vision Multi-Task EfficientNet-B2")
    parser.add_argument("--csv", type=str, default="data/synthetic_cars/dataset.csv")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/autopart_efficientnet_b2.pth")
    parser.add_argument("--epochs-s1", type=int, default=8)
    parser.add_argument("--epochs-s2", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--quick", action="store_true", help="Fast smoke-test run (2+3 epochs)")
    args = parser.parse_args()

    s1 = 2 if args.quick else args.epochs_s1
    s2 = 3 if args.quick else args.epochs_s2

    run_training(
        csv_path=args.csv,
        checkpoint_path=args.checkpoint,
        stage1_epochs=s1,
        stage2_epochs=s2,
        batch_size=args.batch_size,
        pretrained=not args.no_pretrained,
    )


if __name__ == "__main__":
    main()
