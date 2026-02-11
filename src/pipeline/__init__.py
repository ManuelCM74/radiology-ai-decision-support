from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import pandas as pd
import torch
from torch.utils.data import DataLoader

from ..utils import get_project_root, seed_everything, get_device
from ..data.splits import build_index_from_labels, save_index, make_splits, save_splits
from ..data.dataset import RSNAPneumoniaDataset
from ..data.transforms import get_train_transforms, get_eval_transforms
from ..models.resnet_baseline import build_resnet18
from ..models.efficientnet import build_efficientnet_b0
from ..train import train_classifier
from ..metrics import evaluate_binary_classifier


def prepare_data(seed: int = 42) -> Dict[str, Path]:
    """Build index.csv and splits if missing; returns key paths."""
    root = get_project_root()
    data_dir = root / "data"
    raw_dir = data_dir / "raw" / "rsna"
    processed_dir = data_dir / "processed"
    splits_dir = data_dir / "splits"

    labels_csv = raw_dir / "stage_2_train_labels.csv"
    images_dir = raw_dir / "stage_2_train_images"
    preproc_summary = processed_dir / "preprocessing_summary.json"

    index_csv = processed_dir / "index.csv"

    if not index_csv.exists():
        index_df = build_index_from_labels(labels_csv, images_dir)
        save_index(index_df, index_csv)

    # Create splits only if missing
    if not (splits_dir / "train.csv").exists():
        index_df = pd.read_csv(index_csv)
        train_df, val_df, test_df = make_splits(index_df, seed=seed)
        save_splits(train_df, val_df, test_df, splits_dir)

    return {
        "project_root": root,
        "data_dir": data_dir,
        "processed_dir": processed_dir,
        "splits_dir": splits_dir,
        "preproc_summary": preproc_summary,
        "index_csv": index_csv,
    }


def build_dataloaders(
    batch_size: int = 16,
    num_workers: int = 0,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader, DataLoader, Dict]:
    paths = prepare_data(seed=seed)

    index_df = pd.read_csv(paths["index_csv"])
    train_df = pd.read_csv(paths["splits_dir"] / "train.csv")
    val_df = pd.read_csv(paths["splits_dir"] / "val.csv")
    test_df = pd.read_csv(paths["splits_dir"] / "test.csv")

    train_ds = RSNAPneumoniaDataset(index_df, train_df, transforms=get_train_transforms())
    val_ds = RSNAPneumoniaDataset(index_df, val_df, transforms=get_eval_transforms())
    test_ds = RSNAPneumoniaDataset(index_df, test_df, transforms=get_eval_transforms())

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=False,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
    )

    return train_loader, val_loader, test_loader, paths


def run_baseline_resnet18(
    batch_size: int = 16,
    num_workers: int = 0,
    seed: int = 42,
    max_epochs: int = 1,
) -> Dict:
    seed_everything(seed)
    train_loader, val_loader, test_loader, paths = build_dataloaders(
        batch_size=batch_size,
        num_workers=num_workers,
        seed=seed,
    )

    device = get_device()
    model = build_resnet18(pretrained=True, num_classes=1).to(device)

    config = {
        "model_name": "baseline_resnet18",
        "learning_rate": 3e-4,
        "weight_decay": 1e-4,
        "num_epochs": max_epochs,
        "use_pos_weight": False,
    }

    outputs_dir = paths["project_root"] / "notebooks" / "outputs"
    best_path, best_auc, summary = train_classifier(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config,
        device=device,
        outputs_dir=outputs_dir,
    )

    # Evaluate on test
    model.load_state_dict(torch.load(best_path, map_location=device)["model_state_dict"])
    model.eval()

    y_true = []
    y_logits = []
    with torch.no_grad():
        for x, y, _ in test_loader:
            x = x.to(device)
            logits = model(x)[:, 0].cpu().numpy().ravel().tolist()
            y_logits.extend(logits)
            y_true.extend(y.numpy().tolist())

    test_metrics = evaluate_binary_classifier(
        labels=pd.Series(y_true).to_numpy(),
        logits=pd.Series(y_logits).to_numpy(),
        target_specificity=0.90,
    )

    out = {
        "best_auc": best_auc,
        "best_checkpoint": str(best_path),
        "test_metrics": test_metrics,
        "summary": summary,
    }

    return out


def run_efficientnet_b0(
    batch_size: int = 16,
    num_workers: int = 0,
    seed: int = 42,
    num_epochs: int = 10,
) -> Dict:
    seed_everything(seed)
    train_loader, val_loader, test_loader, paths = build_dataloaders(
        batch_size=batch_size,
        num_workers=num_workers,
        seed=seed,
    )

    # Compute pos_weight from train split
    index_df = pd.read_csv(paths["index_csv"])
    train_df = pd.read_csv(paths["splits_dir"] / "train.csv")
    train_l = train_df.merge(index_df[["patientId", "label"]], on="patientId", how="left")
    pos = int(train_l["label"].sum())
    neg = int(len(train_l) - pos)
    pos_weight = (neg / pos) if pos > 0 else 1.0

    config = {
        "model_name": "efficientnet_b0",
        "pretrained": True,
        "learning_rate": 3e-4,
        "weight_decay": 1e-4,
        "batch_size": batch_size,
        "num_epochs": num_epochs,
        "seed": seed,
        "use_pos_weight": True,
        "pos_weight": float(pos_weight),
        "scheduler_mode": "max",
        "scheduler_factor": 0.5,
        "scheduler_patience": 2,
        "target_specificity": 0.90,
    }

    device = get_device()
    model = build_efficientnet_b0(pretrained=True, num_classes=1).to(device)

    outputs_dir = paths["project_root"] / "notebooks" / "outputs"
    best_path, best_auc, summary = train_classifier(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config,
        device=device,
        outputs_dir=outputs_dir,
    )

    # Evaluate on val and test
    def eval_loader(loader):
        y_true = []
        y_logits = []
        model.eval()
        with torch.no_grad():
            for x, y, _ in loader:
                x = x.to(device)
                logits = model(x)[:, 0].cpu().numpy().ravel().tolist()
                y_logits.extend(logits)
                y_true.extend(y.numpy().tolist())
        return evaluate_binary_classifier(
            labels=pd.Series(y_true).to_numpy(),
            logits=pd.Series(y_logits).to_numpy(),
            target_specificity=0.90,
        )

    model.load_state_dict(torch.load(best_path, map_location=device)["model_state_dict"])

    val_metrics = eval_loader(val_loader)
    test_metrics = eval_loader(test_loader)

    metrics_path = outputs_dir / "metrics_efficientnet_b0_val_test.json"
    with metrics_path.open("w") as f:
        json.dump(
            {
                "val": val_metrics,
                "test": test_metrics,
                "checkpoint": str(best_path),
                "config": config,
            },
            f,
            indent=2,
        )

    return {
        "best_auc": best_auc,
        "best_checkpoint": str(best_path),
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "metrics_path": str(metrics_path),
        "summary": summary,
    }
