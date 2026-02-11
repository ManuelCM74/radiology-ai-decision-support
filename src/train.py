from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .metrics import sensitivity_at_specificity


def train_one_epoch(model, loader, criterion, optimizer, device) -> float:
    model.train()
    running_loss = 0.0
    n = 0

    for bx, by, _ in tqdm(loader, desc="train", leave=False):
        bx = bx.to(device)
        by = by.to(device)

        optimizer.zero_grad(set_to_none=True)

        logits = model(bx)[:, 0]
        loss = criterion(logits, by)

        loss.backward()
        optimizer.step()

        bs = bx.size(0)
        running_loss += float(loss.item()) * bs
        n += bs

    return running_loss / max(n, 1)


@torch.no_grad()
def validate(model, loader, device) -> Dict[str, np.ndarray | float]:
    model.eval()
    all_probs = []
    all_labels = []

    for bx, by, _ in loader:
        bx = bx.to(device)
        logits = model(bx)[:, 0]
        probs = torch.sigmoid(logits).detach().cpu().numpy()
        labels = by.detach().cpu().numpy()

        all_probs.append(probs)
        all_labels.append(labels)

    all_probs = np.concatenate(all_probs, axis=0)
    all_labels = np.concatenate(all_labels, axis=0).astype(np.int32)

    auc = float(
        __import__("sklearn.metrics").metrics.roc_auc_score(all_labels, all_probs)
    )

    return {
        "auc": auc,
        "probs": all_probs,
        "labels": all_labels,
    }


def train_classifier(
    model,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: Dict,
    device: torch.device,
    outputs_dir: Path,
) -> Tuple[Path, float, Dict]:
    """
    Train with ReduceLROnPlateau, save best checkpoint and history.
    Returns (best_path, best_auc, summary).
    """
    outputs_dir.mkdir(parents=True, exist_ok=True)
    models_dir = outputs_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    if config.get("use_pos_weight", False):
        pw = torch.tensor([config["pos_weight"]], dtype=torch.float32, device=device)
        criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pw)
    else:
        criterion = torch.nn.BCEWithLogitsLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"],
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode=config.get("scheduler_mode", "max"),
        factor=config.get("scheduler_factor", 0.5),
        patience=config.get("scheduler_patience", 2),
    )

    final_epochs = int(config.get("num_epochs", 10))
    target_spec = float(config.get("target_specificity", 0.90))

    best_auc = -1.0
    best_path = None
    history = []

    for epoch in range(1, final_epochs + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_out = validate(model, val_loader, device)

        sens, op = sensitivity_at_specificity(
            val_out["labels"], val_out["probs"], target_specificity=target_spec
        )

        scheduler.step(val_out["auc"])

        epoch_rec = {
            "epoch": epoch,
            "train_loss": float(train_loss),
            "val_auc": float(val_out["auc"]),
            "val_sens_at_spec": float(sens),
            "val_op_point": op,
            "lr": float(optimizer.param_groups[0]["lr"]),
        }
        history.append(epoch_rec)

        if epoch_rec["val_auc"] > best_auc:
            best_auc = epoch_rec["val_auc"]
            best_path = models_dir / f"{config['model_name']}_best.pt"
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": config,
                    "epoch": epoch,
                    "best_val_auc": best_auc,
                },
                best_path,
            )

    hist_path = outputs_dir / f"train_history_{config['model_name']}.json"
    with open(hist_path, "w") as f:
        json.dump(history, f, indent=2)

    summary = {
        "best_auc": float(best_auc),
        "best_path": str(best_path) if best_path else None,
        "history_path": str(hist_path),
    }
    return best_path, best_auc, summary
