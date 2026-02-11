from __future__ import annotations

from pathlib import Path
from typing import Tuple

import pandas as pd
from sklearn.model_selection import train_test_split


def build_index_from_labels(
    labels_csv: Path,
    images_dir: Path,
) -> pd.DataFrame:
    """
    Build image-level index with schema: patientId | label | path
    label=1 if any Target==1 for that patientId.
    """
    labels_df = pd.read_csv(labels_csv)

    image_level = (
        labels_df
        .groupby("patientId")["Target"]
        .max()
        .astype(int)
        .reset_index()
        .rename(columns={"Target": "label"})
    )

    image_level["path"] = image_level["patientId"].apply(lambda pid: str(images_dir / f"{pid}.dcm"))

    # Sanity checks
    if not image_level["label"].isin([0, 1]).all():
        raise ValueError("Labels must be 0/1")

    missing = image_level[~image_level["path"].apply(lambda p: Path(p).exists())]
    if len(missing) != 0:
        raise FileNotFoundError(f"Missing DICOMs for {len(missing)} patients")

    return image_level


def save_index(index_df: pd.DataFrame, out_csv: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    index_df.to_csv(out_csv, index=False)


def make_splits(
    index_df: pd.DataFrame,
    seed: int = 42,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if abs(train_frac + val_frac + test_frac - 1.0) > 1e-6:
        raise ValueError("train/val/test fractions must sum to 1")

    # First split: train vs temp
    train_df, temp_df = train_test_split(
        index_df[["patientId", "label"]],
        test_size=(1.0 - train_frac),
        random_state=seed,
        stratify=index_df["label"],
    )

    # Second split: val vs test (split temp equally by val/test fraction)
    temp_frac = val_frac + test_frac
    val_ratio = val_frac / temp_frac if temp_frac > 0 else 0.5

    val_df, test_df = train_test_split(
        temp_df,
        test_size=(1.0 - val_ratio),
        random_state=seed,
        stratify=temp_df["label"],
    )

    # Keep only patientId columns in splits
    train_split = train_df[["patientId"]].reset_index(drop=True)
    val_split = val_df[["patientId"]].reset_index(drop=True)
    test_split = test_df[["patientId"]].reset_index(drop=True)

    return train_split, val_split, test_split


def save_splits(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    splits_dir: Path,
) -> None:
    splits_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(splits_dir / "train.csv", index=False)
    val_df.to_csv(splits_dir / "val.csv", index=False)
    test_df.to_csv(splits_dir / "test.csv", index=False)
