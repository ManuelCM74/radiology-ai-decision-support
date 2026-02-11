from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .dicom import load_and_preprocess


class RSNAPneumoniaDataset(Dataset):
    """
    RSNA Pneumonia DICOM dataset.

    Returns: (x, y, patient_id)
      x: torch.float32, shape (3, H, W), in [0,1]
      y: torch.float32 scalar (0/1)
    """

    def __init__(
        self,
        index_df: pd.DataFrame,
        split_df: pd.DataFrame,
        transforms=None,
        preproc_summary_path: Optional[Path] = None,
    ) -> None:
        if "patientId" not in index_df.columns:
            raise ValueError("index_df must include 'patientId'.")
        if "label" not in index_df.columns:
            raise ValueError("index_df must include 'label'.")
        if "path" not in index_df.columns:
            raise ValueError("index_df must include 'path'.")
        if "patientId" not in split_df.columns:
            raise ValueError("split_df must include 'patientId'.")

        self.transforms = transforms

        self.df = (
            split_df[["patientId"]]
            .merge(index_df[["patientId", "label", "path"]], on="patientId", how="left")
            .reset_index(drop=True)
        )

        missing = self.df["path"].isna().sum()
        if missing:
            raise ValueError(f"Missing paths for {missing} patientIds in split_df.")

        if preproc_summary_path is None:
            project_root = Path(__file__).resolve().parents[2]
            preproc_summary_path = project_root / "data" / "processed" / "preprocessing_summary.json"

        with open(preproc_summary_path, "r") as f:
            summary = json.load(f)

        target_h, target_w = summary.get("target_resolution", [512, 512])
        p_low, p_high = summary.get("intensity_window_percentiles", [1, 99])

        self.target_h = int(target_h)
        self.target_w = int(target_w)
        self.p_low = float(p_low)
        self.p_high = float(p_high)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        path = Path(row["path"])
        if not path.exists():
            raise FileNotFoundError(f"Missing DICOM: {path}")

        img = load_and_preprocess(
            path=path,
            target_h=self.target_h,
            target_w=self.target_w,
            p_low=self.p_low,
            p_high=self.p_high,
        )

        # H,W -> H,W,3
        img = np.stack([img, img, img], axis=-1)

        if self.transforms is not None:
            out = self.transforms(image=img)
            img = out["image"] if isinstance(out, dict) else out

        if isinstance(img, np.ndarray):
            img = torch.from_numpy(img).permute(2, 0, 1).float()

        y = torch.tensor(float(row["label"]), dtype=torch.float32)
        pid = row["patientId"]
        return img, y, pid
