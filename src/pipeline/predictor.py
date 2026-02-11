from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
import torch

from ..data.dicom import load_and_preprocess
from ..data.transforms import get_eval_transforms
from ..gradcam import gradcam_single
from ..models.efficientnet import build_efficientnet_b0
from ..utils import get_device, get_project_root

FROZEN_THRESHOLD = 0.8489854335784912
DEFAULT_CKPT_REL = Path("notebooks/outputs/models/efficientnet_b0_best.pt")


class Predictor:
    """
    Inference helper for the frozen EfficientNet-B0 checkpoint.

    Decision support only. Not diagnostic. Probabilities are not calibrated.
    """

    def __init__(
        self,
        ckpt_path: Optional[Union[str, Path]] = None,
        device: str = "auto",
        index_csv: Optional[Union[str, Path]] = None,
    ) -> None:
        self.project_root = get_project_root()
        self.ckpt_path = self._resolve_ckpt(ckpt_path)
        self.device = self._resolve_device(device)
        self.eval_transforms = get_eval_transforms()
        self._load_preproc_summary()
        self._build_model()
        self._patient_id_map = self._load_patient_id_map(index_csv)

    def _resolve_ckpt(self, ckpt_path: Optional[Union[str, Path]]) -> Path:
        if ckpt_path is None:
            return (self.project_root / DEFAULT_CKPT_REL).resolve()
        return Path(ckpt_path).expanduser().resolve()

    def _resolve_device(self, device: str) -> torch.device:
        device = device.lower().strip()
        if device == "auto":
            return get_device()
        if device == "cpu":
            return torch.device(device)
        if device == "mps":
            if not torch.backends.mps.is_available():
                raise RuntimeError("Requested MPS device but MPS is not available.")
            return torch.device(device)
        if device == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("Requested CUDA device but CUDA is not available.")
            return torch.device(device)
        raise ValueError(f"Unknown device: {device}")

    def _load_preproc_summary(self) -> None:
        summary_path = self.project_root / "data" / "processed" / "preprocessing_summary.json"
        if not summary_path.exists():
            raise FileNotFoundError(f"Missing preprocessing summary: {summary_path}")
        with open(summary_path, "r") as f:
            summary = json.load(f)

        target_h, target_w = summary.get("target_resolution", [512, 512])
        p_low, p_high = summary.get("intensity_window_percentiles", [1, 99])

        self.target_h = int(target_h)
        self.target_w = int(target_w)
        self.p_low = float(p_low)
        self.p_high = float(p_high)

    def _build_model(self) -> None:
        if not self.ckpt_path.exists():
            raise FileNotFoundError(f"Missing checkpoint: {self.ckpt_path}")

        model = build_efficientnet_b0(pretrained=False, num_classes=1)
        ckpt = torch.load(self.ckpt_path, map_location="cpu")
        state = ckpt.get("model_state_dict", ckpt)
        model.load_state_dict(state, strict=True)
        model.eval()
        self.model = model.to(self.device)

    def _load_patient_id_map(self, index_csv: Optional[Union[str, Path]]) -> Dict[str, str]:
        if index_csv is None:
            return {}
        path = Path(index_csv).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"index_csv not found: {path}")

        import pandas as pd

        df = pd.read_csv(path)
        if "patientId" not in df.columns:
            return {}
        mapping: Dict[str, str] = {}
        if "path" in df.columns:
            for _, row in df[["patientId", "path"]].dropna().iterrows():
                mapping[str(Path(row["path"]).resolve())] = str(row["patientId"])
                mapping[Path(row["path"]).stem] = str(row["patientId"])
        else:
            for pid in df["patientId"].dropna().unique().tolist():
                mapping[str(pid)] = str(pid)
        return mapping

    def preprocess_file(self, path: Union[str, Path]) -> torch.Tensor:
        """
        Load DICOM and apply frozen preprocessing.

        Returns: torch.float32 tensor (3, 512, 512) in [0,1]
        """
        path = Path(path)
        img = load_and_preprocess(
            path=path,
            target_h=self.target_h,
            target_w=self.target_w,
            p_low=self.p_low,
            p_high=self.p_high,
        )

        img = np.stack([img, img, img], axis=-1)
        out = self.eval_transforms(image=img)
        img_t = out["image"] if isinstance(out, dict) else out

        if isinstance(img_t, np.ndarray):
            img_t = torch.from_numpy(img_t).permute(2, 0, 1)

        return img_t.float()

    def predict_tensor(self, x: torch.Tensor) -> float:
        """Return probability in [0,1] for a preprocessed tensor."""
        if x.dim() == 3:
            x = x.unsqueeze(0)
        x = x.float().to(self.device)
        with torch.no_grad():
            logits = self.model(x)[:, 0]
            prob = torch.sigmoid(logits).detach().cpu().item()
        return float(prob)

    def predict_file(self, path: Union[str, Path], threshold: float = FROZEN_THRESHOLD) -> Dict[str, Any]:
        """
        Run inference on a DICOM file.

        Returns dict with keys: patientId (optional), path, prob, pred_frozen,
        threshold, model_ckpt, warnings.
        """
        path = Path(path)
        x = self.preprocess_file(path)
        prob = self.predict_tensor(x)
        pred = int(prob >= threshold)

        return {
            **self._patient_id_payload(path),
            "path": str(path),
            "prob": float(prob),
            "pred_frozen": int(pred),
            "threshold": float(threshold),
            "model_ckpt": str(self.ckpt_path),
            "warnings": self._warnings(),
        }

    def confounder_scores(self, x: torch.Tensor) -> Dict[str, float]:
        """Compute simple border/corner mean heuristics (Notebook 05)."""
        g = x.float().mean(dim=0)  # (H,W)
        h, w = g.shape
        border_frac = 0.06
        corner_frac = 0.10
        b = int(round(min(h, w) * border_frac))
        c = int(round(min(h, w) * corner_frac))

        top = g[:b, :]
        bot = g[h - b :, :]
        left = g[:, :b]
        right = g[:, w - b :]
        border_mean = torch.cat(
            [top.reshape(-1), bot.reshape(-1), left.reshape(-1), right.reshape(-1)],
            dim=0,
        ).mean()

        tl = g[:c, :c]
        tr = g[:c, w - c :]
        bl = g[h - c :, :c]
        br = g[h - c :, w - c :]
        corner_mean = torch.cat(
            [tl.reshape(-1), tr.reshape(-1), bl.reshape(-1), br.reshape(-1)],
            dim=0,
        ).mean()

        return {
            "border_mean": float(border_mean.item()),
            "corner_mean": float(corner_mean.item()),
        }

    def gradcam_overlay(self, x: torch.Tensor, alpha: float = 0.35) -> np.ndarray:
        """
        Return RGB Grad-CAM overlay as uint8 array (H,W,3).
        """
        target_layer = getattr(self.model, "features", None)
        if target_layer is None:
            raise RuntimeError("Grad-CAM target layer not found for this model.")
        target_layer = target_layer[-1]

        cam_hw, _ = gradcam_single(self.model, target_layer, x, self.device)

        gray = x.float().mean(dim=0).detach().cpu().numpy()
        gray = np.clip(gray, 0.0, 1.0)

        heat = (cam_hw * 255).astype(np.uint8)
        import cv2

        heat = cv2.applyColorMap(heat, cv2.COLORMAP_JET)
        heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)

        gray_rgb = np.stack([gray, gray, gray], axis=-1)
        overlay = (1 - alpha) * gray_rgb + alpha * (heat.astype(np.float32) / 255.0)
        overlay = np.clip(overlay * 255.0, 0, 255).astype(np.uint8)
        return overlay

    def _patient_id_payload(self, path: Path) -> Dict[str, str]:
        if self._patient_id_map:
            resolved = self._patient_id_map.get(str(path.resolve()))
            if resolved is None:
                resolved = self._patient_id_map.get(path.stem)
            if resolved is not None:
                return {"patientId": str(resolved)}
        return {"patientId": path.stem}

    @staticmethod
    def _warnings() -> List[str]:
        return [
            "Decision support only. Not diagnostic.",
            "Probabilities are not calibrated (ECE ~0.25 on val/test).",
            "Threshold is frozen; do not retune on test data.",
        ]
