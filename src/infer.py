from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Iterable, List, Optional

import numpy as np
from datetime import date

from .pipeline.predictor import DEFAULT_CKPT_REL, FROZEN_THRESHOLD, Predictor
from .reporting import build_clinical_report_pdf
from .utils import get_project_root

LOGGER = logging.getLogger("rsna_infer")


def iter_dicom_files(path: Path) -> List[Path]:
    if path.is_file():
        return [path]
    files = [p for p in path.rglob("*") if p.is_file() and p.suffix.lower() == ".dcm"]
    return sorted(files)


def save_json(path: Path, payload: dict) -> None:
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)


def save_csv(path: Path, rows: List[dict]) -> None:
    import pandas as pd

    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)


def _write_overlay(overlay: np.ndarray, path: Path) -> None:
    import cv2

    path.parent.mkdir(parents=True, exist_ok=True)
    bgr = cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(path), bgr)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="RSNA Pneumonia inference (decision support only)")
    default_ckpt = str((get_project_root() / DEFAULT_CKPT_REL).resolve())
    parser.add_argument("--ckpt", type=str, default=default_ckpt, help="Checkpoint path")
    parser.add_argument("--input", type=str, required=True, help="DICOM file or directory")
    parser.add_argument("--index_csv", type=str, default=None, help="Optional index CSV for patientId mapping")
    parser.add_argument(
        "--threshold",
        type=float,
        default=FROZEN_THRESHOLD,
        help="Frozen clinical threshold (do not tune)",
    )
    parser.add_argument("--out", type=str, required=True, help="Output directory")
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "mps", "cuda"],
        help="Device selection",
    )
    parser.add_argument(
        "--save_json",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Save JSON outputs",
    )
    parser.add_argument(
        "--save_csv",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Save CSV outputs",
    )
    parser.add_argument(
        "--gradcam",
        action="store_true",
        help="Save Grad-CAM overlays (if supported)",
    )
    parser.add_argument(
        "--report-pdf",
        action="store_true",
        help="Save clinician-friendly PDF report (decision support only)",
    )
    parser.add_argument(
        "--report-org",
        type=str,
        default="Servicio de Radiodiagnóstico",
        help="Organization name for PDF report",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    parser = build_parser()
    args = parser.parse_args(argv)

    input_path = Path(args.input).expanduser().resolve()
    out_dir = Path(args.out).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    predictor = Predictor(ckpt_path=args.ckpt, device=args.device, index_csv=args.index_csv)

    files = iter_dicom_files(input_path)
    if not files:
        LOGGER.error("No DICOM files found under %s", input_path)
        return 1

    results: List[dict] = []
    json_dir = out_dir / "json"
    overlay_dir = out_dir / "gradcam"
    report_dir = out_dir / "reports"

    for path in files:
        record = predictor.predict_file(path, threshold=args.threshold)
        results.append(record)
        x = None
        overlay = None

        if args.save_json:
            json_dir.mkdir(parents=True, exist_ok=True)
            save_json(json_dir / f"{path.stem}.json", record)

        if args.gradcam:
            try:
                x = predictor.preprocess_file(path)
                overlay = predictor.gradcam_overlay(x)
                _write_overlay(overlay, overlay_dir / f"{path.stem}.png")
            except Exception as exc:  # pragma: no cover - best-effort visualization
                LOGGER.warning("Grad-CAM failed for %s: %s", path, exc)

        if args.report_pdf:
            try:
                if x is None:
                    x = predictor.preprocess_file(path)
                scores = predictor.confounder_scores(x)
                artifact_flag, artifact_note = _artifact_flag_from_tensor(x, scores)
                build_clinical_report_pdf(
                    output_path=str(report_dir / f"{path.stem}_report.pdf"),
                    organization=args.report_org,
                    report_date=date.today(),
                    input_id=record.get("patientId") or path.stem,
                    prob=float(record["prob"]),
                    frozen_threshold=float(record["threshold"]),
                    pred_frozen=int(record["pred_frozen"]),
                    calibration_note="Model probabilities are not calibrated (ECE ~0.25).",
                    confounders={
                        "border_mean": float(scores["border_mean"]),
                        "corner_mean": float(scores["corner_mean"]),
                        "artifact_flag": bool(artifact_flag),
                        "artifact_note": artifact_note,
                    },
                    limitations=[
                        "Use alongside clinical context, exam and radiologist review.",
                        "Not validated for triage or autonomous decisions.",
                    ],
                    image_chw=x.detach().cpu().numpy(),
                    overlay_rgb=overlay if overlay is not None else None,
                )
            except Exception as exc:  # pragma: no cover - report is optional
                LOGGER.warning("PDF report failed for %s: %s", path, exc)

    if input_path.is_file():
        if args.save_json:
            save_json(out_dir / "prediction.json", results[0])
    else:
        if args.save_csv:
            save_csv(out_dir / "predictions.csv", results)

    LOGGER.info("Wrote outputs to %s", out_dir)
    return 0


def _artifact_flag_from_tensor(x, scores):
    g = x.float().mean(dim=0)
    mu = float(g.mean().item())
    sigma = float(g.std().item())
    thresh = mu + 1.5 * sigma
    border = float(scores.get("border_mean", 0.0))
    corner = float(scores.get("corner_mean", 0.0))
    flag = border >= thresh or corner >= thresh
    note = "Heurística: flag si border/corner mean >= media + 1.5*std."
    return flag, note


if __name__ == "__main__":
    raise SystemExit(main())
