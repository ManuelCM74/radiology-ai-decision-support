from __future__ import annotations

import json
import tempfile
from datetime import date
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
import sys

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline.predictor import FROZEN_THRESHOLD, Predictor
from src.reporting.pdf_report import build_clinical_report_pdf
from src.reporting.ollama import generate_llm_report_md


def load_val_thresholds() -> Optional[Dict[str, float]]:
    path = PROJECT_ROOT / "outputs" / "heuristics_val.csv"
    if not path.exists():
        return None

    import pandas as pd

    df = pd.read_csv(path)
    if not {"border_mean", "corner_mean"}.issubset(df.columns):
        return None

    return {
        "border_mean_p95": float(df["border_mean"].quantile(0.95)),
        "corner_mean_p95": float(df["corner_mean"].quantile(0.95)),
    }


def artifact_risk_from_thresholds(
    scores: Dict[str, float], thresholds: Optional[Dict[str, float]], x: np.ndarray
) -> Tuple[bool, str]:
    if thresholds is not None:
        flag = (
            scores["border_mean"] >= thresholds["border_mean_p95"]
            or scores["corner_mean"] >= thresholds["corner_mean_p95"]
        )
        note = "Using val p95 thresholds from outputs/heuristics_val.csv"
        return flag, note

    # Fallback: compare to image mean + 1.5 std
    g = x.mean(axis=0)
    mu = float(g.mean())
    sigma = float(g.std())
    thresh = mu + 1.5 * sigma
    flag = scores["border_mean"] >= thresh or scores["corner_mean"] >= thresh
    note = "Fallback heuristic: flag if border/corner mean >= image mean + 1.5*std"
    return flag, note


def main() -> None:
    st.set_page_config(page_title="RSNA Pneumonia Demo", page_icon="RSNA", layout="centered")

    st.title("RSNA Pneumonia X-ray - Decision Support Demo")
    st.warning(
        "Decision support only. Not diagnostic. Model probabilities are not calibrated (ECE ~0.25 on val/test)."
    )

    st.markdown("Upload a DICOM to run the frozen EfficientNet-B0 checkpoint.")
    uploaded = st.file_uploader("DICOM file", type=["dcm"])  # type: ignore[arg-type]

    if uploaded is None:
        st.info("Awaiting DICOM upload.")
        return

    predictor = Predictor()
    thresholds = load_val_thresholds()

    with tempfile.NamedTemporaryFile(delete=False, suffix=".dcm") as tmp:
        tmp.write(uploaded.getvalue())
        tmp_path = Path(tmp.name)

    x = predictor.preprocess_file(tmp_path)
    tmp_path.unlink(missing_ok=True)
    prob = predictor.predict_tensor(x)
    pred = int(prob >= FROZEN_THRESHOLD)
    scores = predictor.confounder_scores(x)

    st.subheader("Results")
    st.metric("Pneumonia probability", f"{prob:.4f}")
    st.write(f"Frozen threshold: {FROZEN_THRESHOLD}")
    st.write(f"Pred (frozen): {pred}")

    st.subheader("Confounder Heuristics")
    st.write(f"border_mean: {scores['border_mean']:.6f}")
    st.write(f"corner_mean: {scores['corner_mean']:.6f}")

    risk, note = artifact_risk_from_thresholds(scores, thresholds, x.numpy())
    if risk:
        st.warning(f"Artifact risk flagged. {note}")
    else:
        st.info(f"Artifact risk not flagged. {note}")

    st.subheader("Grad-CAM")
    overlay = None
    try:
        overlay = predictor.gradcam_overlay(x)
        st.image(overlay, caption="Grad-CAM overlay", clamp=True)
    except Exception:
        st.info("Grad-CAM not enabled in demo build.")

    st.subheader("Additional Warning (Notebook 05)")
    st.warning(
        "Notebook 05 findings: occasional sensitivity to border/corner artifacts and care-setting "
        "confounders (e.g., tubes/lines or portable AP acquisition cues). These heuristics are "
        "non-causal and only suggest potential artifact risk, not clinical evidence."
    )

    st.subheader("Export")
    save_metadata = st.checkbox("Save metadata JSON (no images)", value=False)
    if save_metadata:
        out_dir = PROJECT_ROOT / "outputs" / "demo"
        out_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "prob": float(prob),
            "pred_frozen": int(pred),
            "threshold": float(FROZEN_THRESHOLD),
            "border_mean": float(scores["border_mean"]),
            "corner_mean": float(scores["corner_mean"]),
        }
        out_path = out_dir / "streamlit_metadata.json"
        with open(out_path, "w") as f:
            json.dump(payload, f, indent=2)
        st.success(f"Saved metadata to {out_path}")

    st.markdown("---")
    st.write("Generate a clinician-friendly PDF report (decision support only).")
    if st.button("Generate PDF report (LLM narrative)"):
        report_dir = PROJECT_ROOT / "outputs" / "reports"
        report_dir.mkdir(parents=True, exist_ok=True)
        base_name = Path(getattr(uploaded, "name", "dicom")).stem
        report_pdf_path = report_dir / f"{base_name}_report.pdf"
        context = {
            "model": "EfficientNet-B0 (frozen checkpoint)",
            "task": "Pneumonia decision support from chest X-ray",
            "threshold_frozen": float(FROZEN_THRESHOLD),
            "probability": float(prob),
            "pred_frozen": int(pred),
            "report_date": str(date.today()),
            "calibration_note": "Probabilities are not calibrated (ECE ~0.25 on val/test).",
            "error_note": (
                "False positives can occur due to artifacts or devices (tubes/lines), "
                "portable AP views, or edge/corner text. "
                "False negatives can occur; low score does not rule out disease."
            ),
            "artifact_heuristics": {
                "border_mean": float(scores["border_mean"]),
                "corner_mean": float(scores["corner_mean"]),
                "note": note,
            },
            "usage_warning": "Decision support only. Not diagnostic. Use clinical judgment.",
        }
        try:
            llm_md = generate_llm_report_md(context)
        except Exception as exc:
            st.warning(f"LLM report failed; using default template. Error: {exc}")
            llm_md = None
        build_clinical_report_pdf(
            output_path=str(report_pdf_path),
            organization="Servicio de Radiodiagnóstico",
            report_date=date.today(),
            input_id=base_name,
            prob=float(prob),
            frozen_threshold=float(FROZEN_THRESHOLD),
            pred_frozen=int(pred),
            calibration_note="Model probabilities are not calibrated (ECE ~0.25).",
            confounders={
                "border_mean": float(scores["border_mean"]),
                "corner_mean": float(scores["corner_mean"]),
                "artifact_flag": bool(risk),
                "artifact_note": note,
            },
            limitations=[
                "Use alongside clinical context, exam and radiologist review.",
                "Not validated for triage or autonomous decisions.",
            ],
            llm_markdown=llm_md,
            image_chw=x.numpy(),
            overlay_rgb=overlay,
        )
        st.success(f"Saved PDF report to {report_pdf_path}")

    st.markdown("---")
    st.write("Generate a clinician-friendly PDF report (default template).")
    if st.button("Generate PDF report (default)"):
        report_dir = PROJECT_ROOT / "outputs" / "reports"
        report_dir.mkdir(parents=True, exist_ok=True)
        base_name = Path(getattr(uploaded, "name", "dicom")).stem
        report_pdf_path = report_dir / f"{base_name}_report_default.pdf"
        build_clinical_report_pdf(
            output_path=str(report_pdf_path),
            organization="Servicio de Radiodiagnóstico",
            report_date=date.today(),
            input_id=base_name,
            prob=float(prob),
            frozen_threshold=float(FROZEN_THRESHOLD),
            pred_frozen=int(pred),
            calibration_note="Model probabilities are not calibrated (ECE ~0.25).",
            confounders={
                "border_mean": float(scores["border_mean"]),
                "corner_mean": float(scores["corner_mean"]),
                "artifact_flag": bool(risk),
                "artifact_note": note,
            },
            limitations=[
                "Use alongside clinical context, exam and radiologist review.",
                "Not validated for triage or autonomous decisions.",
            ],
            image_chw=x.numpy(),
            overlay_rgb=overlay,
        )
        st.success(f"Saved PDF report to {report_pdf_path}")




if __name__ == "__main__":
    main()
