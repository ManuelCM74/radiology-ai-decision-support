from pathlib import Path
from datetime import date

import pytest

reportlab = pytest.importorskip("reportlab")

from src.reporting.pdf_report import build_clinical_report_pdf


def test_build_clinical_report_pdf(tmp_path: Path) -> None:
    out = tmp_path / "report.pdf"
    build_clinical_report_pdf(
        output_path=str(out),
        organization="Servicio de Radiodiagnóstico",
        report_date=date(2026, 2, 10),
        input_id="test-id",
        prob=0.1234,
        frozen_threshold=0.8489854335784912,
        pred_frozen=0,
        calibration_note="Model probabilities are not calibrated (ECE ~0.25).",
        confounders={
            "border_mean": 0.12,
            "corner_mean": 0.08,
            "artifact_flag": False,
            "artifact_note": "Heurística de ejemplo.",
        },
        limitations=["Limitación de prueba."],
    )
    assert out.exists()
    assert out.stat().st_size > 0
