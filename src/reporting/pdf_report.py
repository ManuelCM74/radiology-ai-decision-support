from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from io import BytesIO
from pathlib import Path
from typing import Dict, List, Optional, Union

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle, PageBreak, Image as RLImage
from PIL import Image
import numpy as np


@dataclass
class ReportInputs:
    organization: str
    report_date: Union[date, datetime]
    input_id: str
    prob: float
    frozen_threshold: float
    pred_frozen: Union[bool, int]
    calibration_note: str
    confounders: Dict[str, Union[float, str, bool]]
    limitations: List[str]
    llm_markdown: Optional[str] = None
    image_chw: Optional[np.ndarray] = None
    overlay_rgb: Optional[np.ndarray] = None


def build_clinical_report_pdf(
    output_path: str,
    organization: str,
    report_date: Union[date, datetime],
    input_id: str,
    prob: float,
    frozen_threshold: float,
    pred_frozen: Union[bool, int],
    calibration_note: str,
    confounders: Dict[str, Union[float, str, bool]],
    limitations: List[str],
    llm_markdown: Optional[str] = None,
    image_chw: Optional[np.ndarray] = None,
    overlay_rgb: Optional[np.ndarray] = None,
) -> None:
    inputs = ReportInputs(
        organization=organization,
        report_date=report_date,
        input_id=input_id,
        prob=prob,
        frozen_threshold=frozen_threshold,
        pred_frozen=pred_frozen,
        calibration_note=calibration_note,
        confounders=confounders,
        limitations=limitations,
        llm_markdown=llm_markdown,
        image_chw=image_chw,
        overlay_rgb=overlay_rgb,
    )
    _render_report(Path(output_path), inputs)


def _render_report(path: Path, inputs: ReportInputs) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    styles = _build_styles()
    doc = SimpleDocTemplate(
        str(path),
        pagesize=A4,
        leftMargin=2.0 * cm,
        rightMargin=2.0 * cm,
        topMargin=1.6 * cm,
        bottomMargin=1.6 * cm,
        title="Informe Clínico",
        author=inputs.organization,
    )

    story = []

    story.append(Paragraph("Informe Clínico", styles["ClinicalTitle"]))
    story.append(Spacer(1, 0.3 * cm))

    date_str = _format_date(inputs.report_date)
    header_data = [
        [
            Paragraph(f"<b>Organismo:</b> {inputs.organization}", styles["Body"]),
            Paragraph(f"<b>Fecha del informe:</b> {date_str}", styles["Body"]),
        ],
        [
            Paragraph(f"<b>Identificador:</b> {inputs.input_id}", styles["Body"]),
            Paragraph("<b>Tipo:</b> Apoyo a la decisión", styles["Body"]),
        ],
    ]
    header_table = Table(header_data, colWidths=[8.5 * cm, 8.5 * cm])
    header_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.whitesmoke),
                ("BOX", (0, 0), (-1, -1), 0.5, colors.lightgrey),
                ("INNERGRID", (0, 0), (-1, -1), 0.25, colors.lightgrey),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(header_table)
    story.append(Spacer(1, 0.4 * cm))

    sections = _extract_sections(inputs.llm_markdown) if inputs.llm_markdown else {}

    story.append(_section("Resumen", styles))
    if "Resumen" in sections:
        summary_text = _md_to_paragraph_text(sections["Resumen"])
        summary_text = _prepend_threshold_sentence(summary_text, inputs.prob, inputs.frozen_threshold)
        story.append(Paragraph(summary_text, styles["Body"]))
    else:
        summary = (
            f"Probabilidad del modelo: <b>{inputs.prob:.3f}</b>. "
            f"Umbral congelado: <b>{inputs.frozen_threshold:.3f}</b>. "
            f"Resultado: { _threshold_position(inputs.prob, inputs.frozen_threshold)}."
        )
        story.append(Paragraph(summary, styles["Body"]))
    story.append(Spacer(1, 0.25 * cm))

    story.append(_section("Interpretación del resultado", styles))
    if "Interpretación del resultado" in sections:
        interp_text = _md_to_paragraph_text(sections["Interpretación del resultado"])
        interp_text = _prepend_threshold_sentence(interp_text, inputs.prob, inputs.frozen_threshold)
        story.append(Paragraph(interp_text, styles["Body"]))
    else:
        band = _probability_band(inputs.prob, inputs.frozen_threshold)
        interp = (
            f"La puntuación indica una probabilidad <b>{band}</b> según el modelo. "
            "Este resultado es apoyo a la decisión y no constituye un diagnóstico. "
            "La probabilidad no representa un riesgo clínico real y no está calibrada."
        )
        story.append(Paragraph(interp, styles["Body"]))
        story.append(Paragraph(inputs.calibration_note, styles["BodyMuted"]))
    story.append(Spacer(1, 0.25 * cm))

    story.append(_section("Falsos positivos y falsos negativos", styles))
    if "Falsos positivos y falsos negativos" in sections:
        story.append(Paragraph(_md_to_paragraph_text(sections["Falsos positivos y falsos negativos"]), styles["Body"]))
    else:
        caveats = (
            "Pueden ocurrir falsos positivos por artefactos, dispositivos (tubos/líneas) o vistas portátiles. "
            "También pueden ocurrir falsos negativos; una puntuación baja no excluye enfermedad."
        )
        story.append(Paragraph(caveats, styles["Body"]))
        if inputs.limitations:
            items = "".join([f"<br/>• {lim}" for lim in inputs.limitations])
            story.append(Paragraph(items, styles["Body"]))
    story.append(Spacer(1, 0.25 * cm))

    story.append(_section("Comprobaciones de artefactos", styles))
    if "Comprobaciones de artefactos" in sections:
        story.append(Paragraph(_md_to_paragraph_text(sections["Comprobaciones de artefactos"]), styles["Body"]))
    else:
        conf = _confounder_block(inputs.confounders, styles)
        story.extend(conf)
    story.append(Spacer(1, 0.25 * cm))

    story.append(_section("Aviso de seguridad", styles))
    if "Aviso de seguridad" in sections:
        story.append(Paragraph(_md_to_paragraph_text(sections["Aviso de seguridad"]), styles["BodyStrong"]))
    else:
        warning = (
            "Este informe es únicamente de apoyo a la decisión. "
            "No debe utilizarse como diagnóstico ni como única base para decisiones clínicas. "
            "Use siempre el juicio clínico y la correlación con el resto de datos del paciente."
        )
        story.append(Paragraph(warning, styles["BodyStrong"]))

    story.append(Spacer(1, 0.4 * cm))
    footer = (
        f"Modelo: EfficientNet-B0 | Checkpoint: efficientnet_b0_best.pt | "
        f"Umbral: {inputs.frozen_threshold:.6f} | "
        f"Generado: {date_str}"
    )
    story.append(Paragraph(footer, styles["Footer"]))

    if inputs.image_chw is not None:
        story.append(PageBreak())
        story.append(Paragraph("Imágenes", styles["Section"]))
        story.append(Spacer(1, 0.2 * cm))
        story.extend(_image_block(inputs.image_chw, inputs.overlay_rgb))

    doc.build(story)


def _build_styles():
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="ClinicalTitle",
            parent=styles["Heading1"],
            fontSize=18,
            leading=22,
            alignment=1,
        )
    )
    styles.add(
        ParagraphStyle(
            name="Section",
            parent=styles["Heading2"],
            fontSize=12,
            leading=14,
            textColor=colors.HexColor("#1f1f1f"),
        )
    )
    styles.add(
        ParagraphStyle(
            name="Body",
            parent=styles["BodyText"],
            fontSize=10.5,
            leading=14,
        )
    )
    styles.add(
        ParagraphStyle(
            name="BodyMuted",
            parent=styles["BodyText"],
            fontSize=9.5,
            leading=12,
            textColor=colors.HexColor("#555555"),
        )
    )
    styles.add(
        ParagraphStyle(
            name="BodyStrong",
            parent=styles["BodyText"],
            fontSize=10.5,
            leading=14,
            textColor=colors.HexColor("#111111"),
        )
    )
    styles.add(
        ParagraphStyle(
            name="Footer",
            parent=styles["BodyText"],
            fontSize=8.5,
            leading=10,
            textColor=colors.HexColor("#777777"),
            alignment=1,
        )
    )
    return styles


def _section(title: str, styles) -> Paragraph:
    return Paragraph(title, styles["Section"])


def _format_date(dt: Union[date, datetime]) -> str:
    if isinstance(dt, datetime):
        return dt.date().isoformat()
    if isinstance(dt, str):
        return dt
    return dt.isoformat()


def _probability_band(prob: float, threshold: float) -> str:
    if prob < 0.2:
        return "baja"
    if prob < 0.5:
        return "baja/moderada"
    if prob < threshold:
        return "moderada"
    return "alta (por encima del umbral operativo)"


def _threshold_position(prob: float, threshold: float) -> str:
    if prob >= threshold:
        return "por encima del umbral operativo"
    return "por debajo del umbral operativo"


def _confounder_block(conf: Dict[str, Union[float, str, bool]], styles) -> List[Paragraph]:
    border = conf.get("border_mean")
    corner = conf.get("corner_mean")
    flag = conf.get("artifact_flag")
    note = conf.get("artifact_note")

    lines = []
    if border is not None:
        lines.append(f"border_mean: {float(border):.3f}")
    if corner is not None:
        lines.append(f"corner_mean: {float(corner):.3f}")

    if flag is True:
        risk = "Posible riesgo de artefacto (heurístico). Revisar manualmente."
    elif flag is False:
        risk = "Sin señales altas de artefacto según heurísticas (no concluyente)."
    else:
        risk = "Heurísticas disponibles (no concluyente)."

    if note:
        risk = f"{risk} {note}"

    body = "<br/>".join(lines + [risk])
    return [Paragraph(body, styles["Body"])]


def _prepend_threshold_sentence(text: str, prob: float, threshold: float) -> str:
    status = (
        f"La evaluación ha resultado negativa (probabilidad {prob:.3f}, "
        f"por debajo del umbral operativo de {threshold:.3f})."
        if prob < threshold
        else f"La evaluación ha resultado positiva (probabilidad {prob:.3f}, "
        f"por encima del umbral operativo de {threshold:.3f})."
    )
    return f"{status}<br/>{text}"


def _extract_sections(md_text: Optional[str]) -> Dict[str, str]:
    if not md_text:
        return {}
    sections: Dict[str, List[str]] = {}
    current = None
    for raw in md_text.splitlines():
        line = raw.strip()
        if line.startswith("## "):
            current = line[3:].strip()
            sections[current] = []
            continue
        if current:
            sections[current].append(line)
    return {k: "\n".join(v).strip() for k, v in sections.items() if v}


def _md_to_paragraph_text(text: str) -> str:
    lines = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("- "):
            lines.append(f"• {line[2:].strip()}")
        else:
            lines.append(line)
    return "<br/>".join(lines)


def _np_to_rl_image(arr: np.ndarray, width_cm: float) -> RLImage:
    arr = np.clip(arr, 0.0, 1.0)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    if arr.shape[-1] != 3:
        arr = arr[..., :3]
    img = Image.fromarray((arr * 255).astype("uint8"))
    buf = BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return RLImage(buf, width=width_cm * cm, height=width_cm * cm)


def _image_block(image_chw: np.ndarray, overlay_rgb: Optional[np.ndarray]) -> List:
    gray = image_chw.mean(axis=0)
    img_left = _np_to_rl_image(gray, width_cm=8.0)
    if overlay_rgb is not None:
        overlay = overlay_rgb.astype("float32") / 255.0
        img_right = _np_to_rl_image(overlay, width_cm=8.0)
        right_label = Paragraph("Grad-CAM", getSampleStyleSheet()["BodyText"])
    else:
        img_right = Paragraph("Grad-CAM no disponible", getSampleStyleSheet()["BodyText"])
        right_label = Paragraph("", getSampleStyleSheet()["BodyText"])

    table = Table(
        [
            [Paragraph("Original", getSampleStyleSheet()["BodyText"]), right_label],
            [img_left, img_right],
        ],
        colWidths=[8.5 * cm, 8.5 * cm],
    )
    table.setStyle(
        TableStyle(
            [
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("BOX", (0, 0), (-1, -1), 0.25, colors.lightgrey),
                ("INNERGRID", (0, 0), (-1, -1), 0.25, colors.lightgrey),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    return [table]
