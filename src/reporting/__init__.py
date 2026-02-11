from .ollama import generate_llm_report_md

try:  # Optional dependency: reportlab
    from .pdf_report import build_clinical_report_pdf
except Exception as exc:  # pragma: no cover - optional dependency
    def build_clinical_report_pdf(*args, **kwargs):  # type: ignore[no-redef]
        raise ImportError(
            "build_clinical_report_pdf requires 'reportlab'. Install it first."
        ) from exc

__all__ = ["generate_llm_report_md", "build_clinical_report_pdf"]
