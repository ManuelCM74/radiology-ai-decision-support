from __future__ import annotations

import json
import urllib.request
from typing import Dict


def generate_llm_report_md(
    context: Dict,
    model: str = "llama3.1:8b",
    url: str = "http://localhost:11434/api/generate",
    timeout_s: int = 60,
) -> str:
    system = (
        "Eres un redactor de informes clínicos de apoyo a la decisión. "
        "NO debes emitir un diagnóstico. "
        "Escribe en español claro, con tono institucional (estilo Junta de Andalucía). "
        "Sé prudente, conservador y explícito en las limitaciones. "
        "Usa los datos proporcionados literalmente. "
        "No inventes métricas ni detalles del paciente."
    )

    prompt = (
        "Redacta un informe clínico breve en Markdown, dirigido a personal sanitario.\n"
        "Debe parecer un informe institucional claro (estilo administración sanitaria), con lenguaje accesible.\n"
        "Secciones obligatorias y en este orden:\n"
        "1) Título principal\n"
        "2) Encabezado (organismo, fecha del informe)\n"
        "3) Resumen\n"
        "4) Interpretación del resultado (lenguaje sencillo)\n"
        "5) Falsos positivos y falsos negativos (explicación clara)\n"
        "6) Comprobaciones de artefactos (breve)\n"
        "7) Aviso de seguridad\n\n"
        "Reglas de formato:\n"
        "- Usa exactamente estos encabezados:\n"
        "  # Informe Clínico\n"
        "  ### Organismo: <texto>\n"
        "  ### Fecha del informe: <YYYY-MM-DD>\n"
        "  ## Resumen\n"
        "  ## Interpretación del resultado\n"
        "  ## Falsos positivos y falsos negativos\n"
        "  ## Comprobaciones de artefactos\n"
        "  ## Aviso de seguridad\n"
        "- Párrafos cortos y máximo 1-2 listas con viñetas.\n"
        "- Incluye la probabilidad y el umbral congelado exactamente.\n"
        "- Indica si la probabilidad está por debajo o por encima del umbral.\n"
        "- No afirmes diagnóstico ni certeza.\n"
        "- Longitud máxima 220 palabras.\n\n"
        f"Contexto (JSON): {json.dumps(context)}"
    )

    payload = {
        "model": model,
        "prompt": prompt,
        "system": system,
        "stream": False,
    }

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data.get("response", "").strip() or "(Informe vacío)"
