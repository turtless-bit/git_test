#!/usr/bin/env python3
"""
REPARADOR DE INTEGRIDAD UNMSM
- Diseñado para ejecutarse DESPUÉS del detector de incompletitud.
- Repara preguntas marcadas con _INCOMPLETA=true, huecos numéricos y casos referenciales mal asignados.
- Valida secuencia creciente y continuidad (sin saltos) de preguntas.
"""

import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import fitz  # PyMuPDF
from PIL import Image
from google import genai
from google.genai import types


class Config:
    GEMINI_API_KEY = "REEMPLAZAR_CON_API_KEY"

    # Entrada: salida del detector de incompletitud
    CARPETA_JSON_ENTRADA = Path("/home/qwe/mi_proyecto_db/EXTRACTOR_OUTPUT_MARCADO")
    CARPETA_PDFS = Path("/home/qwe/mi_proyecto_db/EXAMENES")
    CARPETA_CORREGIDOS = Path("/home/qwe/mi_proyecto_db/PREGUNTAS_CORREGIDAS")

    DPI = 300
    MAX_PAGE_SEARCH_DELTA = 2


class ReparadorIntegridad:
    def __init__(self, api_key: str):
        self.client = genai.Client(api_key=api_key)

    def _normalizar_numero(self, valor) -> Optional[int]:
        try:
            if valor is None:
                return None
            return int(valor)
        except (TypeError, ValueError):
            return None

    def _construir_mapa_existentes(self, data: List[Dict]) -> Dict[int, Dict]:
        existentes: Dict[int, Dict] = {}
        for p in data:
            n = self._normalizar_numero(p.get("N° PREGUNTA"))
            if n is not None:
                existentes[n] = p
        return existentes

    def _rangos_y_huecos(self, existentes: Dict[int, Dict]) -> Tuple[int, int, List[int]]:
        min_p, max_p = min(existentes.keys()), max(existentes.keys())
        huecos = [n for n in range(min_p, max_p + 1) if n not in existentes]
        return min_p, max_p, huecos

    def _es_referencial_incompleta(self, pregunta: Dict) -> bool:
        """Heurística para detectar asignaciones incompletas no marcadas por el detector."""
        enunciado = (pregunta.get("ENUNCIADO") or "").strip()
        if not enunciado:
            return True

        patrones = [
            r"\bseg[uú]n el texto\b",
            r"\bseg[uú]n el texto\s+[a-z0-9]\b",
            r"\bdel texto\b",
            r"\bambos textos\b",
            r"\btexto\s+[ab]\b",
            r"\bdel fragmento\b",
            r"\bde acuerdo al texto\b",
            r"\ba partir del texto\b",
        ]
        tiene_referencia = any(re.search(p, enunciado, flags=re.IGNORECASE) for p in patrones)
        if not tiene_referencia:
            return False

        # Si parece solo la "pregunta suelta" sin bloque contextual, marcamos para reparación.
        tiene_bloque = "\n" in enunciado or len(enunciado) >= 220
        return not tiene_bloque

    def _requiere_reparacion(self, p: Optional[Dict], n: int, huecos: set) -> Tuple[bool, str]:
        if n in huecos or not p:
            return True, "hueco_numeracion"

        if p.get("_INCOMPLETA") is True:
            return True, "marcada_incompleta"

        if self._es_referencial_incompleta(p):
            return True, "referencia_sin_contexto"

        return False, "ok"

    def _render_paginas_unidas(self, pdf_path: Path, pagina: int):
        doc = fitz.open(pdf_path)
        idx = max(pagina - 1, 0)
        idx = min(idx, len(doc) - 1)

        p1 = doc[idx].get_pixmap(dpi=Config.DPI)
        img1 = Image.frombytes("RGB", [p1.width, p1.height], p1.samples)

        img_final = img1
        if idx + 1 < len(doc):
            p2 = doc[idx + 1].get_pixmap(dpi=Config.DPI)
            img2 = Image.frombytes("RGB", [p2.width, p2.height], p2.samples)
            alto_total = img1.height + img2.height + 60
            img_final = Image.new("RGB", (max(img1.width, img2.width), alto_total), (255, 255, 255))
            img_final.paste(img1, (0, 0))
            img_final.paste(img2, (0, img1.height + 60))

        doc.close()
        return img_final

    def _prompt_extraccion(self, n_pregunta: int, materia: str, pista_previa: str = "") -> str:
        return f"""
TASK: Extract ONLY question #{n_pregunta} for subject "{materia}" from the merged image pages.

CRITICAL GOAL:
Return a COMPLETE, self-contained question only.
If the question depends on introductory text, poem, dialogue, statements (I, II, III), table columns, or figure references,
include that required content inside ENUNCIADO and/or GRAFICO.

ANTI-MISASSIGNMENT RULES:
- Do NOT return another question number.
- Do NOT return only the short interrogative line if it references external text.
- If stem says "Del texto..." or "Según el texto...", include the relevant text block in ENUNCIADO.
- Keep question numbering exact: N° PREGUNTA must be {n_pregunta}.

CONTEXT HINT (optional):
{pista_previa}

STRICT OUTPUT RULES:
1) OUTPUT EXACTLY ONE JSON OBJECT (not a list, not markdown).
2) ENUNCIADO must start at the question number and end right before option A).
3) OPCIONES must contain exactly 5 items (A-E), preserving original text.
4) If a figure/table/diagram is required, describe it in GRAFICO; otherwise set GRAFICO to null.

REQUIRED JSON FORMAT:
{{
  "N° PREGUNTA": {n_pregunta},
  "MATERIA": "{materia}",
  "ENUNCIADO": "...",
  "GRAFICO": null,
  "OPCIONES": ["A) ...", "B) ...", "C) ...", "D) ...", "E) ..."]
}}
"""

    def _validar_respuesta_ia(self, data: Dict, n_pregunta: int) -> bool:
        if not isinstance(data, dict):
            return False
        n_resp = self._normalizar_numero(data.get("N° PREGUNTA"))
        if n_resp is not None and n_resp != n_pregunta:
            return False

        enunciado = (data.get("ENUNCIADO") or "").strip()
        opciones = data.get("OPCIONES")

        if len(enunciado) < 20:
            return False
        if not isinstance(opciones, list) or len(opciones) != 5:
            return False

        data_aux = {"ENUNCIADO": enunciado}
        if self._es_referencial_incompleta(data_aux):
            return False

        return True

    def solicitar_ia(self, n_pregunta: int, pagina_base: int, pdf_path: Path, materia: str, pista_previa: str = "") -> Optional[Dict]:
        """Reintenta extracción en páginas cercanas para reducir errores de asignación."""
        offsets = [0]
        for d in range(1, Config.MAX_PAGE_SEARCH_DELTA + 1):
            offsets.extend([d, -d])

        for offset in offsets:
            pagina = max(1, pagina_base + offset)
            try:
                img_final = self._render_paginas_unidas(pdf_path, pagina)
                english_prompt = self._prompt_extraccion(n_pregunta, materia, pista_previa)
                response = self.client.models.generate_content(
                    model="gemini-2.0-flash",
                    contents=[english_prompt, img_final],
                    config=types.GenerateContentConfig(
                        temperature=0.0,
                        response_mime_type="application/json",
                    ),
                )
                data = json.loads(response.text)
                if isinstance(data, list) and data:
                    data = data[0]

                if self._validar_respuesta_ia(data, n_pregunta):
                    data["PAGINA"] = pagina
                    return data
            except Exception as e:
                print(f"      [WARN IA p.{pagina}]: {e}")

        return None

    def procesar_archivo(self, json_path: Path) -> None:
        pdf_path = Config.CARPETA_PDFS / f"{json_path.stem}.pdf"
        if not pdf_path.exists():
            print(f"❌ Abortando: No existe el PDF {pdf_path.name}")
            return

        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if not isinstance(data, list) or not data:
            print(f"⚠️ {json_path.name}: JSON vacío o formato inesperado")
            return

        existentes = self._construir_mapa_existentes(data)
        if not existentes:
            print(f"⚠️ {json_path.name}: sin preguntas numeradas válidas")
            return

        min_p, max_p, huecos_lista = self._rangos_y_huecos(existentes)
        huecos = set(huecos_lista)

        print(f"\n{'━' * 70}")
        print(f"📂 ARCHIVO: {json_path.name}")
        print(f"📊 RANGO: {min_p} - {max_p}")
        print(f"🕳️ HUECOS DETECTADOS: {len(huecos_lista)}")
        print(f"{'━' * 70}")

        resultado_final: List[Dict] = []
        reparadas = 0

        for n in range(min_p, max_p + 1):
            original = existentes.get(n)
            reparar, motivo = self._requiere_reparacion(original, n, huecos)

            if not reparar:
                resultado_final.append(original)
                print(f"   [{n}] ✅ OK")
                continue

            print(f"   [{n}] 🛠️ Reparando ({motivo})...", end="", flush=True)

            pag_ref = (original or {}).get("PAGINA") or existentes.get(n - 1, {}).get("PAGINA") or 1
            mat_ref = (original or {}).get("MATERIA") or existentes.get(n - 1, {}).get("MATERIA") or "DESCONOCIDO"
            pista_previa = (existentes.get(n - 1, {}).get("ENUNCIADO") or "")[:200]

            corregida = self.solicitar_ia(n, int(pag_ref), pdf_path, str(mat_ref), pista_previa)

            if corregida and isinstance(corregida, dict):
                corregida["N° PREGUNTA"] = n
                for k in ["_INCOMPLETA", "_RAZON_INCOMPLETITUD", "_ELEMENTOS_FALTANTES", "_TIPO"]:
                    corregida.pop(k, None)
                resultado_final.append(corregida)
                reparadas += 1
                print(" ✅")
            else:
                print(" ❌")
                if original:
                    resultado_final.append(original)

        resultado_final = [
            q for q in resultado_final
            if isinstance(q, dict) and self._normalizar_numero(q.get("N° PREGUNTA")) is not None
        ]
        resultado_final.sort(key=lambda x: int(x["N° PREGUNTA"]))

        nums = [int(q["N° PREGUNTA"]) for q in resultado_final]
        huecos_finales = []
        if nums:
            presentes = set(nums)
            for esperado in range(nums[0], nums[-1] + 1):
                if esperado not in presentes:
                    huecos_finales.append(esperado)

        Config.CARPETA_CORREGIDOS.mkdir(parents=True, exist_ok=True)
        ruta_out = Config.CARPETA_CORREGIDOS / json_path.name
        with open(ruta_out, "w", encoding="utf-8") as f:
            json.dump(resultado_final, f, ensure_ascii=False, indent=2)

        print(f"{'━' * 70}")
        print(f"✅ Reparadas: {reparadas}")
        print(f"📌 Total salida: {len(resultado_final)}")
        if huecos_finales:
            print(f"⚠️ Persisten huecos de numeración: {huecos_finales}")
        else:
            print("✅ Secuencia creciente y completa (sin huecos)")
        print(f"💾 Guardado: {ruta_out}")
        print(f"{'━' * 70}\n")


def main() -> None:
    print(f"\n{'=' * 70}")
    print("REPARADOR DE INTEGRIDAD (POST-DETECTOR)")
    print(f"{'=' * 70}")

    reparador = ReparadorIntegridad(Config.GEMINI_API_KEY)
    jsons = sorted(Config.CARPETA_JSON_ENTRADA.glob("*.json"))

    if not jsons:
        print("⚠️ No se encontraron JSON de entrada.")
        return

    for json_file in jsons:
        reparador.procesar_archivo(json_file)

    print("🚀 Proceso finalizado")


if __name__ == "__main__":
    main()
