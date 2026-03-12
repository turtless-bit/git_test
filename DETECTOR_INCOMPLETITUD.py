#!/usr/bin/env python3
"""
DETECTOR DE INCOMPLETITUD - UNMSM
Detecta preguntas con contexto faltante antes de COMPROBAR_INTEGRIDAD.

Mejoras clave:
- Reduce falsos positivos en preguntas de comprensión lectora ("Del texto...", "Según el texto...").
- Combina reglas locales rápidas + validación con IA solo cuando es necesario.
"""

import json
import re
import time
from pathlib import Path
from typing import Dict, List, Optional

from google import genai
from google.genai import types


class Config:
    GEMINI_API_KEY = "REEMPLAZAR_CON_API_KEY"

    CARPETA_ENTRADA = Path("/home/qwe/mi_proyecto_db/EXTRACTOR_OUTPUT")
    CARPETA_SALIDA = Path("/home/qwe/mi_proyecto_db/EXTRACTOR_OUTPUT_MARCADO")

    DELAY = 1.0
    USAR_IA_EN_AMBIGUOS = True


class DetectorIncompletitud:
    def __init__(self, api_key: str):
        self.client = genai.Client(api_key=api_key)

    # =========================
    # Reglas locales (rápidas)
    # =========================
    def _enunciado(self, pregunta: Dict) -> str:
        return (pregunta.get("ENUNCIADO") or "").strip()

    def _opciones(self, pregunta: Dict) -> List[str]:
        ops = pregunta.get("OPCIONES")
        return ops if isinstance(ops, list) else []

    def _tiene_contexto_textual(self, enunciado: str) -> bool:
        """
        Consideramos que hay contexto textual suficiente cuando hay bloque largo
        o estructura con saltos de línea (típico de textos/fragmentos/diálogos).
        """
        if len(enunciado) >= 220:
            return True
        if "\n" in enunciado and len(enunciado) >= 120:
            return True
        if re.search(r"\btexto\s*a\b", enunciado, re.IGNORECASE) and re.search(r"\btexto\s*b\b", enunciado, re.IGNORECASE):
            return True
        return False

    def _eval_reglas_locales(self, pregunta: Dict) -> Optional[Dict]:
        enunciado = self._enunciado(pregunta)
        opciones = self._opciones(pregunta)
        grafico = pregunta.get("GRAFICO")

        if not enunciado:
            return {
                "completa": False,
                "razon": "ENUNCIADO vacío",
                "elementos_faltantes": ["Enunciado de la pregunta"],
                "tipo_incompletitud": "missing_enunciado",
            }

        # 1) Casos de imagen/gráfico
        if re.search(r"seg[uú]n\s+la\s+(imagen|figura|gr[aá]fico)", enunciado, re.IGNORECASE):
            if grafico in (None, "", "null"):
                return {
                    "completa": False,
                    "razon": "Se refiere a imagen/gráfico pero GRAFICO está vacío",
                    "elementos_faltantes": ["Descripción del gráfico/figura"],
                    "tipo_incompletitud": "missing_graphic_reference",
                }

        # 2) Relacione con tabla/pares
        if re.search(r"\brelacione\b", enunciado, re.IGNORECASE):
            tiene_romanos = bool(re.search(r"\b(I|II|III|IV|V)\b", enunciado))
            tiene_letras = bool(re.search(r"\b[a-e]\b[\).:]", enunciado, re.IGNORECASE))
            if not (tiene_romanos and tiene_letras):
                return {
                    "completa": False,
                    "razon": "Dice 'relacione' pero no define claramente ambos conjuntos",
                    "elementos_faltantes": ["Elementos a relacionar (I, II, III)", "Elementos correspondientes (a, b, c)"],
                    "tipo_incompletitud": "missing_reference_table",
                }

        # 3) V/F con opciones codificadas
        opciones_codificadas = all(re.search(r"\b[\sVFI,.;\-0-9]+\b", o.replace(")", "").replace("(", ""), re.IGNORECASE) for o in opciones) if opciones else False
        menciona_vf = bool(re.search(r"\b(V\s*o\s*F|verdad|falso|verdadero)\b", enunciado, re.IGNORECASE))
        tiene_items = bool(re.search(r"\b(I|II|III|IV|V)\b", enunciado))
        if menciona_vf and opciones_codificadas and not tiene_items:
            return {
                "completa": False,
                "razon": "Pregunta V/F sin proposiciones explícitas a evaluar",
                "elementos_faltantes": ["Proposiciones I, II, III (u otras)"],
                "tipo_incompletitud": "missing_vf_statements",
            }

        # 4) Comprensión lectora: evitar falso positivo
        # Si dice "Del texto..." o "Según el texto..." y SÍ hay bloque contextual, es completa.
        if re.search(r"\b(del|seg[uú]n)\s+el\s+texto\b|\bambos\s+textos\b|\btexto\s+[ab]\b", enunciado, re.IGNORECASE):
            if self._tiene_contexto_textual(enunciado):
                return {
                    "completa": True,
                    "razon": "Pregunta referencial con contexto textual presente",
                }
            # Referencial sin contexto suficiente => incompleta
            return {
                "completa": False,
                "razon": "Referencia a texto/fragmento sin bloque contextual suficiente en ENUNCIADO",
                "elementos_faltantes": ["Texto o fragmento de referencia"],
                "tipo_incompletitud": "missing_text_reference",
            }

        # 5) Enunciado abrupto
        if len(enunciado) < 15:
            return {
                "completa": False,
                "razon": "Enunciado demasiado corto para ser autocontenido",
                "elementos_faltantes": ["Contexto del enunciado"],
                "tipo_incompletitud": "too_short_stem",
            }

        return None

    # =========================
    # IA (solo ambiguos)
    # =========================
    def _prompt_ia(self, pregunta: Dict) -> str:
        pregunta_json = json.dumps(pregunta, ensure_ascii=False, indent=2)
        return f"""
TASK: Determine if this exam question is COMPLETE or INCOMPLETE.

IMPORTANT FOR READING-COMPREHENSION QUESTIONS:
- If ENUNCIADO includes the required text block/fragment (even if it starts with "Del texto" or "Según el texto"), classify as COMPLETE.
- Do NOT mark incomplete just because it references a text, unless the referenced content is truly missing.

QUESTION JSON:
{pregunta_json}

Return strict JSON only.
If COMPLETE:
{{"completa": true, "razon": "..."}}

If INCOMPLETE:
{{
  "completa": false,
  "razon": "...",
  "elementos_faltantes": ["..."],
  "tipo_incompletitud": "..."
}}
"""

    def _analizar_con_ia(self, pregunta: Dict) -> Dict:
        try:
            response = self.client.models.generate_content(
                model="gemini-2.0-flash",
                contents=[self._prompt_ia(pregunta)],
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    response_mime_type="application/json",
                ),
            )
            data = json.loads(response.text)
            if isinstance(data, list) and data:
                data = data[0]
            if not isinstance(data, dict):
                raise ValueError("Respuesta IA no es objeto JSON")
            return data
        except Exception as e:
            print(f" ❌ Error IA: {str(e)[:80]}")
            return {"completa": True, "razon": "Error IA: se conserva pregunta como completa"}

    def analizar_pregunta(self, pregunta: Dict) -> Dict:
        regla = self._eval_reglas_locales(pregunta)
        if regla is not None:
            return regla

        if Config.USAR_IA_EN_AMBIGUOS:
            return self._analizar_con_ia(pregunta)

        return {"completa": True, "razon": "Sin indicios de incompletitud por reglas locales"}


class Procesador:
    def __init__(self, detector: DetectorIncompletitud):
        self.detector = detector

    def procesar_json(self, json_path: Path) -> int:
        print(f"\n{'═' * 70}")
        print(f"📄 {json_path.name}")
        print(f"{'═' * 70}")

        with open(json_path, "r", encoding="utf-8") as f:
            preguntas = json.load(f)

        if not isinstance(preguntas, list):
            print("❌ Formato inválido: se esperaba lista de preguntas")
            return 0

        print(f"   📊 Total preguntas: {len(preguntas)}")

        incompletas_detectadas = []
        completas = 0

        for i, pregunta in enumerate(preguntas, 1):
            num = pregunta.get("N° PREGUNTA")
            print(f"   [{i}/{len(preguntas)}] P#{num}...", end=" ", flush=True)

            analisis = self.detector.analizar_pregunta(pregunta)

            if not analisis.get("completa", True):
                pregunta["_INCOMPLETA"] = True
                pregunta["_RAZON_INCOMPLETITUD"] = analisis.get("razon", "")
                pregunta["_ELEMENTOS_FALTANTES"] = analisis.get("elementos_faltantes", [])
                pregunta["_TIPO"] = analisis.get("tipo_incompletitud", "")

                incompletas_detectadas.append(
                    {
                        "numero": num,
                        "razon": analisis.get("razon", ""),
                        "faltantes": analisis.get("elementos_faltantes", []),
                    }
                )
                print("❌ INCOMPLETA")
                print(f"      → {analisis.get('razon', '')}")
            else:
                completas += 1
                # limpiar marcas previas si existían
                for k in ["_INCOMPLETA", "_RAZON_INCOMPLETITUD", "_ELEMENTOS_FALTANTES", "_TIPO"]:
                    pregunta.pop(k, None)
                print("✅")

            time.sleep(Config.DELAY)

        ruta_salida = Config.CARPETA_SALIDA / json_path.name
        with open(ruta_salida, "w", encoding="utf-8") as f:
            json.dump(preguntas, f, ensure_ascii=False, indent=2)

        print(f"\n   {'─' * 66}")
        print("   📊 RESUMEN:")
        print(f"      ✅ Completas: {completas}")
        print(f"      ❌ Incompletas: {len(incompletas_detectadas)}")

        if incompletas_detectadas:
            print("\n   📝 PREGUNTAS INCOMPLETAS DETECTADAS:")
            for item in incompletas_detectadas:
                print(f"      • P#{item['numero']}: {item['razon']}")
                for faltante in item["faltantes"]:
                    print(f"         - {faltante}")

        print(f"\n   💾 Guardado: {ruta_salida.name}")
        return len(incompletas_detectadas)


def main() -> None:
    print("\n" + "═" * 70)
    print("🔍 DETECTOR DE INCOMPLETITUD - UNMSM")
    print("═" * 70)
    print("\nEste script analiza si las preguntas tienen todos los elementos")
    print("que mencionan en su enunciado.\n")

    Config.CARPETA_SALIDA.mkdir(parents=True, exist_ok=True)

    detector = DetectorIncompletitud(Config.GEMINI_API_KEY)
    procesador = Procesador(detector)

    jsons = sorted(Config.CARPETA_ENTRADA.glob("*.json"))
    if not jsons:
        print("❌ Sin JSON en carpeta de entrada")
        return

    print(f"📂 {len(jsons)} JSON encontrados\n")

    total_incompletas = 0
    for i, json_path in enumerate(jsons, 1):
        print(f"\n[{i}/{len(jsons)}]")
        total_incompletas += procesador.procesar_json(json_path)

    print("\n" + "═" * 70)
    print("✅ DETECCIÓN COMPLETADA")
    print("═" * 70)
    print(f"\n📊 Total preguntas incompletas detectadas: {total_incompletas}")
    print(f"📁 JSON marcados guardados en: {Config.CARPETA_SALIDA}")
    print("\n💡 Siguiente paso: Ejecutar COMPROBAR_INTEGRIDAD.py")
    print("   (reparará marcadas como _INCOMPLETA y casos referenciales detectados)\n")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️ Interrumpido")
    except Exception as e:
        print(f"\n\n❌ ERROR: {e}")
        import traceback

        traceback.print_exc()
