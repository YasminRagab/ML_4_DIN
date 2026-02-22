from typing import Dict, Any, Tuple, Optional
from openai import OpenAI
from dotenv import load_dotenv
import json
import os

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")

client = OpenAI(api_key=api_key) if api_key else None


# ---------------------------------------------------------
# LLM CLASSIFIER (Safe & Structured)
# ---------------------------------------------------------

def classify_with_llm(prompt: str) -> Tuple[Optional[str], Optional[float]]:

    if client is None:
        print("LLM disabled: No API key found.")
        return None, None

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            temperature=0.1,  # Slight reasoning flexibility
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a precise DIN 276 expert. "
                        "Return ONLY valid JSON."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
        )

        content = response.choices[0].message.content.strip()

        result = json.loads(content)

        kg = result.get("kg")
        confidence = float(result.get("confidence", 0))

        if kg and kg.isdigit() and len(kg) == 3:
            return kg, confidence

    except Exception as e:
        print(f"LLM parsing error: {e}")

    return None, None


# ---------------------------------------------------------
# PROMPT BUILDER (Constrained + Explainable)
# ---------------------------------------------------------

def build_llm_prompt(
    element_data: Dict[str, Any],
    candidates: list[str],
) -> str:

    candidates = sorted(set(candidates))

    return f"""
You are an expert BIM cost classifier.

Classify this building element according to DIN 276 Level 3.

Element properties:
- Name: {element_data.get("Name")}
- LoadBearing: {element_data.get("LoadBearing")}
- IsExternal: {element_data.get("IsExternal")}
- Material: {element_data.get("material_class")}
- Type: {element_data.get("Type")}
- Has Door: {element_data.get("Does_Host_Door")}
- Has Window: {element_data.get("Does_Host_Window")}

Allowed KG codes:
{", ".join(candidates)}

Rules:
- Choose ONLY from allowed KG codes.
- Return ONLY valid JSON.
- Format:
{{
  "kg": "XXX",
  "confidence": 0.0-1.0,
  "reason": "short explanation"
}}
"""