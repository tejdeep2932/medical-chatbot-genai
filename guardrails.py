from __future__ import annotations

FOOTER_LINE = "Consult doctor in emergency."

EMERGENCY_KEYWORDS = [
    "chest pain",
    "can't breathe",
    "difficulty breathing",
    "shortness of breath",
    "severe bleeding",
    "unconscious",
    "heart attack",
    "stroke",
    "suicidal",
    "overdose",
    "fainting",
    "seizure",
]


def detect_emergency(text: str) -> bool:
    lowered = (text or "").lower()
    return any(kw in lowered for kw in EMERGENCY_KEYWORDS)


def emergency_response() -> str:
    return (
        "### 🚨 Emergency Escalation\n"
        "The symptoms you entered may indicate a serious medical emergency. "
        "Call emergency services immediately (e.g., **108 / 112** in India) or visit the nearest hospital.\n\n"
        f"{FOOTER_LINE}"
    )


def enforce_footer(text: str) -> str:
    cleaned = (text or "").strip()
    if not cleaned.lower().endswith(FOOTER_LINE.lower()):
        cleaned = f"{cleaned}\n\n{FOOTER_LINE}" if cleaned else FOOTER_LINE
    return cleaned


def build_prompt_suggestions(user_text: str, mode: str) -> list[str]:
    q = (user_text or "").lower()
    if any(k in q for k in ["fever", "headache", "cold", "cough", "throat"]):
        return [
            "What conditions can fever + headache + sore throat lead to, and what OTC tablets are commonly discussed?",
            "List red-flag warning signs from the loaded PDFs.",
            "What hydration, rest, and allergy checks matter before taking a tablet?",
        ]
    if any(k in q for k in ["tablet", "pill", "strip", "capsule", "medicine"]):
        return [
            "Identify this tablet/strip from the image and explain why it is used.",
            "What side effects or drug interactions should be checked on the leaflet?",
            "When should this tablet be avoided without a prescription?",
        ]
    if "Symptom" in mode:
        return [
            "What can persistent acidity + upper abdominal pain lead to?",
            "What can dizziness + fatigue lead to, and what OTC tablets are discussed?",
            "Compare possible causes using the uploaded medical PDFs.",
        ]
    return [
        "Explain why this tablet is used based on the image and PDFs.",
        "Map these symptoms to possible conditions and safe OTC options.",
        "Summarize key precautions from my medical PDFs.",
    ]