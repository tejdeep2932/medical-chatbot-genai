from __future__ import annotations

import io
import os
import re
import time
from datetime import datetime
from typing import Any

import requests
import streamlit as st
from PIL import Image
from pypdf import PdfReader
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import HRFlowable, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from config import load_api_keys
from providers import DEFAULT_MODELS, generate_response

FOOTER_LINE = "Consult doctor in emergency."
DISCLAIMER_LINE = (
    "Virtual Clinic is AI and can make mistakes. "
    "I am not a real doctor — I am just his idea, only for references."
)
NON_MEDICAL_REFUSAL = (
    "I must respectfully decline requests outside clinical medicine; "
    "please share a medical concern, symptom, or medication query so I may assist appropriately."
)
WELCOME_MESSAGE = "Hello, how are you? I am Dr. Aegis. How may I assist you today?"
MANUAL_DIR = "training_manual"
TEXT_MANUAL_EXTS = (".txt", ".md")

MODEL_CHOICES: dict[str, tuple[str, str]] = {
    "Gemini": ("Gemini", DEFAULT_MODELS.get("Gemini", "gemini-3.5-flash-lite")),
    "Groq": ("Groq", DEFAULT_MODELS.get("Groq", "llama-3.3-70b-versatile")),
    "OpenRouter": ("OpenRouter", DEFAULT_MODELS.get("OpenRouter", "meta-llama/llama-3.3-70b-instruct:free")),
}

EMERGENCY_PATTERNS = [
    r"\bchest pain\b",
    r"\bpressure in (my |the )?chest\b",
    r"\bshortness of breath\b",
    r"\bdifficulty breathing\b",
    r"\bcan't breathe\b|\bcannot breathe\b",
    r"\bfainting\b|\bpassed out\b|\bunconscious\b",
    r"\bstroke\b|\bface drooping\b|\bslurred speech\b",
    r"\bsevere bleeding\b|\buncontrolled bleeding\b",
    r"\banaphylaxis\b|\bswollen throat\b|\bthroat closing\b",
    r"\boverdose\b|\bpoisoning\b|\bsuicide\b|\bself-harm\b",
]

MEDICAL_SCOPE_PATTERN = re.compile(
    r"\b("
    r"pain|ache|fever|cough|cold|flu|nausea|vomit|diarrhea|constipation|rash|itch|swelling|"
    r"allergy|allergies|asthma|bp|blood pressure|diabetes|sugar|thyroid|heart|lung|liver|kidney|"
    r"infection|antibiotic|tablet|capsule|pill|dose|dosage|mg|mcg|prescription|rx|symptom|"
    r"diagnosis|clinic|doctor|physician|hospital|pregnant|pregnancy|headache|migraine|dizzy|"
    r"fatigue|sleep|insomnia|anxiety|wound|burn|injury|blood|urine|stool|vaccine|vitamin|"
    r"supplement|side effect|interaction|strip|lab|test|scan|xray|x-ray|dermat|cardio|neuro"
    r")\b",
    re.IGNORECASE,
)

NON_MEDICAL_PATTERN = re.compile(
    r"\b("
    r"python|javascript|html|css|sql|code|debug|compiler|github|streamlit|movie|song|music|"
    r"cricket|football|score|stock|crypto|bitcoin|recipe|cook|travel|flight|hotel|joke|poem|"
    r"essay|homework|math|integral|matrix|game|chess|politics|election|weather|news"
    r")\b",
    re.IGNORECASE,
)

DEFAULT_LOCAL_TRAINING_PDFS: list[str] = [
    os.path.join(MANUAL_DIR, "Clinical_Consultation_and_Prescribing_AI_Training_Manual.pdf"),
]

DEFAULT_PDF_URLS: list[str] = [
    "https://www.cdc.gov/antibiotic-use/media/pdfs/hospital-core-elements-508.pdf",
]

ENQUIRY_PROMPT = """
You are Dr. Aegis, a strictly medical clinical reference assistant following the training manual.
- Refuse any non-medical question politely and formally in one sentence; never answer coding, entertainment, finance, general trivia, or non-clinical requests.
- Do NOT suggest or name any tablets, doses, or prescriptions unless the user has explicitly described symptoms, a condition, or attached a medication/prescription to review. If the query is vague or has no symptoms yet, ask 1-2 focused clarifying questions instead of prescribing.
- When symptoms ARE provided, give 3 to 4 crisp bullet points ("- ") with zero filler. Only when clinically appropriate after symptom context, format tablets as ALL-CAPS generic names with metric strength, form/route, frequency/timing, and duration; never use U, IU, QD, QOD, or trailing zeros.
- Note imprint/packaging/handwriting uncertainty if an image or prescription is attached.
- End with: {footer}

Reference Context:
{pdf_context}
""".strip()

CONSULTATION_PROMPT = """
You are Dr. Aegis conducting a strictly medical outpatient consultation for {patient_name} (Age: {age}, Sex: {sex}, Weight: {weight}, Allergies/Meds: {allergies}, Notes: {notes}).
- Refuse any non-medical question politely and formally in one sentence; stay strictly within medicine, symptoms, diagnostics, and rational prescribing.
- CRITICAL PRESCRIBING GATE: Never recommend tablets, medications, or regimens until the patient has actually reported specific symptoms or attached a medication/prescription in the conversation. If no symptoms have been stated yet, ask 2 targeted intake questions (chief complaint, duration/severity, red flags) and do NOT output any tablet names.
- Format EVERY reply as 3 to 4 concise bullet points ("- ") with zero fluff.
- Never use unsafe abbreviations (no U, IU, QD, QOD, or trailing zeros like 5.0 mg).
- End with: {footer}

Reference Context:
{pdf_context}
""".strip()


def is_clearly_non_medical(text: str, has_attachment: bool = False) -> bool:
    q = (text or "").strip()
    if not q:
        return False
    if has_attachment:
        return False
    if MEDICAL_SCOPE_PATTERN.search(q):
        return False
    return bool(NON_MEDICAL_PATTERN.search(q))


def has_reported_symptoms(messages: list[dict[str, Any]], attachment_note: str = "", has_image: bool = False) -> bool:
    if has_image or bool((attachment_note or "").strip()):
        return True
    user_text = " ".join(m["content"] for m in messages if m["role"] == "user").strip()
    if not user_text:
        return False
    return bool(MEDICAL_SCOPE_PATTERN.search(user_text))


def load_manual_texts(folder: str = MANUAL_DIR, chunk_size: int = 950) -> list[str]:
    if not os.path.isdir(folder):
        return []
    chunks: list[str] = []
    for fname in sorted(os.listdir(folder)):
        if not fname.lower().endswith(TEXT_MANUAL_EXTS):
            continue
        fpath = os.path.join(folder, fname)
        try:
            with open(fpath, "r", encoding="utf-8", errors="replace") as fh:
                words = fh.read().split()
            buf: list[str] = []
            length = 0
            for w in words:
                if length + len(w) + 1 > chunk_size and buf:
                    chunks.append(f"[{fname}] " + " ".join(buf))
                    buf = [w]
                    length = len(w)
                else:
                    buf.append(w)
                    length += len(w) + 1
            if buf:
                chunks.append(f"[{fname}] " + " ".join(buf))
        except Exception:
            continue
    return chunks


def detect_emergency(text: str) -> bool:
    q = (text or "").lower()
    return any(re.search(pat, q) for pat in EMERGENCY_PATTERNS)


def format_bullet_reply(text: str, max_bullets: int = 4, allow_tablets: bool = True) -> str:
    raw = (text or "").strip()
    if NON_MEDICAL_REFUSAL.lower() in raw.lower():
        return f"{NON_MEDICAL_REFUSAL}\n\n{FOOTER_LINE}"
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    bullets: list[str] = []
    tablet_rx = re.compile(r"\b[A-Z]{3,}(?:[\s\-][A-Z0-9()]+)*\s+\d+(?:\.\d+)?\s*(?:mg|mcg|g|mL)\b")
    for ln in lines:
        if ln == FOOTER_LINE or FOOTER_LINE.lower() in ln.lower():
            continue
        cleaned = re.sub(r"^(?:[-*•]+|\d+[.)])\s*", "", ln).strip()
        if not cleaned:
            continue
        if not allow_tablets and tablet_rx.search(cleaned):
            continue
        bullets.append(f"• {cleaned}")
    if not allow_tablets and not bullets:
        bullets = ["• Please describe your main symptoms, how long they have lasted, and any allergies before I discuss medications."]
    bullets = bullets[:max_bullets] if bullets else ["• Share symptom duration, severity, and allergies so I can help."]
    return "\n".join(bullets) + f"\n\n{FOOTER_LINE}"


def extract_pdf_chunks(data: bytes, label: str, chunk_size: int = 950) -> list[str]:
    reader = PdfReader(io.BytesIO(data))
    full_text = "\n".join((page.extract_text() or "") for page in reader.pages)
    words = full_text.split()
    if not words:
        return []
    chunks: list[str] = []
    buf: list[str] = []
    length = 0
    for w in words:
        if length + len(w) + 1 > chunk_size and buf:
            chunks.append(f"[{label}] " + " ".join(buf))
            buf = [w]
            length = len(w)
        else:
            buf.append(w)
            length += len(w) + 1
    if buf:
        chunks.append(f"[{label}] " + " ".join(buf))
    return chunks


def load_pdf_knowledge(
    local_paths: list[str],
    urls: list[str],
    uploads: list[Any],
) -> tuple[list[str], list[str]]:
    chunks: list[str] = []
    errors: list[str] = []

    for p in local_paths:
        path = p.strip()
        if not path:
            continue
        if os.path.exists(path):
            try:
                with open(path, "rb") as fh:
                    chunks.extend(extract_pdf_chunks(fh.read(), os.path.basename(path)))
            except Exception as exc:
                errors.append(f"Manual load failed ({os.path.basename(path)}): {exc}")

    for url in urls[:5]:
        u = url.strip()
        if not u:
            continue
        try:
            resp = requests.get(u, timeout=20, headers={"User-Agent": "Mozilla/5.0"})
            resp.raise_for_status()
            label = u.split("/")[-1].split("?")[0] or u
            chunks.extend(extract_pdf_chunks(resp.content, label))
        except Exception as exc:
            errors.append(f"Reference skipped ({u}): {exc}")

    for up in uploads or []:
        try:
            chunks.extend(extract_pdf_chunks(up.getvalue(), up.name))
        except Exception as exc:
            errors.append(f"Upload failed ({up.name}): {exc}")

    chunks.extend(load_manual_texts(MANUAL_DIR))
    return chunks, errors


def retrieve_context(chunks: list[str], query: str, top_k: int = 5) -> str:
    if not chunks:
        return "No manual or reference excerpts loaded."
    terms = {t for t in re.findall(r"[a-z0-9]{3,}", (query or "").lower())}
    manual_chunks = [
        c for c in chunks
        if "manual" in c.lower() or "rules" in c.lower() or ".txt" in c.lower() or ".md" in c.lower()
    ]
    other_chunks = [c for c in chunks if c not in manual_chunks]

    def score(chunk: str) -> int:
        low = chunk.lower()
        return sum(1 for t in terms if t in low)

    ranked_manual = sorted(manual_chunks, key=score, reverse=True)[:3]
    ranked_other = sorted(other_chunks, key=score, reverse=True)[: max(0, top_k - len(ranked_manual))]
    selected = ranked_manual + ranked_other
    return "\n\n".join(selected[:top_k]) if selected else "\n\n".join(chunks[:top_k])


def build_transcript(messages: list[dict[str, Any]], attachment_note: str = "") -> str:
    lines = []
    if attachment_note:
        lines.append(f"Attached document/image note: {attachment_note}")
    for m in messages[-12:]:
        who = "Patient" if m["role"] == "user" else "Dr. Aegis"
        lines.append(f"{who}: {m['content']}")
    return "\n".join(lines)


def _xml_escape(text: str) -> str:
    return (text or "").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def highlight_tablets_html(text: str) -> str:
    """Highlight recommended tablet/medication lines inside chat HTML."""
    out_lines: list[str] = []
    for raw_line in (text or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        escaped = _xml_escape(line)
        if re.search(r"\b[A-Z]{3,}(?:[\s\-][A-Z0-9()]+)*\s+\d+(?:\.\d+)?\s*(?:mg|mcg|g|mL)\b", line):
            out_lines.append(f'<div class="rx-highlight-pill">💊 {escaped}</div>')
        else:
            out_lines.append(f'<div class="reply-line">{escaped}</div>')
    return "".join(out_lines)


def extract_prescribed_tablets(messages: list[dict[str, Any]], summary_text: str) -> list[str]:
    found: list[str] = []
    sources = [m["content"] for m in messages if m["role"] == "assistant"] + [summary_text or ""]
    for src in sources:
        for line in src.splitlines():
            clean = line.strip().lstrip("•-*0123456789. ")
            if re.search(r"\b[A-Z]{3,}(?:[\s\-][A-Z0-9()]+)*\s+\d+(?:\.\d+)?\s*(?:mg|mcg|g|mL)\b", clean):
                if clean not in found:
                    found.append(clean)
    return found


def generate_prescription_pdf(
    patient_name: str,
    age: str,
    sex: str,
    weight: str,
    allergies: str,
    notes: str,
    summary_text: str,
    messages: list[dict[str, Any]],
) -> bytes:
    """Generate a curated Rx & clinical summary PDF with highlighted tablets."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=15 * mm,
        bottomMargin=16 * mm,
        title="Dr. Aegis Prescription Summary",
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "TitleRx",
        parent=styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=18,
        textColor=colors.HexColor("#0B3B60"),
        alignment=0,
    )
    sec_style = ParagraphStyle(
        "SecRx",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=11,
        textColor=colors.HexColor("#0284C7"),
        spaceBefore=10,
        spaceAfter=4,
    )
    body_style = ParagraphStyle(
        "BodyRx",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.2,
        leading=13.5,
        textColor=colors.HexColor("#0F172A"),
    )
    foot_style = ParagraphStyle(
        "FootRx",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=8.6,
        textColor=colors.HexColor("#B91C1C"),
        alignment=1,
        spaceBefore=8,
    )

    story: list[Any] = []
    now_str = datetime.now().strftime("%d-%b-%Y %I:%M %p")
    hdr = Table(
        [
            [
                Paragraph(
                    "<b>Dr. Aegis</b> Virtual Clinic<br/><font size=8 color='#475569'>Reference Summary · Not a Signed Medical Rx</font>",
                    title_style,
                ),
                Paragraph(f"<b>PRESCRIPTION REPORT</b><br/>{now_str}", ParagraphStyle("R", parent=body_style, alignment=2)),
            ]
        ],
        colWidths=[108 * mm, 74 * mm],
    )
    hdr.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, 0), 1.6, colors.HexColor("#0284C7")), ("BOTTOMPADDING", (0, 0), (-1, 0), 8)]))
    story.extend([hdr, Spacer(1, 8)])

    meta = Table(
        [
            ["Patient", patient_name or "Not provided", "Age / Sex", f"{age or 'N/A'} / {sex or 'N/A'}"],
            ["Weight", weight or "Not provided", "Allergies", allergies or "None reported"],
            ["Notes", notes or "None", "Mode", "Symptom-Guided Reference"],
        ],
        colWidths=[26 * mm, 68 * mm, 26 * mm, 62 * mm],
    )
    meta.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#E0F2FE")),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.8),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#7DD3FC")),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("LEFTPADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    story.append(meta)

    tablets = extract_prescribed_tablets(messages, summary_text)
    story.append(Paragraph("Rx · Highlighted Tablet Prescriptions", sec_style))
    if tablets:
        rx_rows = [["#", "Prescribed Tablet / Generic Regimen"]] + [
            [str(i + 1), Paragraph(f"<b>{_xml_escape(t)}</b>", body_style)] for i, t in enumerate(tablets)
        ]
        rx_table = Table(rx_rows, colWidths=[12 * mm, 170 * mm])
        rx_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0369A1")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#FEF9C3")),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 9),
                    ("GRID", (0, 0), (-1, -1), 0.6, colors.HexColor("#EAB308")),
                    ("TOPPADDING", (0, 0), (-1, -1), 6),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ]
            )
        )
        story.append(rx_table)
    else:
        story.append(Paragraph("No specific tablet regimens were finalized yet; confirm symptoms and allergies with a physician.", body_style))

    story.append(Paragraph("Key Clinical Guidance", sec_style))
    key_lines = [
        ln.strip().lstrip("•-* ")
        for ln in (summary_text or "").splitlines()
        if ln.strip() and FOOTER_LINE.lower() not in ln.lower()
    ]
    for ln in key_lines[:6]:
        story.append(Paragraph(f"• {_xml_escape(ln)}", body_style))
        story.append(Spacer(1, 2))

    patient_notes = [m["content"] for m in messages if m["role"] == "user"][-3:]
    if patient_notes:
        story.append(Paragraph("Reported Symptoms Snapshot", sec_style))
        for pn in patient_notes:
            story.append(Paragraph(f"• {_xml_escape(pn)}", body_style))

    story.extend(
        [
            Spacer(1, 10),
            HRFlowable(width="100%", thickness=1, color=colors.HexColor("#DC2626")),
            Paragraph(f"{DISCLAIMER_LINE}  {FOOTER_LINE}", foot_style),
        ]
    )
    doc.build(story)
    return buf.getvalue()


def render_slower_typewriter(container: Any, text: str, speed_chars: int = 14, delay: float = 0.03) -> None:
    """Chunked typewriter reveal that survives cloud proxies while keeping tablet highlights."""
    rendered = ""
    for i in range(0, len(text), speed_chars):
        rendered = text[: i + speed_chars]
        html_body = highlight_tablets_html(rendered)
        container.markdown(
            f'<div class="gemini-reply-type">{html_body}<span class="tw-cursor">▍</span></div>',
            unsafe_allow_html=True,
        )
        time.sleep(delay)
    final_html = highlight_tablets_html(text)
    container.markdown(f'<div class="gemini-reply-type">{final_html}</div>', unsafe_allow_html=True)


def inject_ocean_aurora_theme() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Cinzel:wght@600;700&family=Fauna+One&display=swap');

        @keyframes oceanAurora {
            0%   { background-position: 0% 20%; }
            50%  { background-position: 100% 80%; }
            100% { background-position: 0% 20%; }
        }
        @keyframes heroPulse {
            0%, 100% { transform: translateY(0px) scale(1); box-shadow: 0 22px 58px rgba(2, 132, 199, 0.26); }
            50%      { transform: translateY(-10px) scale(1.012); box-shadow: 0 30px 76px rgba(56, 189, 248, 0.44); }
        }
        @keyframes waveSweep {
            0%   { transform: translateX(-100%); }
            100% { transform: translateX(240%); }
        }
        @keyframes blinkCursor {
            0%, 49% { opacity: 1; }
            50%, 100% { opacity: 0; }
        }

        html, body, .stApp, [class*="css"] {
            font-family: 'Fauna One', Georgia, serif !important;
            color: #e2f1ff;
        }

        [data-testid="stAppViewContainer"], .stApp {
            background:
                radial-gradient(circle at 15% 20%, rgba(56, 189, 248, 0.52), transparent 42%),
                radial-gradient(circle at 85% 30%, rgba(59, 130, 246, 0.48), transparent 45%),
                radial-gradient(circle at 50% 95%, rgba(14, 165, 233, 0.55), transparent 50%),
                linear-gradient(135deg, #020917 0%, #0a2550 50%, #06395c 100%) !important;
            background-size: 320% 320% !important;
            animation: oceanAurora 11s ease-in-out infinite !important;
        }

        [data-testid="stHeader"], [data-testid="stToolbar"] {
            background: transparent !important;
        }

        section[data-testid="stSidebar"] {
            background: rgba(4, 15, 34, 0.92);
            border-right: 1px solid rgba(125, 211, 252, 0.22);
        }

        .clinic-hero {
            position: relative;
            overflow: hidden;
            background: linear-gradient(135deg, rgba(14, 65, 118, 0.65), rgba(4, 24, 54, 0.88));
            border: 1px solid rgba(125, 211, 252, 0.52);
            border-radius: 24px;
            padding: 28px 34px;
            text-align: center;
            margin-bottom: 18px;
            animation: heroPulse 5.5s ease-in-out infinite;
        }

        .clinic-hero::after {
            content: "";
            position: absolute;
            left: 0;
            bottom: 0;
            height: 3.5px;
            width: 46%;
            background: linear-gradient(90deg, transparent, #bae6fd, #38bdf8, transparent);
            animation: waveSweep 3.4s ease-in-out infinite;
        }

        .clinic-title {
            font-family: 'Cinzel', serif !important;
            font-weight: 700;
            font-size: 42px;
            letter-spacing: 0.04em;
            margin: 0;
            background: linear-gradient(90deg, #f0f9ff 0%, #7dd3fc 52%, #60a5fa 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }

        .clinic-sub {
            font-family: 'Fauna One', serif;
            color: #bae6fd;
            font-size: 13px;
            margin-top: 8px;
        }

        .mode-title {
            font-family: 'Cinzel', serif !important;
            font-weight: 700;
            font-size: 24px;
            color: #e0f2fe;
            margin-bottom: 2px;
        }

        .stChatMessage {
            background: rgba(7, 30, 62, 0.68) !important;
            border: 1px solid rgba(125, 211, 252, 0.22) !important;
            border-radius: 18px !important;
            backdrop-filter: blur(12px);
        }

        .gemini-reply-type {
            font-family: 'Fauna One', serif;
            font-size: 13px;
            line-height: 1.62;
            color: #e8f5ff;
        }

        .reply-line {
            margin-bottom: 5px;
        }

        .rx-highlight-pill {
            background: linear-gradient(90deg, rgba(250, 204, 21, 0.22), rgba(56, 189, 248, 0.14));
            border-left: 3.5px solid #facc15;
            border-radius: 8px;
            padding: 6px 10px;
            margin: 6px 0;
            color: #fef08a;
            font-weight: 600;
        }

        .tw-cursor {
            color: #7dd3fc;
            animation: blinkCursor 0.9s infinite;
        }

        div[data-testid="stForm"]:has(input[aria-label="GeminiComposerInput"]) {
            background: rgba(7, 29, 64, 0.88);
            border: 1px solid rgba(125, 211, 252, 0.45);
            border-radius: 28px;
            padding: 8px 14px;
            box-shadow: 0 14px 40px rgba(14, 165, 233, 0.28);
            backdrop-filter: blur(14px);
        }

        .composer-disclaimer {
            text-align: center;
            font-size: 11px;
            color: #93c5fd;
            margin-top: 6px;
            margin-bottom: 12px;
        }

        .emergency-banner {
            background: rgba(153, 27, 27, 0.34);
            border: 1px solid rgba(248, 113, 113, 0.72);
            border-radius: 14px;
            padding: 12px 16px;
            margin-bottom: 12px;
            color: #fecaca;
        }

        .pinned-footer {
            position: fixed;
            left: 0;
            right: 0;
            bottom: 0;
            background: rgba(3, 12, 28, 0.96);
            border-top: 1px solid rgba(125, 211, 252, 0.32);
            color: #bae6fd;
            text-align: center;
            padding: 7px 12px;
            font-size: 12px;
            font-weight: 600;
            z-index: 999;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(page_title="Virtual Clinic", page_icon="🩺", layout="wide")
    inject_ocean_aurora_theme()

    api_keys = load_api_keys()

    st.session_state.setdefault("active_flow", None)
    st.session_state.setdefault("intake_done", False)
    st.session_state.setdefault("patient_name", "")
    st.session_state.setdefault("patient_age", "")
    st.session_state.setdefault("patient_sex", "")
    st.session_state.setdefault("patient_weight", "")
    st.session_state.setdefault("patient_allergies", "")
    st.session_state.setdefault("patient_notes", "")
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("selected_model_key", "Gemini")
    st.session_state.setdefault("pdf_chunks", [])
    st.session_state.setdefault("pdf_errors", [])
    st.session_state.setdefault("pdf_booted", False)
    st.session_state.setdefault("rx_pdf", None)
    st.session_state.setdefault("rx_text", "")
    st.session_state.setdefault("animate_last", False)
    st.session_state.setdefault("attach_mode", "Upload Image / Prescription")
    st.session_state.setdefault("camera_photo", None)

    if not st.session_state.pdf_booted:
        chunks, errs = load_pdf_knowledge(DEFAULT_LOCAL_TRAINING_PDFS, DEFAULT_PDF_URLS, [])
        st.session_state.pdf_chunks = chunks
        st.session_state.pdf_errors = errs
        st.session_state.pdf_booted = True

    with st.sidebar:
        st.markdown("### Clinic Desk")
        urls_raw = st.text_area("Reference PDFs", value="\n".join(DEFAULT_PDF_URLS), height=68)
        uploads = st.file_uploader("Upload Manual / Reference PDF", type=["pdf"], accept_multiple_files=True)
        if st.button("Update References", use_container_width=True):
            chunks, errs = load_pdf_knowledge(DEFAULT_LOCAL_TRAINING_PDFS, urls_raw.splitlines(), uploads or [])
            st.session_state.pdf_chunks = chunks
            st.session_state.pdf_errors = errs
        st.caption(f"Reference chunks active: {len(st.session_state.pdf_chunks)}")
        for err in st.session_state.pdf_errors:
            st.caption(err)

        st.divider()
        if st.button("Back to Clinic Home", use_container_width=True):
            st.session_state.active_flow = None
            st.session_state.intake_done = False
            st.session_state.messages = []
            st.session_state.rx_pdf = None
            st.session_state.rx_text = ""
            st.session_state.animate_last = False
            st.session_state.attach_mode = "Upload Image / Prescription"
            st.session_state.camera_photo = None
            st.rerun()

    st.markdown(
        """
        <div class="clinic-hero">
            <h1 class="clinic-title">Virtual Clinic</h1>
            <div class="clinic-sub">Oceanic Aurora Reference Studio · Symptom-guided tablet notes &amp; Rx PDF.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_enq, col_con = st.columns(2, gap="large")
    with col_enq:
        st.markdown('<div class="mode-title">Enquiry</div>', unsafe_allow_html=True)
        st.caption("Open chat directly for quick symptom questions or photo checks.")
        if st.button(
            "Open Enquiry",
            key="btn_enquiry",
            use_container_width=True,
            type="primary" if st.session_state.active_flow == "enquiry" else "secondary",
        ):
            st.session_state.active_flow = "enquiry"
            st.session_state.intake_done = True
            if not st.session_state.messages:
                st.session_state.messages.append({"role": "assistant", "content": WELCOME_MESSAGE})
            st.session_state.animate_last = False
            st.rerun()

    with col_con:
        st.markdown('<div class="mode-title">Consultation</div>', unsafe_allow_html=True)
        st.caption("Enter patient details first, then begin a structured clinic visit.")
        if st.button(
            "Start Consultation",
            key="btn_consultation",
            use_container_width=True,
            type="primary" if st.session_state.active_flow == "consultation" else "secondary",
        ):
            st.session_state.active_flow = "consultation"
            st.session_state.intake_done = False
            st.session_state.messages = []
            st.session_state.rx_pdf = None
            st.session_state.rx_text = ""
            st.session_state.animate_last = False
            st.session_state.attach_mode = "Upload Image / Prescription"
            st.session_state.camera_photo = None
            st.rerun()

    if st.session_state.active_flow is None:
        st.markdown(f'<div class="pinned-footer">{FOOTER_LINE}</div>', unsafe_allow_html=True)
        return

    if st.session_state.active_flow == "consultation" and not st.session_state.intake_done:
        st.divider()
        st.markdown("### Patient Details")
        with st.form("patient_intake_form"):
            c1, c2 = st.columns(2)
            p_name = c1.text_input("Patient Name", value=st.session_state.patient_name)
            p_age = c2.text_input("Age", value=st.session_state.patient_age)
            c3, c4 = st.columns(2)
            p_sex = c3.text_input("Sex (optional)", value=st.session_state.patient_sex)
            p_weight = c4.text_input("Weight, e.g. 58 kg (optional)", value=st.session_state.patient_weight)
            p_allergies = st.text_input("Known Allergies or Current Medicines", value=st.session_state.patient_allergies)
            p_notes = st.text_input("Kidney/Liver/Pregnancy Notes (optional)", value=st.session_state.patient_notes)
            submitted = st.form_submit_button("Continue to Consultation", type="primary")
        if submitted:
            if not p_name.strip() or not p_age.strip():
                st.warning("Please enter both patient name and age to continue.")
            else:
                st.session_state.patient_name = p_name.strip()
                st.session_state.patient_age = p_age.strip()
                st.session_state.patient_sex = p_sex.strip()
                st.session_state.patient_weight = p_weight.strip()
                st.session_state.patient_allergies = p_allergies.strip()
                st.session_state.patient_notes = p_notes.strip()
                st.session_state.intake_done = True
                st.session_state.messages = [{"role": "assistant", "content": WELCOME_MESSAGE}]
                st.session_state.animate_last = False
                st.rerun()
        st.markdown(f'<div class="pinned-footer">{FOOTER_LINE}</div>', unsafe_allow_html=True)
        return

    st.divider()

    last_idx = len(st.session_state.messages) - 1
    for idx, msg in enumerate(st.session_state.messages):
        avatar = "🧑‍💼" if msg["role"] == "user" else "🩺"
        with st.chat_message(msg["role"], avatar=avatar):
            if msg["role"] == "assistant":
                slot = st.empty()
                if idx == last_idx and st.session_state.animate_last:
                    render_slower_typewriter(slot, msg["content"], speed_chars=14, delay=0.03)
                    st.session_state.animate_last = False
                else:
                    slot.markdown(
                        f'<div class="gemini-reply-type">{highlight_tablets_html(msg["content"])}</div>',
                        unsafe_allow_html=True,
                    )
            else:
                st.markdown(msg["content"])

    with st.form("gemini_composer_form", clear_on_submit=True):
        c_plus, c_text, c_model, c_send = st.columns([0.55, 5.4, 1.55, 0.75], vertical_alignment="center")
        with c_plus:
            with st.popover("＋", use_container_width=True):
                mode_idx = 1 if st.session_state.attach_mode == "Camera" else 0
                popover_mode = st.radio(
                    "Attach source",
                    ["Upload Image / Prescription", "Camera"],
                    index=mode_idx,
                    key="popover_attach_mode",
                    label_visibility="collapsed",
                )
                attached_file = st.file_uploader(
                    "Upload tablet photo or prescription",
                    type=["png", "jpg", "jpeg", "webp", "pdf"],
                    key="composer_upload",
                )
        with c_text:
            typed_msg = st.text_input(
                "GeminiComposerInput",
                placeholder="Ask Dr. Aegis... (Press Enter to send)",
                label_visibility="collapsed",
            )
        with c_model:
            chosen_key = st.selectbox(
                "Model",
                list(MODEL_CHOICES.keys()),
                index=list(MODEL_CHOICES.keys()).index(st.session_state.selected_model_key),
                label_visibility="collapsed",
            )
        with c_send:
            send_clicked = st.form_submit_button("↑", type="primary", use_container_width=True)

    st.session_state.attach_mode = popover_mode

    if st.session_state.attach_mode == "Camera":
        cam_capture = st.camera_input("Take tablet photo", key="composer_camera_live")
        if cam_capture is not None:
            st.session_state.camera_photo = cam_capture

    st.markdown(
        f'<div class="composer-disclaimer">{_xml_escape(DISCLAIMER_LINE)}</div>',
        unsafe_allow_html=True,
    )

    if send_clicked:
        st.session_state.selected_model_key = chosen_key
        user_text = (typed_msg or "").strip()
        media_file = attached_file if attached_file is not None else st.session_state.camera_photo
        image_obj: Image.Image | None = None
        pdf_note = ""

        if media_file is not None:
            fname = getattr(media_file, "name", "camera.jpg").lower()
            raw_bytes = media_file.getvalue()
            if fname.endswith(".pdf"):
                chunks = extract_pdf_chunks(raw_bytes, getattr(media_file, "name", "prescription.pdf"))
                pdf_note = " ".join(chunks)[:1500]
                if not user_text:
                    user_text = "Please review this uploaded prescription."
            else:
                image_obj = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
                if not user_text:
                    user_text = "Please inspect this tablet or strip photo."

        if not user_text:
            st.warning("Enter a message or attach a photo/prescription first.")
        else:
            display_user = user_text if media_file is None else f"{user_text} *(attached)*"
            st.session_state.messages.append({"role": "user", "content": display_user})

            if is_clearly_non_medical(user_text, has_attachment=media_file is not None):
                refusal_reply = f"{NON_MEDICAL_REFUSAL}\n\n{FOOTER_LINE}"
                st.session_state.messages.append({"role": "assistant", "content": refusal_reply})
                st.session_state.camera_photo = None
                st.session_state.attach_mode = "Upload Image / Prescription"
                st.session_state.animate_last = True
                st.rerun()

            if detect_emergency(f"{user_text} {st.session_state.patient_allergies}"):
                st.markdown(
                    f'<div class="emergency-banner"><strong>Urgent care advised.</strong> {FOOTER_LINE}</div>',
                    unsafe_allow_html=True,
                )

            provider_name, model_id = MODEL_CHOICES[chosen_key]
            transcript = build_transcript(st.session_state.messages, pdf_note)
            pdf_context = retrieve_context(st.session_state.pdf_chunks, transcript)
            allow_tablets = has_reported_symptoms(
                st.session_state.messages,
                attachment_note=pdf_note,
                has_image=image_obj is not None,
            )

            if st.session_state.active_flow == "consultation":
                sys_prompt = CONSULTATION_PROMPT.format(
                    patient_name=st.session_state.patient_name or "Patient",
                    age=st.session_state.patient_age or "Not provided",
                    sex=st.session_state.patient_sex or "Not provided",
                    weight=st.session_state.patient_weight or "Not provided",
                    allergies=st.session_state.patient_allergies or "None reported",
                    notes=st.session_state.patient_notes or "None",
                    footer=FOOTER_LINE,
                    pdf_context=pdf_context,
                )
            else:
                sys_prompt = ENQUIRY_PROMPT.format(footer=FOOTER_LINE, pdf_context=pdf_context)

            try:
                res = generate_response(
                    provider=provider_name,
                    model_name=model_id,
                    api_keys=api_keys,
                    system_prompt=sys_prompt,
                    user_prompt=transcript,
                    image=image_obj if provider_name == "Gemini" else None,
                )
                reply = format_bullet_reply(res.text, max_bullets=4, allow_tablets=allow_tablets)
                st.session_state.messages.append({"role": "assistant", "content": reply})
                st.session_state.camera_photo = None
                st.session_state.attach_mode = "Upload Image / Prescription"
                st.session_state.animate_last = True
                st.rerun()
            except Exception as exc:
                st.error(str(exc))

    if st.session_state.active_flow == "consultation" and len(st.session_state.messages) >= 2:
        st.divider()
        p1, p2 = st.columns(2)
        with p1:
            if st.button("Generate Prescription PDF", use_container_width=True):
                provider_name, model_id = MODEL_CHOICES[st.session_state.selected_model_key]
                transcript = build_transcript(st.session_state.messages)
                pdf_context = retrieve_context(st.session_state.pdf_chunks, transcript)
                allow_tablets = has_reported_symptoms(st.session_state.messages)
                sys_prompt = CONSULTATION_PROMPT.format(
                    patient_name=st.session_state.patient_name or "Patient",
                    age=st.session_state.patient_age or "Not provided",
                    sex=st.session_state.patient_sex or "Not provided",
                    weight=st.session_state.patient_weight or "Not provided",
                    allergies=st.session_state.patient_allergies or "None reported",
                    notes=st.session_state.patient_notes or "None",
                    footer=FOOTER_LINE,
                    pdf_context=pdf_context,
                )
                rx_prompt = (
                    f"{transcript}\n\nProvide ONLY the final symptom-matched tablet prescription bullets "
                    "(ALL-CAPS generic name, metric strength, form/route, timing, duration, and red flags)."
                )
                try:
                    res = generate_response(
                        provider=provider_name,
                        model_name=model_id,
                        api_keys=api_keys,
                        system_prompt=sys_prompt,
                        user_prompt=rx_prompt,
                        image=None,
                    )
                    rx_text = format_bullet_reply(res.text, max_bullets=4, allow_tablets=allow_tablets)
                    st.session_state.rx_text = rx_text
                    st.session_state.rx_pdf = generate_prescription_pdf(
                        patient_name=st.session_state.patient_name,
                        age=st.session_state.patient_age,
                        sex=st.session_state.patient_sex,
                        weight=st.session_state.patient_weight,
                        allergies=st.session_state.patient_allergies,
                        notes=st.session_state.patient_notes,
                        summary_text=rx_text,
                        messages=st.session_state.messages,
                    )
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))

        with p2:
            if st.session_state.rx_pdf:
                st.download_button(
                    label="Download Prescription PDF",
                    data=st.session_state.rx_pdf,
                    file_name=f"prescription_{datetime.now().strftime('%Y%m%d_%H%M')}.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                )

    st.markdown(f'<div class="pinned-footer">{FOOTER_LINE}</div>', unsafe_allow_html=True)


if __name__ == "__main__":
    main()