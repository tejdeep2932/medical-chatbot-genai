from __future__ import annotations

import csv
from datetime import datetime
import streamlit as st
from PIL import Image

from guardrails import (
    FOOTER_LINE,
    build_prompt_suggestions,
    detect_emergency,
    emergency_response,
    enforce_footer,
)
from providers import DEFAULT_MODELS, generate_response
from rag_store import MedicalPdfStore
from theme import apply_cinematic_theme, render_hero, render_result_card

st.set_page_config(page_title="Medical AI Identifier", page_icon="🩺", layout="wide")
apply_cinematic_theme()

if "pdf_store" not in st.session_state:
    st.session_state.pdf_store = MedicalPdfStore()
if "prompt_text" not in st.session_state:
    st.session_state.prompt_text = ""

with st.sidebar:
    st.header("🔑 API Keys & Models")
    provider = st.selectbox(
        "Primary Provider",
        ["Gemini", "Claude", "ChatGPT (OpenAI)", "Grok (xAI)"],
    )
    compare_enabled = st.checkbox("Compare with second provider (GenAI Eval)")
    second_provider = None
    if compare_enabled:
        candidates = [p for p in DEFAULT_MODELS if p != provider]
        second_provider = st.selectbox("Comparison Provider", candidates)

    api_keys = {
        "gemini": st.text_input("Gemini API Key", type="password"),
        "claude": st.text_input("Claude API Key", type="password"),
        "openai": st.text_input("ChatGPT (OpenAI) API Key", type="password"),
        "grok": st.text_input("Grok (xAI) API Key", type="password"),
    }
    model_name = st.text_input("Primary Model ID", value=DEFAULT_MODELS[provider])
    second_model = (
        st.text_input("Comparison Model ID", value=DEFAULT_MODELS[second_provider])
        if second_provider
        else ""
    )

    st.divider()
    st.header("📚 Online & Uploaded PDFs")
    pdf_urls_raw = st.text_area(
        "Online PDF URLs (1 per line)",
        placeholder="https://example.org/medical-guide.pdf",
        height=90,
    )
    uploaded_pdfs = st.file_uploader(
        "Upload Medical PDFs", type=["pdf"], accept_multiple_files=True
    )

    if st.button("Load / Refresh PDF Knowledge", use_container_width=True):
        urls = [u.strip() for u in pdf_urls_raw.splitlines() if u.strip()]
        errs = st.session_state.pdf_store.load_sources(urls, uploaded_pdfs)
        for e in errs:
            st.warning(e)
        st.success(f"Indexed {len(st.session_state.pdf_store.chunks)} chunk(s).")

    for src in st.session_state.pdf_store.sources:
        st.caption(f"• {src}")

render_hero(
    title="Medical AI Identifier",
    subtitle="Smart AI-powered tablet recognition • Symptom triage • Online & uploaded PDF grounding",
    badge="GenAI Clinical Prototype",
)

mode = st.radio(
    "Analysis Mode",
    ["Tablet Image + Uses", "Symptom Checker + Tablets", "General Medical Q&A"],
    horizontal=True,
)

left_col, right_col = st.columns([1, 1.2], gap="large")

with left_col:
    st.subheader("Upload or Capture Image")
    tabs = st.tabs(["📁 Upload Image", "📷 Camera"])
    selected_img_file = None

    with tabs[0]:
        up = st.file_uploader(
            "Choose a clear tablet/strip image (PNG, JPG, WEBP)",
            type=["png", "jpg", "jpeg", "webp"],
        )
        if up:
            selected_img_file = up

    with tabs[1]:
        cam = st.camera_input("Capture tablet or strip")
        if cam:
            selected_img_file = cam

    pil_image: Image.Image | None = None
    if selected_img_file is not None:
        pil_image = Image.open(selected_img_file).convert("RGB")
        st.image(pil_image, caption="Selected Image", use_container_width=True)

with right_col:
    st.subheader("Prompt, Suggestions & Analysis")
    prompt_input = st.text_area(
        "Enter symptoms or question",
        value=st.session_state.prompt_text,
        height=105,
        placeholder="e.g., Fever and sore throat for 2 days, or ask why this tablet is used...",
    )
    st.session_state.prompt_text = prompt_input

    suggestions = build_prompt_suggestions(prompt_input, mode)
    st.markdown("**Prompt Suggestions:**")
    s_cols = st.columns(len(suggestions))
    for i, s in enumerate(suggestions):
        if s_cols[i].button(f"Apply #{i+1}", key=f"sug_{i}", use_container_width=True):
            st.session_state.prompt_text = s
            st.rerun()
        st.caption(s)

    allergies = st.text_input(
        "Known Allergies / Current Medications (optional)",
        placeholder="e.g., penicillin allergy, aspirin sensitivity",
    )

    b1, b2 = st.columns(2)
    run_clicked = b1.button("Identify / Analyze", type="primary", use_container_width=True)
    clear_clicked = b2.button("Clear", use_container_width=True)

    if clear_clicked:
        st.session_state.prompt_text = ""
        st.session_state.pop("outputs", None)
        st.rerun()

    if run_clicked:
        query_text = st.session_state.prompt_text.strip() or (
            "Identify this tablet/strip from the image and explain why it is used."
            if pil_image is not None
            else "Provide a general medical summary."
        )

        if detect_emergency(query_text):
            st.session_state.outputs = [
                ("Emergency Guardrail", "rule", emergency_response(), 0.0, [])
            ]
        else:
            pdf_context, citations = st.session_state.pdf_store.format_context(query_text, top_k=5)
            system_prompt = f"""
You are a GenAI medical prototype assistant grounded in provided PDFs.
Follow these rules strictly:
1. If a tablet/pill image is provided, state what it appears to be (noting imprint/packaging uncertainty), explain WHY it is used, and warn against unverified pill identification.
2. If symptoms are entered, explain what conditions/issues they can lead to, and you may mention commonly discussed OTC tablets with allergy, age, and dosing caveats.
3. Ground facts in the PDF CONTEXT below when relevant and note gaps.
4. Always end with the exact line: {FOOTER_LINE}

PDF CONTEXT:
{pdf_context}
"""
            user_prompt = (
                f"Mode: {mode}\n"
                f"Allergies/Meds: {allergies or 'None specified'}\n"
                f"User Input: {query_text}"
            )

            targets = [(provider, model_name)]
            if compare_enabled and second_provider:
                targets.append((second_provider, second_model))

            results = []
            with open("eval_results.csv", "a", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                for prov, mdl in targets:
                    try:
                        res = generate_response(
                            provider=prov,
                            model_name=mdl,
                            api_keys=api_keys,
                            system_prompt=system_prompt,
                            user_prompt=user_prompt,
                            pil_image=pil_image,
                        )
                        final_text = enforce_footer(res.text)
                        results.append((prov, mdl, final_text, res.latency_sec, citations))
                        writer.writerow([
                            datetime.utcnow().isoformat(),
                            mode,
                            prov,
                            mdl,
                            res.latency_sec,
                            len(citations),
                        ])
                    except Exception as exc:
                        err_text = enforce_footer(f"Error from {prov}: {exc}")
                        results.append((prov, mdl, err_text, 0.0, citations))

            st.session_state.outputs = results

    st.divider()
    st.subheader("Analysis Details")
    if "outputs" in st.session_state:
        for prov, mdl, text, latency, citations in st.session_state.outputs:
            render_result_card(
                provider=prov,
                model=mdl,
                latency=latency,
                body_markdown=text,
                citations=citations,
                footer_line=FOOTER_LINE,
            )
    else:
        st.info("Your tablet usage explanation, symptom possibilities, OTC notes, and emergency line will appear here.")