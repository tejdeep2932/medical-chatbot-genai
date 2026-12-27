from __future__ import annotations

import html
import streamlit as st

CINEMATIC_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&family=Inter:wght@400;500;600&display=swap');

:root {
  --bg-panel: rgba(13, 23, 38, 0.80);
  --border-glow: rgba(45, 212, 191, 0.30);
  --accent-teal: #2dd4bf;
  --accent-blue: #38bdf8;
  --text-main: #e6f1ff;
  --text-muted: #8fa3bf;
}

.stApp {
  background:
    radial-gradient(circle at 12% 15%, rgba(45, 212, 191, 0.14), transparent 38%),
    radial-gradient(circle at 88% 8%, rgba(56, 189, 248, 0.16), transparent 42%),
    linear-gradient(160deg, #050911 0%, #091322 55%, #060c16 100%);
  color: var(--text-main);
  font-family: 'Inter', sans-serif;
}

h1, h2, h3, .cine-title {
  font-family: 'Space Grotesk', sans-serif !important;
  letter-spacing: -0.02em;
}

.cine-hero {
  position: relative;
  padding: 1.5rem 1.75rem;
  border-radius: 18px;
  background: linear-gradient(135deg, rgba(15, 28, 46, 0.92), rgba(8, 17, 30, 0.88));
  border: 1px solid var(--border-glow);
  box-shadow: 0 20px 50px rgba(0, 0, 0, 0.55), inset 0 1px 0 rgba(255, 255, 255, 0.07);
  margin-bottom: 1.25rem;
  overflow: hidden;
}

.cine-kicker {
  display: inline-block;
  font-size: 0.72rem;
  text-transform: uppercase;
  letter-spacing: 0.14em;
  color: var(--accent-teal);
  border: 1px solid rgba(45, 212, 191, 0.35);
  background: rgba(45, 212, 191, 0.08);
  padding: 0.25rem 0.65rem;
  border-radius: 999px;
  margin-bottom: 0.65rem;
}

.cine-sub {
  color: var(--text-muted);
  margin: 0.35rem 0 0;
  font-size: 0.96rem;
}

.cine-card {
  background: var(--bg-panel);
  backdrop-filter: blur(12px);
  border: 1px solid rgba(148, 163, 184, 0.18);
  border-radius: 16px;
  padding: 1.15rem 1.25rem;
  margin-bottom: 1rem;
  box-shadow: 0 12px 32px rgba(0, 0, 0, 0.38);
}

.cine-meta {
  display: flex;
  flex-wrap: wrap;
  gap: 0.5rem;
  margin-bottom: 0.75rem;
}

.cine-pill {
  font-size: 0.78rem;
  padding: 0.22rem 0.65rem;
  border-radius: 999px;
  background: rgba(56, 189, 248, 0.12);
  border: 1px solid rgba(56, 189, 248, 0.3);
  color: #bae6fd;
}

.cine-emergency {
  margin-top: 0.85rem;
  padding: 0.8rem 1rem;
  border-radius: 12px;
  border-left: 4px solid #fb7185;
  background: rgba(190, 18, 60, 0.16);
  color: #ffe4e6;
  font-weight: 600;
}

div[data-testid="stButton"] > button[kind="primary"] {
  background: linear-gradient(135deg, #14b8a6, #0284c7) !important;
  color: #041019 !important;
  font-weight: 700 !important;
  border: none !important;
  border-radius: 12px !important;
  box-shadow: 0 8px 24px rgba(20, 184, 166, 0.28);
}

[data-testid="stSidebar"] {
  background: rgba(7, 13, 24, 0.94) !important;
  border-right: 1px solid rgba(148, 163, 184, 0.14);
}
</style>
"""


def apply_cinematic_theme() -> None:
    st.markdown(CINEMATIC_CSS, unsafe_allow_html=True)


def render_hero(title: str, subtitle: str, badge: str = "GenAI Clinical Lab") -> None:
    st.markdown(
        f"""
        <section class="cine-hero">
          <div class="cine-kicker">{html.escape(badge)}</div>
          <h1 class="cine-title" style="margin:0;font-size:2rem;">{html.escape(title)}</h1>
          <p class="cine-sub">{html.escape(subtitle)}</p>
        </section>
        """,
        unsafe_allow_html=True,
    )


def render_result_card(
    provider: str,
    model: str,
    latency: float,
    body_markdown: str,
    citations: list[str],
    footer_line: str = "Consult doctor in emergency.",
) -> None:
    pills = [
        f'<span class="cine-pill">{html.escape(provider)}</span>',
        f'<span class="cine-pill">{html.escape(model)}</span>',
        f'<span class="cine-pill">{latency:.2f}s</span>',
    ]
    if citations:
        pills.append(f'<span class="cine-pill">{len(set(citations))} PDF refs</span>')

    st.markdown(
        f'<div class="cine-card"><div class="cine-meta">{"".join(pills)}</div>',
        unsafe_allow_html=True,
    )
    st.markdown(body_markdown)
    if citations:
        st.caption("Sources: " + ", ".join(dict.fromkeys(citations)))
    st.markdown(
        f'<div class="cine-emergency">🚨 {html.escape(footer_line)}</div></div>',
        unsafe_allow_html=True,
    )