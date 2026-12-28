from __future__ import annotations

import importlib
import os
import streamlit as st


def get_api_key(secret_name: str) -> str:
    """Import API key from Streamlit secrets, environment variables, or Colab Secrets."""
    try:
        if secret_name in st.secrets:
            val = str(st.secrets[secret_name]).strip()
            if val:
                return val
    except Exception:
        pass

    env_val = os.getenv(secret_name, "").strip()
    if env_val:
        return env_val

    try:
        userdata = importlib.import_module("google.colab.userdata")
        colab_val = (userdata.get(secret_name) or "").strip()
        if colab_val:
            os.environ[secret_name] = colab_val
            return colab_val
    except Exception:
        pass

    return ""


def load_api_keys() -> dict[str, str]:
    return {
        "gemini": get_api_key("GEMINI_API_KEY"),
        "openrouter": get_api_key("OPENROUTER_API_KEY"),
        "groq": get_api_key("GROQ_API_KEY"),
    }