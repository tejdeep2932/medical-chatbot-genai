from __future__ import annotations

import io
import time
from dataclasses import dataclass
from typing import Any

from PIL import Image

DEFAULT_MODELS: dict[str, str] = {
    "Gemini": "gemini-3.5-flash-lite",
    "OpenRouter": "meta-llama/llama-3.3-70b-instruct:free",
    "Groq": "llama-3.3-70b-versatile",

}


@dataclass
class ProviderResponse:
    text: str
    latency_sec: float


def _image_to_jpeg_bytes(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="JPEG")
    return buf.getvalue()


def generate_response(
    provider: str,
    model_name: str,
    api_keys: dict[str, str],
    system_prompt: str,
    user_prompt: str,
    image: Image.Image | None = None,
) -> ProviderResponse:
    t0 = time.perf_counter()

    if provider == "Gemini":
        api_key = api_keys.get("gemini", "")
        if not api_key:
            raise RuntimeError("Missing GEMINI_API_KEY in .streamlit/secrets.toml")
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)
        contents: list[Any] = [user_prompt]
        if image is not None:
            contents.append(
                types.Part.from_bytes(
                    data=_image_to_jpeg_bytes(image),
                    mime_type="image/jpeg",
                )
            )
        resp = client.models.generate_content(
            model=model_name or DEFAULT_MODELS["Gemini"],
            contents=contents,
            config=types.GenerateContentConfig(system_instruction=system_prompt),
        )
        return ProviderResponse(text=resp.text or "", latency_sec=round(time.perf_counter() - t0, 2))

    from openai import OpenAI

    if provider == "OpenRouter":
        api_key = api_keys.get("openrouter", "")
        if not api_key:
            raise RuntimeError("Missing OPENROUTER_API_KEY in .streamlit/secrets.toml")
        client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)
    elif provider == "Groq":
        api_key = api_keys.get("groq", "")
        if not api_key:
            raise RuntimeError("Missing GROQ_API_KEY in .streamlit/secrets.toml")
        client = OpenAI(base_url="https://api.groq.com/openai/v1", api_key=api_key)
    else:
        raise ValueError(f"Unsupported provider: {provider}")

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    resp = client.chat.completions.create(
        model=model_name or DEFAULT_MODELS[provider],
        messages=messages,
    )
    return ProviderResponse(
        text=resp.choices[0].message.content or "",
        latency_sec=round(time.perf_counter() - t0, 2),
    )