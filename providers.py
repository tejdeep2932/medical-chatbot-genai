from __future__ import annotations

import base64
import io
import os
import time
from dataclasses import dataclass
from PIL import Image

from google import genai
from google.genai import types as genai_types
import anthropic
from openai import OpenAI

DEFAULT_MODELS = {
    "Gemini": "gemini-3.8-flash",
    "Claude": "claude-sonnet-5-6",
    "ChatGPT (OpenAI)": "gpt-4o-mini",
    "Grok (xAI)": "grok-2-vision-latest",
}


@dataclass
class ProviderResult:
    provider: str
    model: str
    text: str
    latency_sec: float


def _image_to_png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def generate_response(
    provider: str,
    model_name: str,
    api_keys: dict[str, str],
    system_prompt: str,
    user_prompt: str,
    pil_image: Image.Image | None = None,
) -> ProviderResult:
    t0 = time.perf_counter()
    model = (model_name or DEFAULT_MODELS[provider]).strip()

    if provider == "Gemini":
        key = (api_keys.get("gemini") or os.getenv("GEMINI_API_KEY", "")).strip()
        if not key:
            raise ValueError("Missing Gemini API key.")
        client = genai.Client(api_key=key)
        contents: list = [user_prompt]
        if pil_image is not None:
            contents.append(pil_image)
        resp = client.models.generate_content(
            model=model,
            contents=contents,
            config=genai_types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=0.25,
            ),
        )
        text = resp.text or ""

    elif provider == "Claude":
        key = (api_keys.get("claude") or os.getenv("ANTHROPIC_API_KEY", "")).strip()
        if not key:
            raise ValueError("Missing Claude API key.")
        client = anthropic.Anthropic(api_key=key)
        content: list[dict] = []
        if pil_image is not None:
            b64 = base64.b64encode(_image_to_png_bytes(pil_image)).decode("utf-8")
            content.append(
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": "image/png", "data": b64},
                }
            )
        content.append({"type": "text", "text": user_prompt})
        msg = client.messages.create(
            model=model,
            max_tokens=1400,
            system=system_prompt,
            messages=[{"role": "user", "content": content}],
        )
        text = "".join(
            block.text for block in msg.content if getattr(block, "type", "") == "text"
        )

    elif provider in ("ChatGPT (OpenAI)", "Grok (xAI)"):
        is_grok = provider == "Grok (xAI)"
        key = (
            (api_keys.get("grok") or os.getenv("XAI_API_KEY", ""))
            if is_grok
            else (api_keys.get("openai") or os.getenv("OPENAI_API_KEY", ""))
        ).strip()
        if not key:
            raise ValueError(f"Missing {provider} API key.")
        client = OpenAI(
            api_key=key,
            base_url="https://api.x.ai/v1" if is_grok else None,
        )
        user_content: list[dict] = [{"type": "text", "text": user_prompt}]
        if pil_image is not None:
            b64 = base64.b64encode(_image_to_png_bytes(pil_image)).decode("utf-8")
            user_content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{b64}"},
                }
            )
        resp = client.chat.completions.create(
            model=model,
            temperature=0.25,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
        )
        text = resp.choices[0].message.content or ""

    else:
        raise ValueError(f"Unsupported provider: {provider}")

    return ProviderResult(
        provider=provider,
        model=model,
        text=text,
        latency_sec=round(time.perf_counter() - t0, 2),
    )