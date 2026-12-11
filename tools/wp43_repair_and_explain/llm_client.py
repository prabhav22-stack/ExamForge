"""Gemini/Groq access for WP43 offline tools ONLY (never imported by core/app).

Keys come from env or .streamlit/secrets.toml and are never printed.
"""

from __future__ import annotations

import os
import tomllib
from pathlib import Path
from typing import Optional, Tuple

RECONSTRUCT_MODELS = ("gemini-3.8-flash", "gemini-4-hydrogen")
EXPLAIN_MODEL_CLEAN = "gemini-3.5-flash-lite"
EXPLAIN_MODEL_COMPLEX = "gemini-3.8-flash"
GROQ_MODEL = "openai/gpt-oss-120b"

_SECRETS_PATH = Path(".streamlit/secrets.toml")


def _secrets() -> dict:
    try:
        if _SECRETS_PATH.exists():
            return tomllib.load(open(_SECRETS_PATH, "rb"))
    except Exception:
        pass
    return {}


def api_key(env_name: str) -> str:
    val = os.environ.get(env_name, "").strip()
    if val:
        return val
    return str(_secrets().get(env_name, "") or "").strip()


def gemini_client():
    from google import genai

    key = api_key("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("GEMINI_API_KEY not configured")
    return genai.Client(api_key=key)


def call_gemini_structured(client, model: str, prompt: str, schema, *, grounded: bool = False):
    """One structured-output call; returns a validated pydantic model."""
    from google.genai import types

    config_kwargs = dict(response_mime_type="application/json", response_schema=schema)
    if grounded:
        config_kwargs["tools"] = [types.Tool(google_search=types.GoogleSearch())]
    resp = client.models.generate_content(
        model=model, contents=prompt, config=types.GenerateContentConfig(**config_kwargs)
    )
    text = getattr(resp, "text", "") or ""
    return schema.model_validate_json(text)


def call_gemini_any_model(models, prompt: str, schema, *, grounded: bool = False) -> Tuple[object, str]:
    """Try models in order (quota/model-availability fallback)."""
    client = gemini_client()
    last_exc: Optional[Exception] = None
    for model in models:
        try:
            return call_gemini_structured(client, model, prompt, schema, grounded=grounded), model
        except Exception as exc:  # quota, not-found, transient — try next model
            last_exc = exc
    raise RuntimeError(f"all Gemini models failed: {type(last_exc).__name__ if last_exc else 'unknown'}")
