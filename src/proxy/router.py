import os
from typing import AsyncGenerator
from google import genai
from google.genai import types
from openai import AsyncOpenAI


def _gemini_contents(messages: list[dict]) -> tuple[str | None, list[dict]]:
    """Splits OpenAI-style messages into Gemini system_instruction and contents."""
    sys_parts = [m["content"] for m in messages if m["role"] == "system"]
    system_instruction = "\n".join(sys_parts) if sys_parts else None
    contents = [
        {"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]}
        for m in messages
        if m["role"] != "system"
    ]
    return system_instruction, contents


async def call_gemini(model: str, messages: list[dict], temperature: float, max_tokens: int | None) -> tuple[str, int, int]:
    """Calls Google Gemini natively via google-genai async client."""
    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
    sys_inst, contents = _gemini_contents(messages)
    resp = await client.aio.models.generate_content(
        model=model,
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=sys_inst,
            temperature=temperature,
            max_output_tokens=max_tokens,
        ),
    )
    p_tok = getattr(resp.usage_metadata, "prompt_token_count", 0) or 0
    c_tok = getattr(resp.usage_metadata, "candidates_token_count", 0) or 0
    return (resp.text or ""), p_tok, c_tok


async def stream_gemini(model: str, messages: list[dict], temperature: float, max_tokens: int | None) -> AsyncGenerator[str, None]:
    """Streams text chunks natively from Google Gemini."""
    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
    sys_inst, contents = _gemini_contents(messages)
    stream = await client.aio.models.generate_content_stream(
        model=model,
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=sys_inst,
            temperature=temperature,
            max_output_tokens=max_tokens,
        ),
    )
    async for chunk in stream:
        if chunk.text:
            yield chunk.text


def get_openai_compat_provider(model: str) -> tuple[str, AsyncOpenAI, str]:
    """Handles optional free OpenAI-compatible providers (Groq and local Ollama)."""
    name = model.lower()
    if name.startswith("groq/"):
        return (
            "groq",
            AsyncOpenAI(api_key=os.getenv("GROQ_API_KEY"), base_url="https://api.groq.com/openai/v1", timeout=30.0),
            model.split("/", 1)[1],
        )
    if name.startswith("ollama/"):
        host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
        return (
            "ollama",
            AsyncOpenAI(api_key="ollama", base_url=f"{host}/v1", timeout=30.0),
            model.split("/", 1)[1],
        )
    raise ValueError(f"Unsupported model '{model}'. Use 'gemini-*', 'gemma-*', 'groq/<model>', or 'ollama/<model>'.")
