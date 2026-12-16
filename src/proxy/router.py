import os
from openai import AsyncOpenAI


def get_provider(model: str) -> tuple[str, AsyncOpenAI, str]:
    """Routes requests to a free LLM provider based on the model name."""
    name = model.lower()

    # 1. Google Gemini & Gemma (Free tier - uses GEMINI_API_KEY from .env)
    if name.startswith(("gemini", "gemma")):
        return (
            "gemini",
            AsyncOpenAI(
                api_key=os.getenv("GEMINI_API_KEY"),
                base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
            ),
            model,
        )

    # 2. Groq Cloud (Optional free tier - e.g. "groq/llama-3.3-70b-versatile")
    if name.startswith("groq/"):
        return (
            "groq",
            AsyncOpenAI(
                api_key=os.getenv("GROQ_API_KEY"),
                base_url="https://api.groq.com/openai/v1",
            ),
            model.split("/", 1)[1],
        )

    # 3. Local Ollama (Optional free local models - e.g. "ollama/llama3.2")
    if name.startswith("ollama/"):
        host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
        return (
            "ollama",
            AsyncOpenAI(api_key="ollama", base_url=f"{host}/v1"),
            model.split("/", 1)[1],
        )

    raise ValueError(f"Unsupported model '{model}'. Use 'gemini-3.8-flash' or 'gemini-3.5-flash-lite'.")
