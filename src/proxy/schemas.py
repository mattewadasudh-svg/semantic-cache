import time
import uuid
from typing import Any
from pydantic import BaseModel


class ChatMessage(BaseModel):
    """Represents one message in a chat conversation (system, user, or assistant)."""
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    """
    Mirrors the exact JSON request format of OpenAI's /v1/chat/completions endpoint.
    Defaults to 'gemini-3.8-flash' (100% free on Google AI Studio).
    """
    model: str = "gemini-3.8-flash"
    messages: list[ChatMessage]
    temperature: float = 0.0
    max_tokens: int | None = None
    stream: bool = False


def extract_prompts(messages: list[ChatMessage]) -> tuple[str, str]:
    """
    Extracts:
      1. system_prompt: all 'system' messages joined together
      2. user_prompt: the latest 'user' question
    """
    system_parts = [m.content for m in messages if m.role == "system"]
    user_parts = [m.content for m in messages if m.role == "user"]

    system_prompt = "\n".join(system_parts)
    user_prompt = user_parts[-1] if user_parts else ""
    return system_prompt, user_prompt


def build_openai_response(
    model: str,
    content: str,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    finish_reason: str = "stop",
) -> dict[str, Any]:
    """
    Formats a plain text answer into the standard OpenAI JSON response structure.
    """
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }
