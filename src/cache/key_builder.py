import hashlib
import json

def build_context_hash(
    model: str,
    system_prompt: str = "",
    temperature: float = 0.0,
    max_tokens: int | None = None,
) -> str:
    """
    Creates a unique SHA-256 fingerprint for the LLM configuration.
    If any parameter or system prompt changes, this hash changes completely.
    """
    # Put all non-user-prompt settings into a sorted dictionary
    context_payload = {
        "model": model.strip(),
        "system_prompt": system_prompt.strip(),
        "temperature": round(float(temperature), 4),
        "max_tokens": max_tokens,
    }

    # Convert dictionary to a consistent JSON string and hash it
    raw_string = json.dumps(context_payload, sort_keys=True)
    return hashlib.sha256(raw_string.encode("utf-8")).hexdigest()
