import json
import os
import time
import uuid
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

from src.cache.engine import SemanticCacheEngine
from src.proxy.router import get_provider

load_dotenv(override=True)
app = FastAPI(title="Semantic Cache Proxy")

# Start our Phase 1 cache engine
cache = SemanticCacheEngine(
    redis_url=os.getenv("REDIS_URL", "redis://localhost:6379"),
    similarity_threshold=float(os.getenv("SIMILARITY_THRESHOLD", 0.85)),
    default_ttl=int(os.getenv("DEFAULT_TTL_SECONDS", 86400)),
)


# --- OpenAI-Compatible Request Shape ---
class Message(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    model: str = "gemini-2.5-flash"
    messages: list[Message]
    temperature: float = 0.0
    max_tokens: int | None = None
    stream: bool = False


def format_response(model: str, text: str, p_tok: int = 0, c_tok: int = 0) -> dict:
    """Wraps plain text into the exact JSON structure OpenAI clients expect."""
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:10]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": p_tok, "completion_tokens": c_tok, "total_tokens": p_tok + c_tok},
    }


# --- Main Drop-In Proxy Endpoint ---
@app.post("/v1/chat/completions")
async def chat_completions(req: ChatRequest):
    # Extract system instructions and the user's latest question
    system_prompt = "\n".join(m.content for m in req.messages if m.role == "system")
    user_prompts = [m.content for m in req.messages if m.role == "user"]
    if not user_prompts:
        raise HTTPException(status_code=400, detail="Need at least one user message.")
    user_prompt = user_prompts[-1]

    # Step 1: Check Semantic Cache first
    hit_info = cache.lookup(user_prompt, req.model, system_prompt, req.temperature, req.max_tokens)

    # PATH A: CACHE HIT -> Serve saved answer immediately!
    if hit_info["hit"]:
        answer = hit_info["data"]["response_text"]
        headers = {"X-Cache": "HIT", "X-Cache-Similarity": str(hit_info["similarity"])}

        # If caller asked for streaming, send saved answer in one instant chunk
        if req.stream:
            async def instant_stream():
                chunk = {"choices": [{"index": 0, "delta": {"content": answer}, "finish_reason": "stop"}]}
                yield f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n"
            return StreamingResponse(instant_stream(), media_type="text/event-stream", headers=headers)

        return JSONResponse(content=format_response(req.model, answer), headers=headers)

    # PATH B: CACHE MISS -> Route to free LLM provider
    try:
        provider, client, clean_model = get_provider(req.model)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    headers = {"X-Cache": "MISS", "X-Cache-Provider": provider}
    api_msgs = [{"role": m.role, "content": m.content} for m in req.messages]

    # Sub-path B1: Streaming Miss -> Stream to user + buffer in memory
    if req.stream:
        async def stream_and_save():
            chunks = []
            done_reason = None
            try:
                stream = await client.chat.completions.create(
                    model=clean_model, messages=api_msgs, temperature=req.temperature,
                    max_tokens=req.max_tokens, stream=True
                )
                async for part in stream:
                    yield f"data: {part.model_dump_json()}\n\n"
                    if part.choices:
                        if part.choices[0].delta.content:
                            chunks.append(part.choices[0].delta.content)
                        if part.choices[0].finish_reason:
                            done_reason = part.choices[0].finish_reason
                yield "data: [DONE]\n\n"

                # Save to Redis ONLY if stream finished completely with 'stop'
                full_text = "".join(chunks).strip()
                if done_reason == "stop" and full_text:
                    cache.store(
                        user_prompt, full_text, req.model, system_prompt,
                        req.temperature, req.max_tokens, precomputed_embedding=hit_info["embedding"]
                    )
            except Exception as err:
                yield f"data: {json.dumps({'error': str(err)})}\n\n"

        return StreamingResponse(stream_and_save(), media_type="text/event-stream", headers=headers)

    # Sub-path B2: Non-Streaming Miss -> Call LLM, save to cache, return JSON
    res = await client.chat.completions.create(
        model=clean_model, messages=api_msgs, temperature=req.temperature, max_tokens=req.max_tokens
    )
    answer = res.choices[0].message.content or ""
    reason = res.choices[0].finish_reason or "stop"
    p_tok = res.usage.prompt_tokens if res.usage else 0
    c_tok = res.usage.completion_tokens if res.usage else 0

    if reason == "stop" and answer.strip():
        cache.store(
            user_prompt, answer, req.model, system_prompt, req.temperature,
            req.max_tokens, p_tok, c_tok, reason, precomputed_embedding=hit_info["embedding"]
        )

    return JSONResponse(content=format_response(req.model, answer, p_tok, c_tok), headers=headers)
