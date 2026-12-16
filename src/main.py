import json
import os
import time
import uuid
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

from src.cache.engine import SemanticCacheEngine
from src.proxy.router import call_gemini, get_openai_compat_provider, stream_gemini

load_dotenv(override=True)
app = FastAPI(title="Semantic Cache Proxy")

cache = SemanticCacheEngine(
    redis_url=os.getenv("REDIS_URL", "redis://localhost:6379"),
    similarity_threshold=float(os.getenv("SIMILARITY_THRESHOLD", 0.85)),
    default_ttl=int(os.getenv("DEFAULT_TTL_SECONDS", 86400)),
)


class Message(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    model: str
    messages: list[Message]
    temperature: float = 0.0
    max_tokens: int | None = None
    stream: bool = False


def sse_line(cid: str, model: str, content: str = "", finish_reason: str | None = None) -> str:
    delta = {"content": content} if content else {}
    payload = {
        "id": cid,
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }
    return f"data: {json.dumps(payload)}\n\n"


def format_response(model: str, text: str, p_tok: int = 0, c_tok: int = 0) -> dict:
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:10]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": p_tok, "completion_tokens": c_tok, "total_tokens": p_tok + c_tok},
    }


@app.post("/v1/chat/completions")
async def chat_completions(req: ChatRequest):
    system_prompt = "\n".join(m.content for m in req.messages if m.role == "system")
    user_prompts = [m.content for m in req.messages if m.role == "user"]
    if not user_prompts:
        raise HTTPException(status_code=400, detail="Need at least one user message.")
    user_prompt = user_prompts[-1]

    # 1. Semantic Cache Lookup
    try:
        hit_info = cache.lookup(user_prompt, req.model, system_prompt, req.temperature, req.max_tokens)
    except Exception as err:
        raise HTTPException(status_code=502, detail=f"Cache lookup error: {err}")

    # PATH A: CACHE HIT
    if hit_info["hit"]:
        answer = hit_info["data"]["response_text"]
        headers = {"X-Cache": "HIT", "X-Cache-Similarity": str(hit_info["similarity"])}
        if req.stream:
            async def instant_stream():
                cid = f"chatcmpl-{uuid.uuid4().hex[:10]}"
                yield sse_line(cid, req.model, content=answer)
                yield sse_line(cid, req.model, finish_reason="stop")
                yield "data: [DONE]\n\n"
            return StreamingResponse(instant_stream(), media_type="text/event-stream", headers=headers)
        return JSONResponse(content=format_response(req.model, answer), headers=headers)

    # PATH B: CACHE MISS
    is_gemini = req.model.lower().startswith(("gemini", "gemma"))
    provider = "gemini" if is_gemini else req.model.split("/", 1)[0]
    headers = {"X-Cache": "MISS", "X-Cache-Provider": provider}
    api_msgs = [{"role": m.role, "content": m.content} for m in req.messages]

    # Sub-path B1: Streaming Miss
    if req.stream:
        async def stream_and_save():
            cid = f"chatcmpl-{uuid.uuid4().hex[:10]}"
            chunks = []
            try:
                if is_gemini:
                    async for text_piece in stream_gemini(req.model, api_msgs, req.temperature, req.max_tokens):
                        chunks.append(text_piece)
                        yield sse_line(cid, req.model, content=text_piece)
                else:
                    _, client, clean_model = get_openai_compat_provider(req.model)
                    stream = await client.chat.completions.create(
                        model=clean_model, messages=api_msgs, temperature=req.temperature,
                        max_tokens=req.max_tokens, stream=True
                    )
                    async for part in stream:
                        if part.choices and part.choices[0].delta and part.choices[0].delta.content:
                            piece = part.choices[0].delta.content
                            chunks.append(piece)
                            yield sse_line(cid, req.model, content=piece)

                yield sse_line(cid, req.model, finish_reason="stop")
                yield "data: [DONE]\n\n"

                full_text = "".join(chunks).strip()
                if full_text:
                    cache.store(
                        user_prompt, full_text, req.model, system_prompt,
                        req.temperature, req.max_tokens, precomputed_embedding=hit_info["embedding"]
                    )
            except Exception as err:
                yield f"data: {json.dumps({'error': str(err)})}\n\n"

        return StreamingResponse(stream_and_save(), media_type="text/event-stream", headers=headers)

    # Sub-path B2: Non-Streaming Miss
    try:
        if is_gemini:
            answer, p_tok, c_tok = await call_gemini(req.model, api_msgs, req.temperature, req.max_tokens)
        else:
            _, client, clean_model = get_openai_compat_provider(req.model)
            res = await client.chat.completions.create(
                model=clean_model, messages=api_msgs, temperature=req.temperature, max_tokens=req.max_tokens
            )
            answer = res.choices[0].message.content or ""
            p_tok = res.usage.prompt_tokens if res.usage else 0
            c_tok = res.usage.completion_tokens if res.usage else 0
    except Exception as err:
        raise HTTPException(status_code=502, detail=f"Provider error: {err}")

    if answer.strip():
        cache.store(
            user_prompt, answer, req.model, system_prompt, req.temperature,
            req.max_tokens, p_tok, c_tok, "stop", precomputed_embedding=hit_info["embedding"]
        )

    return JSONResponse(content=format_response(req.model, answer, p_tok, c_tok), headers=headers)
