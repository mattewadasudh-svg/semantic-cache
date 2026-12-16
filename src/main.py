import json
import os
import time
import uuid
from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException, Response
from fastapi.responses import JSONResponse, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel

from src.cache.engine import SemanticCacheEngine
from src.metrics import MetricsTracker
from src.proxy.router import call_gemini, get_openai_compat_provider, stream_gemini

load_dotenv(override=True)
app = FastAPI(title="Semantic Cache Proxy")

cache = SemanticCacheEngine(
    redis_url=os.getenv("REDIS_URL", "redis://localhost:6379"),
    similarity_threshold=float(os.getenv("SIMILARITY_THRESHOLD", 0.85)),
    default_ttl=int(os.getenv("DEFAULT_TTL_SECONDS", 86400)),
    max_entries=int(os.getenv("MAX_CACHE_ENTRIES", 100)),
)
metrics = MetricsTracker()


class Message(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    model: str
    messages: list[Message]
    temperature: float = 0.0
    max_tokens: int | None = None
    stream: bool = False


def sse(cid: str, model: str, text: str = "", done: bool = False) -> str:
    chunk = {
        "id": cid, "object": "chat.completion.chunk", "created": int(time.time()), "model": model,
        "choices": [{"index": 0, "delta": {"content": text} if text else {}, "finish_reason": "stop" if done else None}],
    }
    return f"data: {json.dumps(chunk)}\n\n" + ("data: [DONE]\n\n" if done else "")


def format_json(model: str, text: str, p_tok: int = 0, c_tok: int = 0) -> dict:
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:10]}", "object": "chat.completion",
        "created": int(time.time()), "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": p_tok, "completion_tokens": c_tok, "total_tokens": p_tok + c_tok},
    }


@app.get("/metrics")
def prometheus_metrics():
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/cache/stats")
def stats():
    return {**cache.stats(), **metrics.summary()}


@app.delete("/cache")
def clear_cache():
    return {"deleted": cache.clear()}


@app.delete("/cache/model/{model_name}")
def clear_model(model_name: str):
    return {"model": model_name, "deleted": cache.clear(model=model_name)}


@app.post("/v1/chat/completions")
async def chat_completions(
    req: ChatRequest,
    x_cache_threshold: float | None = Header(default=None),
    x_cache_no_store: bool = Header(default=False),
):
    t0 = time.perf_counter()
    sys_prompt = "\n".join(m.content for m in req.messages if m.role == "system")
    users = [m.content for m in req.messages if m.role == "user"]
    if not users:
        raise HTTPException(status_code=400, detail="Need at least one user message.")
    prompt = users[-1]

    hit = cache.lookup(prompt, req.model, sys_prompt, req.temperature, req.max_tokens, threshold=x_cache_threshold)

    # PATH A: CACHE HIT
    if hit["hit"]:
        data = hit["data"]
        ans = data["response_text"]
        saved = int(data.get("prompt_tokens") or 0) + int(data.get("completion_tokens") or 0)
        metrics.record("HIT", req.model, time.perf_counter() - t0, saved_tokens=saved)
        headers = {"X-Cache": "HIT", "X-Cache-Similarity": str(hit["similarity"])}

        if req.stream:
            async def instant():
                cid = f"chatcmpl-{uuid.uuid4().hex[:10]}"
                yield sse(cid, req.model, ans) + sse(cid, req.model, done=True)
            return StreamingResponse(instant(), media_type="text/event-stream", headers=headers)
        return JSONResponse(content=format_json(req.model, ans), headers=headers)

    # PATH B: CACHE MISS
    is_gemini = req.model.lower().startswith(("gemini", "gemma"))
    headers = {"X-Cache": "MISS", "X-Cache-Provider": "gemini" if is_gemini else req.model.split("/", 1)[0]}
    msgs = [{"role": m.role, "content": m.content} for m in req.messages]

    if req.stream:
        async def stream_and_store():
            cid, chunks = f"chatcmpl-{uuid.uuid4().hex[:10]}", []
            if is_gemini:
                async for piece in stream_gemini(req.model, msgs, req.temperature, req.max_tokens):
                    chunks.append(piece)
                    yield sse(cid, req.model, piece)
            else:
                _, client, clean_model = get_openai_compat_provider(req.model)
                stream = await client.chat.completions.create(
                    model=clean_model, messages=msgs, temperature=req.temperature, max_tokens=req.max_tokens, stream=True
                )
                async for part in stream:
                    if part.choices and part.choices[0].delta and part.choices[0].delta.content:
                        piece = part.choices[0].delta.content
                        chunks.append(piece)
                        yield sse(cid, req.model, piece)
            yield sse(cid, req.model, done=True)
            metrics.record("MISS", req.model, time.perf_counter() - t0)
            if (full := "".join(chunks).strip()) and not x_cache_no_store:
                p_est, c_est = max(1, len(prompt) // 4), max(1, len(full) // 4)
                cache.store(prompt, full, req.model, sys_prompt, req.temperature, req.max_tokens, p_est, c_est, precomputed_embedding=hit["embedding"])

        return StreamingResponse(stream_and_store(), media_type="text/event-stream", headers=headers)

    try:
        if is_gemini:
            ans, p_tok, c_tok = await call_gemini(req.model, msgs, req.temperature, req.max_tokens)
        else:
            _, client, clean_model = get_openai_compat_provider(req.model)
            res = await client.chat.completions.create(
                model=clean_model, messages=msgs, temperature=req.temperature, max_tokens=req.max_tokens
            )
            ans = res.choices[0].message.content or ""
            p_tok = res.usage.prompt_tokens if res.usage else 0
            c_tok = res.usage.completion_tokens if res.usage else 0
    except Exception as err:
        raise HTTPException(status_code=502, detail=f"Provider error: {err}")

    metrics.record("MISS", req.model, time.perf_counter() - t0)
    if ans.strip() and not x_cache_no_store:
        cache.store(prompt, ans, req.model, sys_prompt, req.temperature, req.max_tokens, p_tok, c_tok, precomputed_embedding=hit["embedding"])

    return JSONResponse(content=format_json(req.model, ans, p_tok, c_tok), headers=headers)
