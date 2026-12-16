import os
import time
from typing import Any
from dotenv import load_dotenv
from google import genai
from redisvl.query import VectorQuery
from redisvl.query.filter import Tag
from redisvl.redis.utils import array_to_buffer

from src.cache.key_builder import build_context_hash
from src.cache.policies import choose_ttl, pick_victim
from src.cache.schema import get_cache_index

load_dotenv(override=True)


class SemanticCacheEngine:
    def __init__(
        self,
        redis_url: str = "redis://localhost:6379",
        similarity_threshold: float = 0.85,
        default_ttl: int = 86400,
        max_entries: int = 100,
    ):
        self.index = get_cache_index(redis_url=redis_url)
        self.similarity_threshold = similarity_threshold
        self.default_ttl = default_ttl
        self.max_entries = max_entries
        self.gemini = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

    def _embed(self, text: str) -> list[float]:
        res = self.gemini.models.embed_content(
            model="gemini-embedding-2", contents=text, config={"output_dimensionality": 768}
        )
        return res.embeddings[0].values

    def lookup(
        self, prompt: str, model: str, system_prompt: str = "",
        temperature: float = 0.0, max_tokens: int | None = None, threshold: float | None = None,
    ) -> dict[str, Any]:
        ctx_hash = build_context_hash(model, system_prompt, temperature, max_tokens)
        vec = self._embed(prompt)
        cutoff = threshold if threshold is not None else self.similarity_threshold

        query = VectorQuery(
            vector=vec,
            vector_field_name="prompt_embedding",
            return_fields=["original_prompt", "response_text", "model"],
            num_results=1,
            filter_expression=Tag("context_hash") == ctx_hash,
        )

        try:
            results = self.index.query(query)
        except Exception as err:
            if "No such index" not in str(err):
                raise
            self.index.create(overwrite=False)
            results = self.index.query(query)

        if not results:
            return {"hit": False, "similarity": 0.0, "embedding": vec}

        match = results[0]
        sim = round(1.0 - float(match["vector_distance"]), 4)
        if sim >= cutoff:
            self.index.client.hincrby(match["id"], "hit_count", 1)
            return {"hit": True, "similarity": sim, "data": match}

        return {"hit": False, "similarity": sim, "embedding": vec}

    def store(
        self, prompt: str, response_text: str, model: str, system_prompt: str = "",
        temperature: float = 0.0, max_tokens: int | None = None, prompt_tokens: int = 0,
        completion_tokens: int = 0, finish_reason: str = "stop", precomputed_embedding: list[float] | None = None,
    ) -> str:
        # Evict least-used/oldest entry if cache reached max_entries
        while len(self.index.client.keys("cache_entry:*")) >= self.max_entries:
            victim = pick_victim(self.index.client)
            if not victim:
                break
            self.index.client.delete(victim)

        ttl = choose_ttl(prompt, self.default_ttl)
        vec = precomputed_embedding or self._embed(prompt)
        record = {
            "context_hash": build_context_hash(model, system_prompt, temperature, max_tokens),
            "original_prompt": prompt,
            "response_text": response_text,
            "model": model,
            "finish_reason": finish_reason,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "created_at": int(time.time()),
            "ttl_seconds": ttl,
            "hit_count": 0,
            "prompt_embedding": array_to_buffer(vec, dtype="float32"),
        }

        keys = self.index.load([record])
        self.index.client.expire(keys[0], ttl)
        return keys[0]

    def clear(self, model: str | None = None) -> int:
        """Clears all cached entries, or only entries for a specific model."""
        keys = self.index.client.keys("cache_entry:*")
        if model:
            keys = [
                k for k in keys
                if (v := self.index.client.hget(k, "model")) and (v.decode() if isinstance(v, bytes) else v) == model
            ]
        return int(self.index.client.delete(*keys)) if keys else 0

    def stats(self) -> dict[str, Any]:
        return {
            "cached_entries": len(self.index.client.keys("cache_entry:*")),
            "max_entries": self.max_entries,
            "similarity_threshold": self.similarity_threshold,
            "default_ttl_seconds": self.default_ttl,
        }
