import os
import time
from typing import Any
from dotenv import load_dotenv
from google import genai
from redisvl.query import VectorQuery
from redisvl.query.filter import Tag
from redisvl.redis.utils import array_to_buffer

from src.cache.key_builder import build_context_hash
from src.cache.schema import get_cache_index

load_dotenv(override=True)


class SemanticCacheEngine:
    def __init__(self, redis_url: str = "redis://localhost:6379", similarity_threshold: float = 0.85, default_ttl: int = 86400):
        self.index = get_cache_index(redis_url=redis_url)
        self.similarity_threshold = similarity_threshold
        self.default_ttl = default_ttl
        self.gemini = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

    def _embed(self, text: str) -> list[float]:
        """Turns a sentence into a 768-number vector using free Gemini embeddings."""
        res = self.gemini.models.embed_content(
            model="gemini-embedding-2", contents=text, config={"output_dimensionality": 768}
        )
        return res.embeddings[0].values

    def lookup(self, prompt: str, model: str, system_prompt: str = "", temperature: float = 0.0, max_tokens: int | None = None) -> dict[str, Any]:
        """Searches Redis for a similar prompt under the exact same settings."""
        ctx_hash = build_context_hash(model, system_prompt, temperature, max_tokens)
        vec = self._embed(prompt)

        query = VectorQuery(
            vector=vec,
            vector_field_name="prompt_embedding",
            return_fields=["original_prompt", "response_text", "model", "prompt_tokens", "completion_tokens"],
            num_results=1,
            filter_expression=Tag("context_hash") == ctx_hash,
        )

        # Self-healing: rebuild index automatically if Redis was flushed
        try:
            results = self.index.query(query)
        except Exception as err:
            if "No such index" in str(err):
                self.index.create(overwrite=False)
                results = self.index.query(query)
            else:
                raise

        if not results:
            return {"hit": False, "similarity": 0.0, "embedding": vec}

        match = results[0]
        similarity = round(1.0 - float(match["vector_distance"]), 4)

        if similarity >= self.similarity_threshold:
            self.index.client.hincrby(match["id"], "hit_count", 1)
            return {"hit": True, "similarity": similarity, "data": match}

        return {"hit": False, "similarity": similarity, "embedding": vec}

    def store(
        self, prompt: str, response_text: str, model: str, system_prompt: str = "",
        temperature: float = 0.0, max_tokens: int | None = None, prompt_tokens: int = 0,
        completion_tokens: int = 0, finish_reason: str = "stop", ttl_seconds: int | None = None,
        precomputed_embedding: list[float] | None = None,
    ) -> str:
        """Saves a completed answer into Redis with an automatic expiration timer."""
        ttl = ttl_seconds or self.default_ttl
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

        try:
            keys = self.index.load([record])
        except Exception as err:
            if "No such index" in str(err):
                self.index.create(overwrite=False)
                keys = self.index.load([record])
            else:
                raise

        self.index.client.expire(keys[0], ttl)
        return keys[0]
