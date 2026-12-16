from redisvl.index import SearchIndex

def get_cache_index(redis_url: str = "redis://localhost:6379") -> SearchIndex:
    """
    Defines and creates the Redis vector search index for our semantic cache.
    """
    schema = {
        "index": {
            "name": "llm_semantic_cache",
            "prefix": "cache_entry",      # Every Redis key starts with 'cache_entry:'
            "storage_type": "hash",       # Store each entry as a fast Redis Hash
        },
        "fields": [
            # Exact-match tag so different system prompts/settings never mix
            {"name": "context_hash", "type": "tag"},
            # Stored prompt, answer, and metadata
            {"name": "original_prompt", "type": "text"},
            {"name": "response_text", "type": "text"},
            {"name": "model", "type": "tag"},
            {"name": "finish_reason", "type": "tag"},
            {"name": "prompt_tokens", "type": "numeric"},
            {"name": "completion_tokens", "type": "numeric"},
            {"name": "created_at", "type": "numeric"},
            {"name": "ttl_seconds", "type": "numeric"},
            {"name": "hit_count", "type": "numeric"},
            # Vector field sized to 768 to match our Gemini embedding output
            {
                "name": "prompt_embedding",
                "type": "vector",
                "attrs": {
                    "dims": 768,
                    "distance_metric": "cosine",
                    "algorithm": "hnsw",
                    "datatype": "float32",
                },
            },
        ],
    }

    # Connect to Redis; overwrite=True cleanly resets the index if dims changed
    index = SearchIndex.from_dict(schema, redis_url=redis_url)
    index.create(overwrite=False)
    return index
