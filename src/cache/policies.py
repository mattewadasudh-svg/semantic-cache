VOLATILE_WORDS = ("today", "now", "latest", "news", "weather", "price", "stock", "live", "2026")


def choose_ttl(prompt: str, default_ttl: int = 86400, short_ttl: int = 300) -> int:
    """5-min TTL for live queries; 24-hr TTL for static facts."""
    return short_ttl if any(w in prompt.lower() for w in VOLATILE_WORDS) else default_ttl


def pick_victim(redis_client):
    """Finds the entry with lowest hit_count, breaking ties by oldest created_at."""
    keys = redis_client.keys("cache_entry:*")
    if not keys:
        return None
    return min(
        keys,
        key=lambda k: (
            int(redis_client.hget(k, "hit_count") or 0),
            int(redis_client.hget(k, "created_at") or 0),
        ),
    )
