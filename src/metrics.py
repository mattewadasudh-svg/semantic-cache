from prometheus_client import Counter, Histogram

REQUESTS_TOTAL = Counter("semantic_cache_requests_total", "Total proxy requests", ["outcome", "model"])
LATENCY_SECONDS = Histogram(
    "semantic_cache_latency_seconds",
    "Request latency in seconds",
    ["outcome"],
    buckets=(0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 15.0, 30.0),
)
TOKENS_SAVED_TOTAL = Counter("semantic_cache_tokens_saved_total", "LLM tokens avoided via cache hits")


class MetricsTracker:
    """Tracks live hit rate, latency speedup, and token savings."""

    def __init__(self):
        self.hits = 0
        self.misses = 0
        self.hit_ms: list[float] = []
        self.miss_ms: list[float] = []
        self.tokens_saved = 0

    def record(self, outcome: str, model: str, duration_sec: float, saved_tokens: int = 0) -> None:
        ms = round(duration_sec * 1000, 1)
        REQUESTS_TOTAL.labels(outcome=outcome, model=model).inc()
        LATENCY_SECONDS.labels(outcome=outcome).observe(duration_sec)

        if outcome == "HIT":
            self.hits += 1
            self.hit_ms.append(ms)
            if saved_tokens > 0:
                self.tokens_saved += saved_tokens
                TOKENS_SAVED_TOTAL.inc(saved_tokens)
        else:
            self.misses += 1
            self.miss_ms.append(ms)

    def summary(self) -> dict:
        total = self.hits + self.misses
        hit_rate = round((self.hits / total) * 100, 1) if total else 0.0
        avg_hit = round(sum(self.hit_ms) / len(self.hit_ms), 1) if self.hit_ms else 0.0
        avg_miss = round(sum(self.miss_ms) / len(self.miss_ms), 1) if self.miss_ms else 0.0
        speedup = round(avg_miss / avg_hit, 2) if (avg_hit > 0 and avg_miss > 0) else 0.0
        est_usd = round((self.tokens_saved / 1_000_000) * 0.30, 6)

        return {
            "total_requests": total,
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate_percent": hit_rate,
            "avg_hit_latency_ms": avg_hit,
            "avg_miss_latency_ms": avg_miss,
            "speedup_factor": f"{speedup}x",
            "tokens_saved": self.tokens_saved,
            "estimated_cost_saved_usd": est_usd,
        }
