import time
import httpx
from openai import OpenAI
from src.cache.policies import choose_ttl

MODEL = "gemini-3.5-flash-lite"
client = OpenAI(base_url="http://localhost:8000/v1", api_key="free-proxy", timeout=30.0)

# 1. Smart TTL check (300s for live queries vs 86400s for static facts)
print("1. TTL (live)  :", choose_ttl("What is the stock price today?"), "sec")
print("   TTL (static):", choose_ttl("What is a binary tree?"), "sec")

# 2. Clear cache, store 1 answer, and test strict threshold header (0.99 -> forces MISS)
httpx.delete("http://localhost:8000/cache")
client.chat.completions.create(model=MODEL, messages=[{"role": "user", "content": "What is Kubernetes in one line?"}])
time.sleep(2)

strict = client.chat.completions.with_raw_response.create(
    model=MODEL,
    messages=[{"role": "user", "content": "Explain Kubernetes briefly"}],
    extra_headers={"X-Cache-Threshold": "0.99"},
)
print("2. Strict threshold (0.99) -> X-Cache:", strict.headers.get("X-Cache"))

# 3. Inspect stats and test DELETE /cache invalidation
print("3. Stats before clear:", httpx.get("http://localhost:8000/cache/stats").json())
print("4. Clear cache       :", httpx.delete("http://localhost:8000/cache").json())
print("5. Stats after clear :", httpx.get("http://localhost:8000/cache/stats").json())
