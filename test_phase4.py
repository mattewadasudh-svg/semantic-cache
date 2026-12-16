import time
import httpx
from openai import OpenAI

MODEL = "gemini-3.5-flash-lite"
client = OpenAI(base_url="http://localhost:8000/v1", api_key="free-proxy", timeout=30.0)

# 1. Start fresh
httpx.delete("http://localhost:8000/cache")

# 2. Send 1 MISS + 2 semantic HITs
prompts = [
    "What is a hash table in one short sentence?",
    "Explain a hash table in a single brief sentence",
    "Define hash table in one short line",
]
for i, q in enumerate(prompts, 1):
    res = client.chat.completions.with_raw_response.create(model=MODEL, messages=[{"role": "user", "content": q}])
    print(f"Request {i} -> X-Cache: {res.headers.get('X-Cache')}")
    time.sleep(1.5)

# 3. Inspect live JSON observability metrics
stats = httpx.get("http://localhost:8000/cache/stats").json()
print("\nLive /cache/stats:", stats)

# 4. Verify Prometheus /metrics endpoint
prom_text = httpx.get("http://localhost:8000/metrics").text
has_prom = "semantic_cache_requests_total" in prom_text and "semantic_cache_tokens_saved_total" in prom_text
print("Prometheus /metrics active:", has_prom)
