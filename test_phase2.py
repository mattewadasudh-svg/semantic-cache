import time
from openai import OpenAI

# Active free models confirmed in your Google AI Studio account
MODEL_1 = "gemini-3.5-flash-lite"
MODEL_2 = "gemini-flash-latest"

# Standard OpenAI SDK pointed at our local FastAPI proxy
client = OpenAI(base_url="http://localhost:8000/v1", api_key="free-proxy", timeout=30.0)

# 1. First question -> MISS (calls Gemini and stores in Redis)
t0 = time.perf_counter()
r1 = client.chat.completions.with_raw_response.create(
    model=MODEL_1,
    messages=[{"role": "user", "content": "What is Docker in one short sentence?"}],
)
print(f"1. First call  -> X-Cache: {r1.headers.get('X-Cache')} | {(time.perf_counter()-t0)*1000:.0f} ms")
print("   Answer:", r1.parse().choices[0].message.content.strip())
time.sleep(2)

# 2. Similar meaning -> HIT (served from Redis in milliseconds)
t1 = time.perf_counter()
r2 = client.chat.completions.with_raw_response.create(
    model=MODEL_1,
    messages=[{"role": "user", "content": "Explain Docker in a single brief sentence"}],
)
print(f"2. Similar Q   -> X-Cache: {r2.headers.get('X-Cache')} | {(time.perf_counter()-t1)*1000:.0f} ms")
time.sleep(2)

# 3. Different free model -> MISS (isolated by model name)
r3 = client.chat.completions.with_raw_response.create(
    model=MODEL_2,
    messages=[{"role": "user", "content": "What is Docker in one short sentence?"}],
)
print(f"3. Other model -> X-Cache: {r3.headers.get('X-Cache')}")
time.sleep(2)

# 4. Streaming Miss -> Buffers in memory, then Streaming Hit -> Instant
stream1 = client.chat.completions.create(
    model=MODEL_1,
    messages=[{"role": "user", "content": "Give 2 short benefits of Redis."}],
    stream=True,
)
print("4. Stream Miss:", "".join(c.choices[0].delta.content or "" for c in stream1).strip())
time.sleep(2)

t2 = time.perf_counter()
stream2 = client.chat.completions.create(
    model=MODEL_1,
    messages=[{"role": "user", "content": "List two advantages of using Redis."}],
    stream=True,
)
text2 = "".join(c.choices[0].delta.content or "" for c in stream2).strip()
print(f"5. Stream Hit  ({(time.perf_counter()-t2)*1000:.0f} ms):", text2)
