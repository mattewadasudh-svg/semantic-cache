A drop-in, OpenAI-compatible FastAPI proxy backed by **Redis Stack (HNSW vector search)** and **Google Gemini embeddings** (`gemini-embedding-2`) that caches semantically equivalent LLM responses, reducing end-to-end latency by **8.25x** while cutting redundant token usage.

## Architecture

```text
Client (OpenAI SDK / cURL)
        │  POST /v1/chat/completions  (supports stream=true & X-Cache-Threshold)
        ▼
┌──────────────────────────────────────────────────────────┐
│                 FastAPI Semantic Proxy                   │
│  1. SHA-256 Context Hash (model + system + temp + tokens)│
│  2. Embed User Prompt (768-dim cosine vector)            │
│  3. Redis HNSW Vector Lookup (filtered by context_hash)  │
└───────────────┬──────────────────────────┬───────────────┘
                │ HIT (sim >= threshold)   │ MISS (sim < threshold)
                ▼                          ▼
   Instant JSON / SSE Stream     Provider Router (Gemini / Groq / Ollama)
   + X-Cache: HIT                + Smart TTL & LFU/LRU Eviction Store
   + Prometheus Metrics          + X-Cache: MISS
