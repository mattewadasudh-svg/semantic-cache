import os
from dotenv import load_dotenv
from src.cache.engine import SemanticCacheEngine

# Load variables from .env
load_dotenv()

# Read threshold from .env (defaults to 0.85 if not set)
threshold = float(os.getenv("SIMILARITY_THRESHOLD", 0.85))
cache = SemanticCacheEngine(similarity_threshold=threshold)

# 1. Ask a question (Miss if Redis is fresh, Hit if already saved)
q1 = "What is Python?"
res1 = cache.lookup(prompt=q1, model="gemini-3.8-flash", system_prompt="Be concise.")
print("Test 1 (First time):", res1["hit"])

# FIX: Only store in Redis when lookup() was a MISS (hit == False)
if not res1["hit"]:
    cache.store(
        prompt=q1,
        response_text="Python is a high-level, interpreted programming language.",
        model="gemini-3.8-flash",
        system_prompt="Be concise.",
        prompt_tokens=12,
        completion_tokens=10,
        precomputed_embedding=res1["embedding"],
    )

# 2. Ask the same meaning with different words (Expected: True = Hit)
q2 = "Explain Python to me"
res2 = cache.lookup(prompt=q2, model="gemini-3.8-flash", system_prompt="Be concise.")
print("Test 2 (Paraphrased):", res2["hit"], "| Similarity:", res2["similarity"])

# 3. Ask the exact same question with a DIFFERENT system prompt (Expected: False = Miss)
res3 = cache.lookup(prompt=q1, model="gemini-3.8-flash", system_prompt="Talk like a pirate.")
print("Test 3 (Different system prompt):", res3["hit"])
