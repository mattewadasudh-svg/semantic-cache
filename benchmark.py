import json
import time
import httpx
from openai import OpenAI

MODEL = "gemini-3.5-flash-lite"
PROXY = "http://localhost:8000"
client = OpenAI(base_url=f"{PROXY}/v1", api_key="free-proxy", timeout=45.0)

SEED_PROMPTS = [
    "What is a binary search tree in one short sentence?",
    "Explain how TCP handshake works in one brief sentence.",
    "Define virtual memory in one short sentence.",
]

EVAL_SET = [
    ("Define a binary search tree briefly", True),
    ("How does the TCP three-way handshake work in short?", True),
    ("What is a hash table in one short sentence?", False),
    ("Explain how UDP works in one brief sentence.", False),
]

print("Clearing cache and seeding 3 base prompts...")
httpx.delete(f"{PROXY}/cache")
for q in SEED_PROMPTS:
    client.chat.completions.create(model=MODEL, messages=[{"role": "user", "content": q}])
    time.sleep(4.5)

report = {"model": MODEL, "thresholds": {}}

for thresh in [0.80, 0.85, 0.90]:
    tp = fp = fn = tn = 0
    for query, expected_hit in EVAL_SET:
        res = client.chat.completions.with_raw_response.create(
            model=MODEL,
            messages=[{"role": "user", "content": query}],
            extra_headers={"X-Cache-Threshold": str(thresh), "X-Cache-No-Store": "true"},
        )
        got_hit = res.headers.get("X-Cache") == "HIT"
        if got_hit and expected_hit:
            tp += 1
        elif got_hit and not expected_hit:
            fp += 1
        elif not got_hit and expected_hit:
            fn += 1
        else:
            tn += 1
        time.sleep(0.5 if got_hit else 4.5)

    precision = round(tp / (tp + fp), 3) if (tp + fp) else 1.0
    recall = round(tp / (tp + fn), 3) if (tp + fn) else 0.0
    f1 = round(2 * precision * recall / (precision + recall), 3) if (precision + recall) else 0.0
    report["thresholds"][str(thresh)] = {
        "precision": precision, "recall": recall, "f1": f1, "false_positives": fp
    }
    print(f"Threshold {thresh:.2f} -> Precision: {precision:.2f} | Recall: {recall:.2f} | F1: {f1:.2f} | False Hits: {fp}")

stats = httpx.get(f"{PROXY}/cache/stats").json()
report["live_stats"] = stats
with open("benchmark_results.json", "w") as f:
    json.dump(report, f, indent=2)

print("\nLive Telemetry Summary:")
print(f"  Avg MISS Latency : {stats['avg_miss_latency_ms']} ms")
print(f"  Avg HIT Latency  : {stats['avg_hit_latency_ms']} ms")
print(f"  Speedup Factor   : {stats['speedup_factor']}")
print(f"  Tokens Saved     : {stats['tokens_saved']}")
print("Saved full report to benchmark_results.json")
