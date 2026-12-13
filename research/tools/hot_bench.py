#!/usr/bin/env python3
"""Decode-speed bench for the hot-expert experiment.
hot_bench.py <port> <tag> <max_tokens> [sets=A,B]
Prints decode tok/s per prompt (timings.predicted_per_second, pure decode) and the hot-table hit rate."""
import json, sys, time, urllib.request
port, tag, max_tokens = int(sys.argv[1]), sys.argv[2], int(sys.argv[3])
sets = (sys.argv[4] if len(sys.argv) > 4 else "A,B").split(",")
base = f"http://127.0.0.1:{port}"

def post(path, payload=None, timeout=900):
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(base + path, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())

# SET A = calibration domain (also used to build the hot set); SET B = unseen domains.
SET_A = [
    ("prose_en", "Write a 400-word essay about why cities should plant more trees, with concrete examples."),
    ("python", "Write a Python class LRUCache with get/put in O(1), type hints, docstrings and 6 doctest-style examples, then explain the design."),
    ("json", "Produce a JSON array of 12 fictional employees with fields id, name, department, salary, skills; then explain the schema in prose."),
    ("viet_chat", "Hãy giải thích chi tiết cho người mới học cách hoạt động của bộ nhớ cache CPU (L1/L2/L3), kèm ví dụ thực tế và so sánh với RAM."),
    ("math", "Explain the chain rule in calculus with three worked examples, step by step, then give 5 practice problems with solutions."),
]
SET_B = [
    ("poetry_viet", "Hãy viết một bài thơ tự do 24 dòng về biển đêm và ngọn hải đăng, rồi bình giải ngắn về hình ảnh chủ đạo."),
    ("sql", "Write a PostgreSQL query with window functions that computes a 7-day rolling average of revenue per customer and flags anomalies, with comments."),
    ("shell", "Write a bash script that rotates log files older than 7 days, compresses them, keeps 30 archives, logs its actions and handles errors with traps."),
    ("history", "Write a 350-word analysis of the economic causes of the 1929 stock market crash and the policy mistakes that followed."),
    ("biology", "Explain how CRISPR-Cas9 edits a gene, from guide RNA design to repair pathways, then list three therapeutic applications and their risks."),
]
for i in range(240):
    try:
        post("/v1/models", timeout=3); break
    except Exception:
        time.sleep(1)

results = {}; texts = {}
for sname in sets:
    for name, p in (SET_A if sname == "A" else SET_B):
        t0 = time.time()
        r = post("/v1/chat/completions", {"model": "nefon", "messages": [{"role": "user", "content": p}],
                                          "max_tokens": max_tokens, "temperature": 0})
        dt = time.time() - t0
        m = r["choices"][0]["message"]; u = r.get("usage", {}); tm = r.get("timings") or {}
        txt = (m.get("content") or ""); reasoning = (m.get("reasoning_content") or m.get("reasoning") or "")
        tps = tm.get("predicted_per_second") or 0.0
        results[f"{sname}:{name}"] = tps
        texts[f"{sname}:{name}"] = (reasoning or txt)[:6000]
        print(f"[{tag}] {sname}:{name:12s} prompt={u.get('prompt_tokens')} completion={u.get('completion_tokens')} "
              f"wall={dt:.2f}s decode={tps:.1f} tok/s content_chars={len(txt)} reasoning_chars={len(reasoning)} finish={r['choices'][0].get('finish_reason')}")
h = post("/health")
stats = {k: h.get(k) for k in ["experts_hot_per_layer", "expert_m1_calls", "expert_m1_hot_hits", "expert_m1_misses", "expert_stage_calls", "errors"]}
hits, misses = stats["expert_m1_hot_hits"], stats["expert_m1_misses"]
stats["hit_rate"] = round(100.0 * hits / max(1, hits + misses), 2)
print(f"[{tag}] SUMMARY mean_decode={sum(results.values())/max(1,len(results)):.1f} tok/s "
      f"A_mean={sum(v for k,v in results.items() if k.startswith('A:'))/max(1,sum(1 for k in results if k.startswith('A:'))):.1f} "
      f"B_mean={sum(v for k,v in results.items() if k.startswith('B:'))/max(1,sum(1 for k in results if k.startswith('B:'))):.1f} stats={stats}")
json.dump({"tag": tag, "results": results, "stats": stats, "texts": texts}, open(f"hot_bench_{tag}.json", "w"), indent=1)
