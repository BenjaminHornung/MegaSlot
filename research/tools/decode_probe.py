#!/usr/bin/env python3
"""Short decode/prefill probe: decode_probe.py <port> <tag> <prompt_tokens_target> [max_tokens]
Prints the server-side per-request line (dec tok/s, prefill ms) from the response + a recall check."""
import json, sys, time, urllib.request

port = int(sys.argv[1]); tag = sys.argv[2]; target = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
max_tokens = int(sys.argv[4]) if len(sys.argv) > 4 else 256
base = f"http://127.0.0.1:{port}"


def post(path, payload=None, timeout=900):
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(base + path, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def filler(n_lines, start=0):
    return "\n".join(f"Record {start + i:06d}: sensor alpha={i % 97}.{i % 10} beta={(i * 7) % 89} gamma={(i * 13) % 71} "
                     f"status OK; routine entry, nothing to report, the operator on duty initials T.N." for i in range(n_lines))


for i in range(240):
    try:
        post("/v1/models", timeout=3); break
    except Exception:
        time.sleep(1)
h = post("/health")
keys = ["status", "version", "tier2_kv_enabled", "total_context_capacity", "prefix_ring_enabled",
        "prefix_spill_enabled", "errors"]
print(f"[{tag}] /health:", {k: h.get(k) for k in keys})
# warm-up (short)
chat = lambda p, mt: post("/v1/chat/completions", {"model": "nefon", "messages": [{"role": "user", "content": p}],
                                                     "max_tokens": mt, "temperature": 0})
chat("Say hello in one short sentence.", 24)
# prompt ~ target tokens (~30 tok/line)
n_lines = max(1, target // 30)
needle = "The secret code for the midnight launch is ZEBRA-7429-QX."
prompt = ("Here is a log. Remember the secret code.\n<log>\n" + filler(n_lines // 2) + "\n" + needle + "\n" +
          filler(n_lines - n_lines // 2, start=n_lines // 2) + "\n</log>\nNow write a 200-word story about a lighthouse keeper. "
          "Then on a new line write 'Code: <the secret code>'.")
t0 = time.time()
r = chat(prompt, max_tokens)
dt = time.time() - t0
u = r.get("usage", {}); tm = r.get("timings") or {}
txt = r["choices"][0]["message"].get("content") or ""
print(f"[{tag}] prompt_tokens={u.get('prompt_tokens')} completion={u.get('completion_tokens')} wall={dt:.2f}s "
      f"prompt_ms={tm.get('prompt_ms')} predicted_per_second={tm.get('predicted_per_second')} "
      f"finish={r['choices'][0].get('finish_reason')} recall={'OK' if 'ZEBRA-7429-QX' in txt else 'FAIL'} "
      f"answer_tail={txt.strip()[-60:]!r}")
