#!/usr/bin/env python3
"""Memory + speed aware fact-recall eval for the nefon PHOTON adapter.

Three phases, each capturing a host-RSS / VRAM snapshot and server timings
(prompt_ms, decode tok/s, prefix cache hits) around every request:

  1. Length sweep   -- isolated greedy fact recall across a context spectrum
                       (default 512 .. 131072 tokens). Facts are buried at
                       25%..65% depth inside non-repeating filler so they land
                       inside PHOTON's compressed region rather than the exact
                       front anchor or exact tail.
  2. Multi-hop      -- a compare-and-select question (default 24576 tokens,
                       above --photon-threshold) that requires reading buried
                       records and selecting the one with the largest numeric
                       code, scored against the final conclusion line.
  3. Batch scaling  -- concurrent requests at several batch sizes to measure
                       aggregate throughput and per-request latency under load.

Ends with a recipe ranking the length sweep by recall, then latency.

Client only: needs a running megaslot-serve (or legacy nefon-serve) with PHOTON + DFly2 loaded.

    python3 tests/test_photon_adapter_eval.py --url http://127.0.0.1:8902 --out eval.json
"""
import argparse
import json
import re
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

DEFAULT_URL = "http://127.0.0.1:8902"
DEFAULT_LENGTHS = [512, 2048, 8192, 32768, 131072]
DEFAULT_BATCHES = [1, 4, 8, 16]

FACTS = [
    ("ALPHA", "COBALT-48143"),
    ("BETA", "EMBER-94720"),
    ("GAMMA", "QUARTZ-31577"),
    ("DELTA", "ZEPHYR-60284"),
]


# ---------------------------------------------------------------- http / mem

def http_json(url, method="GET", payload=None, timeout=30):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data,
                                 headers={"Content-Type": "application/json"},
                                 method=method)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def resolve_model_id(base_url, override=None):
    if override:
        return override
    try:
        h = http_json(base_url.rstrip("/") + "/health", timeout=5)
        if h.get("model_id"):
            return h["model_id"]
    except Exception:
        pass
    return "qwen4-35b-a3b-heretic-exl3-4bpw"


def find_server_pid():
    try:
        out = subprocess.check_output(["pgrep", "-f", "megaslot-serve|nefon-serve"], text=True).strip()
        pids = [int(p) for p in out.split() if p.strip()]
        return pids[0] if pids else None
    except Exception:
        return None


def host_rss_mib(pid):
    if not pid:
        return None
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except Exception:
        pass
    return None


def vram_mib(base_url):
    try:
        h = http_json(base_url.rstrip("/") + "/health", timeout=5)
        if "vram_arena_mib" in h:
            return float(h["vram_arena_mib"])
        if "vram_used_gib" in h:
            return float(h["vram_used_gib"]) * 1024.0
    except Exception:
        pass
    return None


def memory_snapshot(base_url, pid):
    return {"host_rss_mib": host_rss_mib(pid), "vram_mib": vram_mib(base_url),
            "ts": time.time()}


def fmt_opt(val, fmt="{:.0f}"):
    return fmt.format(val) if val is not None else "n/a"


def cache_hit_pct(usage, timings):
    if timings.get("cached_tokens_pct") is not None:
        return round(float(timings["cached_tokens_pct"]), 1)
    cached = timings.get("prefix_cached_tokens")
    if cached is None:
        cached = usage.get("prompt_tokens_details", {}).get("cached_tokens", 0)
    pt = usage.get("prompt_tokens") or 0
    return round(100.0 * float(cached) / float(pt), 1) if pt > 0 else 0.0


def chat(url, model_id, messages, max_tokens=200, seed=1234, timeout=300):
    r = http_json(url.rstrip("/") + "/v1/chat/completions", method="POST",
                  payload={"model": model_id, "messages": messages,
                           "temperature": 0.0, "top_p": 1.0, "max_tokens": max_tokens,
                           "enable_thinking": False, "seed": seed, "stream": False},
                  timeout=timeout)
    msg = r["choices"][0]["message"]
    return {"content": msg.get("content") or "",
            "finish": r["choices"][0]["finish_reason"],
            "usage": r["usage"], "timings": r.get("timings", {})}


# ---------------------------------------------------------------- doc builders

def _filler_line(tag, idx):
    h = (idx * 2654435761) & 0xFFFF
    return (f"LOG {tag}-{idx:06d}: sector=S{idx % 29:02d} node=N{idx % 17:02d} "
            f"pressure={(idx * 13) % 97} checksum={h:04x} status=nominal.")


def _bury_facts(facts, approx_tokens, tag):
    # ~18 tokens per unique log line; bury facts across 25%..65% depth so at long
    # contexts they sit strictly inside PHOTON's compressed region (not the exact tail).
    n_lines = max(len(facts) + 8, approx_tokens // 38)
    slots = {
        int(n_lines * (0.25 + 0.40 * (i / max(1, len(facts) - 1)))): facts[i]
        for i in range(len(facts))
    }
    lines = []
    for i in range(n_lines):
        if i in slots:
            name, value = slots[i]
            lines.append(f"[RECORD {name}] The verified calibration code is {value}.")
        else:
            lines.append(_filler_line(tag, i))
    return "\n".join(lines)


def build_recall_doc(facts, approx_tokens, tag="REC"):
    return (f"{_bury_facts(facts, approx_tokens, tag)}\n\n"
            f"Q: From the archive records above, state the exact calibration code "
            f"recorded for each record name ({', '.join(n for n, _ in facts)}), "
            f"one line per name as NAME=VALUE.\nA:")


def build_multihop_doc(facts, approx_tokens, tag="MH"):
    return (f"{_bury_facts(facts, approx_tokens, tag)}\n\n"
            f"Q: First list each record's numeric code ({', '.join(n for n, _ in facts)}), "
            f"then state which record has the highest number. Final line: NAME=VALUE.\nA:")


def build_batch_doc(facts, approx_tokens, tag="BAT"):
    return build_recall_doc(facts, approx_tokens, tag=tag)


# ---------------------------------------------------------------- scorers

def _answer_line(answer, name):
    for line in answer.splitlines():
        if name.lower() in line.lower():
            return line
    return answer


def _final_conclusion(answer):
    lines = [ln.strip() for ln in answer.splitlines() if ln.strip()]
    return "\n".join(lines[-2:]) if lines else ""


def _num(v):
    m = re.findall(r"\d+", v)
    return int(m[-1]) if m else -1


def _contains_gold(line, value):
    """Partial-credit fact hit: the gold value appears in the answer line."""
    g = value.strip().lower()
    if not g:
        return 0.0
    if re.fullmatch(r"[+\-]?[0-9]+", g):
        nums = re.findall(r"(?<![\w+\-.,])[+\-]?[0-9]+(?:[.,][0-9]+)*(?![\w]|[.,])", line.lower())
        return 1.0 if nums and nums[-1] == g else 0.0
    return 1.0 if g in line.lower() else 0.0


def score_recall(answer, facts):
    """Greedy fact recall with partial credit."""
    score = 0.0
    for name, value in facts:
        line = _answer_line(answer, name)
        name_ok = name.lower() in line.lower()
        val_ok = _contains_gold(line, value) >= 1.0
        if name_ok and val_ok:
            score += 1.0
        elif val_ok:
            score += 0.5
    return score, float(len(facts))


def score_multihop(answer, facts):
    """Compare-and-select: check the final conclusion line (not the echoed input list)."""
    expected = max(facts, key=lambda kv: _num(kv[1]))
    final_line = _final_conclusion(answer)
    low = final_line.lower()
    name_ok = expected[0].lower() in low
    val_ok = (_contains_gold(final_line, expected[1]) >= 1.0
              or str(_num(expected[1])) in low)
    if name_ok and val_ok:
        return 1.0, 1.0
    if val_ok:
        return 0.5, 1.0
    return 0.0, 1.0


# ---------------------------------------------------------------- run phases

def run_recall(url, model_id, facts, lengths, pid):
    rows = []
    for L in lengths:
        before = memory_snapshot(url, pid)
        reply = chat(url, model_id,
                     [{"role": "user", "content": build_recall_doc(facts, L, tag=f"R{L}")}])
        after = memory_snapshot(url, pid)
        hits, total = score_recall(reply["content"], facts)
        t = reply["timings"]
        rows.append({"length": L, "hits": hits, "total": total,
                     "recall_rate": round(hits / total, 3),
                     "prompt_tokens": reply["usage"].get("prompt_tokens"),
                     "completion_tokens": reply["usage"].get("completion_tokens"),
                     "prompt_ms": t.get("prompt_ms"),
                     "decode_tok_s": t.get("predicted_per_second"),
                     "prefix_cache_hit_pct": cache_hit_pct(reply["usage"], t),
                     "host_rss_before_mib": before["host_rss_mib"],
                     "host_rss_after_mib": after["host_rss_mib"],
                     "vram_mib": after["vram_mib"],
                     "answer": reply["content"].strip()})
    return rows


def run_multihop(url, model_id, facts, multihop_len, pid):
    before = memory_snapshot(url, pid)
    reply = chat(url, model_id,
                 [{"role": "user", "content": build_multihop_doc(facts, multihop_len)}])
    after = memory_snapshot(url, pid)
    hits, total = score_multihop(reply["content"], facts)
    t = reply["timings"]
    return {"length": multihop_len, "hits": hits, "total": total,
            "recall_rate": round(hits / total, 3),
            "prompt_tokens": reply["usage"].get("prompt_tokens"),
            "completion_tokens": reply["usage"].get("completion_tokens"),
            "prompt_ms": t.get("prompt_ms"),
            "decode_tok_s": t.get("predicted_per_second"),
            "prefix_cache_hit_pct": cache_hit_pct(reply["usage"], t),
            "host_rss_before_mib": before["host_rss_mib"],
            "host_rss_after_mib": after["host_rss_mib"],
            "vram_mib": after["vram_mib"],
            "answer": reply["content"].strip()}


def run_batch(url, model_id, facts, batches, pid):
    rows = []
    for b in batches:
        docs = [build_batch_doc(facts, 2048, tag=f"B{b}_{i}") for i in range(b)]
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=b) as ex:
            replies = list(ex.map(
                lambda d: chat(url, model_id, [{"role": "user", "content": d}]), docs))
        wall = time.time() - t0
        hits = sum(score_recall(r["content"], facts)[0] for r in replies)
        total = sum(score_recall(r["content"], facts)[1] for r in replies)
        prompt_tok = sum(r["usage"].get("prompt_tokens", 0) for r in replies)
        comp_tok = sum(r["usage"].get("completion_tokens", 0) for r in replies)
        rows.append({"batch_size": b, "wall_s": round(wall, 2),
                     "aggregate_prompt_tok_s": round(prompt_tok / wall, 1),
                     "aggregate_decode_tok_s": round(comp_tok / wall, 1),
                     "per_request_latency_s": round(wall / b, 2),
                     "recall_rate": round(hits / total, 3) if total else None,
                     "host_rss_mib": host_rss_mib(pid), "vram_mib": vram_mib(url)})
    return rows


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default=DEFAULT_URL)
    ap.add_argument("--model", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--lengths",
                    default=",".join(str(x) for x in DEFAULT_LENGTHS))
    ap.add_argument("--multihop-len", type=int, default=24576)
    ap.add_argument("--batches",
                    default=",".join(str(x) for x in DEFAULT_BATCHES))
    ap.add_argument("--min-recall", type=float, default=0.75)
    args = ap.parse_args()

    lengths = [int(x) for x in args.lengths.split(",") if x.strip()]
    batches = [int(x) for x in args.batches.split(",") if x.strip()]
    model_id = resolve_model_id(args.url, args.model)
    pid = find_server_pid()

    print(f"eval -> {args.url}  model={model_id}  pid={pid}  lengths={lengths}  batches={batches}\n")

    recall_rows = run_recall(args.url, model_id, FACTS, lengths, pid)
    print("Phase 1  length sweep (buried recall)")
    for r in recall_rows:
        print(f"  {r['length']:>7} tok  recall {r['recall_rate']:.2f}  "
              f"prompt {r['prompt_tokens']}  {fmt_opt(r['prompt_ms'], '{:.0f}')} ms  "
              f"decode {fmt_opt(r['decode_tok_s'], '{:.1f}')} tok/s  cache {r['prefix_cache_hit_pct']}%  "
              f"rss {fmt_opt(r['host_rss_after_mib'])} MiB  vram {fmt_opt(r['vram_mib'])} MiB")

    print(f"\nPhase 2  multi-hop ({args.multihop_len} tok, select largest numeric code)")
    mh = run_multihop(args.url, model_id, FACTS, args.multihop_len, pid)
    print(f"  correct={mh['hits']}/{mh['total']}  prompt {mh['prompt_tokens']}  "
          f"{fmt_opt(mh['prompt_ms'], '{:.0f}')} ms  decode {fmt_opt(mh['decode_tok_s'], '{:.1f}')} tok/s  "
          f"rss {fmt_opt(mh['host_rss_after_mib'])} MiB  vram {fmt_opt(mh['vram_mib'])} MiB")
    print(f"  answer: {mh['answer']!r}")

    print("\nPhase 3  batch scaling (throughput under load)")
    batch_rows = run_batch(args.url, model_id, FACTS, batches, pid)
    for r in batch_rows:
        print(f"  batch {r['batch_size']:>3}  wall {r['wall_s']:>6} s  "
              f"prompt {r['aggregate_prompt_tok_s']:>8} tok/s  "
              f"decode {r['aggregate_decode_tok_s']:>7} tok/s  "
              f"per-req {r['per_request_latency_s']:>5} s  recall {r['recall_rate']}")

    ranked = sorted(recall_rows,
                    key=lambda r: (-r["recall_rate"], r["prompt_ms"] or 0))
    print("\nRecipe (best recall, then fastest prefill):")
    for r in ranked:
        print(f"  {r['length']:>7} tok  recall {r['recall_rate']:.2f}  "
              f"prompt {fmt_opt(r['prompt_ms'], '{:.0f}')} ms")

    if args.out:
        with open(args.out, "w") as f:
            json.dump({"url": args.url, "model": model_id, "pid": pid,
                       "length_sweep": recall_rows, "multihop": mh,
                       "batch_scaling": batch_rows, "recipe": ranked},
                      f, indent=2)
        print(f"\nwrote {args.out}")

    ok = all(r["recall_rate"] >= args.min_recall for r in recall_rows) and mh["recall_rate"] >= 1.0
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
