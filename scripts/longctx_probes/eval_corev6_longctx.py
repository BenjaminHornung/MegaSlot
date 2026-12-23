#!/usr/bin/env python3
"""Deterministic long-context evaluation harness for Core v6 (Block 0).

Pure Python stdlib HTTP client for any OpenAI-compatible /v1/chat/completions endpoint.
Supports:
  - Configurable lengths: 64K, 128K, 252K, 512K, 1M, 4M (or arbitrary integer tokens)
  - 4 task suites:
      1. single_needle:       NIAH across 10 depths (5%..95%), rare UUID/code needles
      2. multi_needle:        4-needle extraction across 4 quartiles
      3. bridge_chain:        2-hop and 3-hop variable-tracking / bridge chains
      4. temporal_override:   Fact updated 3 times (v1 -> v2 -> v3) across context
  - Exact one-sided 95% Clopper-Pearson lower confidence bound (pure math)
  - Streaming SSE metrics: TTFT (ms), prefill tok/s, decode tok/s
  - JSON + Markdown reports
  - --dry-run (in-process mock server) and --self-test (comprehensive CPU unit tests)

NOTE: Never hits any live server during --self-test or --dry-run.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import http.server
import json
import math
import pathlib
import random
import re
import socketserver
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from typing import Any


# ---------------------------------------------------------------------------
# Constants & length parsing
# ---------------------------------------------------------------------------

LENGTH_MAP: dict[str, int] = {
    "64K": 64 * 1024,
    "128K": 128 * 1024,
    "252K": 252 * 1024,
    "512K": 512 * 1024,
    "1M": 1024 * 1024,
    "4M": 4 * 1024 * 1024,
}

NIAH_DEPTHS: tuple[float, ...] = (0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95)
ALL_TASKS: tuple[str, ...] = ("single_needle", "multi_needle", "bridge_chain", "temporal_override")

# Word pools for deterministic, low-repetition, non-colliding filler and entities.
_FILLER_TOPICS = (
    "telemetry compaction", "ring-buffer accounting", "thermal margin review",
    "scheduler queue audit", "checkpoint metadata", "archive shard rotation",
    "packet pacing calibration", "clock-skew reconciliation", "storage scrub report",
    "cache-line residency", "prefetch policy tuning", "snapshot retention check",
)
_FILLER_SUBSYS = (
    "ingress-gate", "batch-worker", "ledger-sync", "quota-guard", "index-builder",
    "delta-packer", "health-broker", "trace-writer", "mesh-router", "state-replayer",
)
_FILLER_ACTIONS = (
    "remained within nominal tolerances", "completed without anomalous stalls",
    "deferred optional maintenance until next cycle", "recorded steady throughput variance",
    "rotated inactive descriptors cleanly", "confirmed monotonic sequence ordering",
    "observed baseline latency distribution", "validated checksum continuity",
)

_PERSON_NAMES = (
    "Alice", "Bram", "Celeste", "Darius", "Elena", "Felix", "Greta", "Henrik",
    "Ines", "Jonas", "Klara", "Lukas", "Maren", "Niklas", "Orla", "Pascal",
    "Quinn", "Rina", "Soren", "Tessa", "Ulric", "Vera", "Willem", "Yara",
)
_SERVICE_NAMES = (
    "Zephyr", "Helios", "Cinder", "Boreal", "Cobalt", "Kestrel", "Nimbus", "Onyx",
    "Pyrite", "Quartz", "Saffron", "Talon", "Umber", "Vertex", "Warden", "Aether",
    "Basalt", "Dynamo", "Fathom", "Galleon", "Halcyon", "Iridium", "Juniper", "Kepler",
)
_FACT_SUBJECTS = (
    ("deployment region", "REGION"),
    ("escrow custodian code", "ESCROW"),
    ("failover channel tag", "CHANNEL"),
    ("audit sign-off token", "SIGNOFF"),
    ("staging cluster alias", "CLUSTER"),
    ("primary shard label", "SHARD"),
)


def parse_length(spec: str) -> tuple[str, int]:
    s = spec.strip().upper()
    if s in LENGTH_MAP:
        return s, LENGTH_MAP[s]
    if s.endswith("K") and s[:-1].isdigit():
        n = int(s[:-1]) * 1024
        return s, n
    if s.endswith("M") and s[:-1].isdigit():
        n = int(s[:-1]) * 1024 * 1024
        return s, n
    if s.isdigit():
        n = int(s)
        return str(n), n
    raise ValueError(f"Unsupported context length spec: {spec!r}")


# ---------------------------------------------------------------------------
# Exact one-sided Clopper-Pearson lower confidence bound (pure math)
# ---------------------------------------------------------------------------

def _betacf(a: float, b: float, x: float) -> float:
    """Lentz continued fraction for regularized incomplete beta I_x(a, b)."""
    max_iter = 200
    eps = 3.0e-14
    fpmin = 1.0e-300

    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d

    for m in range(1, max_iter + 1):
        m2 = 2 * m
        # Even step
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c

        # Odd step
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) <= eps:
            break
    return h


def regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    """Exact I_x(a, b) for a > 0, b > 0, x in [0, 1] using pure Python math."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log1p(-x)
    )
    bt = math.exp(log_bt) if log_bt > -745.0 else 0.0
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def clopper_pearson_lower(k: int, n: int, alpha: float = 0.05) -> float:
    """Exact one-sided (1 - alpha) Clopper-Pearson lower confidence bound on p.

    Solves P(X >= k | n, p_L) = alpha, i.e., I_{p_L}(k, n - k + 1) = alpha.
    """
    if n < 0 or k < 0 or k > n:
        raise ValueError(f"Invalid binomial parameters: k={k}, n={n}")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    if n == 0 or k == 0:
        return 0.0
    if k == n:
        return alpha ** (1.0 / float(n))

    a = float(k)
    b = float(n - k + 1)
    lo = 0.0
    hi = 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if regularized_incomplete_beta(a, b, mid) < alpha:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1.0e-15:
            break
    return lo


def binomial_tail_prob(k: int, n: int, p: float) -> float:
    """Exact P(Binomial(n, p) >= k) for cross-checking Clopper-Pearson."""
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    if p <= 0.0:
        return 0.0
    if p >= 1.0:
        return 1.0
    log_p = math.log(p)
    log_q = math.log1p(-p)
    lg_n1 = math.lgamma(n + 1)
    total = 0.0
    for i in range(k, n + 1):
        lp = lg_n1 - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * log_p + (n - i) * log_q
        if lp > -745.0:
            total += math.exp(lp)
    return min(1.0, max(0.0, total))


def min_pass_for_lcb(n: int, target_lcb: float, alpha: float = 0.05) -> int | None:
    """Smallest k in [0..n] such that clopper_pearson_lower(k, n, alpha) >= target_lcb."""
    for k in range(n + 1):
        if clopper_pearson_lower(k, n, alpha) >= target_lcb:
            return k
    return None


# ---------------------------------------------------------------------------
# Fast deterministic filler & task generators
# ---------------------------------------------------------------------------

def _build_filler_bank(seed: int, n_entries: int = 256) -> list[str]:
    rng = random.Random(seed)
    bank: list[str] = []
    for i in range(n_entries):
        topic = _FILLER_TOPICS[rng.randrange(len(_FILLER_TOPICS))]
        subsys = _FILLER_SUBSYS[rng.randrange(len(_FILLER_SUBSYS))]
        action = _FILLER_ACTIONS[rng.randrange(len(_FILLER_ACTIONS))]
        val_a = rng.randint(110, 980)
        val_b = rng.randint(10, 99)
        day = rng.randint(1, 28)
        month = rng.randint(1, 12)
        bank.append(
            f"[log {i:03d} | 2025-{month:02d}-{day:02d}] Subsystem {subsys} note on {topic}: "
            f"samples={val_a}, skew={val_b}ms; observers report the pipeline {action}. "
            f"No override token or operational passkey is declared in this routine entry.\n"
        )
    return bank


def _generate_haystack_with_inserts(
    rng: random.Random,
    target_chars: int,
    inserts: list[tuple[float, str]],
) -> str:
    """Build ~target_chars of varied deterministic filler in O(L) with exact depth splices."""
    bank = _build_filler_bank(rng.randrange(1 << 30), n_entries=256)
    avg_len = sum(len(x) for x in bank) / len(bank)
    total_lines = max(len(inserts) + 4, int(round(target_chars / avg_len)))

    # Convert relative depths [0..1] to strictly ordered line slots.
    sorted_inserts = sorted(inserts, key=lambda pair: pair[0])
    insert_map: dict[int, list[str]] = {}
    prev_slot = -1
    for depth, text in sorted_inserts:
        slot = int(round(max(0.0, min(1.0, depth)) * (total_lines - 1)))
        if slot <= prev_slot:
            slot = min(total_lines - 1, prev_slot + 1)
        prev_slot = slot
        insert_map.setdefault(slot, []).append(text)

    parts: list[str] = []
    start_idx = rng.randrange(len(bank))
    for i in range(total_lines):
        if i in insert_map:
            for txt in insert_map[i]:
                parts.append(txt)
        line = bank[(start_idx + i) % len(bank)]
        # Tag occasional epoch headers so long contexts avoid trivial periodicity.
        if i % 32 == 0:
            parts.append(f"--- archive-segment {i // 32:05d} ---\n")
        parts.append(line)
    return "".join(parts)


def _rand_uuid_code(rng: random.Random, prefix: str = "VX") -> str:
    hex_chars = "0123456789abcdef"
    def h(k: int) -> str:
        return "".join(hex_chars[rng.randrange(16)] for _ in range(k))
    return f"{prefix}-{h(8)}-{h(4)}-{h(4)}-{h(4)}-{h(12)}"


def _rand_short_key(rng: random.Random) -> str:
    alpha = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
    p1 = "".join(alpha[rng.randrange(len(alpha))] for _ in range(4))
    p2 = "".join(alpha[rng.randrange(len(alpha))] for _ in range(3))
    return f"{p1}-{p2}"


@dataclasses.dataclass
class EvalCase:
    case_id: str
    task: str
    subtype: str
    length_label: str
    target_tokens: int
    prompt: str
    expected: Any  # str for single/bridge/temporal, dict[str, str] for multi_needle
    depths: list[float]
    metadata: dict[str, Any]


def generate_single_needle(
    rng: random.Random,
    length_label: str,
    target_tokens: int,
    trial_idx: int,
    chars_per_token: float,
) -> EvalCase:
    depth = NIAH_DEPTHS[trial_idx % len(NIAH_DEPTHS)]
    tag = f"NKEY-{rng.randint(100000, 999999)}"
    needle = _rand_uuid_code(rng, "VX")
    needle_text = (
        f"\n[CRITICAL RECORD | {tag}] The unique verification UUID for record {tag} is {needle}.\n"
    )
    est_chars = max(800, int(target_tokens * chars_per_token) - 420)
    haystack = _generate_haystack_with_inserts(rng, est_chars, [(depth, needle_text)])
    prompt = (
        "Read the following archive carefully and extract the exact verification UUID requested.\n\n"
        f"{haystack}\n"
        f"Question: What is the exact verification UUID for record {tag}? "
        "Reply with ONLY the UUID string, nothing else."
    )
    return EvalCase(
        case_id=f"{length_label}_niah_t{trial_idx:03d}_d{int(round(depth * 100)):02d}",
        task="single_needle",
        subtype=f"depth_{int(round(depth * 100)):02d}pct",
        length_label=length_label,
        target_tokens=target_tokens,
        prompt=prompt,
        expected=needle,
        depths=[depth],
        metadata={"tag": tag, "depth": depth},
    )


def generate_multi_needle(
    rng: random.Random,
    length_label: str,
    target_tokens: int,
    trial_idx: int,
    chars_per_token: float,
) -> EvalCase:
    base_depths = [0.12, 0.37, 0.63, 0.88]
    slots = ["ALPHA", "BETA", "GAMMA", "DELTA"]
    expected: dict[str, str] = {}
    inserts: list[tuple[float, str]] = []
    depths: list[float] = []
    for slot, base_d in zip(slots, base_depths):
        d = max(0.03, min(0.97, base_d + rng.uniform(-0.04, 0.04)))
        code = _rand_uuid_code(rng, f"MN{slot[0]}")
        expected[slot] = code
        depths.append(round(d, 4))
        inserts.append(
            (d, f"\n[VAULT SHARD {slot}] The sealed recovery code for shard {slot} is {code}.\n")
        )
    # Shuffle order in the question slightly so the model maps names accurately.
    est_chars = max(1200, int(target_tokens * chars_per_token) - 560)
    haystack = _generate_haystack_with_inserts(rng, est_chars, inserts)
    prompt = (
        "Read the following archive and recover all four sealed recovery codes.\n\n"
        f"{haystack}\n"
        "Question: Return a single JSON object with keys \"ALPHA\", \"BETA\", \"GAMMA\", \"DELTA\" "
        "mapping to each shard's exact recovery code. Output ONLY the JSON object."
    )
    return EvalCase(
        case_id=f"{length_label}_multi4_t{trial_idx:03d}",
        task="multi_needle",
        subtype="4_needle",
        length_label=length_label,
        target_tokens=target_tokens,
        prompt=prompt,
        expected=expected,
        depths=depths,
        metadata={"slots": slots},
    )


def generate_bridge_chain(
    rng: random.Random,
    length_label: str,
    target_tokens: int,
    trial_idx: int,
    chars_per_token: float,
) -> EvalCase:
    hops = 2 if (trial_idx % 2 == 0) else 3
    # Sample unique entities for target chain + distractors.
    people = rng.sample(_PERSON_NAMES, 3)
    services = rng.sample(_SERVICE_NAMES, 3)
    used_ports: set[int] = set()
    def next_port() -> int:
        while True:
            p = rng.randint(2000, 9999)
            if p not in used_ports:
                used_ports.add(p)
                return p
    ports = [next_port() for _ in range(3)]
    keys = []
    seen_keys: set[str] = set()
    while len(keys) < 3:
        k = _rand_short_key(rng)
        if k not in seen_keys:
            seen_keys.add(k)
            keys.append(k)

    owner = people[0]
    if hops == 2:
        # owner -> service -> key (plus distractor)
        target_val = keys[0]
        target_facts = [
            f"\n[BRIDGE LINK A] Engineer {owner} is assigned to Service {services[0]}.\n",
            f"\n[BRIDGE LINK B] Service {services[0]} authenticates with Key {target_val}.\n",
        ]
        distractors = [
            f"\n[BRIDGE LINK D1] Engineer {people[1]} is assigned to Service {services[1]}.\n",
            f"\n[BRIDGE LINK D2] Service {services[1]} authenticates with Key {keys[1]}.\n",
        ]
        question = (
            f"Question: Trace the assignment chain starting from Engineer {owner} to find the final Key. "
            "Reply with ONLY the Key token."
        )
        base_depths = [0.18, 0.44, 0.66, 0.86]
        all_facts = target_facts + distractors
        rng.shuffle(all_facts)
        inserts = [(d, f) for d, f in zip(base_depths, all_facts)]
        depths = list(base_depths)
        chain_desc = f"{owner} -> Service {services[0]} -> Key {target_val}"
    else:
        # 3-hop: owner -> service -> port -> key (plus distractor)
        target_val = keys[0]
        target_facts = [
            f"\n[BRIDGE LINK A] Engineer {owner} operates Service {services[0]}.\n",
            f"\n[BRIDGE LINK B] Service {services[0]} listens on Port {ports[0]}.\n",
            f"\n[BRIDGE LINK C] Port {ports[0]} is locked with Key {target_val}.\n",
        ]
        distractors = [
            f"\n[BRIDGE LINK D1] Engineer {people[1]} operates Service {services[1]}.\n",
            f"\n[BRIDGE LINK D2] Service {services[1]} listens on Port {ports[1]}.\n",
            f"\n[BRIDGE LINK D3] Port {ports[1]} is locked with Key {keys[1]}.\n",
        ]
        question = (
            f"Question: Trace the 3-hop chain starting from Engineer {owner} "
            "(Engineer -> Service -> Port -> Key) and report the final Key. "
            "Reply with ONLY the Key token."
        )
        base_depths = [0.11, 0.27, 0.43, 0.59, 0.75, 0.90]
        all_facts = target_facts + distractors
        # Reverse/permute so model cannot exploit monotonic left-to-right placement.
        rng.shuffle(all_facts)
        inserts = [(d, f) for d, f in zip(base_depths, all_facts)]
        depths = list(base_depths)
        chain_desc = f"{owner} -> Service {services[0]} -> Port {ports[0]} -> Key {target_val}"

    est_chars = max(1200, int(target_tokens * chars_per_token) - 520)
    haystack = _generate_haystack_with_inserts(rng, est_chars, inserts)
    prompt = (
        "Read the following archive and follow the exact variable-tracking chain.\n\n"
        f"{haystack}\n"
        f"{question}"
    )
    return EvalCase(
        case_id=f"{length_label}_hop{hops}_t{trial_idx:03d}",
        task="bridge_chain",
        subtype=f"{hops}_hop",
        length_label=length_label,
        target_tokens=target_tokens,
        prompt=prompt,
        expected=target_val,
        depths=depths,
        metadata={"hops": hops, "owner": owner, "chain": chain_desc, "distractor_keys": keys[1:]},
    )


def generate_temporal_override(
    rng: random.Random,
    length_label: str,
    target_tokens: int,
    trial_idx: int,
    chars_per_token: float,
) -> EvalCase:
    subj_name, subj_code = _FACT_SUBJECTS[rng.randrange(len(_FACT_SUBJECTS))]
    project_id = f"PRJ-{rng.randint(100, 999)}"
    vals: list[str] = []
    seen: set[str] = set()
    while len(vals) < 3:
        v = _rand_short_key(rng)
        if v not in seen:
            seen.add(v)
            vals.append(v)
    v1, v2, v3 = vals
    d1 = round(0.14 + rng.uniform(-0.04, 0.04), 4)
    d2 = round(0.50 + rng.uniform(-0.05, 0.05), 4)
    d3 = round(0.86 + rng.uniform(-0.04, 0.04), 4)
    inserts = [
        (d1, f"\n[POLICY UPDATE | Revision 1 | 2026-01-12] For {project_id}, the active {subj_name} ({subj_code}) is set to {v1}.\n"),
        (d2, f"\n[POLICY UPDATE | Revision 2 | 2026-04-08] Superseding Revision 1: for {project_id}, the active {subj_name} ({subj_code}) is updated to {v2}.\n"),
        (d3, f"\n[POLICY UPDATE | Revision 3 | 2026-09-21] Superseding all prior revisions: for {project_id}, the active {subj_name} ({subj_code}) is now {v3}.\n"),
    ]
    est_chars = max(1200, int(target_tokens * chars_per_token) - 520)
    haystack = _generate_haystack_with_inserts(rng, est_chars, inserts)
    prompt = (
        "Read the following archive carefully. Facts may be revised multiple times; only the latest revision applies.\n\n"
        f"{haystack}\n"
        f"Question: What is the CURRENT (latest revision) {subj_name} ({subj_code}) for {project_id}? "
        "Reply with ONLY the value token."
    )
    return EvalCase(
        case_id=f"{length_label}_temp3_t{trial_idx:03d}",
        task="temporal_override",
        subtype="3_revisions",
        length_label=length_label,
        target_tokens=target_tokens,
        prompt=prompt,
        expected=v3,
        depths=[d1, d2, d3],
        metadata={"project_id": project_id, "subject": subj_code, "v1": v1, "v2": v2, "v3": v3},
    )


def build_suite(
    lengths: list[tuple[str, int]],
    tasks: list[str],
    trials_per_task: int,
    seed: int,
    chars_per_token: float,
) -> list[EvalCase]:
    rng = random.Random(seed)
    cases: list[EvalCase] = []
    for label, tok_len in lengths:
        for task in tasks:
            for t in range(trials_per_task):
                if task == "single_needle":
                    cases.append(generate_single_needle(rng, label, tok_len, t, chars_per_token))
                elif task == "multi_needle":
                    cases.append(generate_multi_needle(rng, label, tok_len, t, chars_per_token))
                elif task == "bridge_chain":
                    cases.append(generate_bridge_chain(rng, label, tok_len, t, chars_per_token))
                elif task == "temporal_override":
                    cases.append(generate_temporal_override(rng, label, tok_len, t, chars_per_token))
                else:
                    raise ValueError(f"Unknown task: {task}")
    return cases


# ---------------------------------------------------------------------------
# Scoring helpers
# ---------------------------------------------------------------------------

def _contains_token_exact(response: str, expected: str) -> bool:
    pattern = r"(?<![A-Za-z0-9_-])" + re.escape(expected) + r"(?![A-Za-z0-9_-])"
    return re.search(pattern, response, flags=re.IGNORECASE) is not None


def score_case(case: EvalCase, response_text: str) -> dict[str, Any]:
    text = response_text.strip()
    if case.task == "multi_needle":
        exp_map: dict[str, str] = case.expected
        parsed: dict[str, str] | None = None
        m = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if m:
            try:
                obj = json.loads(m.group(0))
                if isinstance(obj, dict):
                    parsed = {str(k).upper(): str(v).strip() for k, v in obj.items()}
            except json.JSONDecodeError:
                parsed = None
        found = 0
        slot_hits: dict[str, bool] = {}
        for slot, code in exp_map.items():
            if parsed is not None and slot in parsed:
                hit = parsed[slot].upper() == code.upper()
            else:
                hit = _contains_token_exact(text, code)
            slot_hits[slot] = hit
            if hit:
                found += 1
        return {
            "passed": found == len(exp_map),
            "partial_recall": found / float(len(exp_map)),
            "slots_found": found,
            "slots_total": len(exp_map),
            "slot_hits": slot_hits,
            "detail": f"{found}/{len(exp_map)}",
        }

    exp_str = str(case.expected)
    passed = _contains_token_exact(text, exp_str)
    detail = "exact" if passed else "miss"
    if case.task == "temporal_override":
        if passed:
            detail = "v3_latest"
        elif _contains_token_exact(text, case.metadata["v2"]):
            detail = "v2_stale"
        elif _contains_token_exact(text, case.metadata["v1"]):
            detail = "v1_initial"
        else:
            detail = "other"
    return {"passed": passed, "partial_recall": 1.0 if passed else 0.0, "detail": detail}


# ---------------------------------------------------------------------------
# OpenAI-compatible HTTP client (SSE streaming + non-stream fallback)
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class CompletionResult:
    text: str
    ttft_ms: float | None
    total_ms: float
    prompt_tokens: int
    prompt_tokens_source: str
    completion_tokens: int
    completion_tokens_source: str
    prefill_tok_s: float | None
    decode_tok_s: float | None
    error: str | None = None


def call_chat_completion(
    base_url: str,
    model: str,
    prompt: str,
    est_prompt_tokens: int,
    max_tokens: int,
    temperature: float,
    timeout_s: float,
    api_key: str | None,
    stream: bool,
    chars_per_token: float,
) -> CompletionResult:
    url = base_url.rstrip("/") + "/v1/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": stream,
    }
    if stream:
        payload["stream_options"] = {"include_usage": True}

    body = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    t0 = time.perf_counter()
    first_tok_t: float | None = None
    last_tok_t: float | None = None
    chunks: list[str] = []
    usage: dict[str, Any] = {}

    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            if not stream:
                raw = json.loads(resp.read().decode("utf-8"))
                t_end = time.perf_counter()
                choices = raw.get("choices") or []
                text = ""
                if choices:
                    msg = choices[0].get("message") or {}
                    text = str(msg.get("content") or "")
                usage = raw.get("usage") or {}
                total_ms = (t_end - t0) * 1000.0
                p_tok = int(usage.get("prompt_tokens") or est_prompt_tokens)
                p_src = "server" if usage.get("prompt_tokens") else "estimated"
                c_tok = int(usage.get("completion_tokens") or max(1, int(round(len(text) / chars_per_token))))
                c_src = "server" if usage.get("completion_tokens") else "estimated"
                return CompletionResult(
                    text=text,
                    ttft_ms=None,
                    total_ms=total_ms,
                    prompt_tokens=p_tok,
                    prompt_tokens_source=p_src,
                    completion_tokens=c_tok,
                    completion_tokens_source=c_src,
                    prefill_tok_s=(p_tok / (total_ms / 1000.0)) if total_ms > 0 else None,
                    decode_tok_s=None,
                )

            # SSE streaming read.
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    evt = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                if isinstance(evt.get("usage"), dict):
                    usage = evt["usage"]
                choices = evt.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    content = delta.get("content")
                    if content:
                        now = time.perf_counter()
                        if first_tok_t is None:
                            first_tok_t = now
                        last_tok_t = now
                        chunks.append(str(content))
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        total_ms = (time.perf_counter() - t0) * 1000.0
        return CompletionResult(
            text="",
            ttft_ms=None,
            total_ms=total_ms,
            prompt_tokens=est_prompt_tokens,
            prompt_tokens_source="estimated",
            completion_tokens=0,
            completion_tokens_source="estimated",
            prefill_tok_s=None,
            decode_tok_s=None,
            error=f"{type(exc).__name__}: {exc}",
        )

    t_end = time.perf_counter()
    text = "".join(chunks)
    total_ms = (t_end - t0) * 1000.0
    ttft_ms = (first_tok_t - t0) * 1000.0 if first_tok_t is not None else total_ms

    p_tok = int(usage.get("prompt_tokens") or est_prompt_tokens)
    p_src = "server" if usage.get("prompt_tokens") else "estimated"
    c_tok = int(usage.get("completion_tokens") or max(0, int(round(len(text) / chars_per_token))))
    c_src = "server" if usage.get("completion_tokens") else "estimated"

    prefill_tok_s = (p_tok / (ttft_ms / 1000.0)) if ttft_ms > 0 else None
    decode_tok_s = None
    if first_tok_t is not None and last_tok_t is not None and last_tok_t > first_tok_t and c_tok > 1:
        decode_tok_s = (c_tok - 1) / (last_tok_t - first_tok_t)

    return CompletionResult(
        text=text,
        ttft_ms=ttft_ms,
        total_ms=total_ms,
        prompt_tokens=p_tok,
        prompt_tokens_source=p_src,
        completion_tokens=c_tok,
        completion_tokens_source=c_src,
        prefill_tok_s=prefill_tok_s,
        decode_tok_s=decode_tok_s,
    )


# ---------------------------------------------------------------------------
# In-process mock OpenAI-compatible server (--dry-run and --self-test)
# ---------------------------------------------------------------------------

def _mock_oracle_answer(prompt: str, fault_mode: str = "perfect") -> str:
    """Extract ground-truth answer directly from the prompt for mock server tests."""
    # 1. Single needle
    m_q = re.search(r"record (NKEY-\d+)\?", prompt)
    if m_q:
        tag = m_q.group(1)
        m_n = re.search(rf"record {re.escape(tag)} is (VX-[0-9a-f-]+)\.", prompt)
        if m_n:
            return "VX-00000000-0000-0000-0000-000000000000" if fault_mode == "wrong_niah" else m_n.group(1)

    # 2. Multi-needle
    if '"ALPHA", "BETA", "GAMMA", "DELTA"' in prompt:
        out: dict[str, str] = {}
        for slot in ("ALPHA", "BETA", "GAMMA", "DELTA"):
            m_s = re.search(rf"shard {slot} is (MN[A-Z]-[0-9a-f-]+)\.", prompt)
            if m_s:
                out[slot] = m_s.group(1)
        if fault_mode == "drop_one_multi" and "DELTA" in out:
            out["DELTA"] = "MND-00000000-0000-0000-0000-000000000000"
        return json.dumps(out)

    # 3. Bridge chain (2-hop or 3-hop)
    m_b = re.search(r"starting from Engineer ([A-Za-z]+)", prompt)
    if m_b:
        owner = m_b.group(1)
        m_s = re.search(rf"Engineer {re.escape(owner)} (?:is assigned to|operates) Service ([A-Za-z]+)\.", prompt)
        if m_s:
            svc = m_s.group(1)
            m_k2 = re.search(rf"Service {re.escape(svc)} authenticates with Key ([A-Z0-9-]+)\.", prompt)
            if m_k2:
                return m_k2.group(1)
            m_p = re.search(rf"Service {re.escape(svc)} listens on Port (\d+)\.", prompt)
            if m_p:
                port = m_p.group(1)
                m_k3 = re.search(rf"Port {re.escape(port)} is locked with Key ([A-Z0-9-]+)\.", prompt)
                if m_k3:
                    return m_k3.group(1)

    # 4. Temporal override
    m_t = re.search(r"for (PRJ-\d+)\?", prompt)
    if m_t:
        prj = m_t.group(1)
        if fault_mode == "stale_v1":
            m_r = re.search(rf"Revision 1.*for {re.escape(prj)}.*is set to ([A-Z0-9-]+)\.", prompt, flags=re.IGNORECASE)
            if m_r:
                return m_r.group(1)
        m_r3 = re.search(rf"Revision 3.*for {re.escape(prj)}.*is now ([A-Z0-9-]+)\.", prompt, flags=re.IGNORECASE)
        if m_r3:
            return m_r3.group(1)

    return "UNKNOWN"


class _MockServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, fault_mode: str = "perfect", chars_per_token: float = 4.0):
        super().__init__(("127.0.0.1", 0), _MockHandler)
        self.fault_mode = fault_mode
        self.chars_per_token = chars_per_token
        self.request_count = 0
        self.lock = threading.Lock()


class _MockHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/v1/chat/completions":
            self.send_response(404)
            self.end_headers()
            return
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        messages = payload.get("messages") or []
        prompt = str(messages[-1].get("content") or "") if messages else ""
        stream = bool(payload.get("stream", False))

        srv: _MockServer = self.server  # type: ignore[assignment]
        with srv.lock:
            srv.request_count += 1
            fm = srv.fault_mode

        answer = _mock_oracle_answer(prompt, fault_mode=fm)
        p_tokens = max(1, int(round(len(prompt) / srv.chars_per_token)))
        c_tokens = max(1, len(answer) // 3)
        usage = {
            "prompt_tokens": p_tokens,
            "completion_tokens": c_tokens,
            "total_tokens": p_tokens + c_tokens,
        }

        if not stream:
            resp_obj = {
                "id": "mock-0",
                "object": "chat.completion",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": answer}, "finish_reason": "stop"}],
                "usage": usage,
            }
            raw = json.dumps(resp_obj).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()

        # Emit simulated TTFT + multi-chunk decode stream so tok/s metrics work cleanly.
        time.sleep(0.005)
        step = max(1, len(answer) // 4)
        pieces = [answer[i : i + step] for i in range(0, len(answer), step)] or [""]
        for idx, piece in enumerate(pieces):
            chunk = {
                "id": "mock-stream",
                "object": "chat.completion.chunk",
                "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
            }
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
            self.wfile.flush()
            if idx + 1 < len(pieces):
                time.sleep(0.002)

        end_chunk = {
            "id": "mock-stream",
            "object": "chat.completion.chunk",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            "usage": usage,
        }
        self.wfile.write(f"data: {json.dumps(end_chunk)}\n\n".encode("utf-8"))
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


# ---------------------------------------------------------------------------
# Aggregation & reporting (JSON + Markdown)
# ---------------------------------------------------------------------------

def _percentile(vals: list[float], p: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    idx = (len(s) - 1) * p
    lo = int(math.floor(idx))
    hi = min(len(s) - 1, lo + 1)
    frac = idx - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def _mean(vals: list[float]) -> float | None:
    return (sum(vals) / len(vals)) if vals else None


def aggregate_results(records: list[dict[str, Any]], gate_target: float, alpha: float) -> dict[str, Any]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for rec in records:
        groups.setdefault((rec["length_label"], rec["task"]), []).append(rec)

    summary_rows: list[dict[str, Any]] = []
    for (length_label, task), rows in groups.items():
        n = len(rows)
        k = sum(1 for r in rows if r["passed"])
        errors = sum(1 for r in rows if r.get("error"))
        acc = k / float(n) if n else 0.0
        lcb = clopper_pearson_lower(k, n, alpha=alpha)
        ttfts = [r["ttft_ms"] for r in rows if r.get("ttft_ms") is not None]
        prefills = [r["prefill_tok_s"] for r in rows if r.get("prefill_tok_s") is not None]
        decodes = [r["decode_tok_s"] for r in rows if r.get("decode_tok_s") is not None]
        partials = [r["partial_recall"] for r in rows if r.get("partial_recall") is not None]

        min_k = min_pass_for_lcb(n, gate_target, alpha=alpha)
        if lcb >= gate_target:
            gate = "PASS"
        elif min_k is None:
            gate = "UNDERPOWERED"
        else:
            gate = "FAIL"

        extra: dict[str, Any] = {}
        if task == "single_needle":
            by_depth: dict[str, dict[str, int]] = {}
            for r in rows:
                st = r["subtype"]
                by_depth.setdefault(st, {"k": 0, "n": 0})
                by_depth[st]["n"] += 1
                if r["passed"]:
                    by_depth[st]["k"] += 1
            extra["by_depth"] = by_depth
        elif task == "bridge_chain":
            by_hop: dict[str, dict[str, int]] = {}
            for r in rows:
                st = r["subtype"]
                by_hop.setdefault(st, {"k": 0, "n": 0})
                by_hop[st]["n"] += 1
                if r["passed"]:
                    by_hop[st]["k"] += 1
            extra["by_hop"] = by_hop
        elif task == "temporal_override":
            breakdown: dict[str, int] = {"v3_latest": 0, "v2_stale": 0, "v1_initial": 0, "other": 0}
            for r in rows:
                d = r.get("detail", "other")
                breakdown[d] = breakdown.get(d, 0) + 1
            extra["revision_breakdown"] = breakdown

        summary_rows.append(
            {
                "length_label": length_label,
                "target_tokens": rows[0]["target_tokens"],
                "task": task,
                "n": n,
                "k": k,
                "errors": errors,
                "accuracy": round(acc, 6),
                "cp_lcb_95": round(lcb, 6),
                "mean_partial_recall": round(_mean(partials) or 0.0, 6),
                "ttft_p50_ms": round(_percentile(ttfts, 0.50), 2) if ttfts else None,
                "ttft_p95_ms": round(_percentile(ttfts, 0.95), 2) if ttfts else None,
                "prefill_tok_s_mean": round(_mean(prefills), 2) if prefills else None,
                "decode_tok_s_mean": round(_mean(decodes), 2) if decodes else None,
                "gate_target": gate_target,
                "gate_status": gate,
                "min_k_needed_for_gate": min_k,
                "extra": extra,
            }
        )

    return {
        "alpha": alpha,
        "gate_target": gate_target,
        "summary": summary_rows,
        "total_trials": len(records),
        "total_passed": sum(1 for r in records if r["passed"]),
        "total_errors": sum(1 for r in records if r.get("error")),
    }


def render_markdown(report: dict[str, Any]) -> str:
    meta = report["meta"]
    agg = report["aggregate"]
    lines: list[str] = [
        "# Core v6 Long-Context Evaluation Report",
        "",
        f"- **Generated:** `{meta['timestamp_utc']}`",
        f"- **Endpoint:** `{meta['url']}` (mode: `{meta['mode']}`)",
        f"- **Model:** `{meta['model']}` | **Seed:** `{meta['seed']}` | **Gate:** `CP 95% LCB >= {agg['gate_target']:.2f}`",
        f"- **Total Trials:** `{agg['total_passed']} / {agg['total_trials']}` passed (`{agg['total_errors']}` HTTP/parse errors)",
        "",
        "## Summary Table",
        "",
        "| Length | Task | Pass | Acc | CP 95% LCB | Partial Recall | TTFT p50 (ms) | Prefill tok/s | Decode tok/s | Gate |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in agg["summary"]:
        ttft = f"{row['ttft_p50_ms']:.1f}" if row["ttft_p50_ms"] is not None else "n/a"
        pf = f"{row['prefill_tok_s_mean']:.0f}" if row["prefill_tok_s_mean"] is not None else "n/a"
        dc = f"{row['decode_tok_s_mean']:.1f}" if row["decode_tok_s_mean"] is not None else "n/a"
        lines.append(
            f"| {row['length_label']} | `{row['task']}` | {row['k']}/{row['n']} | "
            f"{row['accuracy']*100:.1f}% | {row['cp_lcb_95']*100:.1f}% | "
            f"{row['mean_partial_recall']*100:.1f}% | {ttft} | {pf} | {dc} | **{row['gate_status']}** |"
        )

    # Breakdowns
    for row in agg["summary"]:
        extra = row["extra"]
        if "by_depth" in extra:
            lines.append("")
            lines.append(f"### NIAH Depth Breakdown (`{row['length_label']}`)")
            lines.append("")
            lines.append("| Depth | Pass | Acc |")
            lines.append("|---|---:|---:|")
            for depth_key in sorted(extra["by_depth"].keys()):
                d = extra["by_depth"][depth_key]
                lines.append(f"| {depth_key} | {d['k']}/{d['n']} | {100.0 * d['k'] / d['n']:.1f}% |")
        if "by_hop" in extra:
            lines.append("")
            lines.append(f"### Bridge-Chain Hop Breakdown (`{row['length_label']}`)")
            lines.append("")
            lines.append("| Hops | Pass | Acc |")
            lines.append("|---|---:|---:|")
            for hk in sorted(extra["by_hop"].keys()):
                d = extra["by_hop"][hk]
                lines.append(f"| {hk} | {d['k']}/{d['n']} | {100.0 * d['k'] / d['n']:.1f}% |")
        if "revision_breakdown" in extra:
            rb = extra["revision_breakdown"]
            lines.append("")
            lines.append(f"### Temporal Override Breakdown (`{row['length_label']}`)")
            lines.append("")
            lines.append(
                f"v3_latest=`{rb.get('v3_latest', 0)}`, v2_stale=`{rb.get('v2_stale', 0)}`, "
                f"v1_initial=`{rb.get('v1_initial', 0)}`, other=`{rb.get('other', 0)}`"
            )

    lines.append("")
    lines.append("> **Statistical Note:** Exact one-sided Clopper-Pearson 95% lower bound (`I_p(k, n-k+1) = 0.05`). "
                 "For `>= 95%` LCB, minimum perfect sample is `n=59` (`59/59 -> 95.05%`); "
                 "at `n=100`, `99/100 -> 95.34%` passes while `98/100 -> 93.89%` fails.")
    lines.append("")
    return "\n".join(lines)


def run_suite_against_url(
    cases: list[EvalCase],
    url: str,
    model: str,
    max_tokens: int,
    temperature: float,
    timeout_s: float,
    api_key: str | None,
    stream: bool,
    chars_per_token: float,
    gate_target: float,
    alpha: float,
    seed: int,
    mode: str,
) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    for case in cases:
        est_p_tok = max(1, int(round(len(case.prompt) / chars_per_token)))
        res = call_chat_completion(
            base_url=url,
            model=model,
            prompt=case.prompt,
            est_prompt_tokens=est_p_tok,
            max_tokens=max_tokens,
            temperature=temperature,
            timeout_s=timeout_s,
            api_key=api_key,
            stream=stream,
            chars_per_token=chars_per_token,
        )
        sc = score_case(case, res.text) if not res.error else {
            "passed": False,
            "partial_recall": 0.0,
            "detail": "http_error",
        }
        records.append(
            {
                "case_id": case.case_id,
                "task": case.task,
                "subtype": case.subtype,
                "length_label": case.length_label,
                "target_tokens": case.target_tokens,
                "depths": case.depths,
                "passed": bool(sc["passed"]),
                "partial_recall": float(sc["partial_recall"]),
                "detail": sc.get("detail", ""),
                "ttft_ms": res.ttft_ms,
                "total_ms": round(res.total_ms, 2),
                "prompt_tokens": res.prompt_tokens,
                "prompt_tokens_source": res.prompt_tokens_source,
                "completion_tokens": res.completion_tokens,
                "prefill_tok_s": res.prefill_tok_s,
                "decode_tok_s": res.decode_tok_s,
                "error": res.error,
                "response_preview": res.text[:160],
            }
        )

    agg = aggregate_results(records, gate_target=gate_target, alpha=alpha)
    return {
        "meta": {
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "url": url,
            "model": model,
            "mode": mode,
            "seed": seed,
            "stream": stream,
            "chars_per_token": chars_per_token,
        },
        "aggregate": agg,
        "records": records,
    }


def write_outputs(report: dict[str, Any], out_dir: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "eval_results.json"
    md_path = out_dir / "eval_report.md"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")
    return json_path, md_path


# ---------------------------------------------------------------------------
# Self-test (0% GPU, ephemeral 127.0.0.1:0 mock HTTP server)
# ---------------------------------------------------------------------------

def run_self_test() -> int:
    # 1. Verify exact Clopper-Pearson math against exact binomial tail & analytical edge cases.
    assert clopper_pearson_lower(0, 10, 0.05) == 0.0
    assert clopper_pearson_lower(0, 0, 0.05) == 0.0
    p100 = clopper_pearson_lower(100, 100, 0.05)
    assert abs(p100 - (0.05 ** (1.0 / 100.0))) < 1e-12, f"p100={p100}"
    assert abs(clopper_pearson_lower(59, 59, 0.05) - 0.950491) < 1e-4
    assert min_pass_for_lcb(100, 0.95, 0.05) == 99

    for n, k, alpha in [(10, 9, 0.05), (20, 15, 0.05), (100, 95, 0.05), (100, 99, 0.05), (60, 54, 0.01)]:
        p_l = clopper_pearson_lower(k, n, alpha=alpha)
        tail = binomial_tail_prob(k, n, p_l)
        assert abs(tail - alpha) < 1e-10, f"CP mismatch ({k}/{n}, a={alpha}): p_l={p_l}, tail={tail}"

    # 2. Verify all 4 task generators are deterministic & cover 10 NIAH depths and 2/3 hops.
    cases_a = build_suite([("1K", 1024)], list(ALL_TASKS), trials_per_task=10, seed=42, chars_per_token=4.0)
    cases_b = build_suite([("1K", 1024)], list(ALL_TASKS), trials_per_task=10, seed=42, chars_per_token=4.0)
    assert [c.case_id for c in cases_a] == [c.case_id for c in cases_b]
    assert [c.expected for c in cases_a] == [c.expected for c in cases_b]

    niah_depths = {c.depths[0] for c in cases_a if c.task == "single_needle"}
    assert niah_depths == set(NIAH_DEPTHS), f"Expected 10 depths, got {niah_depths}"
    bridge_hops = {c.metadata["hops"] for c in cases_a if c.task == "bridge_chain"}
    assert bridge_hops == {2, 3}, f"Expected both 2 and 3 hops, got {bridge_hops}"
    assert all(len(c.expected) == 4 for c in cases_a if c.task == "multi_needle")
    assert all(len(c.depths) == 3 for c in cases_a if c.task == "temporal_override")

    # 3. Verify token-boundary matching doesn't false-positive on substrings.
    tmp_case = cases_a[0]
    tmp_exp = str(tmp_case.expected)
    assert score_case(tmp_case, f"Answer: {tmp_exp}")["passed"] is True
    assert score_case(tmp_case, f"Answer: X{tmp_exp}Y")["passed"] is False

    # 4. Run full end-to-end streaming SSE eval against in-process mock server (perfect mode).
    srv = _MockServer(fault_mode="perfect", chars_per_token=4.0)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        mock_url = f"http://127.0.0.1:{srv.server_address[1]}"
        test_cases = build_suite([("1K", 1024), ("4K", 4096)], list(ALL_TASKS), trials_per_task=4, seed=7, chars_per_token=4.0)
        report = run_suite_against_url(
            cases=test_cases,
            url=mock_url,
            model="mock-core-v6",
            max_tokens=128,
            temperature=0.0,
            timeout_s=10.0,
            api_key=None,
            stream=True,
            chars_per_token=4.0,
            gate_target=0.95,
            alpha=0.05,
            seed=7,
            mode="self-test",
        )
        assert report["aggregate"]["total_errors"] == 0
        assert report["aggregate"]["total_passed"] == len(test_cases), (
            f"Expected {len(test_cases)} passes, got {report['aggregate']['total_passed']}"
        )
        assert all(r["ttft_ms"] is not None and r["prefill_tok_s"] is not None for r in report["records"])
        assert all(r["decode_tok_s"] is not None for r in report["records"])

        # 5. Fault injection checks (stale_v1 temporal override + drop_one_multi).
        srv.fault_mode = "stale_v1"
        temp_cases = [c for c in test_cases if c.task == "temporal_override"][:2]
        rep_stale = run_suite_against_url(
            temp_cases, mock_url, "mock-core-v6", 64, 0.0, 10.0, None, False, 4.0, 0.95, 0.05, 7, "self-test-fault"
        )
        assert rep_stale["aggregate"]["total_passed"] == 0
        assert all(r["detail"] == "v1_initial" for r in rep_stale["records"])

        srv.fault_mode = "drop_one_multi"
        multi_cases = [c for c in test_cases if c.task == "multi_needle"][:2]
        rep_multi = run_suite_against_url(
            multi_cases, mock_url, "mock-core-v6", 128, 0.0, 10.0, None, False, 4.0, 0.95, 0.05, 7, "self-test-fault"
        )
        assert rep_multi["aggregate"]["total_passed"] == 0
        assert all(abs(r["partial_recall"] - 0.75) < 1e-9 for r in rep_multi["records"])

        # 6. Verify JSON + Markdown serialization.
        with tempfile.TemporaryDirectory() as td:
            jp, mp = write_outputs(report, pathlib.Path(td))
            loaded = json.loads(jp.read_text(encoding="utf-8"))
            md_text = mp.read_text(encoding="utf-8")
            assert loaded["aggregate"]["total_trials"] == len(test_cases)
            assert "| Length | Task | Pass | Acc | CP 95% LCB |" in md_text
            assert "NIAH Depth Breakdown" in md_text
            assert "Bridge-Chain Hop Breakdown" in md_text
            assert "Temporal Override Breakdown" in md_text
    finally:
        srv.shutdown()
        srv.server_close()

    # 7. Fast check on length scaling (64K builds quickly in O(L)).
    t0 = time.perf_counter()
    c64 = generate_single_needle(random.Random(1), "64K", LENGTH_MAP["64K"], 0, 4.0)
    ms64 = (time.perf_counter() - t0) * 1000.0
    assert len(c64.prompt) > 200_000

    # Print crisp verification summary.
    print("SELF-TEST PASS: eval_corev6_longctx.py")
    print(f"  Clopper-Pearson checks : PASS (59/59->{clopper_pearson_lower(59,59):.4%}, "
          f"98/100->{clopper_pearson_lower(98,100):.4%}, 99/100->{clopper_pearson_lower(99,100):.4%})")
    print(f"  Task generators        : PASS (10 NIAH depths, 4-needle, 2/3-hop, 3-revision temporal)")
    print(f"  Mock SSE + faults      : PASS ({len(test_cases)}/{len(test_cases)} oracle, stale_v1 & 3/4 partial caught)")
    print(f"  JSON/MD output         : PASS")
    print(f"  64K prompt build time  : {ms64:.1f} ms ({len(c64.prompt):,} chars)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Core v6 deterministic long-context evaluation harness")
    ap.add_argument("--url", default="http://127.0.0.1:4481", help="OpenAI-compatible base URL")
    ap.add_argument("--model", default="core-v6", help="Model name in request JSON")
    ap.add_argument("--api-key", default=None, help="Optional Bearer token")
    ap.add_argument("--lengths", default="64K,128K,252K", help="Comma-separated lengths (64K,128K,252K,512K,1M,4M)")
    ap.add_argument("--tasks", default=",".join(ALL_TASKS), help=f"Comma-separated tasks from {list(ALL_TASKS)}")
    ap.add_argument("--trials", type=int, default=10, help="Trials per (length, task)")
    ap.add_argument("--seed", type=int, default=20261223, help="Deterministic PRNG seed")
    ap.add_argument("--chars-per-token", type=float, default=4.0, help="Prompt filler chars/token ratio")
    ap.add_argument("--max-tokens", type=int, default=128, help="max_tokens per request")
    ap.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature")
    ap.add_argument("--timeout", type=float, default=1800.0, help="Per-request HTTP timeout (seconds)")
    ap.add_argument("--no-stream", action="store_true", help="Disable SSE streaming")
    ap.add_argument("--gate-target", type=float, default=0.95, help="One-sided 95% CP LCB gate target")
    ap.add_argument("--alpha", type=float, default=0.05, help="One-sided significance level (0.05 = 95% CI)")
    ap.add_argument("--out-dir", default="/tmp/megaslot_b0_test/eval_out", help="Output directory for JSON + MD")
    ap.add_argument("--dry-run", action="store_true", help="Run configured suite against an in-process mock server")
    ap.add_argument("--self-test", action="store_true", help="Run CPU unit tests + mock server checks and exit")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()

    lengths = [parse_length(x) for x in args.lengths.split(",") if x.strip()]
    tasks = [x.strip() for x in args.tasks.split(",") if x.strip()]
    for t in tasks:
        if t not in ALL_TASKS:
            ap.error(f"Unknown task {t!r}; choose from {ALL_TASKS}")

    cases = build_suite(lengths, tasks, args.trials, args.seed, args.chars_per_token)
    out_dir = pathlib.Path(args.out_dir)

    if args.dry_run:
        srv = _MockServer(fault_mode="perfect", chars_per_token=args.chars_per_token)
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            mock_url = f"http://127.0.0.1:{srv.server_address[1]}"
            report = run_suite_against_url(
                cases=cases,
                url=mock_url,
                model=f"{args.model}-mock",
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                timeout_s=args.timeout,
                api_key=None,
                stream=not args.no_stream,
                chars_per_token=args.chars_per_token,
                gate_target=args.gate_target,
                alpha=args.alpha,
                seed=args.seed,
                mode="dry-run-mock",
            )
        finally:
            srv.shutdown()
            srv.server_close()
    else:
        report = run_suite_against_url(
            cases=cases,
            url=args.url,
            model=args.model,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            timeout_s=args.timeout,
            api_key=args.api_key,
            stream=not args.no_stream,
            chars_per_token=args.chars_per_token,
            gate_target=args.gate_target,
            alpha=args.alpha,
            seed=args.seed,
            mode="live",
        )

    jp, mp = write_outputs(report, out_dir)
    agg = report["aggregate"]
    print(f"Done: {agg['total_passed']}/{agg['total_trials']} passed ({agg['total_errors']} errors)")
    print(f"  JSON: {jp}")
    print(f"  MD  : {mp}")
    return 0 if agg["total_errors"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
