#!/usr/bin/env python3
"""Build a curated PolyStrata draft vocabulary (`draft_vocab.bin`).

Why this exists
---------------
A speculative draft LM-head only proposes tokens; the exact target `output.weight` is
evaluated afterwards, so restricting the *draft* rows never changes verification. The
obvious shortcut -- keep rows 0..N-1 (a "top-N prefix" cutoff) -- collapses acceptance:
for a Qwen4-style 248,320-entry vocabulary the rows that matter for EN+DE+CJK text and
code are spread over the whole table, and every structural/control token lives at
>= 248000. PolyStrata measured a curated set that keeps all single-byte/ASCII/
programming/German/common-CJK rows plus all special/control rows at ~106,496 entries;
it restores exact-verify-level acceptance and ~17-19% faster draft LM-head evaluation.

Output format (consumed by `nefon/include/draft_vocab.hpp`)
-----------------------------------------------------------
Raw little-endian `int32` token IDs, no header, strictly ascending, deduplicated.
`4 * count` bytes, `count` in `[1, vocab_size]`. The loader validates bounds, ordering
and duplicates, and pads the *row count* to 128 internally so the WMMA/vectorized GEMV
tiles stay full.

Usage
-----
    python3 tools/build_draft_vocab.py \
        --tokenizer /models/Qwen4-35B/tokenizer.json \
        --out /models/Qwen4-35B/draft_vocab.bin --size 106496

    # inspect the selection without writing anything
    python3 tools/build_draft_vocab.py --tokenizer tok.json --dry-run

Exit codes: 0 = written / dry-run ok, 2 = invalid input or arguments.
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

DEFAULT_SIZE = 106496        # 832 * 128, 128-aligned like the GEMV tile width
DEFAULT_ALIGN = 128
DEFAULT_CONTROL_FLOOR = 248000
DEFAULT_MAX_ASCII_LEN = 16
DEFAULT_MAX_UTF8_CHARS = 3


# --------------------------------------------------------------------------------------
# GPT-2 / Qwen byte-level alphabet
# --------------------------------------------------------------------------------------
def bytes_to_unicode() -> Dict[int, str]:
    """The standard GPT-2 byte -> unicode-character table used by byte-level BPE."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\u00a1"), ord("\u00ac") + 1))
        + list(range(ord("\u00ae"), ord("\u00ff") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


BYTE_ENCODER = bytes_to_unicode()
BYTE_DECODER = {ch: b for b, ch in BYTE_ENCODER.items()}


def token_to_bytes(token: str) -> Optional[bytes]:
    """Decode a stored vocabulary token into raw bytes.

    Byte-level vocabularies store one character per byte through the GPT-2 alphabet; plain
    vocabularies store UTF-8 text. Returns None when neither interpretation works.
    """
    if not token:
        return b""
    if all(ch in BYTE_DECODER for ch in token):
        return bytes(BYTE_DECODER[ch] for ch in token)
    try:
        return token.encode("utf-8")
    except UnicodeEncodeError:
        return None


def is_ascii(bs: bytes) -> bool:
    return all(0x20 <= b <= 0x7E for b in bs)


def is_pure_whitespace(bs: bytes) -> bool:
    return bool(bs) and all(b in (0x20, 0x09, 0x0A, 0x0D) for b in bs)


def utf8_char_count(bs: bytes) -> int:
    try:
        return len(bs.decode("utf-8"))
    except UnicodeDecodeError:
        return 1 << 30


# --------------------------------------------------------------------------------------
# tokenizer.json
# --------------------------------------------------------------------------------------
class Tokenizer:
    def __init__(self, path: str) -> None:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        model = data.get("model") or {}
        vocab = model.get("vocab")
        if not isinstance(vocab, dict) or not vocab:
            raise ValueError(f"{path}: model.vocab is missing or empty")
        self.path = path
        self.tokens: List[str] = [""] * (max(vocab.values()) + 1)
        self.known = [False] * len(self.tokens)
        for tok, idx in vocab.items():
            if idx < 0:
                raise ValueError(f"{path}: negative token id for {tok!r}")
            if idx >= len(self.tokens):
                self.tokens.extend([""] * (idx + 1 - len(self.tokens)))
                self.known.extend([False] * (idx + 1 - len(self.known)))
            self.tokens[idx] = tok
            self.known[idx] = True

        self.special_ids = set()
        for entry in data.get("added_tokens") or []:
            idx = int(entry.get("id", -1))
            content = entry.get("content", "")
            if idx < 0:
                continue
            if idx >= len(self.tokens):
                self.tokens.extend([""] * (idx + 1 - len(self.tokens)))
                self.known.extend([False] * (idx + 1 - len(self.known)))
            self.tokens[idx] = content
            self.known[idx] = True
            if entry.get("special"):
                self.special_ids.add(idx)

        self.merge_rank: Dict[int, int] = {}
        merges = model.get("merges") or []
        for rank, merge in enumerate(merges):
            piece = merge if isinstance(merge, str) else " ".join(merge)
            parts = piece.split(" ")
            if len(parts) != 2:
                continue
            try:
                left = vocab[parts[0]]
                right = vocab[parts[1]]
            except KeyError:
                continue
            merged = parts[0] + parts[1]
            idx = vocab.get(merged)
            if idx is None:
                continue
            self.merge_rank.setdefault(idx, rank + max(left, right))

    @property
    def vocab_size(self) -> int:
        return len(self.tokens)

    def valid_ids(self) -> Iterable[int]:
        return (i for i in range(len(self.tokens)) if self.known[i])


# --------------------------------------------------------------------------------------
# curation
# --------------------------------------------------------------------------------------
CATEGORY_NAMES = (
    "control",
    "single-byte",
    "whitespace",
    "utf8-short",
    "ascii",
    "frequency",
)


def categorize(tok: Tokenizer, control_floor: int, max_ascii_len: int,
               max_utf8_chars: int) -> List[List[int]]:
    """Bucket every known token into the six curation tiers (highest priority first)."""
    buckets: List[List[int]] = [[] for _ in CATEGORY_NAMES]
    for idx in tok.valid_ids():
        token = tok.tokens[idx]
        bs = token_to_bytes(token)
        if idx in tok.special_ids or idx >= control_floor:
            buckets[0].append(idx)
            continue
        if bs is None:
            continue
        if len(bs) <= 1:
            buckets[1].append(idx)
            continue
        # Pure indentation/whitespace runs are tiny in count and critical for code formatting.
        if is_pure_whitespace(bs) and len(bs) <= max_ascii_len:
            buckets[2].append(idx)
            continue
        if is_ascii(bs) and len(bs) <= max_ascii_len:
            buckets[4].append(idx)
            continue
        if utf8_char_count(bs) <= max_utf8_chars:
            buckets[3].append(idx)
            continue
        buckets[5].append(idx)
    return buckets


def select(buckets: List[List[int]], tok: Tokenizer, size: int) -> Tuple[List[int], List[int]]:
    """Keep tiers 0..2 (control, single-byte, pure whitespace) unconditionally, then fill
    the remaining budget by BPE frequency (merge_rank, id) across ascii, utf8-short, and
    frequency tiers so neither English/Code nor German/CJK gets starved."""
    chosen: List[int] = []
    per_category: List[int] = [0] * len(CATEGORY_NAMES)
    seen = set()
    for tier in range(3):
        taken = 0
        for idx in sorted(buckets[tier]):
            if idx in seen:
                continue
            if len(chosen) >= size:
                break
            seen.add(idx)
            chosen.append(idx)
            taken += 1
        per_category[tier] = taken

    if len(chosen) < size:
        ranked: List[Tuple[int, int, int]] = []
        for tier in (3, 4, 5):
            for idx in buckets[tier]:
                if idx not in seen:
                    ranked.append((tok.merge_rank.get(idx, 1 << 30), idx, tier))
        ranked.sort()
        for _, idx, tier in ranked:
            if len(chosen) >= size:
                break
            if idx in seen:
                continue
            seen.add(idx)
            chosen.append(idx)
            per_category[tier] += 1
    chosen.sort()
    return chosen, per_category


def write_bin(path: str, ids: Sequence[int]) -> None:
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(struct.pack("<%di" % len(ids), *ids))
    os.replace(tmp, path)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Build a curated PolyStrata draft vocabulary (raw little-endian int32 IDs).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--tokenizer", required=True, help="Hugging Face tokenizer.json")
    ap.add_argument("--out", default="draft_vocab.bin", help="output .bin path")
    ap.add_argument("--size", type=int, default=DEFAULT_SIZE, help="target row count")
    ap.add_argument("--align", type=int, default=DEFAULT_ALIGN,
                    help="round --size down to this multiple (WMMA/GEMV tile width)")
    ap.add_argument("--control-floor", type=int, default=DEFAULT_CONTROL_FLOOR,
                    help="token ids >= this are always kept (Qwen4 control block)")
    ap.add_argument("--max-ascii-len", type=int, default=DEFAULT_MAX_ASCII_LEN,
                    help="keep pure-ASCII tokens up to this many bytes (code/punctuation)")
    ap.add_argument("--max-utf8-chars", type=int, default=DEFAULT_MAX_UTF8_CHARS,
                    help="keep short non-ASCII tokens up to this many characters (DE/CJK)")
    ap.add_argument("--dry-run", action="store_true", help="print statistics, write nothing")
    ap.add_argument("--quiet", action="store_true", help="only print errors")
    args = ap.parse_args(argv)

    def log(msg: str) -> None:
        if not args.quiet:
            print(msg, file=sys.stderr)

    if args.size < 256:
        log("error: --size must be >= 256")
        return 2
    if args.align > 1:
        size = (args.size // args.align) * args.align
    else:
        size = args.size
    if size <= 0:
        log("error: --size rounds to 0")
        return 2

    try:
        tok = Tokenizer(args.tokenizer)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        log(f"error: {exc}")
        return 2

    buckets = categorize(tok, args.control_floor, args.max_ascii_len, args.max_utf8_chars)
    if not buckets[0]:
        log(f"error: no token ids >= --control-floor {args.control_floor}; wrong tokenizer?")
        return 2

    ids, per_cat = select(buckets, tok, size)
    if not ids:
        log("error: nothing selected")
        return 2

    vocab_size = tok.vocab_size
    for idx in ids:
        if idx < 0 or idx >= vocab_size:
            log(f"error: selected id {idx} outside [0, {vocab_size})")
            return 2
    if any(b <= a for a, b in zip(ids, ids[1:])):
        log("error: internal order/duplicate violation in the selection")
        return 2
    missing_control = [i for i in buckets[0] if i not in set(ids)]
    if missing_control:
        log(f"error: {len(missing_control)} control tokens were dropped (size too small?)")
        return 2

    log(f"[draft_vocab] tokenizer: {args.tokenizer} (vocab {vocab_size}, "
        f"{len(tok.special_ids)} special)")
    for name, count in zip(CATEGORY_NAMES, per_cat):
        log(f"[draft_vocab]   {name:<13} {count:>7}")
    log(f"[draft_vocab] selected {len(ids)} rows of {size} requested "
        f"({len(ids) / vocab_size:.1%} of the vocabulary)")
    log(f"[draft_vocab] Q4_0 draft head would need {len(ids) * 2048 * 9 // 16 / (1 << 20):.1f} MiB "
        f"(INT8 {len(ids) * 2048 / (1 << 20):.1f} MiB) at hidden_size 2048")

    if args.dry_run:
        log("[draft_vocab] dry run: nothing written")
        return 0

    try:
        write_bin(args.out, ids)
    except OSError as exc:
        log(f"error: cannot write {args.out}: {exc}")
        return 2
    log(f"[draft_vocab] wrote {args.out} ({4 * len(ids)} bytes, "
        f"{len(ids)} int32 LE ids, ascending)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
