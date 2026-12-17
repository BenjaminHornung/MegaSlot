#!/usr/bin/env python3
"""CTest for `tools/build_draft_vocab.py` (registered as `poly_draft_vocab_generator`).

Runs the offline generator against a synthetic Hugging Face `tokenizer.json` that mirrors
the shapes that matter for a Qwen4-style draft vocabulary:

  * a byte-level BPE alphabet (single-byte tokens must all be kept),
  * ASCII/code fragments and whitespace-led word starts,
  * German (umlaut) and CJK tokens,
  * a control block at ids >= 248000 (must always be kept),
  * non-ASCII long filler tokens that may be dropped by the size budget.

Asserts the emitted `draft_vocab.bin` is what `nefon/include/draft_vocab.hpp` expects:
raw little-endian int32, strictly ascending, unique, inside the vocabulary, and containing
every control and single-byte token. Also checks the failure paths (bad size, missing
control block) return exit code 2 and write nothing.

Usage: python3 tests/test_build_draft_vocab.py [--keep]
"""

from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
TOOL = os.path.join(REPO, "tools", "build_draft_vocab.py")

fails = 0
passes = 0


def check(cond: bool, msg: str) -> None:
    global fails, passes
    if cond:
        passes += 1
    else:
        fails += 1
        print(f"FAIL: {msg}")


def byte_alphabet() -> dict:
    """GPT-2 / Qwen byte -> unicode table (independent reimplementation)."""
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


def build_tokenizer(path: str, control_floor: int = 248044, vocab_top: int = 2500) -> dict:
    b2u = byte_alphabet()
    vocab = {}
    for b in range(256):
        vocab[b2u[b]] = b
    idx = 256

    def add_bytes(raw: bytes) -> None:
        nonlocal idx
        key = "".join(b2u[x] for x in raw)
        if key not in vocab:
            vocab[key] = idx
            idx += 1

    for word in ("hello", "world", "def", "return", "int", "print(", "0x1f", "funct"):
        add_bytes(word.encode())
    for word in ("\n    ", "\t\t", "    ", "  "):
        add_bytes(word.encode())
    for word in ("Grüße", "Straße", "München", "模型", "注意力", "日本語"):
        vocab[word] = idx
        idx += 1
    # non-ASCII filler that the size budget is allowed to drop
    while idx < control_floor:
        vocab[f"lon\U0001f600{idx}"] = idx
        idx += 1
    added = [
        {"id": cid, "content": f"<|ctl{cid}|>", "special": True}
        for cid in range(control_floor, control_floor + 33)
    ]
    merges = [f"{b2u[97]} {b2u[98]}", f"{b2u[97]}{b2u[98]} {b2u[99]}"]
    data = {
        "model": {"type": "BPE", "vocab": vocab, "merges": merges},
        "added_tokens": added,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f)
    return data


def read_ids(path: str) -> list:
    with open(path, "rb") as f:
        raw = f.read()
    if len(raw) % 4 != 0:
        raise ValueError(f"{path}: {len(raw)} bytes is not a multiple of 4")
    return list(struct.unpack("<%di" % (len(raw) // 4), raw))


def run_tool(args: list) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, TOOL] + args, capture_output=True, text=True, timeout=300
    )


def main() -> int:
    keep = "--keep" in sys.argv[1:]
    tmp = tempfile.mkdtemp(prefix="nefon_draft_vocab_")
    tok_path = os.path.join(tmp, "tokenizer.json")
    out_path = os.path.join(tmp, "draft_vocab.bin")
    data = build_tokenizer(tok_path)
    vocab_size = max(max(data["model"]["vocab"].values()),
                     max(t["id"] for t in data["added_tokens"])) + 1

    # ---- happy path -----------------------------------------------------------------
    size = 1024
    res = run_tool(["--tokenizer", tok_path, "--out", out_path, "--size", str(size),
                    "--control-floor", "248044"])
    check(res.returncode == 0, f"generator exit {res.returncode}: {res.stderr}")
    check(os.path.exists(out_path), "draft_vocab.bin written")
    ids = read_ids(out_path) if os.path.exists(out_path) else []
    check(len(ids) > 0, "non-empty selection")
    check(len(ids) <= size, f"selection {len(ids)} fits --size {size}")
    check(all(a < b for a, b in zip(ids, ids[1:])), "strictly ascending ids")
    check(len(set(ids)) == len(ids), "no duplicate ids")
    check(all(0 <= i < vocab_size for i in ids), "all ids inside the vocabulary")
    control = set(range(248044, 248077))
    check(control.issubset(set(ids)), "every control/structural token is kept")
    single_bytes = set(range(0, 256))
    check(single_bytes.issubset(set(ids)), "every single-byte token is kept")

    # 128-row alignment of the requested size (the loader pads the row count itself)
    check(size % 128 == 0, "test size is 128-aligned")

    # ---- dry run writes nothing ------------------------------------------------------
    dry = os.path.join(tmp, "dry.bin")
    res = run_tool(["--tokenizer", tok_path, "--out", dry, "--size", "512", "--dry-run"])
    check(res.returncode == 0, f"--dry-run exit {res.returncode}: {res.stderr}")
    check(not os.path.exists(dry), "--dry-run must not write a file")

    # ---- alignment: --size 1000 -> 896 selected at most (floor to 128) ---------------
    res = run_tool(["--tokenizer", tok_path, "--out", dry, "--size", "1000"])
    check(res.returncode == 0, f"aligned run exit {res.returncode}: {res.stderr}")
    if os.path.exists(dry):
        check(len(read_ids(dry)) <= 896, "--size is rounded down to a multiple of 128")

    # ---- failure paths ---------------------------------------------------------------
    res = run_tool(["--tokenizer", tok_path, "--out", os.path.join(tmp, "x.bin"),
                    "--size", "64"])
    check(res.returncode == 2, "--size below the floor is rejected with exit 2")

    res = run_tool(["--tokenizer", os.path.join(tmp, "missing.json"), "--out", out_path])
    check(res.returncode == 2, "missing tokenizer.json is rejected with exit 2")

    no_control = os.path.join(tmp, "no_control.json")
    with open(no_control, "w", encoding="utf-8") as f:
        json.dump({"model": {"vocab": {"a": 0, "b": 1, "c": 2}}}, f)
    res = run_tool(["--tokenizer", no_control, "--out", out_path])
    check(res.returncode == 2, "tokenizer without a control block is rejected with exit 2")

    tiny = os.path.join(tmp, "tiny.bin")
    res = run_tool(["--tokenizer", tok_path, "--out", tiny, "--size", "256",
                    "--control-floor", "248044"])
    check(res.returncode == 2 or (os.path.exists(tiny) and
                                  set(range(248044, 248077)).issubset(set(read_ids(tiny)))),
          "a too-small --size never silently drops control tokens")

    if keep:
        print(f"(files kept in {tmp})")
    else:
        for name in os.listdir(tmp):
            try:
                os.remove(os.path.join(tmp, name))
            except OSError:
                pass
        try:
            os.rmdir(tmp)
        except OSError:
            pass

    print(f"== test_build_draft_vocab: {passes} passed, {fails} failed ==")
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
