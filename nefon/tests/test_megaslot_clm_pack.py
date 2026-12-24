#!/usr/bin/env python3
"""Standalone tests for nefon/tools/megaslot_clm_pack.cpp (Audit Window #2 fixes).

Usage:
    python3 test_megaslot_clm_pack.py [path-to-megaslot-clm-pack]

The binary path can also be given via the MEGASLOT_CLM_PACK_BIN environment
variable; otherwise a few default build locations are probed. Stdlib only.
All fixtures are created in a temporary directory. Malicious .clm containers
are crafted byte-by-byte (NFPCK format v2) to exercise the hardened
parser/extractor, so this file doubles as an independent format
cross-check against the C++ writer.

Covered findings:
  P1-1 path traversal on extract          -> test_path_traversal_rejected
  P1-2 out-of-bounds read on extract      -> test_wrap_fields (+ traversal tests)
  P1-3 unsafe header parsing              -> test_wrap_fields, test_truncated_corrupt
  P1-4 server model_hash64 refusal        -> test_header_invariants
  P1-5 silent duplicate-path data loss    -> test_duplicate_input_collision
  P2   excludes/symlinks/output/max-mib   -> test_exclude_components,
                                             test_symlink_reported,
                                             test_output_inside_input,
                                             test_max_mib
"""

import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time

FNV_OFFSET = 0xCBF29CE484222325
FNV_PRIME = 0x100000001B3
MASK64 = (1 << 64) - 1

CLM_MAGIC = b"NFCLM01\x00"
PACK_MAGIC = b"NFPCK01\x00"
CLM_VERSION = 1
PACK_VERSION = 2
HDR_BYTES = 64
REC_BYTES = 64
STRIDE = 52  # record bytes [8..59] carry payload; bytes [60..63] must stay zero

HDR_FLAG_PACK = 0x1
HDR_FLAG_COLD = 0x2


def fnv1a64(data: bytes, h: int = FNV_OFFSET) -> int:
    for b in data:
        h = ((h ^ b) * FNV_PRIME) & MASK64
    return h


def find_binary() -> str:
    cands = []
    if len(sys.argv) > 1:
        cands.append(sys.argv[1])
    env = os.environ.get("MEGASLOT_CLM_PACK_BIN")
    if env:
        cands.append(env)
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)  # nefon/
    cands += [
        os.path.join(root, "build", "megaslot-clm-pack"),
        os.path.join(root, "build", "tools", "megaslot-clm-pack"),
        os.path.join(root, "build", "bin", "megaslot-clm-pack"),
        "/tmp/megaslot-clm-pack-asan",
        "/tmp/megaslot-clm-pack",
    ]
    for c in cands:
        if c and os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    sys.exit("megaslot-clm-pack binary not found; pass it as argv[1] or set MEGASLOT_CLM_PACK_BIN")


BIN = find_binary()


class Failure(Exception):
    pass


def run(args, expect_rc=None, expect_fail=False, timeout=300):
    p = subprocess.run([BIN] + [str(a) for a in args],
                       capture_output=True, text=True, timeout=timeout)
    if expect_fail and p.returncode == 0:
        raise Failure(f"expected failure but rc=0: {args}\nstdout={p.stdout}\nstderr={p.stderr}")
    if expect_rc is not None and p.returncode != expect_rc:
        raise Failure(f"expected rc={expect_rc} got {p.returncode}: {args}\n"
                      f"stdout={p.stdout}\nstderr={p.stderr}")
    return p


# ---------------------------------------------------------------------------
# NFPCK v2 / CLM container crafter + parser (mirrors the C++ format exactly)
# ---------------------------------------------------------------------------

def manifest_entry(rel, etype, size, h, off):
    rb = rel.encode("utf-8") if isinstance(rel, str) else rel
    return (struct.pack("<I", len(rb)) + rb + struct.pack("<B", etype) + b"\x00" * 3
            + struct.pack("<QQQ", size, h, off))


def build_clm(pack_header: bytes, manifest: bytes, payload: bytes, flags: int,
              model_hash64: int = 0, control4: bytes = b"\x00\x00\x00\x00") -> bytes:
    assert len(pack_header) == HDR_BYTES
    assert len(control4) == 4
    body = pack_header + manifest + payload
    nrec = (len(body) + STRIDE - 1) // STRIDE
    body += b"\x00" * (nrec * STRIDE - len(body))
    records = bytearray()
    for i in range(nrec):
        chunk = body[i * STRIDE:(i + 1) * STRIDE]
        rec = struct.pack("<Q", i) + chunk + control4
        assert len(rec) == REC_BYTES
        records += rec
    hdr = bytearray(HDR_BYTES)
    hdr[0:8] = CLM_MAGIC
    struct.pack_into("<I", hdr, 8, CLM_VERSION)   # version
    struct.pack_into("<I", hdr, 12, 0)            # vocab_size
    struct.pack_into("<Q", hdr, 16, nrec)         # num_records
    struct.pack_into("<Q", hdr, 24, model_hash64)
    struct.pack_into("<Q", hdr, 32, fnv1a64(bytes(hdr[0:32]) + bytes(records)))
    struct.pack_into("<Q", hdr, 40, flags)
    return bytes(hdr) + bytes(records)


def craft_pack(entries, flags=HDR_FLAG_PACK, model_hash64=0,
               num_entries_override=None, manifest_bytes_override=None,
               payload_bytes_override=None, version=PACK_VERSION,
               control4=b"\x00\x00\x00\x00"):
    """entries: list of dicts with keys rel, etype(0=file/1=dir), content,
    and optional size_override / hash_override / offset_override."""
    manifest = b""
    payload = b""
    for e in entries:
        content = e.get("content") or b""
        etype = e.get("etype", 0)
        off = e.get("offset_override", len(payload))
        size = e.get("size_override", len(content))
        h = e.get("hash_override", fnv1a64(content))
        manifest += manifest_entry(e["rel"], etype, size, h, off)
        if etype == 0:
            payload += content
    mh = fnv1a64(manifest)
    ph = fnv1a64(payload)
    ne = num_entries_override if num_entries_override is not None else len(entries)
    mb = manifest_bytes_override if manifest_bytes_override is not None else len(manifest)
    pb = payload_bytes_override if payload_bytes_override is not None else len(payload)
    hdr32 = PACK_MAGIC + struct.pack("<IIQQ", version, ne, mb, pb)
    assert len(hdr32) == 32
    content_hash = fnv1a64(hdr32 + manifest + payload)
    pack_header = hdr32 + struct.pack("<QQQ", mh, ph, content_hash) + b"\x00" * 8
    assert len(pack_header) == HDR_BYTES
    return build_clm(pack_header, manifest, payload, flags, model_hash64, control4)


def parse_clm(data: bytes) -> dict:
    if data[0:8] != CLM_MAGIC:
        raise Failure("bad CLM magic")
    version, vocab = struct.unpack_from("<II", data, 8)
    nrec, model_hash, checksum, flags = struct.unpack_from("<QQQQ", data, 16)
    if len(data) != HDR_BYTES + nrec * REC_BYTES:
        raise Failure("CLM size/record count mismatch")
    records = data[HDR_BYTES:]
    if fnv1a64(data[0:32] + records) != checksum:
        raise Failure("CLM checksum mismatch")
    payload = b"".join(records[i * REC_BYTES + 8: i * REC_BYTES + 8 + STRIDE]
                       for i in range(nrec))
    return {"version": version, "vocab": vocab, "nrec": nrec,
            "model_hash64": model_hash, "flags": flags,
            "records": records, "payload": payload}


def parse_pack(payload: bytes) -> dict:
    if payload[0:8] != PACK_MAGIC:
        raise Failure("bad NFPCK magic")
    version, num_entries = struct.unpack_from("<II", payload, 8)
    (manifest_bytes, payload_bytes, manifest_hash,
     payload_hash, content_hash) = struct.unpack_from("<QQQQQ", payload, 16)
    manifest = payload[HDR_BYTES:HDR_BYTES + manifest_bytes]
    body = payload[HDR_BYTES + manifest_bytes:HDR_BYTES + manifest_bytes + payload_bytes]
    entries = []
    off = 0
    for _ in range(num_entries):
        (plen,) = struct.unpack_from("<I", manifest, off)
        off += 4
        rel = manifest[off:off + plen].decode("utf-8")
        off += plen
        etype = manifest[off]
        off += 1 + 3
        size, h, doff = struct.unpack_from("<QQQ", manifest, off)
        off += 24
        entries.append({"rel": rel, "etype": etype, "size": size, "hash": h, "offset": doff})
    return {"version": version, "num_entries": num_entries, "entries": entries,
            "manifest": manifest, "body": body, "manifest_hash": manifest_hash,
            "payload_hash": payload_hash, "content_hash": content_hash}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def write(path, data: bytes):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)


def tree_files(root):
    out = {}
    for dirpath, _dirnames, filenames in os.walk(root):
        for fn in filenames:
            full = os.path.join(dirpath, fn)
            rel = os.path.relpath(full, root)
            with open(full, "rb") as f:
                out[rel] = f.read()
    return out


def sha256_file(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# tests
# ---------------------------------------------------------------------------

def test_help_version_selftest(tmp):
    p = run(["--help"], expect_rc=0)
    if "megaslot-clm-pack" not in p.stdout:
        raise Failure("--help output missing banner")
    p = run(["--version"], expect_rc=0)
    if "megaslot-clm-pack" not in p.stdout:
        raise Failure("--version output missing banner")
    run(["--self-test"], expect_rc=0, timeout=600)


def test_roundtrip_lossless(tmp):
    src = os.path.join(tmp, "src")
    write(os.path.join(src, "empty.bin"), b"")
    write(os.path.join(src, "hello world.txt"), b"Hello, CLM pack!\nLine 2\n")
    write(os.path.join(src, "sub dir", "all_bytes.bin"), bytes(range(256)) * 100)
    write(os.path.join(src, "sub dir", "deep", "nested.bin"), os.urandom(4096))
    write(os.path.join(src, "utf8_name_\u00e9.txt"), "utf8 content\n".encode())
    os.makedirs(os.path.join(src, "empty_dir"))
    clm = os.path.join(tmp, "out.clm")
    run(["--out", clm, "--clm-cold", src], expect_rc=0)
    run(["--verify", clm], expect_rc=0)
    ext = os.path.join(tmp, "ext")
    run(["--extract", ext, "--verify", clm], expect_rc=0)
    orig = tree_files(src)
    got = tree_files(ext)
    if orig != got:
        raise Failure(f"round-trip mismatch: orig={sorted(orig)} got={sorted(got)}")
    if not os.path.isdir(os.path.join(ext, "empty_dir")):
        raise Failure("empty dir not restored")


def test_large_file_over_64mib(tmp):
    src = os.path.join(tmp, "bigsrc")
    os.makedirs(src)
    unit = bytes(range(256)) * 4096  # 1 MiB deterministic pattern
    big = os.path.join(src, "big70mib.bin")
    with open(big, "wb") as f:
        for _ in range(70):
            f.write(unit)
    size = os.path.getsize(big)
    if size <= 64 * 1024 * 1024:
        raise Failure("fixture not over 64 MiB")
    clm = os.path.join(tmp, "big.clm")
    run(["--out", clm, "--clm-cold", src], expect_rc=0, timeout=600)
    if os.path.getsize(clm) <= 64 * 1024 * 1024:
        raise Failure("container not over 64 MiB (Tier-2 cap bypass not exercised)")
    run(["--verify", clm], expect_rc=0, timeout=600)
    ext = os.path.join(tmp, "bigext")
    run(["--extract", ext, "--verify", clm], expect_rc=0, timeout=600)
    if sha256_file(big) != sha256_file(os.path.join(ext, "big70mib.bin")):
        raise Failure("70 MiB round-trip hash mismatch")


def test_header_invariants(tmp):
    """P1-4: model_hash64 must be 0, flags bit0 set, records inert, NFPCK v2."""
    src = os.path.join(tmp, "hsrc")
    write(os.path.join(src, "a.txt"), b"A" * 100)
    clm = os.path.join(tmp, "h.clm")
    run(["--out", clm, "--clm-cold", src], expect_rc=0)
    with open(clm, "rb") as f:
        data = f.read()
    info = parse_clm(data)
    if info["version"] != CLM_VERSION:
        raise Failure(f"CLM version {info['version']} != 1")
    if info["model_hash64"] != 0:
        raise Failure(f"model_hash64 {info['model_hash64']:#x} != 0 (server would refuse attach)")
    if not (info["flags"] & HDR_FLAG_PACK):
        raise Failure("hdr.flags bit0 (pack marker) not set")
    if not (info["flags"] & HDR_FLAG_COLD):
        raise Failure("hdr.flags bit1 (cold marker) not set with --clm-cold")
    recs = info["records"]
    for i in range(info["nrec"]):
        ctl = recs[i * REC_BYTES + 60: i * REC_BYTES + 64]
        if ctl != b"\x00\x00\x00\x00":
            raise Failure(f"record {i} control bytes non-zero: {ctl.hex()} (not inert)")
    pack = parse_pack(info["payload"])
    if pack["version"] != PACK_VERSION:
        raise Failure(f"NFPCK version {pack['version']} != 2")
    if pack["num_entries"] != 1 or pack["entries"][0]["rel"] != "a.txt":
        raise Failure(f"unexpected entries: {pack['entries']}")
    # content hash must verify independently
    hdr32 = info["payload"][0:32]
    if fnv1a64(hdr32 + pack["manifest"] + pack["body"]) != pack["content_hash"]:
        raise Failure("content hash does not verify")


def test_determinism(tmp):
    src = os.path.join(tmp, "dsrc")
    write(os.path.join(src, "a.txt"), b"A\n")
    write(os.path.join(src, "b.txt"), b"B\n")
    c1 = os.path.join(tmp, "d1.clm")
    c2 = os.path.join(tmp, "d2.clm")
    run(["--out", c1, src], expect_rc=0)
    run(["--out", c2, src], expect_rc=0)
    with open(c1, "rb") as f:
        b1 = f.read()
    with open(c2, "rb") as f:
        b2 = f.read()
    if b1 != b2:
        raise Failure("two packs of identical input differ (non-deterministic)")


def test_output_inside_input(tmp):
    """P2: an existing output inside the input dir must not be packed into itself."""
    src = os.path.join(tmp, "osrc")
    write(os.path.join(src, "a.txt"), b"A\n")
    write(os.path.join(src, "b.txt"), b"B\n")
    clm = os.path.join(src, "pack.clm")  # output INSIDE the input dir
    run(["--out", clm, src], expect_rc=0)
    with open(clm, "rb") as f:
        first = f.read()
    p = run(["--out", clm, src], expect_rc=0)
    if "output path inside inputs" not in p.stderr:
        raise Failure("second pack did not report output-path exclusion")
    with open(clm, "rb") as f:
        second = f.read()
    if first != second:
        raise Failure("output-inside-input changed the container (packed into itself)")
    ext = os.path.join(tmp, "oext")
    run(["--extract", ext, "--verify", clm], expect_rc=0)
    if os.path.exists(os.path.join(ext, "pack.clm")):
        raise Failure("pack.clm was packed into itself")


def test_path_traversal_rejected(tmp):
    """P1-1/P1-2: crafted traversal entries must be rejected, never written."""
    xdir = os.path.join(tmp, "x")
    extract = os.path.join(xdir, "extract")
    abs_target = os.path.join(tmp, "abs_evil.txt")
    cases = [
        ("../evil.txt", os.path.join(xdir, "evil.txt")),
        ("a/../../evil.txt", os.path.join(xdir, "evil.txt")),
        ("..\\evil.txt", os.path.join(xdir, "evil.txt")),
        (abs_target, abs_target),
        ("C:\\evil.txt", os.path.join(extract, "C:\\evil.txt")),
        ("C:/evil.txt", os.path.join(extract, "C:/evil.txt")),
        ("C:evil.txt", os.path.join(extract, "C:evil.txt")),
    ]
    for i, (rel, escape_target) in enumerate(cases):
        content = b"EVIL-PAYLOAD"
        data = craft_pack([{"rel": rel, "content": content}])
        clm = os.path.join(tmp, f"evil{i}.clm")
        write(clm, data)
        # verify-only must fail
        run(["--verify", clm], expect_fail=True)
        # verify+extract must fail and write nothing
        run(["--extract", extract, "--verify", clm], expect_fail=True)
        if os.path.exists(escape_target):
            raise Failure(f"traversal entry {rel!r} escaped to {escape_target}")
        if os.path.isdir(extract) and os.listdir(extract):
            raise Failure(f"traversal entry {rel!r} wrote into extract dir: {os.listdir(extract)}")


def test_truncated_corrupt(tmp):
    src = os.path.join(tmp, "tsrc")
    write(os.path.join(src, "a.txt"), b"A" * 1000)
    clm = os.path.join(tmp, "t.clm")
    run(["--out", clm, src], expect_rc=0)
    with open(clm, "rb") as f:
        good = f.read()

    def expect_reject(name, data):
        p = os.path.join(tmp, name)
        write(p, data)
        run(["--verify", p], expect_fail=True)

    expect_reject("trunc.clm", good[: len(good) // 2])
    expect_reject("trunc_hdronly.clm", good[:32])
    bad = bytearray(good)
    bad[HDR_BYTES + 100] ^= 0xFF
    expect_reject("corrupt.clm", bytes(bad))
    badmagic = bytearray(good)
    badmagic[0] = ord("X")
    expect_reject("badmagic.clm", bytes(badmagic))
    expect_reject("trailing.clm", good + b"\x00")
    # NFPCK v1 must be rejected with a clear error (format changed in v2)
    v1 = craft_pack([{"rel": "a.txt", "content": b"A"}], version=1)
    p = os.path.join(tmp, "v1.clm")
    write(p, v1)
    r = run(["--verify", p], expect_fail=True)
    if "version" not in r.stderr:
        raise Failure(f"v1 rejection message unclear: {r.stderr}")


def test_wrap_fields(tmp):
    """P1-2/P1-3: wrap-around and inconsistent header fields must be rejected
    quickly (no huge allocations, no OOB reads)."""
    content = b"AB"

    def expect_reject(name, data, max_seconds=20):
        p = os.path.join(tmp, name)
        write(p, data)
        t0 = time.time()
        run(["--verify", p], expect_fail=True, timeout=max_seconds)
        if time.time() - t0 > max_seconds:
            raise Failure(f"{name} took too long (possible huge allocation)")

    # manifest_bytes = UINT64_MAX (addition wrap in v1 parser)
    expect_reject("wrap_mb.clm", craft_pack(
        [{"rel": "f.bin", "content": b"X"}],
        manifest_bytes_override=MASK64))
    # payload_bytes = UINT64_MAX
    expect_reject("wrap_pb.clm", craft_pack(
        [{"rel": "f.bin", "content": b"X"}],
        payload_bytes_override=MASK64))
    # num_entries huge with a tiny manifest (allocation trust in v1 parser)
    expect_reject("wrap_ne.clm", craft_pack(
        [{"rel": "f.bin", "content": b"X"}],
        num_entries_override=0xFFFFFFFF))
    # entry data_offset = UINT64_MAX, size = 2 (offset+size wrap in v1 verify)
    expect_reject("wrap_off.clm", craft_pack(
        [{"rel": "oob.bin", "content": content,
          "offset_override": MASK64, "size_override": 2, "hash_override": 0}]))
    # entry size huge with offset 0
    expect_reject("wrap_size.clm", craft_pack(
        [{"rel": "oob.bin", "content": content,
          "size_override": MASK64, "hash_override": 0}]))
    # duplicate entry paths inside one manifest
    expect_reject("dupentry.clm", craft_pack(
        [{"rel": "dup.txt", "content": b"Z"},
         {"rel": "dup.txt", "content": b"Z"}]))
    # bad entry type
    expect_reject("badtype.clm", craft_pack(
        [{"rel": "f.bin", "etype": 7, "content": b"X"}]))
    # non-inert record control bytes (suffix_len != 0) must be rejected
    expect_reject("noninert.clm", craft_pack(
        [{"rel": "f.bin", "content": b"X"}],
        control4=b"\x04\x00\x00\x00"))


def test_duplicate_input_collision(tmp):
    """P1-5: two inputs with the same relative path must fail loudly."""
    a = os.path.join(tmp, "a")
    b = os.path.join(tmp, "b")
    write(os.path.join(a, "README.md"), b"one\n")
    write(os.path.join(b, "README.md"), b"two\n")
    clm = os.path.join(tmp, "dup.clm")
    p = run(["--out", clm, a, b], expect_fail=True)
    if "duplicate" not in p.stderr:
        raise Failure(f"duplicate collision not reported clearly: {p.stderr}")
    if os.path.exists(clm):
        raise Failure("output written despite duplicate collision")


def test_exclude_components(tmp):
    """P2: excludes match whole components; .gitignore/.github must be kept."""
    src = os.path.join(tmp, "esrc")
    write(os.path.join(src, ".git", "config"), b"git\n")
    write(os.path.join(src, ".gitignore"), b"ign\n")
    write(os.path.join(src, ".github", "workflows", "x.yml"), b"wf\n")
    write(os.path.join(src, "node_modules", "pkg", "index.js"), b"js\n")
    write(os.path.join(src, "keep.txt"), b"keep\n")
    clm = os.path.join(tmp, "e.clm")
    p = run(["--out", clm, src], expect_rc=0)
    if "skip (excluded)" not in p.stderr:
        raise Failure("excluded entries not reported to stderr")
    ext = os.path.join(tmp, "eext")
    run(["--extract", ext, "--verify", clm], expect_rc=0)
    for kept in [".gitignore", os.path.join(".github", "workflows", "x.yml"), "keep.txt"]:
        if not os.path.isfile(os.path.join(ext, kept)):
            raise Failure(f"{kept} wrongly excluded (substring matching?)")
    for dropped in [".git", "node_modules"]:
        if os.path.exists(os.path.join(ext, dropped)):
            raise Failure(f"{dropped} should have been excluded")


def test_symlink_reported(tmp):
    """P2: symlinks must be reported on stderr and never packed."""
    src = os.path.join(tmp, "ssrc")
    write(os.path.join(src, "real.txt"), b"real\n")
    os.symlink("real.txt", os.path.join(src, "link"))
    clm = os.path.join(tmp, "s.clm")
    p = run(["--out", clm, src], expect_rc=0)
    if "skip (symlink)" not in p.stderr:
        raise Failure(f"symlink skip not reported: {p.stderr}")
    ext = os.path.join(tmp, "sext")
    run(["--extract", ext, "--verify", clm], expect_rc=0)
    if os.path.lexists(os.path.join(ext, "link")):
        raise Failure("symlink was packed")


def test_max_mib(tmp):
    """P2: --max-mib must abort before writing the temp payload."""
    src = os.path.join(tmp, "msrc")
    write(os.path.join(src, "big.bin"), os.urandom(2 * 1024 * 1024))
    clm = os.path.join(tmp, "m.clm")
    p = run(["--out", clm, "--max-mib", "1", src], expect_fail=True)
    if "max-mib" not in p.stderr and "exceeding" not in p.stderr:
        raise Failure(f"max-mib abort not explained: {p.stderr}")
    if os.path.exists(clm):
        raise Failure("output written despite --max-mib")
    if os.path.exists(clm + ".payload.tmp"):
        raise Failure("payload temp written before --max-mib check")


def test_clm_cold_flag(tmp):
    """P2: --clm-cold must be functional (message + hdr.flags bit1)."""
    src = os.path.join(tmp, "csrc")
    write(os.path.join(src, "a.txt"), b"A\n")
    clm = os.path.join(tmp, "c.clm")
    p = run(["--out", clm, "--clm-cold", src], expect_rc=0)
    if "clm-cold" not in p.stderr or "Tier-2" not in p.stderr:
        raise Failure(f"--clm-cold message missing: {p.stderr}")
    with open(clm, "rb") as f:
        info = parse_clm(f.read())
    if not (info["flags"] & HDR_FLAG_COLD):
        raise Failure("hdr.flags bit1 not set by --clm-cold")
    # without --clm-cold bit1 must be clear
    clm2 = os.path.join(tmp, "c2.clm")
    run(["--out", clm2, src], expect_rc=0)
    with open(clm2, "rb") as f:
        info2 = parse_clm(f.read())
    if info2["flags"] & HDR_FLAG_COLD:
        raise Failure("hdr.flags bit1 set without --clm-cold")
    # --clm-cold with a missing output directory must fail early
    run(["--out", os.path.join(tmp, "no", "such", "dir", "x.clm"), "--clm-cold", src],
        expect_fail=True)


def test_python_crafted_roundtrip(tmp):
    """Cross-validation: a fully Python-crafted valid pack must verify and
    extract losslessly with the C++ binary."""
    files = {
        "a.txt": b"alpha\n",
        "sub/b.bin": bytes(range(256)) * 40,
        "empty.bin": b"",
    }
    entries = [{"rel": "sub", "etype": 1, "content": None}]
    off = 0
    for rel, content in files.items():
        entries.append({"rel": rel, "content": content, "offset_override": off})
        off += len(content)
    data = craft_pack(entries, flags=HDR_FLAG_PACK | HDR_FLAG_COLD)
    clm = os.path.join(tmp, "py.clm")
    write(clm, data)
    run(["--verify", clm], expect_rc=0)
    ext = os.path.join(tmp, "pyext")
    run(["--extract", ext, "--verify", clm], expect_rc=0)
    for rel, content in files.items():
        with open(os.path.join(ext, rel), "rb") as f:
            if f.read() != content:
                raise Failure(f"python-crafted pack extracted wrong bytes for {rel}")
    if not os.path.isdir(os.path.join(ext, "sub")):
        raise Failure("python-crafted dir entry not restored")


def test_binary_pack_python_parse(tmp):
    """Cross-validation: parse a binary-produced container with the Python
    parser and check entries/hashes independently."""
    src = os.path.join(tmp, "bpsrc")
    write(os.path.join(src, "x.txt"), b"X" * 500)
    write(os.path.join(src, "y.txt"), b"Y" * 700)
    clm = os.path.join(tmp, "bp.clm")
    run(["--out", clm, src], expect_rc=0)
    with open(clm, "rb") as f:
        info = parse_clm(f.read())  # raises on checksum/size mismatch
    pack = parse_pack(info["payload"])
    rels = sorted(e["rel"] for e in pack["entries"])
    if rels != ["x.txt", "y.txt"]:
        raise Failure(f"unexpected entry list: {rels}")
    for e in pack["entries"]:
        body = pack["body"][e["offset"]: e["offset"] + e["size"]]
        if fnv1a64(body) != e["hash"]:
            raise Failure(f"entry hash mismatch for {e['rel']}")
    if fnv1a64(pack["body"]) != pack["payload_hash"]:
        raise Failure("payload hash mismatch")
    if fnv1a64(pack["manifest"]) != pack["manifest_hash"]:
        raise Failure("manifest hash mismatch")


# ---------------------------------------------------------------------------
# runner
# ---------------------------------------------------------------------------

ALL_TESTS = [
    test_help_version_selftest,
    test_roundtrip_lossless,
    test_large_file_over_64mib,
    test_header_invariants,
    test_determinism,
    test_output_inside_input,
    test_path_traversal_rejected,
    test_truncated_corrupt,
    test_wrap_fields,
    test_duplicate_input_collision,
    test_exclude_components,
    test_symlink_reported,
    test_max_mib,
    test_clm_cold_flag,
    test_python_crafted_roundtrip,
    test_binary_pack_python_parse,
]


def main():
    print(f"binary: {BIN}")
    failures = 0
    for t in ALL_TESTS:
        tmp = tempfile.mkdtemp(prefix="megaslot_clm_pack_test_")
        try:
            t(tmp)
            print(f"PASS {t.__name__}")
        except Exception as e:  # noqa: BLE001
            failures += 1
            print(f"FAIL {t.__name__}: {e}")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    print(f"\n{len(ALL_TESTS) - failures }/{len(ALL_TESTS)} tests passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
