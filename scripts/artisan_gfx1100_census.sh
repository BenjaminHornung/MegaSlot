#!/usr/bin/env bash
# artisan_gfx1100_census.sh — Automated ROCm/HIP gfx1100 ELF, Register, LDS & Spill Census Tool.
#
# Extracts `.hip_fatbin` from a HIP object (.o) or linked ELF binary/shared library,
# splits multi-bundle fatbins, unbundles the target AMDGPU HSACO (default: gfx1100),
# parses `llvm-readelf --notes` AMDHSA kernel metadata, computes exact RDNA3 gfx1100
# CTA/WGP occupancy, and enforces zero-spill / max-VGPR / max-LDS CI gates (0% GPU).
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: artisan_gfx1100_census.sh [OPTIONS] <file.o|binary>

Automated gfx1100 (RDNA3) AMDHSA ELF / register / LDS / spill census (0% GPU).
Supports single HIP object files (.o), linked binaries/shared libs (multi-bundle
.hip_fatbin), and raw AMDGPU HSACO ELF files.

Options:
  --filter <regex>     Only include kernels matching Python regex (matched on
                       both demangled and mangled names)
  --fail-on-spill      Exit non-zero (2) if any matched kernel has vspill > 0
                       or sspill > 0
  --max-vgpr <N>       Exit non-zero (3) if any matched kernel has VGPR > N
  --max-lds <bytes>    Exit non-zero (4) if any matched kernel has LDS_B > bytes
  --json <out.json>    Write structured JSON report to <out.json>
  --compare <base>     Compare <file> against baseline <base.o|binary> and show
                       per-kernel deltas (dVGPR, dSpill, dLDS, dCTA)
  --target <triple>    Explicit offload target (default: auto-detect gfx1100,
                       e.g. hipv4-amdgcn-amd-amdhsa--gfx1100)
  --sort <key>         Sort rows by: elf (default), name, vgpr, lds, spill, cta
  --raw                Print raw mangled kernel names instead of demangled names
  -h, --help           Show this help message and exit

Environment:
  ROCM_LLVM_BIN        Override directory containing llvm-objcopy,
                       clang-offload-bundler, and llvm-readelf.
                       Default search order:
                         1. $ROCM_LLVM_BIN
                         2. /home/hornung/.local/share/qwen4-rocm-10.3/opt/rocm/core-10.3/lib/llvm/bin
                         3. /opt/rocm/llvm/bin
                         4. /opt/rocm/core-*/lib/llvm/bin
                         5. $PATH

Exit codes:
  0  Success (all gates passed)
  1  Usage / tooling / extraction error
  2  --fail-on-spill gate violated
  3  --max-vgpr gate violated
  4  --max-lds gate violated
EOF
}

FILTER=""
FAIL_ON_SPILL=0
MAX_VGPR=""
MAX_LDS=""
JSON_OUT=""
COMPARE_FILE=""
TARGET=""
SORT_KEY="elf"
RAW_NAMES=0
INPUT_FILE=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help)
            usage
            exit 0
            ;;
        --filter)
            [[ $# -ge 2 ]] || { echo "error: --filter requires an argument" >&2; exit 1; }
            FILTER="$2"
            shift 2
            ;;
        --fail-on-spill)
            FAIL_ON_SPILL=1
            shift
            ;;
        --max-vgpr)
            [[ $# -ge 2 ]] || { echo "error: --max-vgpr requires an integer" >&2; exit 1; }
            MAX_VGPR="$2"
            shift 2
            ;;
        --max-lds)
            [[ $# -ge 2 ]] || { echo "error: --max-lds requires an integer" >&2; exit 1; }
            MAX_LDS="$2"
            shift 2
            ;;
        --json)
            [[ $# -ge 2 ]] || { echo "error: --json requires an output path" >&2; exit 1; }
            JSON_OUT="$2"
            shift 2
            ;;
        --compare)
            [[ $# -ge 2 ]] || { echo "error: --compare requires a baseline file" >&2; exit 1; }
            COMPARE_FILE="$2"
            shift 2
            ;;
        --target)
            [[ $# -ge 2 ]] || { echo "error: --target requires a target triple" >&2; exit 1; }
            TARGET="$2"
            shift 2
            ;;
        --sort)
            [[ $# -ge 2 ]] || { echo "error: --sort requires one of: elf, name, vgpr, lds, spill, cta" >&2; exit 1; }
            SORT_KEY="$2"
            shift 2
            ;;
        --raw)
            RAW_NAMES=1
            shift
            ;;
        --)
            shift
            break
            ;;
        -*)
            echo "error: unknown option: $1" >&2
            usage >&2
            exit 1
            ;;
        *)
            if [[ -n "$INPUT_FILE" ]]; then
                echo "error: unexpected extra positional argument: $1" >&2
                exit 1
            fi
            INPUT_FILE="$1"
            shift
            ;;
    esac
done

if [[ -z "$INPUT_FILE" && $# -ge 1 ]]; then
    INPUT_FILE="$1"
fi

if [[ -z "$INPUT_FILE" ]]; then
    echo "error: missing input <file.o|binary>" >&2
    usage >&2
    exit 1
fi

if [[ ! -r "$INPUT_FILE" ]]; then
    echo "error: input file not readable: $INPUT_FILE" >&2
    exit 1
fi

if [[ -n "$COMPARE_FILE" && ! -r "$COMPARE_FILE" ]]; then
    echo "error: compare file not readable: $COMPARE_FILE" >&2
    exit 1
fi

if [[ -n "$MAX_VGPR" && ! "$MAX_VGPR" =~ ^[0-9]+$ ]]; then
    echo "error: --max-vgpr must be a non-negative integer: $MAX_VGPR" >&2
    exit 1
fi

if [[ -n "$MAX_LDS" && ! "$MAX_LDS" =~ ^[0-9]+$ ]]; then
    echo "error: --max-lds must be a non-negative integer: $MAX_LDS" >&2
    exit 1
fi

case "$SORT_KEY" in
    elf|name|vgpr|lds|spill|cta) ;;
    *)
        echo "error: invalid --sort key '$SORT_KEY' (expected elf|name|vgpr|lds|spill|cta)" >&2
        exit 1
        ;;
esac

# Discover ROCm LLVM tools.
discover_llvm_bin() {
    local candidates=()
    if [[ -n "${ROCM_LLVM_BIN:-}" ]]; then
        candidates+=("$ROCM_LLVM_BIN")
    fi
    candidates+=(
        "/home/hornung/.local/share/qwen4-rocm-10.3/opt/rocm/core-10.3/lib/llvm/bin"
        "/opt/rocm/llvm/bin"
    )
    local d
    for d in /opt/rocm/core-*/lib/llvm/bin; do
        [[ -d "$d" ]] && candidates+=("$d")
    done

    for d in "${candidates[@]}"; do
        if [[ -x "$d/llvm-objcopy" && -x "$d/clang-offload-bundler" && -x "$d/llvm-readelf" ]]; then
            printf '%s\n' "$d"
            return 0
        fi
    done

    if command -v llvm-objcopy >/dev/null 2>&1 \
        && command -v clang-offload-bundler >/dev/null 2>&1 \
        && command -v llvm-readelf >/dev/null 2>&1; then
        dirname "$(command -v llvm-readelf)"
        return 0
    fi
    return 1
}

if ! LLVM_BIN="$(discover_llvm_bin)"; then
    echo "error: could not locate llvm-objcopy, clang-offload-bundler, and llvm-readelf." >&2
    echo "hint: set ROCM_LLVM_BIN=/path/to/rocm/llvm/bin" >&2
    exit 1
fi

if ! command -v python3 >/dev/null 2>&1; then
    echo "error: python3 is required" >&2
    exit 1
fi

CXXFILT=""
if [[ -x "$LLVM_BIN/llvm-cxxfilt" ]]; then
    CXXFILT="$LLVM_BIN/llvm-cxxfilt"
elif command -v c++filt >/dev/null 2>&1; then
    CXXFILT="$(command -v c++filt)"
fi

TMPDIR="$(mktemp -d "${TMPDIR:-/tmp}/artisan_census.XXXXXX")"
cleanup() {
    rm -rf "$TMPDIR"
}
trap cleanup EXIT INT TERM

python3 - \
    "$LLVM_BIN" \
    "$CXXFILT" \
    "$TMPDIR" \
    "$INPUT_FILE" \
    "$COMPARE_FILE" \
    "$FILTER" \
    "$FAIL_ON_SPILL" \
    "$MAX_VGPR" \
    "$MAX_LDS" \
    "$JSON_OUT" \
    "$TARGET" \
    "$SORT_KEY" \
    "$RAW_NAMES" <<'PYEOF'
import atexit
import json
import os
import re
import shutil
import subprocess
import sys

(
    llvm_bin,
    cxxfilt,
    tmpdir,
    input_file,
    compare_file,
    filter_regex,
    fail_on_spill_s,
    max_vgpr_s,
    max_lds_s,
    json_out,
    explicit_target,
    sort_key,
    raw_names_s,
) = sys.argv[1:14]

fail_on_spill = fail_on_spill_s == "1"
max_vgpr = int(max_vgpr_s) if max_vgpr_s else None
max_lds = int(max_lds_s) if max_lds_s else None
raw_names = raw_names_s == "1"

atexit.register(shutil.rmtree, tmpdir, True)

objcopy = os.path.join(llvm_bin, "llvm-objcopy")
bundler = os.path.join(llvm_bin, "clang-offload-bundler")
readelf = os.path.join(llvm_bin, "llvm-readelf")

MAGIC = b"__CLANG_OFFLOAD_BUNDLE__"


def run_cmd(cmd, check=True):
    return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=check)


def calc_cta_per_wgp(vgpr, lds, maxwg, wave_size, wgp_mode):
    # RDNA3 gfx1100 WGP occupancy model (workgroup_processor_mode == 1 -> WGP, 0 -> CU)
    wave_size = wave_size or 32
    maxwg = maxwg or wave_size
    waves_per_cta = max(1, (maxwg + wave_size - 1) // wave_size)

    if wgp_mode == 0:
        simds = 2
        max_wg = 16
        lds_total = 65536
    else:
        simds = 4
        max_wg = 32
        lds_total = 131072

    if wave_size == 32:
        # gfx1100 Wave32: 1,536 VGPRs/SIMD32, 24-VGPR allocation granule, max 16 waves/SIMD32.
        vgpr_per_simd = 1536
        granule = 24
        max_waves_per_simd = 16
        alloc_vgpr = min(256, max(granule, ((max(vgpr, 1) + granule - 1) // granule) * granule))
        waves_per_simd = min(max_waves_per_simd, vgpr_per_simd // alloc_vgpr)
    else:
        # Fallback for Wave64 (e.g. gfx906/CDNA or Wave64 mode): 1,024 VGPRs/SIMD, 16-VGPR granule.
        vgpr_per_simd = 1024
        granule = 16
        max_waves_per_simd = 8
        alloc_vgpr = min(256, max(granule, ((max(vgpr, 1) + granule - 1) // granule) * granule))
        waves_per_simd = min(max_waves_per_simd, vgpr_per_simd // alloc_vgpr)

    cta_vgpr = (waves_per_simd * simds) // waves_per_cta

    if lds > 65536:
        cta_lds = 0
    elif lds > 0:
        alloc_lds = ((lds + 511) // 512) * 512
        cta_lds = lds_total // alloc_lds
    else:
        cta_lds = max_wg

    return min(max_wg, cta_vgpr, cta_lds)


def parse_amdhsa_notes(notes_text):
    kernels = []
    in_kernels = False
    cur = None

    def flush():
        nonlocal cur
        if cur is not None and "name" in cur:
            vgpr = cur.get("vgpr_count", 0)
            lds = cur.get("group_segment_fixed_size", 0)
            maxwg = cur.get("max_flat_workgroup_size", 0)
            wave = cur.get("wavefront_size", 32)
            wgp = cur.get("workgroup_processor_mode", 1)
            cur["cta_per_wgp"] = calc_cta_per_wgp(vgpr, lds, maxwg, wave, wgp)
            kernels.append(cur)
        cur = None

    int_fields = {
        ".vgpr_count": "vgpr_count",
        ".sgpr_count": "sgpr_count",
        ".vgpr_spill_count": "vgpr_spill_count",
        ".sgpr_spill_count": "sgpr_spill_count",
        ".private_segment_fixed_size": "private_segment_fixed_size",
        ".group_segment_fixed_size": "group_segment_fixed_size",
        ".max_flat_workgroup_size": "max_flat_workgroup_size",
        ".wavefront_size": "wavefront_size",
        ".workgroup_processor_mode": "workgroup_processor_mode",
    }

    for raw_line in notes_text.splitlines():
        line = raw_line.rstrip()
        stripped = line.strip()
        if stripped == "amdhsa.kernels:":
            in_kernels = True
            continue
        if not in_kernels:
            continue
        if stripped in ("...", "---") or (line and not line.startswith(" ") and not line.startswith("-") and ":" in line):
            flush()
            in_kernels = False
            continue

        # New kernel entry starts at indent 2: "  - .args:" or "  - .name: ..."
        if re.match(r"^  - \.", line):
            flush()
            cur = {
                "vgpr_count": 0,
                "sgpr_count": 0,
                "vgpr_spill_count": 0,
                "sgpr_spill_count": 0,
                "private_segment_fixed_size": 0,
                "group_segment_fixed_size": 0,
                "max_flat_workgroup_size": 0,
                "wavefront_size": 32,
                "workgroup_processor_mode": 1,
                "uses_dynamic_stack": False,
            }
            rest = line[4:].strip()
        elif cur is not None and re.match(r"^    \.", line):
            rest = stripped
        else:
            continue

        if ":" not in rest:
            continue
        k, v = rest.split(":", 1)
        k = k.strip()
        v = v.strip().strip("'\"")
        if k in int_fields:
            try:
                cur[int_fields[k]] = int(v, 0)
            except ValueError:
                pass
        elif k == ".name":
            cur["name"] = v
        elif k == ".symbol":
            cur["symbol"] = v
        elif k == ".uses_dynamic_stack":
            cur["uses_dynamic_stack"] = v.lower() == "true"

    flush()
    return kernels


def demangle_batch(names):
    if not names or not cxxfilt:
        return {n: n for n in names}
    p = subprocess.run(
        [cxxfilt],
        input="\n".join(names) + "\n",
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    if p.returncode != 0:
        return {n: n for n in names}
    out_lines = p.stdout.splitlines()
    if len(out_lines) != len(names):
        return {n: n for n in names}
    return dict(zip(names, out_lines))


def shorten_demangled(sig):
    # Strip parameter list and anonymous-namespace noise for compact readable table display.
    depth = 0
    cut = len(sig)
    # Find outermost argument list '(' ... ')' at the end of the function signature.
    if sig.endswith(")"):
        for i in range(len(sig) - 1, -1, -1):
            ch = sig[i]
            if ch == ")":
                depth += 1
            elif ch == "(":
                depth -= 1
                if depth == 0:
                    cut = i
                    break
    s = sig[:cut].strip()
    s = s.replace("(anonymous namespace)::", "")
    if s.startswith("void "):
        s = s[5:]
    return s


def pick_target(listed_targets, requested):
    if requested:
        # clang-offload-bundler accepts hipv4-... even when --list prints hip-...
        if requested in listed_targets:
            return requested
        alt = requested.replace("hipv4-", "hip-", 1)
        if alt in listed_targets:
            return requested
        return None
    for cand in (
        "hipv4-amdgcn-amd-amdhsa--gfx1100",
        "hip-amdgcn-amd-amdhsa--gfx1100",
    ):
        if cand in listed_targets:
            return cand
    for t in listed_targets:
        if "amdgcn" in t and "gfx1100" in t:
            return t
    return None


def extract_kernels(path, tag):
    work = os.path.join(tmpdir, tag)
    os.makedirs(work, exist_ok=True)
    fatbin = os.path.join(work, "fatbin.bin")

    res = run_cmd([objcopy, "--dump-section", f".hip_fatbin={fatbin}", path], check=False)
    if res.returncode != 0 or not os.path.exists(fatbin) or os.path.getsize(fatbin) == 0:
        # Maybe the input is already a raw AMDGPU HSACO ELF.
        r2 = run_cmd([readelf, "--notes", path], check=False)
        if r2.returncode == 0 and "amdhsa.kernels:" in r2.stdout:
            return parse_amdhsa_notes(r2.stdout), ["raw-hsaco"]
        sys.stderr.write(f"error: failed to extract .hip_fatbin from {path}\n{res.stderr}")
        sys.exit(1)

    with open(fatbin, "rb") as f:
        data = f.read()

    offsets = []
    pos = 0
    while True:
        idx = data.find(MAGIC, pos)
        if idx < 0:
            break
        offsets.append(idx)
        pos = idx + len(MAGIC)

    if not offsets:
        sys.stderr.write(f"error: no __CLANG_OFFLOAD_BUNDLE__ header found in .hip_fatbin of {path}\n")
        sys.exit(1)

    all_kernels = []
    seen_targets = []
    for i, off in enumerate(offsets):
        end = offsets[i + 1] if i + 1 < len(offsets) else len(data)
        chunk_path = os.path.join(work, f"bundle_{i}.bin")
        with open(chunk_path, "wb") as cf:
            cf.write(data[off:end])

        lst = run_cmd([bundler, "--list", "--type=o", f"--input={chunk_path}"], check=False)
        if lst.returncode != 0:
            continue
        targets = [ln.strip() for ln in lst.stdout.splitlines() if ln.strip()]
        chosen = pick_target(targets, explicit_target)
        if not chosen:
            continue
        if chosen not in seen_targets:
            seen_targets.append(chosen)

        hsaco = os.path.join(work, f"bundle_{i}.hsaco")
        unb = run_cmd(
            [
                bundler,
                "--unbundle",
                "--type=o",
                f"--targets={chosen}",
                f"--input={chunk_path}",
                f"--output={hsaco}",
            ],
            check=False,
        )
        if unb.returncode != 0 or not os.path.exists(hsaco) or os.path.getsize(hsaco) == 0:
            continue

        notes = run_cmd([readelf, "--notes", hsaco], check=False)
        if notes.returncode != 0:
            continue
        all_kernels.extend(parse_amdhsa_notes(notes.stdout))

    # Deduplicate by mangled name preserving first ELF order (linked binaries rarely duplicate).
    dedup = []
    seen = set()
    for k in all_kernels:
        nm = k["name"]
        if nm not in seen:
            seen.add(nm)
            dedup.append(k)

    # Demangle names.
    dem_map = demangle_batch([k["name"] for k in dedup])
    for idx, k in enumerate(dedup):
        dem = dem_map.get(k["name"], k["name"])
        k["demangled"] = dem
        k["short_name"] = shorten_demangled(dem)
        k["elf_order"] = idx

    return dedup, seen_targets


kernels, targets = extract_kernels(input_file, "cur")

if filter_regex:
    try:
        rx = re.compile(filter_regex)
    except re.error as e:
        sys.stderr.write(f"error: invalid --filter regex '{filter_regex}': {e}\n")
        sys.exit(1)
    kernels = [
        k for k in kernels
        if rx.search(k["name"]) or rx.search(k["demangled"]) or rx.search(k["short_name"])
    ]

base_map = None
if compare_file:
    base_kernels, _ = extract_kernels(compare_file, "base")
    if filter_regex:
        rx = re.compile(filter_regex)
        base_kernels = [
            k for k in base_kernels
            if rx.search(k["name"]) or rx.search(k["demangled"]) or rx.search(k["short_name"])
        ]
    base_map = {k["name"]: k for k in base_kernels}

if sort_key == "name":
    kernels.sort(key=lambda k: k["name"] if raw_names else k["short_name"])
elif sort_key == "vgpr":
    kernels.sort(key=lambda k: (-k["vgpr_count"], k["elf_order"]))
elif sort_key == "lds":
    kernels.sort(key=lambda k: (-k["group_segment_fixed_size"], k["elf_order"]))
elif sort_key == "spill":
    kernels.sort(key=lambda k: (-(k["vgpr_spill_count"] + k["sgpr_spill_count"]), -k["vgpr_count"], k["elf_order"]))
elif sort_key == "cta":
    kernels.sort(key=lambda k: (k["cta_per_wgp"], -k["vgpr_count"], k["elf_order"]))

sum_vspill = sum(k["vgpr_spill_count"] for k in kernels)
sum_sspill = sum(k["sgpr_spill_count"] for k in kernels)
max_vgpr_seen = max((k["vgpr_count"] for k in kernels), default=0)
max_lds_seen = max((k["group_segment_fixed_size"] for k in kernels), default=0)
min_cta_seen = min((k["cta_per_wgp"] for k in kernels), default=0)

disp_names = [k["name"] if raw_names else k["short_name"] for k in kernels]
name_w = max([len("kernel")] + [min(len(n), 88) for n in disp_names])


def trunc(s, w):
    return s if len(s) <= w else s[: w - 3] + "..."


def fmt_delta(val):
    if val is None:
        return "NEW"
    return f"{val:+d}" if val != 0 else "0"


print(f"ARTISAN gfx1100 Census: {input_file}")
print(f"Target(s): {', '.join(targets) if targets else 'none'} | Kernels: {len(kernels)}"
      + (f" | Filter: /{filter_regex}/" if filter_regex else "")
      + (f" | Base: {compare_file}" if compare_file else ""))

if base_map is not None:
    hdr = (
        f"{'kernel':<{name_w}} | {'VGPR':>4} | {'SGPR':>4} | {'vspill':>6} | {'sspill':>6} | "
        f"{'priv_B':>6} | {'LDS_B':>6} | {'maxwg':>5} | {'CTA/WGP':>7} | "
        f"{'dVGPR':>5} | {'dSpill':>6} | {'dLDS':>7} | {'dCTA':>4}"
    )
else:
    hdr = (
        f"{'kernel':<{name_w}} | {'VGPR':>4} | {'SGPR':>4} | {'vspill':>6} | {'sspill':>6} | "
        f"{'priv_B':>6} | {'LDS_B':>6} | {'maxwg':>5} | {'CTA/WGP':>7}"
    )
sep = "-" * len(hdr)
print(sep)
print(hdr)
print(sep)

compare_rows = []
for k, dn in zip(kernels, disp_names):
    row = (
        f"{trunc(dn, name_w):<{name_w}} | "
        f"{k['vgpr_count']:>4d} | "
        f"{k['sgpr_count']:>4d} | "
        f"{k['vgpr_spill_count']:>6d} | "
        f"{k['sgpr_spill_count']:>6d} | "
        f"{k['private_segment_fixed_size']:>6d} | "
        f"{k['group_segment_fixed_size']:>6d} | "
        f"{k['max_flat_workgroup_size']:>5d} | "
        f"{k['cta_per_wgp']:>7d}"
    )
    if base_map is not None:
        bk = base_map.get(k["name"])
        if bk is None:
            dv = ds = dl = dc = None
        else:
            dv = k["vgpr_count"] - bk["vgpr_count"]
            ds = (k["vgpr_spill_count"] + k["sgpr_spill_count"]) - (bk["vgpr_spill_count"] + bk["sgpr_spill_count"])
            dl = k["group_segment_fixed_size"] - bk["group_segment_fixed_size"]
            dc = k["cta_per_wgp"] - bk["cta_per_wgp"]
        row += f" | {fmt_delta(dv):>5} | {fmt_delta(ds):>6} | {fmt_delta(dl):>7} | {fmt_delta(dc):>4}"
        compare_rows.append({"name": k["name"], "dVGPR": dv, "dSpill": ds, "dLDS": dl, "dCTA": dc})
    print(row)

print(sep)
print(
    f"SUMMARY: kernels={len(kernels)} | sum_vspill={sum_vspill} | sum_sspill={sum_sspill} | "
    f"max_VGPR={max_vgpr_seen} | max_LDS={max_lds_seen} B | min_CTA/WGP={min_cta_seen}"
)

if base_map is not None:
    cur_names = {k["name"] for k in kernels}
    removed = sorted(set(base_map.keys()) - cur_names)
    added = sum(1 for r in compare_rows if r["dVGPR"] is None)
    reg_cta = sum(1 for r in compare_rows if r["dCTA"] is not None and r["dCTA"] < 0)
    reg_spill = sum(1 for r in compare_rows if r["dSpill"] is not None and r["dSpill"] > 0)
    print(f"COMPARE: added={added} | removed={len(removed)} | cta_regressions={reg_cta} | spill_regressions={reg_spill}")

violations = []
exit_code = 0

if fail_on_spill and (sum_vspill > 0 or sum_sspill > 0):
    bad = [k for k in kernels if k["vgpr_spill_count"] > 0 or k["sgpr_spill_count"] > 0]
    violations.append(f"FAIL --fail-on-spill: {len(bad)} kernel(s) spilled (sum_vspill={sum_vspill}, sum_sspill={sum_sspill})")
    exit_code = 2

if max_vgpr is not None and max_vgpr_seen > max_vgpr:
    bad = [k for k in kernels if k["vgpr_count"] > max_vgpr]
    violations.append(f"FAIL --max-vgpr {max_vgpr}: {len(bad)} kernel(s) exceeded limit (max_VGPR={max_vgpr_seen})")
    if exit_code == 0:
        exit_code = 3

if max_lds is not None and max_lds_seen > max_lds:
    bad = [k for k in kernels if k["group_segment_fixed_size"] > max_lds]
    violations.append(f"FAIL --max-lds {max_lds}: {len(bad)} kernel(s) exceeded limit (max_LDS={max_lds_seen} B)")
    if exit_code == 0:
        exit_code = 4

if json_out:
    payload = {
        "input": input_file,
        "compare": compare_file or None,
        "targets": targets,
        "filter": filter_regex or None,
        "summary": {
            "kernels": len(kernels),
            "sum_vspill": sum_vspill,
            "sum_sspill": sum_sspill,
            "max_vgpr": max_vgpr_seen,
            "max_lds_bytes": max_lds_seen,
            "min_cta_per_wgp": min_cta_seen,
        },
        "gates": {
            "fail_on_spill": fail_on_spill,
            "max_vgpr": max_vgpr,
            "max_lds": max_lds,
            "passed": exit_code == 0,
            "violations": violations,
        },
        "kernels": kernels,
    }
    if base_map is not None:
        payload["compare_deltas"] = compare_rows
    with open(json_out, "w", encoding="utf-8", newline="\n") as jf:
        json.dump(payload, jf, indent=2)
        jf.write("\n")

for v in violations:
    sys.stderr.write(v + "\n")

sys.exit(exit_code)
PYEOF
