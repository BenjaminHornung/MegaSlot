#!/bin/bash
# Builds the real engine for the host only (no device code, no GPU) and links it against fakehip.cpp.
#   ./build.sh [out dir, default ./build]
#   CXX_HIP   a clang with HIP support       (default /opt/rocm/bin/amdclang++)
#   HIP_INC   -I flags for the HIP headers   (default -I/opt/rocm/include)
#   JOBS      parallel compilers             (default nproc)
set -u
here=$(cd "$(dirname "$0")" && pwd); root=$(cd "$here/../.." && pwd); out=${1:-$here/build}; mkdir -p "$out"
CXX_HIP=${CXX_HIP:-/opt/rocm/bin/amdclang++}; HIP_INC=${HIP_INC:--I/opt/rocm/include}; JOBS=${JOBS:-$(nproc)}
export CXX_HIP root here
export INC="-I$here/stubs -I$root/include/hip_compat -I$root/include -I$root/csrc -I$root/third_party $HIP_INC"
export DEF="-DNEFON_USE_HIP=1 -D__HIP_PLATFORM_AMD__=1 -DNEFON_HAS_V7_RDNA3_KERNELS=1 -DNEFON_HAS_GDP_WY_WMMA=1 -DNEFON_HAS_OPUS_K1_K2_K3=1 -DNEFON_HIP_WMMA_GFX11=1 -DNEFON_DISABLE_WMMA_BANK_COLOR=1 -DNEFON_HAS_DFLY21=1 -DNEFON_VERSION=\"bench\" -DMEGASLOT_VERSION=\"bench\""
export AVX="-mavx512f -mavx512dq -mavx512vl -mavx512bw -mavx512vnni -mf16c"

# The arena reports every allocation with its tag, so that the dumps can name the buffers.
sed -e 's|^void\* StaticGpuArena::alloc(size_t bytes|extern "C" void fh_note_region(const char*, void*, size_t);\n&|' \
    -e 's|^    offset_ = next;$|    offset_ = next; fh_note_region(tag, static_cast<uint8_t*>(base_) + aligned_off, bytes);|' \
    "$root/csrc/runtime/arena_allocator.cu" > "$out/arena_allocator.cu"
grep -q fh_note_region "$out/arena_allocator.cu" || { echo "arena_allocator.cu changed: adapt the sed line"; exit 1; }

cu() { # <source> <object> [flags]: host half of a HIP file
  local s=$1 o=$2; shift 2
  $CXX_HIP -x hip --offload-host-only -c --offload-arch=gfx1100 -std=gnu++20 -O1 -g0 -fPIC -fuse-cuid=none -march=x86-64-v3 $INC $DEF -Wno-everything -include "$root/include/hip_compat/cuda_runtime.h" "$@" "$s" -o "$o"; }
cpp() { local c=$1 s=$2 o=$3; shift 3; $c -c -O1 -g0 -fPIC -march=x86-64-v3 -std=gnu++20 $INC $DEF -w -include "$root/include/hip_compat/cuda_runtime.h" "$@" "$s" -o "$o"; }
one() { # skip objects that are newer than their source and every engine header
  local s=$1 o=$2; [ -s "$o" ] && [ "$o" -nt "$s" ] && [ -z "$(find "$root/include" "$here" -maxdepth 1 -newer "$o" -name '*.h*' -print -quit)" ] && return 0
  local x=""; for f in $AVX; do x="$x -Xarch_host $f"; done
  case "$s" in
    */nemochonk_engine.cu)    cu "$s" "$o" $x ;;
    */census.cpp|*/coherence.cpp) cu "$s" "$o" -I"$here" ;;
    */fakehip.cpp)            $CXX_HIP -c -O1 -fPIC -std=gnu++20 -I"$here" $HIP_INC -D__HIP_PLATFORM_AMD__=1 -Wno-everything "$s" -o "$o" ;;
    */nemochonk_lora.cpp)     cpp g++ "$s" "$o" ;;
    */nemochonk_mxfp4_cpu.cpp) cpp "$CXX_HIP" "$s" "$o" $AVX ;;
    *.cpp)                    cpp "$CXX_HIP" "$s" "$o" ;;
    *)                        cu "$s" "$o" ;;
  esac > "$o.log" 2>&1 || { echo "FAILED $s"; grep -m3 error "$o.log"; rm -f "$o"; }; }
export -f cu cpp one

R=$root/csrc
src="$out/arena_allocator.cu $here/fakehip.cpp $here/census.cpp $here/coherence.cpp
$R/runtime/graph_any_order.cu $R/runtime/host_hugepage_dma.cu $R/runtime/model_weights.cu $R/runtime/prefix_ring_cache.cu $R/runtime/engine.cu $R/runtime/qwen4_dflash2.cu
$R/tokenizer/tekken_tokenizer.cpp $R/runtime/safetensors_loader.cpp $R/runtime/prefix_disk_spill.cpp $R/runtime/gguf_loader.cpp
$(ls "$R"/exl3_sm86/moe_trellis_verify*.cu) $R/exl3_sm86/gemm_trellis_prefill.cu $R/exl3_sm86/fused_hc_rmsnorm_wht128.cu
$R/spec_decode/sampler_248k.cu $R/spec_decode/mtp_drafter.cu $R/spec_decode/mtp_nanospec.cu $R/spec_decode/dfly2_graph_runner.cu $R/spec_decode/constrained_grammar.cpp
$R/attention/ple_engram.cu $R/attention/gated_deltanet_verify.cu $R/attention/qsa_paged_int8.cu $R/attention/tier2_cold_kv.cu $R/attention/pure_lru.cu $R/photon/post_l2_chunker.cu
$(ls "$R"/nemochonk/*.cu) $R/nemochonk/nemochonk_clm_sidecar.cpp $R/nemochonk/nemochonk_lora.cpp $R/nemochonk/nemochonk_mxfp4_cpu.cpp $R/nemochonk/nemochonk_chat.cpp $R/nemochonk/nemochonk_aql_replay.cpp"
for s in $src; do echo "$s $out/$(basename "$(dirname "$s")")_$(basename "$s" | tr . _).o"; done | xargs -P "$JOBS" -L 1 bash -c 'one "$0" "$1"'

W=""; for f in hipLaunchKernel hipMemcpyAsync hipMemsetAsync hipEventRecord hipStreamWaitEvent hipLaunchHostFunc hipStreamEndCapture; do W="$W -Wl,--wrap=$f"; done
objs=$(ls "$out"/*.o | grep -vE 'census_cpp|coherence_cpp')
for m in census coherence; do
  $CXX_HIP "$out"/*_${m}_cpp.o $objs -o "$out/$m" $W -Wl,-z,muldefs -lpthread -ldl -lpcre2-8 -lgomp > "$out/link_$m.log" 2>&1 && echo "built $out/$m" || { echo "link of $m failed:"; grep -oE "undefined (reference to|symbol).*" "$out/link_$m.log" | sort | uniq -c | sort -rn | head; }
done
g++ -std=c++20 -O2 -I"$root/include" "$here/replay_dag.cpp" "$R/nemochonk/nemochonk_aql_replay.cpp" -o "$out/replay_dag" && echo "built $out/replay_dag"
