#!/bin/bash
# The Native-Linux pack checks without a GPU: ./build.sh && ./run.sh [build dir]      (about 6 GB of RAM, sparse files)
here=$(cd "$(dirname "$0")" && pwd); b=${1:-$here/build}; m=$b/model64; cd "$b" || exit 1
[ -f "$m/params.json" ] || python3 "$here/mkmodel.py" "$m" 64
ad=$b/adapters; [ -d "$ad/slot1" ] || python3 "$here/mkadapters.py" "$ad"
# The 8M mode maps about 20 GB of address space that is never filled.
[ "$(cat /proc/sys/vm/overcommit_memory)" = 1 ] || echo "note: the 8M runs need 'sudo sysctl vm.overcommit_memory=1' (way back: =0)"
export NEFON_WIDE_RES_FP24=1 NEFON_NEMOCHONK_MOE_SUPER_BATCH=8192 NEFON_NEMOCHONK_KV_HOST=1 FAKE_PIN_MIB=40000; fail=0

echo "== verify pass, M=4, 20,000 tokens, KV in host memory: kernels and barriers"
row() { # every variant is compared with a run of the same settings in launch order
  local t=$1 p=(); shift; for v in "$@"; do case $v in NEFON_GRAPH_*) ;; *) p+=("$v") ;; esac; done
  env "${p[@]}" DUMP="$b/p.tsv" ./census "$m" 262144 2048 20000 4 > /dev/null 2>&1; env "$@" DUMP="$b/v.tsv" ./census "$m" 262144 2048 20000 4 > "$b/c.txt" 2>"$b/c.err"
  local r; r=$(python3 "$here/racecheck.py" --ref "$b/p.tsv" "$b/v.tsv") || fail=1; printf '%-34s %s\n' "$t" "$(echo "$r" | head -3 | cut -d' ' -f2-)"; }
sorted_row() { # graphs captured a second time: every kernel of the first capture must still see the same data
  local t=$1; shift; env "$@" DUMP="$b/v.tsv" DUMP1="$b/v1.tsv" ./census "$m" 262144 2048 20000 4 > "$b/c.txt" 2>"$b/c.err" || fail=1
  local r; r=$(python3 "$here/ordercheck.py" "$b/v.tsv" "$b/v1.tsv") || fail=1; printf '%-34s %s\n' "$t" "$(echo "$r" | cut -d' ' -f2- | tr '\n' '|' | sed 's/|$//; s/|/ | M=1: /')"; }
row "as is"
row "any order" NEFON_GRAPH_ANY_ORDER=1
row "bitmap union" NEFON_DSA_UNION_BITMAP=1
row "KV mirror" NEFON_KV_SCRATCH_MIRROR=1
row "KV mirror + any order" NEFON_KV_SCRATCH_MIRROR=1 NEFON_GRAPH_ANY_ORDER=1
row "KV mirror + level order" NEFON_KV_SCRATCH_MIRROR=1 NEFON_GRAPH_LEVEL_ORDER=1
row "KV mirror + level order + tails" NEFON_KV_SCRATCH_MIRROR=1 NEFON_GRAPH_LEVEL_ORDER=1 NEFON_GRAPH_TAIL_FUSION=1

echo "== the same with LoRA and with the V4 loop, checked against the first capture"
all="NEFON_KV_SCRATCH_MIRROR=1 NEFON_GRAPH_LEVEL_ORDER=1 NEFON_GRAPH_TAIL_FUSION=1 NEFON_GRAPH_LORA_TAIL=1"; s1="NEFON_LORA_SLOT1=$ad/slot1"
v4="NEFON_V4_NESTED_ADAPTER=$ad/v4.safetensors NEFON_V4_K_MICRO=2 NEFON_V4_M2_FFN_MODE=shared_only NEFON_V4_M2_REUSE_M1_TOPK=1 NEFON_V4_READONLY_GHOST=1"
sorted_row "no adapter" $all
sorted_row "LoRA slot 1" $all $s1
sorted_row "LoRA slots 0 and 1" $all $s1 NEFON_LORA_SLOT0=$ad/slot0
sorted_row "LoRA slot 1, INT8" $all $s1 NEFON_LORA_AUTO_INT8=1
sorted_row "V4 + LoRA slot 1" $all $v4 $s1
sorted_row "V4 + LoRA slot 1, INT8" $all $v4 $s1 NEFON_LORA_AUTO_INT8=1

echo "== the same graph as input of the AQL replay compiler (NEFON_AQL_REPLAY=2)"
env NEFON_KV_SCRATCH_MIRROR=1 DUMP="$b/m.tsv" ./census "$m" 262144 2048 20000 4 > /dev/null 2>&1; ./replay_dag "$b/m.tsv" chain | sed -n '1,2p'; ./replay_dag "$b/m.tsv" | tail -4

echo "== 500-token follow-up prompt"
for v in 0 1; do echo "snapshot inline=$v  $(NEFON_PREFIX_SNAP_INLINE=$v TURN=500 ./census "$m" 262144 2048 20000 4 2>/dev/null | grep '== turn')"; done

echo "== prefill of 200,000 tokens: kernel starts by key block of the indexer"
for v in 65536 131072 262144; do echo "NEFON_DSA_STREAM_KEY_BLOCK=$v $(NEFON_DSA_STREAM_KEY_BLOCK=$v ./census "$m" 262144 2048 200000 4 2>/dev/null | grep '== prefill' | grep -o 'kernels(eager)=[0-9]*')"; done

echo "== verify pass, M=4, 70,000 tokens, after the hot tier has spilled at 65,536"
long="NEFON_ALLOW_EXTRAP_CTX=1 NEFON_LONGCTX_PAGEABLE_8M=1 NEFON_8M_HOT_VRAM_TIER_TOKENS=65536"
for v in "NEFON_KV_NATIVE_PIN=0" "NEFON_KV_NATIVE_PIN=1 NEFON_DSA_UNION_BITMAP=1"; do echo "$v $(env $long $v ./census "$m" 8388608 2048 70000 4 2>/dev/null | grep '== verify' | cut -c14-)"; done

echo "== random conversations: KV rows and recurrent state must match the token history, snapshots must not change"
on="NEFON_GRAPH_LEVEL_ORDER=1 NEFON_GRAPH_TAIL_FUSION=1 NEFON_GRAPH_LORA_TAIL=1 NEFON_KV_SCRATCH_MIRROR=1 NEFON_DSA_UNION_BITMAP=1 NEFON_PREFIX_SNAP_INLINE=1 NEFON_KV_NATIVE_PIN=1"
conv() { # <title> <max_seq> <max ctx> <env...>
  local t=$1 ms=$2 mc=$3; shift 3
  for s in ${SEEDS:-1 2 3}; do
    env NEFON_STATETIER_INT8=0 BIG=40000 "$@" ./coherence "$m" "$ms" 2048 "$s" 14 "$mc" > "$b/off.txt" 2>/dev/null; r0=$?
    env NEFON_STATETIER_INT8=0 BIG=40000 "$@" $on ./coherence "$m" "$ms" 2048 "$s" 14 "$mc" > "$b/on.txt" 2>/dev/null; r1=$?
    d0=$(grep -o 'digest [0-9a-f]*' "$b/off.txt"); d1=$(grep -o 'digest [0-9a-f]*' "$b/on.txt"); p() { grep -o "in prefill [0-9]*" "$1" | grep -o '[0-9]*$'; }
    ok=ok; { [ $r0 -ne 0 ] || [ $r1 -ne 0 ] || [ -z "$d1" ] || [ "$d0" != "$d1" ]; } && { ok=FAILED; fail=1; }
    echo "$t seed $s: $ok, trunk passes in prefill $(p "$b/off.txt") -> $(p "$b/on.txt")"
  done; }
conv "256K, host KV        " 262144 90000
conv "256K, +448 MiB mirror" 262144 130000 NEFON_KV_SCRATCH_MIRROR_EXTRA_MIB=448
conv "GDP C16 + BF16       " 262144 50000 NEFON_GDP_WY_WMMA_C16=1 NEFON_GDP_4OUT_BF16=1
conv "GDP BT32             " 262144 50000 NEFON_GDP_WY_WMMA_BT32=1
conv "8M, spill at 65,536  " 8388608 90000 $long
conv "LoRA slot 1          " 262144 50000 $s1
[ $fail -eq 0 ] && echo "ALL OK" || echo "FAILED"; exit $fail
