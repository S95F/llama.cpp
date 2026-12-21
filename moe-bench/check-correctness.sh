#!/usr/bin/env bash
# The MoE cache must not change what the model generates: it only moves expert
# weights into VRAM, the kernels and the values are the same.  This greedily
# decodes the same prompt under every cache configuration and under the
# unmodified upstream build, and diffs the output.
#
#   ./moe-bench/check-correctness.sh <model.gguf> [baseline_bin_dir]
#
# baseline_bin_dir is the bin/ of a build of upstream master.  Without it only
# the configurations of this build are compared against each other.

set -uo pipefail

MODEL=${1:?usage: check-correctness.sh <model.gguf> [baseline_bin_dir]}
BASE_BIN=${2:-}
BIN=${BIN:-./build/bin}
OUT=${OUT:-moe-bench/out/correctness}
NCMOE=${NCMOE:-40}
THREADS=${THREADS:-8}
NGEN=${NGEN:-256}

# experts the cache does not serve would run on the CPU, whose rounding differs from CUDA's and flips a greedy token
# within a few hundred tokens: offload them too, so that only the movement of the experts differs (EXP-0005)
export GGML_OP_OFFLOAD_MIN_BATCH=${GGML_OP_OFFLOAD_MIN_BATCH:-1}

# only the rows that ask for it pin host experts (EXP-0007), read with direct I/O (upstream 2ed8d0971, opt-in on this branch) or set any other cache variable, whatever the caller's environment says
. "$(dirname "$0")/env.sh"

mkdir -p "$OUT"
rm -f "$OUT"/*.txt
PROMPT=moe-bench/prompt.txt

# run <name> <bin dir> <env assignment|-> <extra args...>
run() {
    local name=$1; shift
    local bindir=$1; shift
    local envs=$1; shift
    echo "-- $name ${envs#-}"
    local -a pre=(env)
    [ "$envs" != "-" ] && pre+=("$envs")
    "${pre[@]}" "$bindir/llama-completion" -m "$MODEL" -ngl 99 -ncmoe "$NCMOE" \
        -c 2048 -n "$NGEN" -f "$PROMPT" --temp 0 --seed 1 -t "$THREADS" \
        --no-warmup -no-cnv "$@" < /dev/null 2>/dev/null \
        | sed -e 's/\r$//' > "$OUT/$name.txt"
    wc -c < "$OUT/$name.txt"
}

# reference: cache disabled, this build
run cache-off "$BIN" - --moe-cache-mib 0

# cache on, above and below the one-token threshold, default eviction (ClassLRU above, the sampled SLRU below) and the SLRU with sampling off or forced on
# at 610 MiB the 36-layer group is above the threshold and the 3-layer group below, so both policies plan in one run
run cache2048-auto   "$BIN" -                         --moe-cache-mib 2048
run cache610-auto    "$BIN" -                         --moe-cache-mib 610
run cache528-auto    "$BIN" -                         --moe-cache-mib 528
run cache528-lru     "$BIN" LLAMA_MOE_CACHE_SAMPLE=0  --moe-cache-mib 528
LLAMA_MOE_CACHE_POLICY=slru run cache2048-lru "$BIN" LLAMA_MOE_CACHE_SAMPLE=0  --moe-cache-mib 2048
LLAMA_MOE_CACHE_POLICY=slru run cache2048-s16 "$BIN" LLAMA_MOE_CACHE_SAMPLE=16 --moe-cache-mib 2048

# victim scored by use count only, and a cache small enough to starve a group of slots
run cache528-dist0   "$BIN" LLAMA_MOE_CACHE_DIST=0    --moe-cache-mib 528
run cache256-auto    "$BIN" -                         --moe-cache-mib 256

# pinned host expert pages must not change anything either, with the fills of ClassLRU (1024 MiB) and of the sampled SLRU (528 MiB)
run cache1024-pinned "$BIN" GGML_CUDA_REGISTER_HOST=1 --moe-cache-mib 1024
run cache528-pinned  "$BIN" GGML_CUDA_REGISTER_HOST=1 --moe-cache-mib 528

# nor pinning by expert, ordered by a selection trace (PIN_PROFILE, the LLAMA_MOE_CACHE_TRACE format)
if [ -n "${PIN_PROFILE:-}" ]; then
    LLAMA_MOE_PIN_PROFILE="$PIN_PROFILE" run cache2048-pinprof "$BIN" GGML_CUDA_REGISTER_HOST=1 --moe-cache-mib 2048
fi

# nor pinning in the middle of the generation, by the selections of its first small batches
LLAMA_MOE_PIN_ONLINE=16 run cache2048-pinonline "$BIN" GGML_CUDA_REGISTER_HOST=1 --moe-cache-mib 2048
# 14000, not 15000: about 15 GiB is the WDDM pinned budget here, and with that little left a later kernel launch
# fails with a CUDA out of memory error (both sides of the cddaa915a merge, at 15000 and 15200 MiB)
LLAMA_MOE_PIN_ONLINE=64 LLAMA_MOE_PIN_MIB=14000 run cache2048-pinonline14000 "$BIN" GGML_CUDA_REGISTER_HOST=1 --moe-cache-mib 2048

# nor pinning by the counts of an earlier run: the first run counts and writes the file, the second pins by it
rm -f "$OUT/pin_counts.dat" "$OUT/pin_counts.dat.tmp"
LLAMA_MOE_PIN_COUNTS="$OUT/pin_counts.dat" run cache2048-pincounts-first "$BIN" GGML_CUDA_REGISTER_HOST=1 --moe-cache-mib 2048
LLAMA_MOE_PIN_COUNTS="$OUT/pin_counts.dat" run cache2048-pincounts "$BIN" GGML_CUDA_REGISTER_HOST=1 --moe-cache-mib 2048

# nor prefetching the pages of the missed experts, all pageable or around pinned ones
run cache2048-prefetch "$BIN" LLAMA_MOE_PREFETCH=1 --moe-cache-mib 2048
if [ -n "${PIN_PROFILE:-}" ]; then
    LLAMA_MOE_PREFETCH=1 LLAMA_MOE_PIN_PROFILE="$PIN_PROFILE" run cache2048-pinprof-prefetch "$BIN" GGML_CUDA_REGISTER_HOST=1 --moe-cache-mib 2048
    LLAMA_MOE_PREFETCH=2 LLAMA_MOE_PIN_PROFILE="$PIN_PROFILE" run cache2048-pinprof-prefetch2 "$BIN" GGML_CUDA_REGISTER_HOST=1 --moe-cache-mib 2048
fi

# nor ClassLRU below the threshold (the SLRU above it is cache2048-lru: at 2048 MiB it samples in no group)
run cache528-classlru  "$BIN" LLAMA_MOE_CACHE_POLICY=classlru --moe-cache-mib 528

# nor reading the uploaded experts with direct I/O, alone and next to experts pinned by profile or online (ranges with a pinned byte skip the reader)
run cache2048-dio "$BIN" LLAMA_MOE_CACHE_DIRECT_IO=1 --moe-cache-mib 2048
if [ -n "${PIN_PROFILE:-}" ]; then
    LLAMA_MOE_CACHE_DIRECT_IO=1 LLAMA_MOE_PIN_PROFILE="$PIN_PROFILE" run cache2048-pinprof-dio "$BIN" GGML_CUDA_REGISTER_HOST=1 --moe-cache-mib 2048
fi
LLAMA_MOE_CACHE_DIRECT_IO=1 LLAMA_MOE_PIN_ONLINE=16 run cache2048-pinonline-dio "$BIN" GGML_CUDA_REGISTER_HOST=1 --moe-cache-mib 2048

# the rows above plan with ClassLRU in every group: the same upload paths with the fills of the sampled SLRU
run cache528-prefetch "$BIN" LLAMA_MOE_PREFETCH=1 --moe-cache-mib 528
LLAMA_MOE_CACHE_DIRECT_IO=1 LLAMA_MOE_PIN_ONLINE=16 run cache528-pinonline-dio "$BIN" GGML_CUDA_REGISTER_HOST=1 --moe-cache-mib 528

if [ -n "$BASE_BIN" ]; then
    run upstream-off  "$BASE_BIN" - --moe-cache-mib 0
    run upstream-2048 "$BASE_BIN" - --moe-cache-mib 2048
fi

echo
echo "== diff against cache-off =="
fail=0
for f in "$OUT"/*.txt; do
    n=$(basename "$f" .txt)
    [ "$n" = "cache-off" ] && continue
    if diff -q "$OUT/cache-off.txt" "$f" > /dev/null; then
        echo "  OK    $n"
    else
        echo "  DIFF  $n"
        diff "$OUT/cache-off.txt" "$f" | head -10
        fail=1
    fi
done
exit $fail
