#!/usr/bin/env bash
# Checks after merging upstream 0da2b846c into the branch (from 0f2b8b12a). The directory is named
# after the upstream base: the merge was checked before it was committed.
#
#   ./research/results/baseline/rebase-0da2b846c/check.sh [model.gguf]
#
#   1. B1, the shipping policy and the plain LRU arm (LLAMA_MOE_CACHE_SAMPLE=0) at
#      every size. The router check: 2048 MiB must reproduce 60.25% / 59733.91 MiB
#      (hits 49165, misses 32443), BENCHMARKS.md B1 since 10c477876.
#   2. The discriminator: the 2048 MiB run with the CSV selection trace on the merged and
#      the pre-merge build. Same ids and other counts would be a resolution bug; other ids
#      would be upstream numerics (the router moved).
#   3. B3 with the profile, online pinning and direct I/O arms, then every output diffed
#      against the pre-merge B3 outputs of the 08cd108a1 check (same prompt, same flags).
#   4. test-backend-ops on MUL_MAT_ID, test-moe-cache-ops, test-llama-archs on qwen35moe.
# Decode timing across the merge is bench.sh.
#
# Since this merge the CUDA backend allows host registration by default on Windows and the
# cache can read with direct I/O, so both are set here: pinning as the earlier checks inherited
# it from the user environment, direct I/O off (opt-in on this branch).

set -uo pipefail

export PATH="/c/Users/steve/cuda126/bin:$PATH"
export GGML_CUDA_REGISTER_HOST=1
export LLAMA_MOE_CACHE_DIRECT_IO=0
unset LLAMA_MOE_PREFETCH LLAMA_MOE_PIN_MIB LLAMA_MOE_PIN_PROFILE LLAMA_MOE_PIN_ONLINE LLAMA_MOE_CACHE_IN_GRAPH \
      LLAMA_MOE_CACHE_SAMPLE LLAMA_MOE_CACHE_DIST LLAMA_MOE_CACHE_SLRU_RAMP LLAMA_MOE_CACHE_TRACE LLAMA_MOE_CACHE_TRACE_BIN \
      LLAMA_MOE_COPY_LOG LLAMA_MOE_CACHE_LOG

MODEL=${1:-C:/code/Codey/models/qwen3.6-35b/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf}
OUT=research/results/baseline/rebase-0da2b846c
CAP=C:/nsys/rebase_0da2b846c
BIN=./build/bin
PRE_BIN=C:/nsys/premerge_331eee23a/build/bin
PRE_B3=C:/nsys/rebase_08cd108a1/correctness256
PROFILE=C:/nsys/exp0005/profile_bcd.csv

mkdir -p "$OUT" "$CAP"

if tasklist //NH | grep -qiE "llama-(completion|bench)"; then
    echo "another llama process is running, stopping" >&2
    exit 1
fi

{
    echo "merge   : $(git rev-parse --short HEAD) ($(git log -1 --format=%s))"
    echo "merging : $(git rev-parse --short MERGE_HEAD 2>/dev/null || echo none) into $(git rev-parse --short HEAD)"
    echo "pre     : $PRE_BIN ($(git -C C:/nsys/premerge_331eee23a/src rev-parse --short HEAD))"
    echo "model   : $MODEL"
    echo "avail   : $(powershell -NoProfile -Command '[math]::Round((Get-Counter "\Memory\Available MBytes").CounterSamples[0].CookedValue)') MiB"
    echo "game    : $(tasklist //FI "IMAGENAME eq VIractal.exe" //NH | grep -i viractal || echo "no VIractal.exe")"
    echo "env     : GGML_CUDA_REGISTER_HOST=$GGML_CUDA_REGISTER_HOST LLAMA_MOE_CACHE_DIRECT_IO=$LLAMA_MOE_CACHE_DIRECT_IO"
    echo "started : $(date -u +%Y-%m-%dT%H:%M:%SZ)"
} | tee "$OUT/info.txt"

# 1. B1
echo "mib,arm,hits,misses,hit_rate,uploaded_mib" > "$OUT/b1.csv"
: > "$OUT/b1_raw.txt"
b1() {
    local mib=$1 arm=$2
    shift 2
    local log="$CAP/b1_${mib}_${arm}.log" line
    env "$@" "$BIN/llama-completion" -m "$MODEL" -ngl 99 -ncmoe 40 --moe-cache-mib "$mib" \
        -c 2048 -n 256 -f moe-bench/prompt.txt --temp 0 --seed 1 \
        -t 8 --no-warmup -no-cnv -v < /dev/null > "$CAP/b1_${mib}_${arm}.out" 2> "$log"
    line=$(grep -E "ubatch <= 8" "$log" | tail -1)
    echo "mcmoe=$mib arm=$arm $line" | tee -a "$OUT/b1_raw.txt"
    echo "$line" | sed -E "s/.*hits = ([0-9]+), misses = ([0-9]+).*hit rate = ([0-9.]+)%, uploaded = ([0-9.]+) MiB.*/$mib,$arm,\1,\2,\3,\4/" >> "$OUT/b1.csv"
}
for mib in 2048 1024 645 586 528 384 256; do
    b1 "$mib" default LLAMA_MOE_CACHE_NONE=1
    b1 "$mib" lru LLAMA_MOE_CACHE_SAMPLE=0
done

# 2. the selection trace of the 2048 MiB run on both builds
trace() {
    local tag=$1 bindir=$2
    LLAMA_MOE_CACHE_TRACE="$CAP/trace_2048_$tag.csv" "$bindir/llama-completion" -m "$MODEL" -ngl 99 -ncmoe 40 --moe-cache-mib 2048 \
        -c 2048 -n 256 -f moe-bench/prompt.txt --temp 0 --seed 1 \
        -t 8 --no-warmup -no-cnv -v < /dev/null > "$CAP/trace_2048_$tag.out" 2> "$CAP/trace_2048_$tag.log"
}
trace merged "$BIN"
trace premerge "$PRE_BIN"
/c/Python313/python - "$CAP/trace_2048_premerge.csv" "$CAP/trace_2048_merged.csv" <<'PY' | tee "$OUT/trace_across_merge.txt"
import sys
def rows(p):
    with open(p) as f:
        next(f)
        return [l.rstrip('\n').split(',') for l in f]
a, b = rows(sys.argv[1]), rows(sys.argv[2])
print('lookups: premerge %d, merged %d' % (len(a), len(b)))
ids = sum(1 for x, y in zip(a, b) if (x[1], x[2], x[5]) != (y[1], y[2], y[5]))
cnt = sum(1 for x, y in zip(a, b) if (x[3], x[4]) != (y[3], y[4]))
first = next((i for i, (x, y) in enumerate(zip(a, b)) if x[1:] != y[1:]), None)
print('lookups with other layer/ids: %d; with other hit/miss counts: %d' % (ids, cnt))
print('first difference: %s' % ('none' if first is None else 'lookup %d: %s | %s' % (first, a[first], b[first])))
PY

# 3. B3, then across the merge
PIN_PROFILE="$PROFILE" NGEN=256 OUT="$CAP/correctness256" \
    ./moe-bench/check-correctness.sh "$MODEL" > "$OUT/b3_correctness_gpu256.txt" 2>&1
echo "exit $?" >> "$OUT/b3_correctness_gpu256.txt"
{
    echo "== merged B3 outputs against the pre-merge ones ($PRE_B3) =="
    for f in "$PRE_B3"/*.txt; do
        name=$(basename "$f")
        if [ ! -f "$CAP/correctness256/$name" ]; then
            echo "  MISSING $name"
        elif cmp -s "$f" "$CAP/correctness256/$name"; then
            echo "  SAME    $name ($(wc -c < "$f") bytes)"
        else
            echo "  DIFFER  $name at $(cmp "$f" "$CAP/correctness256/$name" | sed -E 's/.*byte ([0-9]+).*/byte \1/')"
        fi
    done
} | tee "$OUT/b3_across_merge.txt"

# 4. op and model tests
"$BIN/test-backend-ops" test -o MUL_MAT_ID -b CUDA0 > "$CAP/test_backend_ops_mmid.txt" 2>&1
echo "exit $?" >> "$CAP/test_backend_ops_mmid.txt"
grep -E "tests passed|FAIL|Backend CUDA0|exit" "$CAP/test_backend_ops_mmid.txt" | tail -8 | tee "$OUT/test_backend_ops_mmid.txt"
"$BIN/test-moe-cache-ops" > "$CAP/test_moe_cache_ops.txt" 2>&1
echo "exit $?" >> "$CAP/test_moe_cache_ops.txt"
tail -8 "$CAP/test_moe_cache_ops.txt" | tee "$OUT/test_moe_cache_ops.txt"
for reg in 0 1; do
    GGML_CUDA_REGISTER_HOST=$reg "$BIN/test-llama-archs" -a qwen35moe > "$CAP/test_llama_archs_reg$reg.txt" 2>&1
    echo "exit $?" >> "$CAP/test_llama_archs_reg$reg.txt"
    { echo "== GGML_CUDA_REGISTER_HOST=$reg"; grep -iE "moe cache|fail|pass|exit" "$CAP/test_llama_archs_reg$reg.txt" | tail -20; } | tee -a "$OUT/test_llama_archs.txt"
done
# qwen35moe has no host-expert cases in this test; deepseek2 runs them (MoE cache, no eviction, non-host)
# (added after the first run: its results were appended to test_llama_archs.txt by hand, with the same commands)
for reg in 0 1; do
    GGML_CUDA_REGISTER_HOST=$reg "$BIN/test-llama-archs" -a deepseek2 > "$CAP/test_llama_archs_deepseek2_reg$reg.txt" 2>&1
    { echo "== -a deepseek2, GGML_CUDA_REGISTER_HOST=$reg (the archs with host experts and the MoE cache cases)"
      grep -E "deepseek2|Summary" "$CAP/test_llama_archs_deepseek2_reg$reg.txt" | sed 's/\x1b\[[0-9;]*m//g'; } | tee -a "$OUT/test_llama_archs.txt"
done

echo "finished: $(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee -a "$OUT/info.txt"
