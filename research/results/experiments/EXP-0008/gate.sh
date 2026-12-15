#!/usr/bin/env bash
# EXP-0008 gate on the final build: B1 (the shipping and plain LRU arms must reproduce rebase-0da2b846c/b1.csv
# exactly), the ClassLRU arm at seven sizes with a selection trace each, replayed call by call through
# moe-cache-tune.py's ClassLRU; B3 with the new rows; op and model tests.
#
#   ./research/results/experiments/EXP-0008/gate.sh [model.gguf]

set -uo pipefail
cd "$(dirname "$0")/../../../.."
. moe-bench/env.sh
export PATH="/c/Users/steve/cuda126/bin:$PATH"
# B1 as the merge check ran it: pinning as the user environment sets it
export GGML_CUDA_REGISTER_HOST=1

MODEL=${1:-C:/code/Codey/models/qwen3.6-35b/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf}
OUT=research/results/experiments/EXP-0008
CAP=C:/nsys/exp0008/gate
BIN=./build/bin
REF=research/results/baseline/rebase-0da2b846c/b1.csv
PROFILE=C:/nsys/exp0005/profile_bcd.csv
PY=/c/Python313/python
mkdir -p "$CAP"

if tasklist //NH | grep -qiE "llama-(completion|bench)"; then
    echo "another llama process is running, stopping" >&2
    exit 1
fi
echo "gate started $(date -u +%Y-%m-%dT%H:%M:%SZ), build $(stat -c %y $BIN/llama.dll)" | tee "$OUT/gate_info.txt"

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
    b1 "$mib" classlru LLAMA_MOE_CACHE_POLICY=classlru LLAMA_MOE_CACHE_TRACE="$CAP/trace_${mib}_classlru.csv"
done
{
    echo "== default and lru rows against $REF"
    if diff <(grep -v classlru "$OUT/b1.csv" | tr -d '\r') <(tr -d '\r' < "$REF"); then echo "  IDENTICAL (14 rows)"; else echo "  DIFFER"; fi
    echo "== classlru, each trace replayed through scripts/moe-cache-tune.py ClassLRU"
    for mib in 2048 1024 645 586 528 384 256; do
        echo "-- $mib MiB"
        "$PY" "$OUT/replay_classlru.py" scripts/moe-cache-tune.py moe-bench/layout-qwen35moe-35b-a3b-ud-q4kxl.json \
            "$CAP/trace_${mib}_classlru.csv" "$mib" | sed 's/^/   /'
    done
    echo "== every B1 stdout against the 2048 MiB default"
    for f in "$CAP"/b1_*.out; do cmp -s "$f" "$CAP/b1_2048_default.out" && echo "  SAME   $(basename "$f")" || echo "  DIFFER $(basename "$f")"; done
} | tee "$OUT/b1_check.txt"

PIN_PROFILE="$PROFILE" NGEN=256 OUT="$CAP/correctness256" \
    ./moe-bench/check-correctness.sh "$MODEL" > "$OUT/b3_correctness_gpu256.txt" 2>&1
echo "exit $?" >> "$OUT/b3_correctness_gpu256.txt"
grep -E "OK|FAIL|DIFF|exit" "$OUT/b3_correctness_gpu256.txt" | tail -24

"$BIN/test-backend-ops" test -o MUL_MAT_ID -b CUDA0 > "$CAP/test_backend_ops_mmid.txt" 2>&1
echo "exit $?" >> "$CAP/test_backend_ops_mmid.txt"
grep -E "tests passed|FAIL|Backend CUDA0|exit" "$CAP/test_backend_ops_mmid.txt" | tail -8 | tee "$OUT/test_backend_ops_mmid.txt"
"$BIN/test-moe-cache-ops" > "$CAP/test_moe_cache_ops.txt" 2>&1
echo "exit $?" >> "$CAP/test_moe_cache_ops.txt"
tail -8 "$CAP/test_moe_cache_ops.txt" | tee "$OUT/test_moe_cache_ops.txt"
: > "$OUT/test_llama_archs.txt"
for a in qwen35moe deepseek2; do
    for reg in 0 1; do
        GGML_CUDA_REGISTER_HOST=$reg "$BIN/test-llama-archs" -a $a > "$CAP/test_llama_archs_${a}_reg$reg.txt" 2>&1
        echo "exit $?" >> "$CAP/test_llama_archs_${a}_reg$reg.txt"
        { echo "== -a $a, GGML_CUDA_REGISTER_HOST=$reg"
          grep -E "$a|Summary|exit" "$CAP/test_llama_archs_${a}_reg$reg.txt" | sed 's/\x1b\[[0-9;]*m//g'; } | tee -a "$OUT/test_llama_archs.txt"
    done
done
echo "gate finished $(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee -a "$OUT/gate_info.txt"
