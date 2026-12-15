#!/usr/bin/env bash
# EXP-0009 gate: B1 with the hybrid default, on the B1 prompt and prompts b, c, d, at the seven B1 sizes and at 610 MiB
# (the 36-layer group above one token's experts, the 3-layer group below); the SLRU and LRU arms must reproduce the
# cddaa915a references; every hybrid trace is checked group by group (decompose.py); B3 and the op and model tests.
#
#   ./research/results/experiments/EXP-0009/gate.sh [model.gguf]

set -uo pipefail
cd "$(dirname "$0")/../../../.."
. moe-bench/env.sh
export PATH="/c/Users/steve/cuda126/bin:$PATH"
# B1 as the merge checks ran it: pinning as the user environment sets it
export GGML_CUDA_REGISTER_HOST=1

MODEL=${1:-C:/code/Codey/models/qwen3.6-35b/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf}
OUT=research/results/experiments/EXP-0009
CAP=C:/nsys/exp0009/gate
P4=C:/nsys/exp0008/policy4
G8=C:/nsys/exp0008/gate
BIN=./build/bin
LAYOUT=moe-bench/layout-qwen35moe-35b-a3b-ud-q4kxl.json
PROFILE=C:/nsys/exp0005/profile_bcd.csv
PY=/c/Python313/python
SIZES="2048 1024 645 610 586 528 384 256"
mkdir -p "$CAP"

if tasklist //NH | grep -qiE "llama-(completion|bench)"; then
    echo "another llama process is running, stopping" >&2
    exit 1
fi
echo "gate started $(date -u +%Y-%m-%dT%H:%M:%SZ), build $(stat -c %y $BIN/llama.dll)" | tee "$OUT/gate_info.txt"

echo "trace,mib,arm,hits,misses,hit_rate,uploaded_mib" > "$OUT/b1.csv"
: > "$OUT/b1_raw.txt"
# b1 <prompt tag> <mib> <arm> <env assignments...>
b1() {
    local p=$1 mib=$2 arm=$3 line
    shift 3
    local tag=${p}_${mib}_${arm} f=moe-bench/prompt.txt
    [ "$p" != prompt ] && f=moe-bench/$p.txt
    env "$@" LLAMA_MOE_CACHE_TRACE="$CAP/trace_$tag.csv" "$BIN/llama-completion" -m "$MODEL" -ngl 99 -ncmoe 40 --moe-cache-mib "$mib" \
        -c 2048 -n 256 -f "$f" --temp 0 --seed 1 \
        -t 8 --no-warmup -no-cnv -v < /dev/null > "$CAP/out_$tag.txt" 2> "$CAP/log_$tag.txt"
    line=$(grep -E "ubatch <= 8" "$CAP/log_$tag.txt" | tail -1)
    echo "$p mcmoe=$mib arm=$arm $line" | tee -a "$OUT/b1_raw.txt"
    echo "$line" | sed -E "s/.*hits = ([0-9]+), misses = ([0-9]+).*hit rate = ([0-9.]+)%, uploaded = ([0-9.]+) MiB.*/$p,$mib,$arm,\1,\2,\3,\4/" >> "$OUT/b1.csv"
}
for mib in $SIZES; do
    b1 prompt "$mib" hybrid LLAMA_MOE_CACHE_NONE=1
    b1 prompt "$mib" slru LLAMA_MOE_CACHE_POLICY=slru
    [ "$mib" != 610 ] && b1 prompt "$mib" lru LLAMA_MOE_CACHE_POLICY=slru LLAMA_MOE_CACHE_SAMPLE=0
    [ "$mib" = 610 ] && b1 prompt "$mib" classlru LLAMA_MOE_CACHE_POLICY=classlru
done
for p in prompt_b prompt_c prompt_d; do
    for mib in $SIZES; do
        b1 "$p" "$mib" hybrid LLAMA_MOE_CACHE_NONE=1
        [ "$mib" = 610 ] && b1 "$p" "$mib" slru LLAMA_MOE_CACHE_POLICY=slru
    done
done
echo "b1 finished $(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee -a "$OUT/gate_info.txt"

{
    echo "== the slru and lru arms against the cddaa915a references (research/results/baseline/rebase-10c477876/b1.csv)"
    "$PY" - "$OUT/b1.csv" research/results/baseline/rebase-10c477876/b1.csv <<'EOF'
import csv, sys
new = {(r["mib"], r["arm"]): r for r in csv.DictReader(open(sys.argv[1])) if r["trace"] == "prompt"}
n = bad = 0
for r in csv.DictReader(open(sys.argv[2])):
    arm = {"default": "slru", "lru": "lru"}.get(r["arm"])
    if arm is None:
        continue
    x = new[(r["mib"], arm)]
    ok = all(x[k] == r[k] for k in ("hits", "misses", "hit_rate", "uploaded_mib"))
    n += 1; bad += not ok
    print("  %-5s %4s MiB %s" % (arm, r["mib"], "same" if ok else "DIFFER %s vs %s" % (x, r)))
print("  %d of %d rows identical" % (n - bad, n))
EOF
    for p in prompt prompt_b prompt_c prompt_d; do
        for mib in $SIZES; do
            echo "-- $p $mib MiB"
            ref=()
            if [ "$p" = prompt ]; then
                ref+=(--slru "$CAP/trace_prompt_${mib}_slru.csv")
                [ -f "$G8/trace_${mib}_classlru.csv" ] && ref+=(--classlru "$G8/trace_${mib}_classlru.csv")
                [ "$mib" = 610 ] && ref+=(--classlru "$CAP/trace_prompt_610_classlru.csv")
            else
                s=$P4/trace_${p#prompt_}_${mib}.csv
                [ "$mib" = 610 ] && s=$CAP/trace_${p}_610_slru.csv
                ref+=(--slru "$s")
            fi
            "$PY" "$OUT/decompose.py" scripts/moe-cache-tune.py "$LAYOUT" "$mib" "$CAP/trace_${p}_${mib}_hybrid.csv" "${ref[@]}" | sed 's/^/   /'
        done
    done
    echo "== every stdout against the hybrid run of the same prompt and size (must be the same) and of 2048 MiB"
    for f in "$CAP"/out_*.txt; do
        b=$(basename "$f" .txt)
        p=$(echo "$b" | sed -E 's/^out_(prompt(_[bcd])?)_([0-9]+)_.*/\1/'); m=$(echo "$b" | sed -E 's/^out_(prompt(_[bcd])?)_([0-9]+)_.*/\3/')
        cmp -s "$f" "$CAP/out_${p}_${m}_hybrid.txt" && same=same || same=DIFFER
        cmp -s "$f" "$CAP/out_${p}_2048_hybrid.txt" && s2048=same || s2048=differs
        echo "  $b: $same as ${m} MiB hybrid, $s2048 from 2048 MiB hybrid"
    done
} | tee "$OUT/b1_check.txt"

PIN_PROFILE="$PROFILE" NGEN=256 OUT="$CAP/correctness256" \
    ./moe-bench/check-correctness.sh "$MODEL" > "$OUT/b3_correctness_gpu256.txt" 2>&1
echo "exit $?" >> "$OUT/b3_correctness_gpu256.txt"
grep -E "OK|FAIL|DIFF|exit" "$OUT/b3_correctness_gpu256.txt" | tail -24

"$BIN/test-backend-ops" test -o MUL_MAT_ID -b CUDA0 > "$CAP/test_backend_ops_mmid.txt" 2>&1
echo "exit $?" >> "$CAP/test_backend_ops_mmid.txt"
grep -E "tests passed|FAIL|Backend CUDA0|exit" "$CAP/test_backend_ops_mmid.txt" | sed 's/\x1b\[[0-9;]*m//g' | tail -8 | tee "$OUT/test_backend_ops_mmid.txt"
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
