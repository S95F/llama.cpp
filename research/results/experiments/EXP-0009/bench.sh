#!/usr/bin/env bash
# EXP-0009 decode: the hybrid default (A) against the SLRU in every group (B, LLAMA_MOE_CACHE_POLICY=slru), one binary,
# the user's setup (GGML_CUDA_REGISTER_HOST=1). Part 1 is B2 at 2048 MiB (-p 0 -n 64 -r 4), ABBA then BAAB. Part 2 generates
# 1024 tokens with llama-completion at 2048 and 1024 MiB, ABBA then BAAB each, and reads the eval time per token and the
# cache telemetry. Each part starts with one run that is not counted (the first process of a sequence is an outlier in every
# B2 since 2ca33f0d7).
#
#   ./research/results/experiments/EXP-0009/bench.sh [model.gguf]

set -uo pipefail
cd "$(dirname "$0")/../../../.."
. moe-bench/env.sh
export PATH="/c/Users/steve/cuda126/bin:$PATH"
export GGML_CUDA_REGISTER_HOST=1

MODEL=${1:-C:/code/Codey/models/qwen3.6-35b/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf}
DIR=research/results/experiments/EXP-0009
CAP=C:/nsys/exp0009/bench
OUT=$DIR/bench.md
JL=$DIR/bench.jsonl
LONG=$DIR/long.csv
BIN=${BIN:-./build/bin}
mkdir -p "$CAP"

avail() {
    powershell -NoProfile -Command '[math]::Round((Get-Counter "\Memory\Available MBytes").CounterSamples[0].CookedValue)'
}
gpu() {
    nvidia-smi --query-gpu=utilization.gpu,power.draw,memory.used --format=csv,noheader
}
arm_env() {
    case $1 in
        hybrid) echo LLAMA_MOE_CACHE_NONE=1 ;;
        slru)   echo LLAMA_MOE_CACHE_POLICY=slru ;;
        *) echo "unknown arm $1" >&2; return 1 ;;
    esac
}

if tasklist //NH | grep -qiE "llama-(completion|bench)"; then
    echo "another llama process is running, stopping" >&2
    exit 1
fi

: > "$OUT"
: > "$JL"
echo "seq,mib,arm,eval_ms_per_token,eval_tokens,hits,misses,hit_rate,uploaded_mib,avail_mib" > "$LONG"
echo "started $(date -u +%Y-%m-%dT%H:%M:%SZ), build $(stat -c %y $BIN/llama.dll), GGML_CUDA_REGISTER_HOST=$GGML_CUDA_REGISTER_HOST" | tee -a "$OUT"

n=0
bench() {
    local arm=$1 err e
    e=$(arm_env "$arm") || exit 1
    n=$((n + 1))
    err=$(mktemp)
    echo "== $n $arm ($e) avail $(avail) MiB, gpu idle: $(gpu)" | tee -a "$OUT"
    env $e "$BIN/llama-bench" -m "$MODEL" -ngl 99 -ncmoe 40 -mcmoe 2048 -p 0 -n 64 -r 4 -t 8 \
        -o md -oe jsonl 2> "$err" | tee -a "$OUT"
    grep '^{' "$err" | sed "s/^{/{\"arm\": \"$arm\", \"seq\": $n, /" >> "$JL"
    rm -f "$err"
}
bench hybrid
sed -i "s/\"seq\": 1, /\"seq\": 1, \"warmup\": true, /" "$JL"
for arm in hybrid slru slru hybrid slru hybrid hybrid slru; do
    bench "$arm"
done
echo "part 1 finished $(date -u +%Y-%m-%dT%H:%M:%SZ), gpu idle: $(gpu)" | tee -a "$OUT"

long() {
    local mib=$1 arm=$2 e log line ms tok a
    e=$(arm_env "$arm") || exit 1
    n=$((n + 1))
    log="$CAP/long_${n}_${mib}_${arm}.log"
    a=$(avail)
    env $e "$BIN/llama-completion" -m "$MODEL" -ngl 99 -ncmoe 40 --moe-cache-mib "$mib" \
        -c 2048 -n 1024 -f moe-bench/prompt.txt --temp 0 --seed 1 \
        -t 8 --no-warmup -no-cnv -v < /dev/null > "$CAP/long_${n}_${mib}_${arm}.out" 2> "$log"
    line=$(grep -E "eval time" "$log" | grep -v "prompt eval" | tail -1)
    ms=$(echo "$line" | sed -E 's/.*\(\s*([0-9.]+) ms per token.*/\1/')
    tok=$(echo "$line" | sed -E 's/.*\/\s*([0-9]+) runs.*/\1/')
    stats=$(grep -E "ubatch <= 8" "$log" | tail -1 | sed -E 's/.*hits = ([0-9]+), misses = ([0-9]+).*hit rate = ([0-9.]+)%, uploaded = ([0-9.]+) MiB.*/\1,\2,\3,\4/')
    echo "$n,$mib,$arm,$ms,$tok,$stats,$a" | tee -a "$LONG"
}
for mib in 2048 1024; do
    long "$mib" hybrid
    sed -i -E "s/^($n,$mib,hybrid,)/w\1/" "$LONG"
    for arm in hybrid slru slru hybrid slru hybrid hybrid slru; do
        long "$mib" "$arm"
    done
done
echo "finished $(date -u +%Y-%m-%dT%H:%M:%SZ), gpu idle: $(gpu)" | tee -a "$OUT"
/c/Python313/python "$DIR/summarize.py" | tee "$DIR/bench_summary.txt"
