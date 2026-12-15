#!/usr/bin/env bash
# EXP-0008 B2: decode at 2048 MiB with B2's protocol (-p 0 -n 64 -r 4), slot maps pinned (A, the default) against
# pageable (B, LLAMA_MOE_CACHE_PINNED_MAPS=0), one binary, ABBA then BAAB, the user's setup (GGML_CUDA_REGISTER_HOST=1)
# LLAMA_MOE_CACHE_PINNED_MAPS existed only in the build these runs used; the pinned maps were removed after them
#
#   ./research/results/experiments/EXP-0008/bench.sh [model.gguf]

set -uo pipefail
cd "$(dirname "$0")/../../../.."
. moe-bench/env.sh
export PATH="/c/Users/steve/cuda126/bin:$PATH"
export GGML_CUDA_REGISTER_HOST=1

MODEL=${1:-C:/code/Codey/models/qwen3.6-35b/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf}
DIR=research/results/experiments/EXP-0008
OUT=$DIR/bench.md
JL=$DIR/bench.jsonl
BIN=${BIN:-./build/bin}

avail() {
    powershell -NoProfile -Command '[math]::Round((Get-Counter "\Memory\Available MBytes").CounterSamples[0].CookedValue)'
}
gpu() {
    nvidia-smi --query-gpu=utilization.gpu,power.draw,memory.used --format=csv,noheader
}

if tasklist //NH | grep -qiE "llama-(completion|bench)"; then
    echo "another llama process is running, stopping" >&2
    exit 1
fi

: > "$OUT"
: > "$JL"
echo "started $(date -u +%Y-%m-%dT%H:%M:%SZ), build $(stat -c %y $BIN/llama.dll), GGML_CUDA_REGISTER_HOST=$GGML_CUDA_REGISTER_HOST" | tee -a "$OUT"
n=0
bench() {
    local tag=$1 err
    shift
    n=$((n + 1))
    err=$(mktemp)
    echo "== $n $tag ($*) avail $(avail) MiB, gpu idle: $(gpu)" | tee -a "$OUT"
    env "$@" "$BIN/llama-bench" -m "$MODEL" -ngl 99 -ncmoe 40 -mcmoe 2048 -p 0 -n 64 -r 4 -t 8 \
        -o md -oe jsonl 2> "$err" | tee -a "$OUT"
    grep '^{' "$err" | sed "s/^{/{\"arm\": \"$tag\", \"seq\": $n, /" >> "$JL"
    rm -f "$err"
}
for tag in A B B A B A A B; do
    if [ "$tag" = A ]; then bench pinned LLAMA_MOE_CACHE_NONE=1; else bench paged LLAMA_MOE_CACHE_PINNED_MAPS=0; fi
done
echo "finished $(date -u +%Y-%m-%dT%H:%M:%SZ), gpu idle: $(gpu)" | tee -a "$OUT"
/c/Python313/python "$DIR/summarize.py" | tee "$DIR/bench_summary.txt"
