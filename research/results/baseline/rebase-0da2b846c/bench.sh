#!/usr/bin/env bash
# Across the merge of upstream 0da2b846c: the startup lines and buffer sizes of the 2048 MiB
# run, then decode with B2's own protocol (-p 0 -n 64 -r 4) at 2048 MiB, merged (A) against
# pre-merge 0f2b8b12a (B), ABBA then BAAB. Same form as rebase-08cd108a1/bench.sh.
#
#   ./research/results/baseline/rebase-0da2b846c/bench.sh [model.gguf]
#
# Run after check.sh, whose 2048 MiB trace runs on both builds give the startup lines.
# Pinning is set explicitly as before (both arms pin the default cap in address order),
# and direct I/O is off in both (the pre-merge build has none; opt-in on this branch).

set -uo pipefail

export PATH="/c/Users/steve/cuda126/bin:$PATH"
export GGML_CUDA_REGISTER_HOST=1
export LLAMA_MOE_CACHE_DIRECT_IO=0
unset LLAMA_MOE_PREFETCH LLAMA_MOE_PIN_MIB LLAMA_MOE_PIN_PROFILE LLAMA_MOE_PIN_ONLINE LLAMA_MOE_CACHE_IN_GRAPH \
      LLAMA_MOE_CACHE_SAMPLE LLAMA_MOE_CACHE_DIST LLAMA_MOE_CACHE_SLRU_RAMP LLAMA_MOE_CACHE_TRACE LLAMA_MOE_CACHE_TRACE_BIN \
      LLAMA_MOE_COPY_LOG LLAMA_MOE_CACHE_LOG

MODEL=${1:-C:/code/Codey/models/qwen3.6-35b/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf}
DIR=research/results/baseline/rebase-0da2b846c
CAP=C:/nsys/rebase_0da2b846c
OUT=$DIR/bench.md
JL=$DIR/bench.jsonl
A=./build/bin
B=C:/nsys/premerge_331eee23a/build/bin

avail() {
    powershell -NoProfile -Command '[math]::Round((Get-Counter "\Memory\Available MBytes").CounterSamples[0].CookedValue)'
}

gpu() {
    nvidia-smi --query-gpu=utilization.gpu,power.draw,memory.used --format=csv,noheader
}

game() {
    tasklist //FI "IMAGENAME eq VIractal.exe" //NH | grep -i viractal || echo "no VIractal.exe"
}

if tasklist //NH | grep -qiE "llama-(completion|bench)"; then
    echo "another llama process is running, stopping" >&2
    exit 1
fi

pat='buffer size|MoE cache size|ubatch <= 8|large batches|graph splits|registered|direct I/O|within the graph|MoE cache state'
{
    echo "== pre-merge $(git -C C:/nsys/premerge_331eee23a/src rev-parse --short HEAD) =="
    grep -E "$pat" "$CAP/trace_2048_premerge.log"
    echo "== merged =="
    grep -E "$pat" "$CAP/trace_2048_merged.log"
    echo "== stdout =="
    cmp -s "$CAP/trace_2048_premerge.out" "$CAP/trace_2048_merged.out" && echo "  identical" || echo "  DIFFER"
} > "$DIR/buffers_across_merge.txt"

: > "$OUT"
: > "$JL"
echo "started $(date -u +%Y-%m-%dT%H:%M:%SZ), GGML_CUDA_REGISTER_HOST=$GGML_CUDA_REGISTER_HOST LLAMA_MOE_CACHE_DIRECT_IO=$LLAMA_MOE_CACHE_DIRECT_IO" | tee -a "$OUT"
n=0
bench() {
    local tag=$1 bindir=$2 err
    n=$((n + 1))
    err=$(mktemp)
    echo "== $n $tag ($bindir) avail $(avail) MiB, gpu idle: $(gpu), $(game)" | tee -a "$OUT"
    "$bindir/llama-bench" -m "$MODEL" -ngl 99 -ncmoe 40 -mcmoe 2048 -p 0 -n 64 -r 4 -t 8 \
        -o md -oe jsonl 2> "$err" | tee -a "$OUT"
    grep '^{' "$err" | sed "s/^{/{\"arm\": \"$tag\", \"seq\": $n, /" >> "$JL"
    rm -f "$err"
}
for tag in A B B A B A A B; do
    if [ "$tag" = A ]; then bench merged "$A"; else bench premerge "$B"; fi
done
echo "finished $(date -u +%Y-%m-%dT%H:%M:%SZ), gpu idle: $(gpu)" | tee -a "$OUT"
