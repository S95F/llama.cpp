#!/usr/bin/env bash
# EXP-0008: slot maps in pinned vs pageable memory, one binary (LLAMA_MOE_CACHE_PINNED_MAPS), the EXP-0007 addr arm
# (GGML_CUDA_REGISTER_HOST=1, no prefetch), 1024 tokens under Nsight, mirrored order, no balloon
# LLAMA_MOE_CACHE_PINNED_MAPS existed only in the build these runs used; the pinned maps were removed after them
set -u
cd "$(dirname "$0")/../../../.."
. moe-bench/env.sh
export PATH="/c/Users/steve/cuda126/bin:$PATH"
NSYS="/c/Program Files/NVIDIA Corporation/Nsight Systems 2025.6.3/target-windows-x64/nsys.exe"
MODEL=${MODEL:-C:/code/Codey/models/qwen3.6-35b/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf}
BIN=${BIN:-./build/bin/llama-completion}
PY=/c/Python313/python
E5=research/results/experiments/EXP-0005
OUT=research/results/experiments/EXP-0008
CAP=${CAP:-C:/nsys/exp0008}
RUNS=${*:-"paged_r1 pinned_r1 pinned_r2 paged_r2"}
mkdir -p "$CAP"

arm_env() {
    case ${1%_r*} in
        paged)  echo "GGML_CUDA_REGISTER_HOST=1 LLAMA_MOE_CACHE_PINNED_MAPS=0" ;;
        pinned) echo "GGML_CUDA_REGISTER_HOST=1" ;;
        *) echo "bad arm $1" >&2; exit 1 ;;
    esac
}

{
    echo "started $(date -u +%Y-%m-%dT%H:%M:%SZ), tree $(git rev-parse --short HEAD) + working tree"
    echo "build   $(stat -c %y build/bin/llama.dll)"
    echo "nsys    $("$NSYS" --version)"
} | tee "$OUT/info.txt"

for tag in $RUNS; do
    env_=$(arm_env "$tag") || exit 1
    if tasklist //NH | grep -qiE "llama-(completion|bench)"; then
        echo "stopped before $tag: another llama binary is running" | tee -a "$OUT/info.txt"
        exit 1
    fi
    "$PY" "$E5/evict.py" > "$OUT/pre_$tag.txt"
    echo "== $tag: $env_, avail $(tail -1 "$OUT/pre_$tag.txt"), gpu $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader)" | tee -a "$OUT/info.txt"
    # shellcheck disable=SC2046
    env $env_ "$NSYS" profile --trace=cuda-sw,nvtx --sample=none --cpuctxsw=none \
        --cuda-memory-usage=false --cuda-graph-trace=graph:host-only --gpu-metrics-devices=none \
        --force-overwrite=true --export=sqlite --output="$CAP/$tag" \
        "$BIN" -m "$MODEL" -ngl 99 -ncmoe 40 --moe-cache-mib 2048 -c 2048 -n 1024 --temp 0 --seed 1 -t 8 \
        --no-warmup -no-cnv -lv 4 -f moe-bench/prompt.txt < /dev/null > "$CAP/nsys_$tag.txt" 2> "$CAP/log_$tag.txt" \
        || echo "run failed: $tag" | tee -a "$OUT/info.txt"
    grep -E 'slot maps in|ubatch <= 8|large batches|registered' "$CAP/log_$tag.txt" | sed 's/^/    /' | tee -a "$OUT/info.txt"
    sha256sum "$CAP/nsys_$tag.txt" | cut -c1-16 | sed 's/^/    stdout sha256 /' | tee -a "$OUT/info.txt"
done
echo "finished $(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee -a "$OUT/info.txt"
