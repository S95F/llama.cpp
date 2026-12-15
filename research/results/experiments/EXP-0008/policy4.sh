#!/usr/bin/env bash
# EXP-0008: the shipping SLRU on hardware with prompts b, c and d at the seven B1 sizes, each with a selection trace,
# and upstream's ClassLRU replayed on the same trace (exact on hardware at all seven sizes of the prompt trace, gate.sh),
# for the four-trace screening rule (BENCHMARKS.md B6)
#
#   ./research/results/experiments/EXP-0008/policy4.sh [model.gguf]

set -uo pipefail
cd "$(dirname "$0")/../../../.."
. moe-bench/env.sh
export PATH="/c/Users/steve/cuda126/bin:$PATH"
export GGML_CUDA_REGISTER_HOST=1

MODEL=${1:-C:/code/Codey/models/qwen3.6-35b/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf}
OUT=research/results/experiments/EXP-0008
CAP=C:/nsys/exp0008/policy4
BIN=./build/bin
PY=/c/Python313/python
mkdir -p "$CAP"

if tasklist //NH | grep -qiE "llama-(completion|bench)"; then
    echo "another llama process is running, stopping" >&2
    exit 1
fi
echo "policy4 started $(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee "$OUT/policy4_info.txt"
echo "trace,mib,policy,hits,misses,hit_rate" > "$OUT/policy4.csv"
for p in b c d; do
    for mib in 2048 1024 645 586 528 384 256; do
        tag=${p}_${mib}
        LLAMA_MOE_CACHE_TRACE="$CAP/trace_$tag.csv" "$BIN/llama-completion" -m "$MODEL" -ngl 99 -ncmoe 40 --moe-cache-mib "$mib" \
            -c 2048 -n 256 -f "moe-bench/prompt_$p.txt" --temp 0 --seed 1 \
            -t 8 --no-warmup -no-cnv -v < /dev/null > "$CAP/out_$tag.txt" 2> "$CAP/log_$tag.txt"
        line=$(grep -E "ubatch <= 8" "$CAP/log_$tag.txt" | tail -1)
        echo "prompt_$p $mib $line" | tee -a "$OUT/policy4_info.txt"
        echo "$line" | sed -E "s/.*hits = ([0-9]+), misses = ([0-9]+).*hit rate = ([0-9.]+)%.*/prompt_$p,$mib,slru,\1,\2,\3/" >> "$OUT/policy4.csv"
        "$PY" "$OUT/replay_classlru.py" scripts/moe-cache-tune.py moe-bench/layout-qwen35moe-35b-a3b-ud-q4kxl.json "$CAP/trace_$tag.csv" "$mib" \
            > "$CAP/replay_$tag.txt"
        sed -nE "s/.*replay hits ([0-9]+) misses ([0-9]+).*/prompt_$p,$mib,classlru,\1,\2/p" "$CAP/replay_$tag.txt" \
            | awk -F, '{printf "%s,%.2f\n", $0, 100*$4/($4+$5)}' >> "$OUT/policy4.csv"
    done
done
echo "policy4 finished $(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee -a "$OUT/policy4_info.txt"
