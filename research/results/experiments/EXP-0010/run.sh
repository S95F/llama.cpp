#!/usr/bin/env bash
# EXP-0010: B8, the agent session replayed on the configuration of Codey's server. One binary, three launches:
# rep1 and rep2 at the default verbosity (the timing), then lv4 with -lv 4 and LLAMA_MOE_CACHE_LOG, whose log shows the
# context checkpoints, the prompt cache and the MoE cache's own lines.
# Added after those three, not planned before them: lv4b, the session again with the cache's totals every 1000
# slot-map copies (at least one line per request), and words, Codey's speed-check prompt against source code.
# The binary is Codey's deploy unless SERVER is set. Codey's own server must be stopped.
# Each arm logs the GPU every 5 s (gpu_<arm>.csv), and the GPU engines of the process WATCH (gpu_other_<arm>.csv beside the server logs),
# so that a run beside another GPU user can be told from a clean one.
#
#   ./research/results/experiments/EXP-0010/run.sh [arm ...]

set -uo pipefail
cd "$(dirname "$0")/../../../.."
. moe-bench/env.sh
export PATH="/c/Users/steve/cuda126/bin:$PATH"
# Codey's server inherits this one variable from the user environment and sets nothing else
export GGML_CUDA_REGISTER_HOST=1
unset LLAMA_MOE_CACHE_DIRECT_IO

SERVER=${SERVER:-C:/code/llama.cpp-moe-bin/llama-server.exe}
MODEL=${MODEL:-C:/code/Codey/models/qwen3.6-35b/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf}
DIR=research/results/experiments/EXP-0010
CAP=C:/nsys/exp0010
PY=/c/Python313/python
PORT=18436
WATCH=${WATCH:-alpaca.exe}
# the arguments of Codey's llmServers entry on 2026-12-15, on another port
ARGS=(-m "$MODEL" --n-cpu-moe 44 --moe-cache-mib 3072 -ngl 99 -fa on -c 49152 -ctk q4_0 -ctv q4_0 -np 1
      --cache-reuse 256 --jinja --reasoning off -ub 2048 --port $PORT --host 127.0.0.1)

mkdir -p "$CAP"
if tasklist //NH | grep -qiE "llama-(server|completion|bench)"; then
    echo "another llama process is running, stopping" >&2
    exit 1
fi

gpu() {
    nvidia-smi --query-gpu=utilization.gpu,power.draw,memory.used --format=csv,noheader
}

$PY -I moe-bench/agent_session.py --out "$CAP/session.jsonl" | tee "$DIR/session_info.txt"

run() {
    local arm=$1
    shift
    if [ -e "$DIR/$arm.jsonl" ]; then
        echo "$DIR/$arm.jsonl exists, skipping $arm" >&2
        return
    fi
    echo "== $arm $(date -u +%Y-%m-%dT%H:%M:%SZ) server $(stat -c %y "$SERVER") gpu idle: $(gpu)" | tee -a "$DIR/run_info.txt"
    nvidia-smi --query-gpu=timestamp,utilization.gpu,power.draw,memory.used --format=csv -l 5 > "$DIR/gpu_$arm.csv" &
    local samplers=$!
    local other
    other=$(tasklist //NH //FI "IMAGENAME eq $WATCH" | awk '$2 ~ /^[0-9]+$/ { print $2; exit }')
    if [ -n "$other" ]; then
        typeperf "\\GPU Engine(pid_${other}_*)\\Utilization Percentage" -si 5 -f CSV -y -o "$(cygpath -w "$CAP/gpu_other_$arm.csv")" > /dev/null &
        samplers="$samplers $!"
    fi
    $PY -I moe-bench/agent_replay.py --requests "${REQ:-$CAP/session.jsonl}" --out "$DIR/$arm.jsonl" \
        --server "$SERVER" --log "$CAP/server_$arm.txt" -- "${ARGS[@]}" "$@" | tee "$DIR/$arm.txt"
    local rc=${PIPESTATUS[0]}
    kill $samplers 2> /dev/null
    echo "   $arm done $(date -u +%Y-%m-%dT%H:%M:%SZ) exit $rc gpu idle: $(gpu)" | tee -a "$DIR/run_info.txt"
    return $rc
}

for arm in "${@:-rep1 rep2 lv4}"; do
    for a in $arm; do
        case $a in
            rep*)
                run "$a" || exit 1
                cp "$CAP/server_$a.txt" "$DIR/server_$a.txt"
                ;;
            lv4)
                LLAMA_MOE_CACHE_LOG=4000 run lv4 -lv 4 || exit 1
                grep -aE "checkpoint|llama_moe_cache|prompt cache|cache state|forcing full|print_timing: .*(prompt eval|       eval) time|selected slot" \
                    "$CAP/server_lv4.txt" | cut -c1-400 > "$DIR/server_lv4_extract.txt"
                ;;
            lv4b)
                LLAMA_MOE_CACHE_LOG=1000 run lv4b -lv 4 || exit 1
                grep -aE "llama_moe_cache|print_timing: .*(prompt processing|prompt eval|       eval) time|print_timing: .*prompt processing" \
                    "$CAP/server_lv4b.txt" | cut -c1-400 > "$DIR/server_lv4b_extract.txt"
                ;;
            words)
                $PY -I "$DIR/words_session.py" --out "$CAP/words.jsonl" | tee "$DIR/words_info.txt"
                REQ="$CAP/words.jsonl" LLAMA_MOE_CACHE_LOG=1000 run words -lv 4 || exit 1
                grep -aE "llama_moe_cache|print_timing: .*(prompt eval|       eval) time|print_timing: .*prompt processing" \
                    "$CAP/server_words.txt" | cut -c1-400 > "$DIR/server_words_extract.txt"
                ;;
            *)
                echo "unknown arm $a" >&2
                exit 1
                ;;
        esac
    done
done
