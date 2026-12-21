#!/usr/bin/env bash
# EXP-0011: R25, settings of Codey's server that need no new code, each as one launch of B8 (the agent session of
# moe-bench/agent_session.py on Codey's deploy binary and arguments). An arm changes one setting against ref.
# Every arm runs with -lv 4 and LLAMA_MOE_CACHE_LOG=1000 (EXP-0010's lv4b, which did not change the times), so each one
# carries the cache's counters, the checkpoints and the prompt cache in its log.
# Beside each arm: the GPU every 5 s (gpu_<arm>.csv), the GPU engines of the processes in WATCH and the system's
# memory counters every second (both beside the server logs, in CAP: typeperf writes the host name). From ub4096c on
# also the GPU memory of every process (gpumem_<arm>.csv in CAP), added after combo_ram.
# Codey's own server must be stopped.
#
#   ./research/results/experiments/EXP-0011/run.sh arm [arm ...]     (pf2b, online64b: the same setting again)
#   COMBO_ENV="NAME=value ..." COMBO_ARGS="--flag value ..." ./research/results/experiments/EXP-0011/run.sh combo

set -uo pipefail
cd "$(dirname "$0")/../../../.."
. moe-bench/env.sh
export PATH="/c/Users/steve/cuda126/bin:$PATH"
# Codey's server inherits this one variable from the user environment and sets nothing else
export GGML_CUDA_REGISTER_HOST=1
unset LLAMA_MOE_CACHE_DIRECT_IO
export LLAMA_MOE_CACHE_LOG=1000

SERVER=${SERVER:-C:/code/llama.cpp-moe-bin/llama-server.exe}
MODEL=${MODEL:-C:/code/Codey/models/qwen3.6-35b/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf}
DIR=research/results/experiments/EXP-0011
REF=research/results/experiments/EXP-0010
CAP=C:/nsys/exp0011
PY=/c/Python313/python
PORT=18436
WATCH=${WATCH:-alpaca.exe codey-gui.exe}
TRACE=$CAP/trace_b8.csv
# the arguments of Codey's llmServers entry on 2026-12-15, on another port
ARGS=(-m "$MODEL" --n-cpu-moe 44 --moe-cache-mib 3072 -ngl 99 -fa on -c 49152 -ctk q4_0 -ctv q4_0 -np 1
      --cache-reuse 256 --jinja --reasoning off -ub 2048 --port $PORT --host 127.0.0.1 -lv 4)

[ $# -gt 0 ] || { echo "usage: $0 arm [arm ...]" >&2; exit 1; }
mkdir -p "$CAP"

gpu() {
    nvidia-smi --query-gpu=utilization.gpu,power.draw,memory.used --format=csv,noheader
}

# the session must be the one EXP-0010 measured
$PY -I moe-bench/agent_session.py --out "$CAP/session.jsonl" > "$DIR/session_info.txt"
if ! cmp -s "$DIR/session_info.txt" "$REF/session_info.txt"; then
    echo "the session differs from EXP-0010's, stopping" >&2
    exit 1
fi

run() {
    local arm=$1
    shift
    if [ -e "$DIR/$arm.jsonl" ]; then
        echo "$DIR/$arm.jsonl exists, skipping $arm" >&2
        return
    fi
    if tasklist //NH | grep -qiE "llama-(server|completion|bench)"; then
        echo "another llama process is running, stopping before $arm" >&2
        return 1
    fi
    echo "== $arm $(date -u +%Y-%m-%dT%H:%M:%SZ) server $(stat -c %y "$SERVER") gpu idle: $(gpu) args: $*" | tee -a "$DIR/run_info.txt"
    nvidia-smi --query-gpu=timestamp,utilization.gpu,power.draw,memory.used --format=csv -l 5 > "$DIR/gpu_$arm.csv" &
    local samplers=$!
    typeperf "\\Memory\\Available MBytes" "\\Memory\\Pages Input/sec" "\\Memory\\Page Reads/sec" "\\Memory\\Pages Output/sec" \
        -si 1 -f CSV -y -o "$(cygpath -w "$CAP/mem_$arm.csv")" > /dev/null &
    samplers="$samplers $!"
    # GPU memory by process every 5 s: a server whose dedicated memory falls while its shared memory grows was moved out of the card
    powershell -NoProfile -Command "while (\$true) { \$t = Get-Date -Format s; (Get-Counter '\\GPU Process Memory(*)\\Dedicated Usage','\\GPU Process Memory(*)\\Shared Usage' -ErrorAction SilentlyContinue).CounterSamples | Where-Object { \$_.CookedValue -gt 50MB } | ForEach-Object { \"\$t,\$(\$_.InstanceName),\$(\$_.Path -replace '.*\\\\',''),\$([math]::Round(\$_.CookedValue/1MB))\" }; Start-Sleep 5 }" > "$CAP/gpumem_$arm.csv" 2> /dev/null &
    samplers="$samplers $!"
    local name other
    for name in $WATCH; do
        other=$(tasklist //NH //FI "IMAGENAME eq $name" | awk '$2 ~ /^[0-9]+$/ { print $2; exit }')
        if [ -n "$other" ]; then
            typeperf "\\GPU Engine(pid_${other}_*)\\Utilization Percentage" -si 5 -f CSV -y -o "$(cygpath -w "$CAP/gpu_${name%.exe}_$arm.csv")" > /dev/null &
            samplers="$samplers $!"
        fi
    done
    $PY -I moe-bench/agent_replay.py --requests "$CAP/session.jsonl" --out "$DIR/$arm.jsonl" \
        --server "$SERVER" --log "$CAP/server_$arm.txt" -- "${ARGS[@]}" "$@" | tee "$DIR/$arm.txt"
    local rc=${PIPESTATUS[0]}
    kill $samplers 2> /dev/null
    grep -aE "checkpoint|llama_moe_cache|impl: |register_ranges|pinned the experts|pinning nothing|prompt cache|cache state|forcing full|compute buffer size|n_u?batch +=|print_timing: .*(prompt processing|prompt eval|       eval) time|selected slot" \
        "$CAP/server_$arm.txt" | cut -c1-400 > "$DIR/server_${arm}_extract.txt"
    echo "   $arm done $(date -u +%Y-%m-%dT%H:%M:%SZ) exit $rc gpu idle: $(gpu)" | tee -a "$DIR/run_info.txt"
    return $rc
}

for a in "$@"; do
    case $a in
        ref*)     run "$a" || exit 1 ;;
        pf2*)     LLAMA_MOE_PREFETCH=2 run "$a" || exit 1 ;;
        online64*) LLAMA_MOE_PIN_ONLINE=64 run "$a" || exit 1 ;;
        ram2048)  run "$a" --cache-ram 2048 || exit 1 ;;
        pin10240) LLAMA_MOE_PIN_MIB=10240 run "$a" --cache-ram 2048 || exit 1 ;;
        pin12288) LLAMA_MOE_PIN_MIB=12288 run "$a" --cache-ram 2048 || exit 1 ;;
        ub4096)   run "$a" -b 4096 -ub 4096 || exit 1 ;;
        # the same with the cache smaller by UB_CACHE_CUT MiB, for a compute buffer that does not fit beside it
        ub4096c)  run "$a" -b 4096 -ub 4096 --moe-cache-mib $((3072 - ${UB_CACHE_CUT:?})) || exit 1 ;;
        trace)    LLAMA_MOE_CACHE_TRACE=$TRACE run "$a" || exit 1 ;;
        profile*) LLAMA_MOE_PIN_PROFILE=$TRACE run "$a" || exit 1 ;;
        combo*)
            # shellcheck disable=SC2086,SC2163
            ( [ -z "${COMBO_ENV:-}" ] || export $COMBO_ENV; run "$a" ${COMBO_ARGS:-} ) || exit 1
            ;;
        *)
            echo "unknown arm $a" >&2
            exit 1
            ;;
    esac
done
