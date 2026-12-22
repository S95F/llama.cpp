#!/usr/bin/env bash
# EXP-0013: R32, the server keeps its own pin profile (LLAMA_MOE_PIN_COUNTS). Every arm is one launch on Codey's arguments
# of the llama-server built from this tree, except deploy:
#   learn2    session 2 with a new counts file and a trace; its counts become the seed. Not timed
#   kill2     the first requests of session 2 with a new counts file and a trace, then the server is killed. Not timed
#   ref*      B8, no pin variable
#   counts*   B8 with LLAMA_MOE_PIN_COUNTS on a fresh copy of the seed
#   prof*     B8 with LLAMA_MOE_PIN_PROFILE on learn2's trace
#   deploy*   B8 on the binary that Codey ran until 2026-12-21 (b1494-dd13a9889), no pin variable
# Logs and samplers as in EXP-0012/run.sh. Codey's own server must be stopped.
#
#   ./research/results/experiments/EXP-0013/run.sh arm [arm ...]

set -uo pipefail
cd "$(dirname "$0")/../../../.."
. moe-bench/env.sh
export PATH="/c/Users/steve/cuda126/bin:$PATH"
# Codey's server inherits this one variable from the user environment and sets nothing else
export GGML_CUDA_REGISTER_HOST=1
unset LLAMA_MOE_CACHE_DIRECT_IO
export LLAMA_MOE_CACHE_LOG=1000

SERVER=${SERVER:-C:/code/llama.cpp-fork/build/bin/llama-server.exe}
DEPLOY=C:/code/llama.cpp-moe-bin-dd13a9889/llama-server.exe
MODEL=${MODEL:-C:/code/Codey/models/qwen3.6-35b/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf}
DIR=research/results/experiments/EXP-0013
REF=research/results/experiments/EXP-0010
CAP=C:/nsys/exp0013
PY=/c/Python313/python
PORT=18436
WATCH=${WATCH:-alpaca.exe codey-gui.exe}
SEED=$CAP/seed.dat
TRACE2=$CAP/trace_learn2.csv
KILL_REQUESTS=${KILL_REQUESTS:-25}
# the arguments of Codey's llmServers entry on 2026-12-15, on another port
ARGS=(-m "$MODEL" --n-cpu-moe 44 --moe-cache-mib 3072 -ngl 99 -fa on -c 49152 -ctk q4_0 -ctv q4_0 -np 1
      --cache-reuse 256 --jinja --reasoning off -ub 2048 --port $PORT --host 127.0.0.1 -lv 4)

[ $# -gt 0 ] || { echo "usage: $0 arm [arm ...]" >&2; exit 1; }
mkdir -p "$CAP"

gpu() {
    nvidia-smi --query-gpu=utilization.gpu,power.draw,memory.used --format=csv,noheader
}

# the timed session must be the one EXP-0010 measured
$PY -I moe-bench/agent_session.py --out "$CAP/session.jsonl" > "$DIR/session_info.txt"
if ! cmp -s "$DIR/session_info.txt" "$REF/session_info.txt"; then
    echo "the session differs from EXP-0010's, stopping" >&2
    exit 1
fi
$PY -I moe-bench/agent_session.py --session 2 --seed 2 --out "$CAP/session2.jsonl" > "$DIR/session2_info.txt"

SAMPLERS=""
samplers_start() {
    local arm=$1
    nvidia-smi --query-gpu=timestamp,utilization.gpu,power.draw,memory.used --format=csv -l 5 > "$DIR/gpu_$arm.csv" &
    SAMPLERS=$!
    typeperf "\\Memory\\Available MBytes" "\\Memory\\Pages Input/sec" "\\Memory\\Page Reads/sec" "\\Memory\\Pages Output/sec" \
        -si 1 -f CSV -y -o "$(cygpath -w "$CAP/mem_$arm.csv")" > /dev/null &
    SAMPLERS="$SAMPLERS $!"
    powershell -NoProfile -Command "while (\$true) { \$t = Get-Date -Format s; (Get-Counter '\\GPU Process Memory(*)\\Dedicated Usage','\\GPU Process Memory(*)\\Shared Usage' -ErrorAction SilentlyContinue).CounterSamples | Where-Object { \$_.CookedValue -gt 50MB } | ForEach-Object { \"\$t,\$(\$_.InstanceName),\$(\$_.Path -replace '.*\\\\',''),\$([math]::Round(\$_.CookedValue/1MB))\" }; Start-Sleep 5 }" > "$CAP/gpumem_$arm.csv" 2> /dev/null &
    SAMPLERS="$SAMPLERS $!"
    # who else holds memory: the processes above 500 MiB of private bytes, every 30 s
    powershell -NoProfile -Command "while (\$true) { \$t = Get-Date -Format s; Get-Process | Where-Object { \$_.PrivateMemorySize64 -gt 500MB } | ForEach-Object { \"\$t,\$(\$_.ProcessName),\$(\$_.Id),\$([math]::Round(\$_.PrivateMemorySize64/1MB)),\$([math]::Round(\$_.WorkingSet64/1MB))\" }; Start-Sleep 30 }" > "$CAP/procs_$arm.csv" 2> /dev/null &
    SAMPLERS="$SAMPLERS $!"
    # the 3D engine of every process, to see who draws beside the server
    typeperf "\\GPU Engine(*engtype_3D)\\Utilization Percentage" -si 5 -f CSV -y -o "$(cygpath -w "$CAP/gpu3d_$arm.csv")" > /dev/null &
    SAMPLERS="$SAMPLERS $!"
    local name other
    for name in $WATCH; do
        other=$(tasklist //NH //FI "IMAGENAME eq $name" | awk '$2 ~ /^[0-9]+$/ { print $2; exit }')
        if [ -n "$other" ]; then
            typeperf "\\GPU Engine(pid_${other}_*)\\Utilization Percentage" -si 5 -f CSV -y -o "$(cygpath -w "$CAP/gpu_${name%.exe}_$arm.csv")" > /dev/null &
            SAMPLERS="$SAMPLERS $!"
        fi
    done
}

extract() {
    grep -aE "checkpoint|llama_moe_cache|impl: |register_ranges|ranges_by_use|read_counts|write_counts|pinned the experts|pinning nothing|prompt cache|cache state|forcing full|compute buffer size|n_u?batch +=|print_timing: .*(prompt processing|prompt eval|       eval) time|selected slot" \
        "$CAP/server_$1.txt" | cut -c1-400 > "$DIR/server_$1_extract.txt"
}

# start <arm>: the checks and the first line of run_info.txt; 1 if the arm must not run
start() {
    local arm=$1
    if [ -e "$DIR/$arm.jsonl" ]; then
        echo "$DIR/$arm.jsonl exists, skipping $arm" >&2
        return 2
    fi
    if tasklist //NH | grep -qiE "llama-(server|completion|bench)"; then
        echo "another llama process is running, stopping before $arm" >&2
        return 1
    fi
    local pin=""
    if [ -n "${LLAMA_MOE_PIN_PROFILE:-}" ]; then
        [ -s "$LLAMA_MOE_PIN_PROFILE" ] || { echo "no profile $LLAMA_MOE_PIN_PROFILE, stopping before $arm" >&2; return 1; }
        pin=" profile: $LLAMA_MOE_PIN_PROFILE sha256 $(sha256sum "$LLAMA_MOE_PIN_PROFILE" | cut -c1-16)"
    fi
    if [ -n "${LLAMA_MOE_PIN_COUNTS:-}" ]; then
        pin="$pin counts: $LLAMA_MOE_PIN_COUNTS sha256 $([ -e "$LLAMA_MOE_PIN_COUNTS" ] && sha256sum "$LLAMA_MOE_PIN_COUNTS" | cut -c1-16 || echo none)"
    fi
    echo "== $arm $(date -u +%Y-%m-%dT%H:%M:%SZ) server $ARM_SERVER $(stat -c %y "$ARM_SERVER") gpu idle: $(gpu)$pin" | tee -a "$DIR/run_info.txt"
}

# run <arm> <requests>
run() {
    local arm=$1 requests=$2
    local ARM_SERVER=${ARM_SERVER:-$SERVER}
    start "$arm"
    case $? in 1) return 1 ;; 2) return 0 ;; esac
    samplers_start "$arm"
    $PY -I moe-bench/agent_replay.py --requests "$requests" --out "$DIR/$arm.jsonl" \
        --server "$ARM_SERVER" --log "$CAP/server_$arm.txt" -- "${ARGS[@]}" | tee "$DIR/$arm.txt"
    local rc=${PIPESTATUS[0]}
    kill $SAMPLERS 2> /dev/null
    extract "$arm"
    echo "   $arm done $(date -u +%Y-%m-%dT%H:%M:%SZ) exit $rc gpu idle: $(gpu)" | tee -a "$DIR/run_info.txt"
    return $rc
}

# killed <arm>: the first KILL_REQUESTS requests of session 2 on a server started here, which is then killed as Codey kills its server
killed() {
    local arm=$1
    local ARM_SERVER=$SERVER
    start "$arm"
    case $? in 1) return 1 ;; 2) return 0 ;; esac
    head -n "$KILL_REQUESTS" "$CAP/session2.jsonl" > "$CAP/session2_head.jsonl"
    "$ARM_SERVER" "${ARGS[@]}" > "$CAP/server_$arm.txt" 2>&1 < /dev/null &
    local n=0
    until curl -s -o /dev/null -f "http://127.0.0.1:$PORT/health"; do
        sleep 2
        n=$((n + 1))
        [ $n -lt 300 ] || { echo "the server did not start" >&2; return 1; }
    done
    local pid
    pid=$(tasklist //NH //FI "IMAGENAME eq llama-server.exe" | awk '$2 ~ /^[0-9]+$/ { print $2; exit }')
    $PY -I moe-bench/agent_replay.py --requests "$CAP/session2_head.jsonl" --out "$DIR/$arm.jsonl" \
        --url "http://127.0.0.1:$PORT" | tee "$DIR/$arm.txt"
    local rc=${PIPESTATUS[0]}
    taskkill //F //PID "$pid" > /dev/null
    sleep 3
    extract "$arm"
    echo "   $arm killed pid $pid $(date -u +%Y-%m-%dT%H:%M:%SZ) replay exit $rc gpu idle: $(gpu)" | tee -a "$DIR/run_info.txt"
    return $rc
}

for a in "$@"; do
    case $a in
        ref*)    run "$a" "$CAP/session.jsonl" || exit 1 ;;
        deploy*) ARM_SERVER=$DEPLOY run "$a" "$CAP/session.jsonl" || exit 1 ;;
        prof*)   LLAMA_MOE_PIN_PROFILE=$TRACE2 run "$a" "$CAP/session.jsonl" || exit 1 ;;
        counts*)
            [ -s "$SEED" ] || { echo "no seed $SEED: run learn2 first" >&2; exit 1; }
            [ -e "$DIR/$a.jsonl" ] || cp "$SEED" "$CAP/counts_$a.dat"
            LLAMA_MOE_PIN_COUNTS=$CAP/counts_$a.dat run "$a" "$CAP/session.jsonl" || exit 1
            ;;
        learn2)
            [ -e "$DIR/$a.jsonl" ] || rm -f "$CAP/counts_$a.dat" "$CAP/counts_$a.dat.tmp"
            LLAMA_MOE_PIN_COUNTS=$CAP/counts_$a.dat LLAMA_MOE_CACHE_TRACE=$TRACE2 run "$a" "$CAP/session2.jsonl" || exit 1
            [ -e "$SEED" ] || cp "$CAP/counts_$a.dat" "$SEED"
            ;;
        kill2)
            [ -e "$DIR/$a.jsonl" ] || rm -f "$CAP/counts_$a.dat" "$CAP/counts_$a.dat.tmp"
            LLAMA_MOE_PIN_COUNTS=$CAP/counts_$a.dat LLAMA_MOE_CACHE_TRACE=$CAP/trace_$a.csv killed "$a" || exit 1
            ;;
        *)
            echo "unknown arm $a" >&2
            exit 1
            ;;
    esac
done
