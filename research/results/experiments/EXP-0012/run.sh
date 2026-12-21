#!/usr/bin/env bash
# EXP-0012: R31, the experts pinned by a profile of another session. Every timed arm is one launch of B8 (session 1 of
# moe-bench/agent_session.py on Codey's deploy binary and arguments) and differs from ref only in LLAMA_MOE_PIN_PROFILE:
#   own*    the trace of B8 itself (EXP-0011's trace arm)
#   other*  the trace of session 2 (another task on other files, seed 2), recorded here by the arm trace2
#   prose*  the trace of three prose prompts in llama-completion (EXP-0005)
# Logs and samplers as in EXP-0011/run.sh. Codey's own server must be stopped.
#
#   ./research/results/experiments/EXP-0012/run.sh arm [arm ...]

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
DIR=research/results/experiments/EXP-0012
REF=research/results/experiments/EXP-0010
CAP=C:/nsys/exp0012
PY=/c/Python313/python
PORT=18436
WATCH=${WATCH:-alpaca.exe codey-gui.exe}
OWN=C:/nsys/exp0011/trace_b8.csv
OTHER=$CAP/trace_s2.csv
PROSE=C:/nsys/exp0005/profile_bcd.csv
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

# run <arm> <requests> [server arguments]
run() {
    local arm=$1 requests=$2
    shift 2
    if [ -e "$DIR/$arm.jsonl" ]; then
        echo "$DIR/$arm.jsonl exists, skipping $arm" >&2
        return
    fi
    if tasklist //NH | grep -qiE "llama-(server|completion|bench)"; then
        echo "another llama process is running, stopping before $arm" >&2
        return 1
    fi
    local profile=""
    if [ -n "${LLAMA_MOE_PIN_PROFILE:-}" ]; then
        [ -s "$LLAMA_MOE_PIN_PROFILE" ] || { echo "no profile $LLAMA_MOE_PIN_PROFILE, stopping before $arm" >&2; return 1; }
        profile=" profile: $LLAMA_MOE_PIN_PROFILE sha256 $(sha256sum "$LLAMA_MOE_PIN_PROFILE" | cut -c1-16)"
    fi
    echo "== $arm $(date -u +%Y-%m-%dT%H:%M:%SZ) server $(stat -c %y "$SERVER") gpu idle: $(gpu)$profile args: $*" | tee -a "$DIR/run_info.txt"
    nvidia-smi --query-gpu=timestamp,utilization.gpu,power.draw,memory.used --format=csv -l 5 > "$DIR/gpu_$arm.csv" &
    local samplers=$!
    typeperf "\\Memory\\Available MBytes" "\\Memory\\Pages Input/sec" "\\Memory\\Page Reads/sec" "\\Memory\\Pages Output/sec" \
        -si 1 -f CSV -y -o "$(cygpath -w "$CAP/mem_$arm.csv")" > /dev/null &
    samplers="$samplers $!"
    powershell -NoProfile -Command "while (\$true) { \$t = Get-Date -Format s; (Get-Counter '\\GPU Process Memory(*)\\Dedicated Usage','\\GPU Process Memory(*)\\Shared Usage' -ErrorAction SilentlyContinue).CounterSamples | Where-Object { \$_.CookedValue -gt 50MB } | ForEach-Object { \"\$t,\$(\$_.InstanceName),\$(\$_.Path -replace '.*\\\\',''),\$([math]::Round(\$_.CookedValue/1MB))\" }; Start-Sleep 5 }" > "$CAP/gpumem_$arm.csv" 2> /dev/null &
    samplers="$samplers $!"
    # who else holds memory: the processes above 500 MiB of private bytes, every 30 s (added for the third block)
    powershell -NoProfile -Command "while (\$true) { \$t = Get-Date -Format s; Get-Process | Where-Object { \$_.PrivateMemorySize64 -gt 500MB } | ForEach-Object { \"\$t,\$(\$_.ProcessName),\$(\$_.Id),\$([math]::Round(\$_.PrivateMemorySize64/1MB)),\$([math]::Round(\$_.WorkingSet64/1MB))\" }; Start-Sleep 30 }" > "$CAP/procs_$arm.csv" 2> /dev/null &
    samplers="$samplers $!"
    local name other
    for name in $WATCH; do
        other=$(tasklist //NH //FI "IMAGENAME eq $name" | awk '$2 ~ /^[0-9]+$/ { print $2; exit }')
        if [ -n "$other" ]; then
            typeperf "\\GPU Engine(pid_${other}_*)\\Utilization Percentage" -si 5 -f CSV -y -o "$(cygpath -w "$CAP/gpu_${name%.exe}_$arm.csv")" > /dev/null &
            samplers="$samplers $!"
        fi
    done
    $PY -I moe-bench/agent_replay.py --requests "$requests" --out "$DIR/$arm.jsonl" \
        --server "$SERVER" --log "$CAP/server_$arm.txt" -- "${ARGS[@]}" "$@" | tee "$DIR/$arm.txt"
    local rc=${PIPESTATUS[0]}
    kill $samplers 2> /dev/null
    grep -aE "checkpoint|llama_moe_cache|impl: |register_ranges|ranges_by_use|pinned the experts|pinning nothing|prompt cache|cache state|forcing full|compute buffer size|n_u?batch +=|print_timing: .*(prompt processing|prompt eval|       eval) time|selected slot" \
        "$CAP/server_$arm.txt" | cut -c1-400 > "$DIR/server_${arm}_extract.txt"
    echo "   $arm done $(date -u +%Y-%m-%dT%H:%M:%SZ) exit $rc gpu idle: $(gpu)" | tee -a "$DIR/run_info.txt"
    return $rc
}

for a in "$@"; do
    case $a in
        ref*)   run "$a" "$CAP/session.jsonl" || exit 1 ;;
        own*)   LLAMA_MOE_PIN_PROFILE=$OWN run "$a" "$CAP/session.jsonl" || exit 1 ;;
        other*) LLAMA_MOE_PIN_PROFILE=$OTHER run "$a" "$CAP/session.jsonl" || exit 1 ;;
        prose*) LLAMA_MOE_PIN_PROFILE=$PROSE run "$a" "$CAP/session.jsonl" || exit 1 ;;
        # session 2 with the default pinning, to record its selections
        trace2) LLAMA_MOE_CACHE_TRACE=$OTHER run "$a" "$CAP/session2.jsonl" || exit 1 ;;
        *)
            echo "unknown arm $a" >&2
            exit 1
            ;;
    esac
done
