#!/usr/bin/env bash
# verify_cpu.sh — run each stage with --engine cpu while sampling
# asmonitor to check ANE/GPU stay quiet. If CoreML silently reroutes to ANE,
# we'd see ANE utilisation spike.
set -e
cd "$(dirname "$0")/.."

ASM=../asmonitor/.build/release/asmonitor
BIN=./build/pi0_cli

sample_background() {
    # Sample asmonitor JSON every 0.5s while $1 PID is alive.
    local pid="$1"
    while kill -0 "$pid" 2>/dev/null; do
        "$ASM" --json | python3 -c "
import json, sys
d = json.load(sys.stdin)
print(f'ANE={d[\"ane_util_pct\"]:5.1f}%  ANE-W={d[\"ane_power_w\"]:.3f}W   GPU={d[\"gpu_active_pct\"]:5.1f}%  GPU-W={d[\"gpu_power_w\"]:.3f}W   CPU={d[\"cpu_usage_pct\"]:5.1f}%  CPU-W={d[\"cpu_power_w\"]:.2f}W')
"
        sleep 0.5
    done
}

run_stage() {
    local stage="$1" engine="$2"
    echo "=== $stage @ $engine ==="
    case "$stage" in
    v)
        "$BIN" v models reference/v_in_rank4.bin /tmp/v_out --engine "$engine" --warmup 0 --iters 10 &
        ;;
    l)
        "$BIN" l models reference/prefix_embs.bin /tmp/l_out --engine "$engine" --warmup 0 --iters 5 &
        ;;
    ae)
        "$BIN" ae models reference/prefix_embs.bin reference/state.bin reference/noise.bin /tmp/ae_out \
            --engine "$engine" --warmup 0 --iters 3 &
        ;;
    esac
    local pid=$!
    sleep 1  # skip the model-load phase
    sample_background "$pid"
    wait "$pid"
    echo
}

for engine in cpu; do
    run_stage v  "$engine"
    run_stage l  "$engine"
    run_stage ae "$engine"
done
