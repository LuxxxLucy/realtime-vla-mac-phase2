#!/usr/bin/env bash
# run_all.sh — one-shot bench orchestrator for realtime-vla-mac-impl.
#
#   1. Prereq       models/ + reference/ inputs are present, binary is built.
#   2. Standalone   V/L/AE × {ANE, GPU, CPU} in separate processes (the
#                   `matrix` subcommand preloads 9 engine-copies and thrashes
#                   L-CPU 25× on 24 GB; per-process is the clean baseline).
#   3. Correctness  validate_all.py vs PyTorch fp32 + cross-engine vs ANE.
#   4. Serial E2E   best serial = all three on ANE; read seq_total_p50.
#   5. Optimized    diverse-engine (V-GPU, L-ANE, AE-CPU); read concurrent cycle.
#   6. Report       results/run_all.md — single consolidated markdown.

set -eu
cd "$(dirname "$0")/.."

BIN=./build/pi0_cli
REF=reference
RES=results

mkdir -p "$RES"

# --- 1. Prereqs --------------------------------------------------------------
if [ ! -x "$BIN" ]; then
    echo "[run_all] building pi0_cli"
    make -j
fi

for f in models reference; do
    [ -e "$f" ] || { echo "ERROR: $f/ missing (expected symlink to _artifacts/$f)"; exit 1; }
done
for f in v_in_rank4.bin prefix_embs.bin state.bin noise.bin; do
    [ -f "$REF/$f" ] || { echo "ERROR: $REF/$f missing"; exit 1; }
done

HAS_PT_REFS=0
if [ -f "$REF/l_ref_pt.npy" ] && [ -f "$REF/ae_ref_pt.npy" ] && [ -f "$REF/v_out_pt.npy" ]; then
    HAS_PT_REFS=1
else
    echo "[run_all] NOTE: PyTorch refs missing — skipping cross-engine vs fp32 table."
    echo "                See README.md § Correctness to generate."
fi

# --- 2. Standalone per-stage × per-engine bench ------------------------------
run_single() {
    local stage=$1 engine=$2 warmup=$3 iters=$4
    local out="$RES/${stage}_out"
    local json="$RES/${stage}_${engine}.json"
    echo "=== $stage @ $engine  (warmup=$warmup iters=$iters) ==="
    case "$stage" in
      v)  "$BIN" v  models "$REF/v_in_rank4.bin" "$out" \
              --engine "$engine" --warmup "$warmup" --iters "$iters" --bench-json "$json" ;;
      l)  "$BIN" l  models "$REF/prefix_embs.bin" "$out" \
              --engine "$engine" --warmup "$warmup" --iters "$iters" --bench-json "$json" ;;
      ae) "$BIN" ae models "$REF/prefix_embs.bin" "$REF/state.bin" "$REF/noise.bin" "$out" \
              --engine "$engine" --warmup "$warmup" --iters "$iters" --bench-json "$json" ;;
    esac
    echo
}

# V is cheap everywhere.
run_single v  ane 3 15
run_single v  gpu 3 15
run_single v  cpu 3 15
# L: CPU is O(s); trim iters.
run_single l  ane 3 10
run_single l  gpu 3 10
run_single l  cpu 1 5
# AE: GPU is wide-variance, CPU is slow.
run_single ae ane 3 10
run_single ae gpu 2 5
run_single ae cpu 1 3

# --- 3. Correctness ----------------------------------------------------------
if [ "$HAS_PT_REFS" -eq 1 ]; then
    echo "=== correctness (vs PyTorch fp32 + cross-engine) ==="
    python3 scripts/validate_all.py | tee "$RES/validate_all.md"
fi

# --- 4. Serial best E2E (all-ANE) --------------------------------------------
echo "=== E2E serial best (V=L=AE=ANE) ==="
"$BIN" pipeline models \
    "$REF/v_in_rank4.bin" "$REF/prefix_embs.bin" "$REF/state.bin" "$REF/noise.bin" \
    "$RES" --v-engine ane --l-engine ane --ae-engine ane --warmup 3 --iters 10

# --- 5. Optimized concurrent E2E (V-GPU, L-ANE, AE-CPU) ----------------------
echo "=== E2E optimized concurrent (V=GPU, L=ANE, AE=CPU) ==="
"$BIN" pipeline models \
    "$REF/v_in_rank4.bin" "$REF/prefix_embs.bin" "$REF/state.bin" "$REF/noise.bin" \
    "$RES" --v-engine gpu --l-engine ane --ae-engine cpu --warmup 3 --iters 10

# --- 6. Combined report ------------------------------------------------------
echo "=== writing $RES/run_all.md ==="
python3 scripts/run_all_report.py | tee "$RES/run_all.md"
