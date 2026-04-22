#!/usr/bin/env bash
# run_all_resident.sh — fast-path bench orchestrator.
#
# Replaces run_all.sh's 10 separate pi0_cli invocations (each paying a
# ~30 s compile+load tax pre-Path-B, ~200 ms warm post-Path-B) with ONE
# pi0_cli run process that loads V/L/AE once and serves every bench
# request over stdin line-JSON.
#
# Wall-time target: ~40 s total (was ~5 min pre-Path-B).
# Disk growth target: ~0 bytes (Path B keeps compiled artefacts stable).
#
# Per-engine lazy preload still happens on first request of that engine,
# so the full V×{ANE,GPU,CPU} + L×{ANE,GPU,CPU} + AE×{ANE,GPU,CPU}
# matrix touches all 9 compile paths. Memory pressure is the same as
# run_all.sh's per-process approach because requests are serialised —
# no two engines co-resident for the same stage at once beyond what the
# shipped Pi0* components already cache.

set -eu
cd "$(dirname "$0")/.."

BIN=./build/pi0_cli
REF=reference
RES=results
mkdir -p "$RES"

[ -x "$BIN" ] || { echo "[run_all_resident] building pi0_cli"; make -j; }
for f in models reference; do
    [ -e "$f" ] || { echo "ERROR: $f/ missing"; exit 1; }
done

# Build the request stream. Each line is a JSON request; pi0_cli run emits
# one JSON line per response to stdout. Stderr stays noise-free.
{
    for e in ane gpu cpu; do
        printf '{"op":"v","engine":"%s","image":"%s/v_in_rank4.bin","warmup":3,"iters":10,"out":"%s/v_out"}\n' "$e" "$REF" "$RES"
    done
    for e in ane gpu cpu; do
        iters=10; warmup=3
        [ "$e" = "cpu" ] && { iters=5; warmup=1; }
        printf '{"op":"l","engine":"%s","input":"%s/prefix_embs.bin","warmup":%d,"iters":%d,"out":"%s/l_out"}\n' "$e" "$REF" "$warmup" "$iters" "$RES"
    done
    for e in ane gpu cpu; do
        iters=10; warmup=3
        [ "$e" = "gpu" ] && { iters=5; warmup=2; }
        [ "$e" = "cpu" ] && { iters=3; warmup=1; }
        printf '{"op":"ae","engine":"%s","prefix":"%s/prefix_embs.bin","state":"%s/state.bin","noise":"%s/noise.bin","warmup":%d,"iters":%d,"out":"%s/ae_out"}\n' "$e" "$REF" "$REF" "$REF" "$warmup" "$iters" "$RES"
    done
    # Best serial baseline: all three on ANE.
    printf '{"op":"pipeline","v_engine":"ane","l_engine":"ane","ae_engine":"ane","image":"%s/v_in_rank4.bin","prefix":"%s/prefix_embs.bin","state":"%s/state.bin","noise":"%s/noise.bin","warmup":3,"iters":10}\n' "$REF" "$REF" "$REF" "$REF"
    # Optimized concurrent: V=GPU, L=ANE, AE=CPU.
    printf '{"op":"pipeline","v_engine":"gpu","l_engine":"ane","ae_engine":"cpu","image":"%s/v_in_rank4.bin","prefix":"%s/prefix_embs.bin","state":"%s/state.bin","noise":"%s/noise.bin","warmup":3,"iters":10}\n' "$REF" "$REF" "$REF" "$REF"
    printf '{"op":"bye"}\n'
} | "$BIN" run models > "$RES/run_all_resident.jsonl" 2>&1

echo "[run_all_resident] wrote $RES/run_all_resident.jsonl"
echo "[run_all_resident] summary:"
# Pretty-print stats per op.
awk '
    /"op":"v"/ || /"op":"l"/ || /"op":"ae"/ {
        match($0, /"op":"[^"]+"/); op = substr($0, RSTART+6, RLENGTH-7);
        match($0, /"engine":"[^"]+"/); eng = (RSTART > 0) ? substr($0, RSTART+10, RLENGTH-11) : "?";
        match($0, /"p50":[0-9.]+/); p50 = (RSTART > 0) ? substr($0, RSTART+6, RLENGTH-6) : "?";
        printf "  %-3s %-3s  p50=%s ms\n", op, eng, p50;
    }
    /"op":"pipeline"/ {
        match($0, /"v_engine":"[^"]+"/); v = substr($0, RSTART+12, RLENGTH-13);
        match($0, /"l_engine":"[^"]+"/); l = substr($0, RSTART+12, RLENGTH-13);
        match($0, /"ae_engine":"[^"]+"/); a = substr($0, RSTART+13, RLENGTH-14);
        match($0, /"concurrent_cycle_p50":[0-9.]+/); c = substr($0, RSTART+23, RLENGTH-23);
        match($0, /"hz":[0-9.]+/); hz = substr($0, RSTART+5, RLENGTH-5);
        printf "  pipe V=%s L=%s AE=%s  cycle_p50=%s ms (%s Hz)\n", v, l, a, c, hz;
    }
' "$RES/run_all_resident.jsonl"
