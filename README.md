# realtime-vla-mac-impl (phase 2)

End-to-end π0 on Apple M4 Air. Phase 2 baseline is V-GPU + L-ANE + AE-CPU concurrent, 344 ms cycle, 2.90 Hz, inherited from `../realtime-vla-mac-phase1/`.

**Goal of phase 2**: apply Track-A levers from `../research/apple-silicon-next-steps.md` (L7, L11, L12, L1, L2, L3) to raise the cycle toward 5 Hz without weight modification, model substitution, or quantization.

**Core is pure Objective-C**: `MLModel`, `MLMultiArray`, `Foundation`. Each `Pi0*` component lazily caches models per engine (ANE / GPU / CPU); engine is selected at call time. Test / bench harness is plain C (`clock_gettime`, `qsort`, `FILE*`). No C++.

## Layout

```
realtime-vla-mac-impl/
├── include/pi0/          # public ObjC headers + bench.h
├── src/                  # *.m (Pi0VEncoder / Pi0LPrefixKV / Pi0AExpert / Pi0Tensor) + main.m + bench.c
├── scripts/              # run_all.sh orchestrator, validators, PyTorch fp32 baselines, verify_cpu.sh
├── results/              # bench JSON, cross-engine cos/L2 reports, pipeline logs, run_all.md
├── models/    -> symlink to ../_artifacts/models
├── weights/   -> symlink
└── reference/ -> symlink (inputs + PyTorch refs)
```

## Build & run

```bash
make -j                                  # builds build/pi0_cli
./build/pi0_cli hello

# one-shot: prereq check + per-stage × per-engine bench + correctness +
# serial-best + optimized concurrent E2E. Writes results/run_all.md.
./scripts/run_all.sh

# single stage + engine:
./build/pi0_cli v   models reference/v_in_rank4.bin     results/v_out   --engine ane
./build/pi0_cli l   models reference/prefix_embs.bin    results/l_out   --engine gpu
./build/pi0_cli ae  models reference/prefix_embs.bin reference/state.bin reference/noise.bin \
                    results/ae_out --engine cpu

# concurrent-engine streaming bench (V ‖ L ‖ AE on distinct engines):
./build/pi0_cli pipeline models reference/v_in_rank4.bin reference/prefix_embs.bin \
                        reference/state.bin reference/noise.bin results \
                        --v-engine gpu --l-engine ane --ae-engine cpu
```

The `matrix` subcommand from phase 1 is dropped — preloading nine engine-copies crossed the 24 GB swap threshold. Per-process runs (`run_all.sh`) are the clean baseline.

## Correctness

`scripts/gen_pt_refs.py` builds `reference/l_ref_pt.npy` and `reference/ae_ref_pt.npy` from PyTorch fp32 using the exact same code path as the CoreML export. `scripts/validate_all.py` scores every `{stage}_out_{engine}.bin` in `results/` against its reference and emits a markdown table.

```bash
cd ../realtime-vla-mac-swift-test-impl && \
  uv run --with-editable ../vla-impl-pytorch-pi0 \
    python ../realtime-vla-mac-impl/scripts/gen_pt_refs.py

cd ../realtime-vla-mac-impl && python3 scripts/validate_all.py
```

Every lever that lands in phase 2 re-runs cos-sim vs PyTorch fp32 before it is accepted. Gates live in `../research/apple-silicon-next-steps.md`.

## CPU-engine verification

`scripts/verify_cpu.sh` samples `asmonitor --json` while each stage runs under `--engine cpu`. Confirms `MLComputeUnits.cpuOnly` is honoured (ANE util 0.1 %, ANE power 0.008 W throughout).
