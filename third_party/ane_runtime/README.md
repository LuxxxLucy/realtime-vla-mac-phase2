# ane_runtime (vendored from maderix/ANE)

Upstream: https://github.com/maderix/ANE  
Commit:   `d91c9845c078` (2026-03-10)  
License:  MIT (see `LICENSE`)  
Files:    `ane_runtime.h` (165 LOC, verbatim from `training/ane_runtime.h`),
          `ane_mil_gen.h` (208 LOC, verbatim from `training/ane_mil_gen.h`)

Purpose: direct `_ANEInMemoryModel` dispatch bypassing the ~200-400 µs
per-call CoreML Espresso/e5rt cost. Used by Probe 7 Phase 2 (L10) to
measure p50/p99 dispatch latency on the M4 Air; a pass there
(p50 ≤ 120 µs) unblocks porting L-ANE off CoreML.

## Build constraints

- Requires `-fno-objc-arc` (maderix's `ANEKernel` struct holds `id` members
  allocated with `calloc`, which ARC cannot manage).
- Needs frameworks: `Foundation`, `IOSurface`. `CoreML` is not required for
  the runtime itself.
- Private API: `/System/Library/PrivateFrameworks/AppleNeuralEngine.framework`
  is opened via `dlopen`. No entitlements needed on macOS 15 for unsigned
  builds. Probe 7 verified the class/selector set exists on Darwin 24.6.

## Re-fetch (if the vendored copy drifts)

```sh
cd third_party/ane_runtime
curl -sfL https://raw.githubusercontent.com/maderix/ANE/d91c9845c078/training/ane_runtime.h -o ane_runtime.h
curl -sfL https://raw.githubusercontent.com/maderix/ANE/d91c9845c078/training/ane_mil_gen.h -o ane_mil_gen.h
curl -sfL https://raw.githubusercontent.com/maderix/ANE/d91c9845c078/LICENSE -o LICENSE
```
