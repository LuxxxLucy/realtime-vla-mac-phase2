"""run_all_report.py — consolidate run_all.sh outputs into one markdown page.

Reads the JSON files produced by `run_all.sh`:
  results/{v,l,ae}_{ane,gpu,cpu}.json        — per-stage standalone p50
  results/pipeline_ane-ane-ane.json          — serial best E2E
  results/pipeline_gpu-ane-cpu.json          — optimized concurrent E2E
  results/validate_all.md                    — correctness table (optional)
"""
from __future__ import annotations

import json
from pathlib import Path

RES = Path(__file__).resolve().parent.parent / "results"
STAGES = ["v", "l", "ae"]
ENGINES = ["ane", "gpu", "cpu"]


def load_json(name):
    p = RES / name
    return json.loads(p.read_text()) if p.exists() else None


def main():
    print("# realtime-vla-mac-impl — one-shot bench report\n")

    # --- Per-stage × per-engine standalone p50 -------------------------------
    print("## Per-stage × per-engine standalone (p50, ms)\n")
    print("| stage | ANE | GPU | CPU |")
    print("|---|---:|---:|---:|")
    for s in STAGES:
        row = [s.upper()]
        for e in ENGINES:
            d = load_json(f"{s}_{e}.json")
            row.append(f"{d['p50']:.1f}" if d else "—")
        print("| " + " | ".join(row) + " |")
    print()

    # --- Correctness (inlined if available) ----------------------------------
    va = RES / "validate_all.md"
    if va.exists():
        print("## Correctness\n")
        print(va.read_text().strip())
        print()

    # --- E2E serial best -----------------------------------------------------
    ser = load_json("pipeline_ane-ane-ane.json")
    opt = load_json("pipeline_gpu-ane-cpu.json")
    print("## End-to-end\n")
    print("| schedule | V | L | AE | cycle (ms) | Hz |")
    print("|---|---:|---:|---:|---:|---:|")
    if ser:
        hz = 1000.0 / ser["seq_total_p50"]
        print(f"| serial best (all-ANE)               | "
              f"{ser['v_p50']:.1f} | {ser['l_p50']:.1f} | {ser['ae_p50']:.1f} | "
              f"**{ser['seq_total_p50']:.1f}** | **{hz:.2f}** |")
    if opt:
        hz = 1000.0 / opt["concurrent_cycle_p50"]
        print(f"| optimized (V-GPU, L-ANE, AE-CPU)    | "
              f"{opt['v_p50']:.1f} | {opt['l_p50']:.1f} | {opt['ae_p50']:.1f} | "
              f"**{opt['concurrent_cycle_p50']:.1f}** | **{hz:.2f}** |")
    print()

    if ser and opt:
        speedup = ser["seq_total_p50"] / opt["concurrent_cycle_p50"]
        print(f"Optimized vs serial best: **{speedup:.2f}×** faster.\n")


if __name__ == "__main__":
    main()
