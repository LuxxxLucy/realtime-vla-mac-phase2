"""validate_all.py — score every (stage, engine) output against PyTorch fp32
references and cross-engine against the ANE output.

Prints a markdown-ready table of cos / L2 / max|Δ| per backend per stage.
"""
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

RES = Path(__file__).resolve().parent.parent / "results"
REF = Path(__file__).resolve().parent.parent / "reference"


def load_bin(p: Path, rank: int) -> np.ndarray:
    d = p.read_bytes()
    shape = struct.unpack(f"<{rank}i", d[: 4 * rank])
    count = int(np.prod(shape))
    x = np.frombuffer(d[4 * rank :], dtype=np.float16, count=count).astype(np.float32)
    return x.reshape(shape)


def cos(a, b):
    a = a.ravel(); b = b.ravel()
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def report(label, got, ref):
    if got.shape != ref.shape:
        got = got.reshape(ref.shape)
    d = (got - ref).ravel()
    print(f"| {label} | {got.shape} | {cos(got, ref):.8f} | {np.linalg.norm(d):.4e} | {np.abs(d).max():.4e} | {np.abs(d).mean():.4e} |")


def main():
    print("### vs PyTorch fp32 reference\n")
    print("| stage.engine | shape | cosine | L2 | max\\|Δ\\| | mean\\|Δ\\| |")
    print("|---|---|---:|---:|---:|---:|")

    refs = {
        "v":  (REF / "v_out_pt.npy",  3),
        "l":  (REF / "l_ref_pt.npy",  3),
        "ae": (REF / "ae_ref_pt.npy", 3),
    }
    for stage, (ref_path, rank) in refs.items():
        if not ref_path.exists():
            print(f"(missing reference: {ref_path.name})")
            continue
        ref = np.load(ref_path).astype(np.float32)
        for eng in ["ane", "gpu", "cpu"]:
            p = RES / f"{stage}_out_{eng}.bin"
            if not p.exists():
                continue
            got = load_bin(p, rank)
            report(f"{stage}.{eng}", got, ref)

    print("\n### cross-engine (ANE pivot)\n")
    print("| stage.pair | cosine | L2 | max\\|Δ\\| | mean\\|Δ\\| |")
    print("|---|---:|---:|---:|---:|")
    for stage, (_, rank) in refs.items():
        a = RES / f"{stage}_out_ane.bin"
        if not a.exists():
            continue
        ane = load_bin(a, rank)
        for eng in ["gpu", "cpu"]:
            p = RES / f"{stage}_out_{eng}.bin"
            if not p.exists():
                continue
            other = load_bin(p, rank)
            d = (other - ane).ravel()
            print(f"| {stage} ANE vs {eng} | {cos(other, ane):.8f} | {np.linalg.norm(d):.4e} | {np.abs(d).max():.4e} | {np.abs(d).mean():.4e} |")


if __name__ == "__main__":
    main()
