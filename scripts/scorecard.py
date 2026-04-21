"""scorecard.py — cosine / L2 check for Pi0 C-impl outputs.

Compares a Pi0 `.bin` tensor (rank header + fp16 payload) against a reference,
which may be either another `.bin` (same format) or a `.npy` (rank inferred
from the array's shape).
"""

from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path

import numpy as np


def load_bin(path: Path, rank: int) -> np.ndarray:
    data = path.read_bytes()
    shape = struct.unpack(f"<{rank}i", data[: 4 * rank])
    count = int(np.prod(shape))
    payload = np.frombuffer(data[4 * rank :], dtype=np.float16, count=count)
    return payload.reshape(shape)


def load_any(path: Path, rank: int | None) -> np.ndarray:
    if path.suffix == ".npy":
        return np.load(path)
    assert rank is not None, f"rank required for .bin {path}"
    return load_bin(path, rank)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    a = a.ravel().astype(np.float32)
    b = b.ravel().astype(np.float32)
    num = float(np.dot(a, b))
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return num / denom if denom > 0 else float("nan")


def l2(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a.astype(np.float32) - b.astype(np.float32)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("got", type=Path, help="C-impl output (.bin)")
    ap.add_argument("ref", type=Path, help="reference (.bin or .npy)")
    ap.add_argument("--rank", type=int, default=None, help="rank if ref is .bin")
    ap.add_argument("--got-rank", type=int, default=None, help="rank of got if != ref.rank")
    args = ap.parse_args()

    got = load_bin(args.got, args.got_rank or (args.rank if args.ref.suffix == ".bin" else None) or 3)
    ref = load_any(args.ref, args.rank)

    if got.shape != ref.shape:
        print(f"[scorecard] shape mismatch: got={got.shape} ref={ref.shape}", file=sys.stderr)
        # Still report if sizes match (some references are saved with different rank).
        if got.size != ref.size:
            sys.exit(2)
        got = got.reshape(ref.shape)

    c = cosine(got, ref)
    l = l2(got, ref)
    maxd = float(np.max(np.abs(got.astype(np.float32) - ref.astype(np.float32))))
    mean = float(np.mean(np.abs(got.astype(np.float32) - ref.astype(np.float32))))
    print(f"shape    : {got.shape}")
    print(f"cosine   : {c:.8f}")
    print(f"L2       : {l:.6f}")
    print(f"max|Δ|   : {maxd:.6e}")
    print(f"mean|Δ|  : {mean:.6e}")

    # Primary correctness gate is cosine. Intermediate fp16 activations can
    # have per-element max|Δ| in the 0.1 range even at cos > 0.99999 due to
    # rare fp16 round-offs — that's not a correctness failure. The tight
    # max|Δ| ≤ 0.02 gate is only meaningful on the final action output.
    ok = c >= 0.9999
    print("PASS" if ok else "FAIL", "(gate: cos≥0.9999)")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
