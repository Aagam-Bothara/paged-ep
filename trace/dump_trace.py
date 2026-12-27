#!/usr/bin/env python3
"""Validate a PEPT trace file and print a human-readable summary.

Usage: python dump_trace.py traces/coding_calib.pept [--tokens 3]
Format: see the docstring of record_qwen3_routes.py.
"""
import argparse
import os
import struct

import numpy as np

DOMAINS = ["coding", "math", "chat", "uniform"]
SPLITS = ["calibration", "eval"]


def read_trace(path):
    with open(path, "rb") as f:
        magic, ver, L, E, K, R, T = struct.unpack("<4sIIIIIQ", f.read(32))
        if magic != b"PEPT" or ver != 1:
            raise ValueError(f"not a PEPT v1 file (magic={magic!r}, version={ver})")
        table = np.frombuffer(f.read(12 * R), dtype=[("num_tokens", "<u4"), ("prompt_len", "<u4"),
                                                     ("domain", "u1"), ("split", "u1"),
                                                     ("reserved", "<u2")])
        token_ids = np.fromfile(f, "<u4", T)
        ids = np.fromfile(f, "u1", T * L * K).reshape(T, L, K)
        w = np.fromfile(f, "<f2", T * L * K).reshape(T, L, K)
    expected = 32 + 12 * R + 4 * T + T * L * K * 3
    if os.path.getsize(path) != expected:
        raise ValueError(f"size {os.path.getsize(path)} != expected {expected}")
    if table["num_tokens"].sum() != T:
        raise ValueError("request table does not sum to num_tokens")
    if (table["domain"] >= len(DOMAINS)).any() or (table["split"] >= len(SPLITS)).any():
        raise ValueError("unknown domain/split enum value")
    if ids.max(initial=0) >= E:
        raise ValueError("expert id out of range")
    if (np.sort(ids, axis=-1)[..., 1:] == np.sort(ids, axis=-1)[..., :-1]).any():
        raise ValueError("duplicate expert id within one token's top-k")
    return (L, E, K), table, token_ids, ids, w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--tokens", type=int, default=2, help="tokens to print per request")
    args = ap.parse_args()
    (L, E, K), table, token_ids, ids, w = read_trace(args.path)

    print(f"{args.path}: layers={L} experts={E} top_k={K} "
          f"requests={len(table)} tokens={len(token_ids)}")
    sums = w.astype(np.float32).sum(-1)
    print(f"weight sums per (token, layer): min={sums.min():.4f} max={sums.max():.4f}")
    start = 0
    for r, row in enumerate(table):
        n, p = int(row["num_tokens"]), int(row["prompt_len"])
        print(f"req {r}: {DOMAINS[row['domain']]}/{SPLITS[row['split']]} "
              f"tokens={n} prefill={p} decode={n - p}")
        for t in range(start, start + min(args.tokens, n)):
            print(f"  token {t} (id {token_ids[t]}) layer 0 -> experts {ids[t, 0].tolist()} "
                  f"weights {[round(float(x), 3) for x in w[t, 0]]}")
        start += n

    counts = np.bincount(ids[:, 0].ravel(), minlength=E)
    hot = np.argsort(counts)[::-1][:5]
    share = counts[hot].sum() / counts.sum()
    print(f"layer 0 hottest experts {hot.tolist()} take {share:.1%} of routes "
          f"(uniform would be {5 / E:.1%})")


if __name__ == "__main__":
    main()
