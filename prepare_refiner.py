"""Cache frozen base reconstructions and calibrate training levels without test data."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from ra_ntc.arithmetic import TOTAL, quantize_cdf
from ra_ntc.base import BaseCodec
from ra_ntc.data import dictionary, load_csi, segments
from ra_ntc.refiner import gaussian_scores


TARGETS = [0.4, 0.85, 1.3, 1.75, 2.2]


def initial_level(eigen, pi, budget):
    """Solve the prior-weighted Gaussian allocation only to seed the search."""
    bits = 1024 * budget + 16 * (pi * np.log2(np.maximum(pi, 1e-30))).sum()
    if bits <= 0:
        raise ValueError("Initial enhancement budget cannot cover the component labels.")
    values = np.log2(eigen.ravel())
    order = np.argsort(values)[::-1]
    weights = np.broadcast_to(16 * pi[:, None], eigen.shape).ravel()[order]
    mass = np.cumsum(weights)
    moment = np.cumsum(weights * values[order])
    curve = np.maximum.accumulate((moment - mass * values[order]) / 2)
    i = max(0, np.searchsorted(curve, bits, side="right") - 1)
    return float(2 ** ((moment[i] - 2 * bits) / mass[i]))


def refine(rows, target):
    brackets = [(a, b) for a, b in zip(rows, rows[1:])
                if a["bpc"] <= target <= b["bpc"] and a["bpc"] < b["bpc"]]
    if not brackets:
        return None
    # Labels can switch as mu changes. Refine the narrowest observed bracket.
    a, b = min(brackets, key=lambda ab: ab[0]["mu"] / ab[1]["mu"])
    fraction = np.clip((target - a["bpc"]) / (b["bpc"] - a["bpc"]), 0.15, 0.85)
    return float(a["mu"] * (b["mu"] / a["mu"]) ** fraction)


@torch.no_grad()
def calibrate(residual, base_bpc, book, q):
    """Measure training-only likelihood, CDF costs and expected termination/padding."""
    basis, eigen, pi = book
    p = pi.float().clamp_min(1e-30)
    p /= p.sum()
    lp = p.log().double()
    label_cost = -np.log2(np.diff(quantize_cdf(p.numpy())).astype(np.float64) / TOTAL)
    sd = eigen.float().sqrt().numpy()
    flat = residual.reshape(-1, 128)
    bank = basis.transpose(0, 1).contiguous().view(128, -1)
    z = torch.bmm(flat[:, None], bank.expand(len(flat), -1, -1)).view(-1, len(pi), 128)
    rows = torch.arange(len(flat))

    def sweep(levels):
        if len(levels) == 0:
            return []
        levels = torch.as_tensor(levels, dtype=torch.float64)
        candidates = []
        for chunk in z.split(512):
            score = gaussian_scores(chunk.square(), eigen, levels)
            candidates.append((score + lp).argmax(-1))
        results = []
        for level, labels in zip(levels.tolist(), torch.cat(candidates, 1)):
            idx = labels.numpy()
            coefficients = z[rows, labels].numpy()
            allocated = q.select(eigen.numpy(), level)[idx]
            active = allocated > 0
            ids = allocated[active]
            symbols = q.symbols(coefficients[active], sd[idx][active], ids)
            pos = q.cdfs.offsets[ids] + symbols
            counts = q.cdfs.data[pos + 1] - q.cdfs.data[pos]
            bits = label_cost[idx].sum() - np.log2(counts.astype(np.float64) / TOTAL).sum()
            bpc = base_bpc + (bits / len(residual) + 4.5) / 1024
            results.append({"mu": level, "bpc": float(bpc)})
        return results

    def start(budget):
        return initial_level(eigen.numpy(), pi.numpy(), budget)

    high, low = start(0.15), start(2.55)
    points = sweep(np.geomspace(high, low, 32))
    if min(r["bpc"] for r in points) > min(TARGETS):
        top = max(eigen.max().item(), high) * 1.01
        points = sweep(np.geomspace(top, high, 9)[:-1]) + points
    if max(r["bpc"] for r in points) < max(TARGETS):
        points.extend(sweep(np.geomspace(low, start(5.0), 10)[1:]))
    for _ in range(3):
        levels = [refine(points, target) for target in TARGETS]
        points.extend(sweep([mu for mu in levels if mu is not None]))
        points.sort(key=lambda r: -r["mu"])
    selected = [min(points, key=lambda row: abs(row["bpc"] - target)) for target in TARGETS]
    rates = [r["bpc"] for r in points]
    if min(rates) > min(TARGETS) or max(rates) < max(TARGETS):
        raise ValueError(f"Training rate range {min(rates):.5f}..{max(rates):.5f} excludes a target.")
    if any(abs(row["bpc"] - t) >= 0.005 for row, t in zip(selected, TARGETS)):
        raise ValueError("Calibration missed a target by >=0.005 bpc. Check the model and training subset.")
    return selected


@torch.no_grad()
def extract(base, path, limit):
    x = load_csi(path, limit)
    h = torch.empty((len(x), 16, 128))
    r = torch.empty_like(h)
    bits = np.empty(len(x), dtype=np.float64)
    for i in range(0, len(x), 256):
        sl = slice(i, i + 256)
        batch = base.analyze(x[sl])
        h[sl] = segments(torch.from_numpy(batch.x_hat))
        r[sl] = segments(torch.from_numpy(x[sl] - batch.x_hat))
        bits[sl] = batch.bits
    return h, r, bits


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "dictionary", "train", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--val", "--validation", type=Path, required=True)
    parser.add_argument("--limit", type=int, help="Use the first N samples from each split.")
    parser.add_argument("--calibration-size", type=int, default=1000)
    parser.add_argument("--mu", type=float, nargs=5, help="Skip calibration using supplied levels.")
    args = parser.parse_args(argv)
    if args.train.resolve() == args.val.resolve():
        parser.error("Supply distinct training and validation splits.")
    if args.calibration_size < 1:
        parser.error("The calibration subset must be nonempty.")
    if args.mu and not all(np.isfinite(v) and v > 0 for v in args.mu):
        parser.error("Water levels must be positive and finite.")
    if any((args.out / f).exists() for f in ("train.npz", "val.npz", "levels.json")):
        parser.error("Use a fresh output directory.")
    base = BaseCodec(args.base)
    book = dictionary(args.dictionary)
    if len(book[2]) < 4:
        parser.error("Training requires at least four components.")
    record = {"base_sha256": hashlib.sha256(args.base.read_bytes()).hexdigest(),
              "dictionary_sha256": hashlib.sha256(args.dictionary.read_bytes()).hexdigest(),
              "K": len(book[2]), "mu": args.mu, "calibration": "supplied"}
    args.out.mkdir(parents=True, exist_ok=True)
    for name, source in (("train", args.train), ("val", args.val)):
        h, r, bits = extract(base, source, args.limit)
        if name == "train" and not args.mu:
            from ra_ntc.quantization import table
            n = args.calibration_size
            if n > len(h):
                parser.error("--calibration-size exceeds the training sample count.")
            rows = calibrate(r[:n], bits[:n].mean() / 1024, book, table())
            record.update(mu=[row["mu"] for row in rows], calibration="training", samples=n,
                          target_bpc=TARGETS, estimated_bpc=[row["bpc"] for row in rows])
        record[name + "_samples"] = len(h)
        np.savez(args.out / (name + ".npz"), h=h.numpy(), r=r.numpy())
        print(f"Prepared {len(h)} {name} reports.", flush=True)
        del h, r, bits
    (args.out / "levels.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n",
                                           encoding="utf-8")
    print("Training water levels", record["mu"])


if __name__ == "__main__":
    main()
