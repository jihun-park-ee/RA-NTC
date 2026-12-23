"""Evaluate actual arithmetic payloads. Calibration uses the validation split only."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import torch

from ra_ntc.base import BLOCK
from ra_ntc.codec import Codec
from ra_ntc.data import load_csi

REFERENCE = Path(__file__).resolve().parent / "reference"
BUDGETS = (.125, .25, .5, .75, 1., 1.25, 1.5, 1.75, 2., 2.125)


def validation_levels(codec, x, targets=None):
    """Twenty-one initial trials and three log-domain refinements on measured bpc."""
    # Cache only validation prefixes. Every trial continues its own arithmetic stream.
    prefixes = [codec.prefix(x[i:i + BLOCK]) for i in range(0, len(x), BLOCK)]

    def rate(mu):
        size = 0
        for pre in prefixes:
            size += sum(map(len, codec.send(pre, mu)[0]))
        return 8. * size / (1024 * len(x))

    base = rate(None)
    targets = np.asarray(targets if targets else [base + b for b in BUDGETS])
    if not np.all(np.isfinite(targets) & (targets > base)):
        raise ValueError(f"Target total bpc must exceed the validation base rate {base}.")
    trials = {}
    grid = np.geomspace(3e-4, 6e-9, 21)
    for step in range(4):
        for mu in grid:
            if float(mu) not in trials:
                trials[float(mu)] = rate(float(mu))
        # The MAP control can need higher water levels at the lowest rate.
        if step == 0 and codec.mode == "map" and min(trials.values()) >= targets.min():
            for mu in (0.0006, 0.0012, 0.003, 0.01, 0.03):
                trials[mu] = rate(mu)
        xy = sorted((bpc, math.log(mu)) for mu, bpc in trials.items())
        rates, log_mu = np.array(xy).T
        if targets.min() < rates[0] or targets.max() > rates[-1]:
            raise ValueError(f"Requested rate outside measured range {rates[0]}..{rates[-1]}.")
        grid = np.exp(np.interp(targets, rates, log_mu))
    best = [min(trials, key=lambda v: abs(trials[v] - t)) for t in targets]
    rows = [dict(target=float(t), mu=v, achieved=trials[v]) for t, v in zip(targets, best)]
    return best, dict(samples=len(x), base_bpc=base, selection=rows,
                      trials=[dict(mu=v, bpc=b) for v, b in trials.items()])


def published_levels(codec, weights):
    """Only archived bundles exported from the matched original triplet qualify."""
    meta = json.loads((weights / "manifest.json").read_text())
    known = json.loads((REFERENCE / "checkpoints.json").read_text())[f"k{codec.k}"]
    required = ("base", "dictionary", "refiner") if codec.mode == "refined" else ("base", "dictionary")
    if any(meta["source_sha256"].get(k) != known["sha256"][k] for k in required) or any(
            meta["sha256"].get(key) != value for key, value in codec.hashes.items()):
        raise ValueError("Original matched weights required. Use --validation for new weights.")
    if codec.mode != "refined" and codec.k != 128:
        raise ValueError("The unrefined controls in Fig. 1 use K=128.")
    key = {"map": "map_wo", "rd": "rd_wo", "refined": f"ra{codec.k}"}[codec.mode]
    with (REFERENCE / "indoor.csv").open(newline="") as f:
        levels = [float(r["mu"]) for r in csv.DictReader(f) if r["key"] == key and r["mu"]]
    if not levels:
        raise ValueError("Missing validation levels.")
    return levels


def evaluate(codec, x, levels, out):
    """Compute the NMSE only on the receiver output. Save one example per level."""
    sizes = [0] * len(levels)
    errors = np.zeros(len(levels), np.float64)
    hashes = [hashlib.sha256() for _ in levels]
    for start in range(0, len(x), BLOCK):
        samples = x[start:start + BLOCK]
        pre = codec.prefix(samples)
        for i, mu in enumerate(levels):
            payloads, reconstructed = codec.send(pre, mu)
            received = codec.decode(payloads, mu)
            np.testing.assert_array_equal(received, reconstructed)
            if not np.isfinite(received).all():
                raise ArithmeticError("Nonfinite reconstruction.")
            errors[i] += np.square(samples.astype(np.float64) - received).sum()
            for blob in payloads:
                sizes[i] += len(blob)
                # Hash framing for audit only. Length fields are not charged to the rate.
                hashes[i].update(len(blob).to_bytes(4, "big") + blob)
            if start == 0:
                stem = f"point_{i:02d}"
                blob = payloads[0]
                (out / (stem + ".bin")).write_bytes(blob)
                record = dict(mode=codec.mode, k=codec.k, mu=mu, weights=codec.hashes,
                              threads=torch.get_num_threads(), bytes=len(blob),
                              packet_sha256=hashlib.sha256(blob).hexdigest(),
                              reconstruction_sha256=hashlib.sha256(received[0].tobytes()).hexdigest())
                (out / (stem + ".json")).write_text(json.dumps(record, indent=2) + "\n")
    return [dict(mode=codec.mode if mu is not None else "base", k=codec.k, mu=mu,
                 reports=len(x), bits=8. * sizes[i] / len(x), bpc=8. * sizes[i] / (1024 * len(x)),
                 nmse_db=10 * math.log10(errors[i] / len(x)) if errors[i] else -math.inf,
                 stream_sha256=hashes[i].hexdigest()) for i, mu in enumerate(levels)]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--mode", choices=("refined", "rd", "map"), default="refined")
    parser.add_argument("--test", type=Path, required=True)
    policy = parser.add_mutually_exclusive_group(required=True)
    policy.add_argument("--mu", type=float, nargs="+", help="Explicit positive levels for a diagnostic")
    policy.add_argument("--validation", type=Path, help="Calibrate for this model and selection rule")
    policy.add_argument("--paper-grid", action="store_true", help="Use archived validation levels")
    parser.add_argument("--validation-count", type=int, default=1000)
    parser.add_argument("--targets", type=float, nargs="+", help="Target TOTAL bpc on validation")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.targets and not args.validation:
        parser.error("--targets requires --validation.")
    if args.threads < 1:
        parser.error("--threads must be positive.")
    if args.validation and args.validation.resolve() == args.test.resolve():
        parser.error("Keep test and validation splits distinct.")
    if args.mu and not all(math.isfinite(v) and v > 0 for v in args.mu):
        parser.error("Water levels must be positive and finite.")
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("Choose an empty --out directory for each run.")
    torch.set_num_threads(args.threads)
    codec = Codec(args.weights, args.mode)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if args.validation:
        levels, cal = validation_levels(codec, load_csi(args.validation, args.validation_count), args.targets)
        (out / "validation.json").write_text(json.dumps(cal, indent=2) + "\n")
        print("Validation target / achieved", [(r["target"], r["achieved"]) for r in cal["selection"]])
    else:
        levels = args.mu or published_levels(codec, args.weights)
    x = load_csi(args.test, args.limit)
    rows = evaluate(codec, x, [None, *levels], out)
    with (out / "measured.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for row in rows:
        print(f"{row['mode']:7s} K={codec.k}   {row['bpc']:.6f} bpc    {row['nmse_db']:.4f} dB")
    print(f"Verified {len(x) * len(rows)} packets, including base-only packets.")


if __name__ == "__main__":
    main()
