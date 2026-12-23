"""Decode an example report in a separate process without a CSI file."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from ra_ntc.codec import Codec


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", required=True, type=Path)
    p.add_argument("--record", required=True, type=Path, help="point_XX.json from evaluate.py")
    p.add_argument("--out", required=True, type=Path, help="Output reconstruction in .npy format")
    args = p.parse_args(argv)
    meta = json.loads(args.record.read_text())
    blob = args.record.with_suffix(".bin").read_bytes()
    if len(blob) != meta["bytes"] or hashlib.sha256(blob).hexdigest() != meta["packet_sha256"]:
        raise ValueError("Packet failed integrity check.")
    torch.set_num_threads(meta["threads"])
    codec = Codec(args.weights, meta["mode"])
    if codec.hashes != meta["weights"]:
        raise ValueError("Model mismatch.")
    x = codec.decode([blob], meta["mu"])[0]
    if hashlib.sha256(x.tobytes()).hexdigest() != meta["reconstruction_sha256"]:
        raise ValueError("Reconstruction mismatch. Check CPU kernels, versions and weights.")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.out, x, allow_pickle=False)
    print(f"Verified {len(blob)}-byte packet and reconstructed shape {x.shape}.")


if __name__ == "__main__":
    main()
