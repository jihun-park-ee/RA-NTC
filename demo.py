"""Exercise all training stages and decode a packet without data or model downloads."""

import argparse
import csv
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import evaluate
import prepare_refiner
import train_joint
import train_refiner


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, help="Keep the synthetic run in a new directory")
    p.add_argument("--components", type=int, choices=(64, 128), default=64)
    args = p.parse_args()
    torch.set_num_threads(2)
    if args.out is not None:
        args.out.mkdir(parents=True, exist_ok=False)
        run(args.out, args.components)
    else:
        with TemporaryDirectory() as tmp:
            run(Path(tmp), args.components)


def run(root, k):
    print("Synthetic interface test only. All weights are learned from random data.", flush=True)
    gen = np.random.default_rng(88)
    for name, n in (("train", 16), ("validation", 4), ("test", 3)):
        x = gen.normal(size=(n, 2, 32, 32)).astype("float32")
        np.save(root / f"{name}.npy", x)
    train, validation = str(root / "train.npy"), str(root / "validation.npy")
    bundle, cache, results = root / "weights", root / "cache", root / "reports"
    book = str(bundle / "dictionary.npz")
    train_joint.main(["--train", train, "--validation", validation, "--out", str(bundle),
                      "--components", str(k), "--bootstrap-epochs", "1", "--pretrain-epochs", "1",
                      "--joint-epochs", "1", "--refit-every", "1", "--anchor-every", "1",
                      "--em-iters", "1", "--validation-count", "4", "--batch-size", "4",
                      "--device", "cpu"])
    # A barely trained base has a very different rate from the paper models.
    prepare_refiner.main(["--base", str(bundle / "base.pt"), "--dictionary", book,
                          "--train", train, "--val", validation, "--out", str(cache),
                          "--mu", "1e-3", "4e-4", "2e-4", "1e-4", "2e-5"])
    train_refiner.main(["--train", str(cache / "train.npz"), "--val", str(cache / "val.npz"),
                        "--dictionary", book, "--levels", str(cache / "levels.json"),
                        "--out", str(bundle), "--epochs", "1", "1", "1",
                        "--batch", "4", "--joint-batch", "2", "--device", "cpu"])
    evaluate.main(["--weights", str(bundle), "--test", str(root / "test.npy"),
                   "--mu", "4e-4", "2e-5", "--out", str(results)])
    with (results / "measured.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 3 or int(rows[-1]["reports"]) != 3:
        raise RuntimeError("Incomplete demo evaluation.")
    subprocess.run([sys.executable, str(Path(__file__).with_name("decode_report.py")),
                    "--weights", str(bundle), "--record", str(results / "point_02.json"),
                    "--out", str(results / "decoded.npy")], check=True)
    print(f"OK. K={k}, CPU training and independent arithmetic decoding completed.")


if __name__ == "__main__":
    main()
