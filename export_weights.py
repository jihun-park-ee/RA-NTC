"""Convert an authenticated original TVT model triplet to inference-only files."""

import argparse
import hashlib
import io
import json
import pickle
from pathlib import Path
from tempfile import TemporaryDirectory


RECEIPTS = Path(__file__).resolve().parent / "reference" / "checkpoints.json"


def _authenticated_bytes(path, expected):
    # Deserialize the same bytes that were checked, even if path is replaced.
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(
            f"SHA-256 mismatch for {path}. Supply the original TVT files for this K."
        )
    return raw


class _NumericReader(pickle.Unpickler):
    """Read NumPy arrays in the original, hash-checked training dictionary."""

    def find_class(self, module, name):
        import numpy as np

        module = module.replace("numpy._core", "numpy.core")
        if (module, name) not in {
            ("numpy", "dtype"),
            ("numpy", "ndarray"),
            ("numpy.core.numeric", "_frombuffer"),
            ("numpy.core.multiarray", "_reconstruct"),
            ("numpy.core.multiarray", "scalar"),
        }:
            raise pickle.UnpicklingError("Unsupported object in numeric dictionary")
        if int(np.__version__.split(".")[0]) >= 2:
            module = module.replace("numpy.core", "numpy._core")
        return super().find_class(module, name)


def _dictionary(raw, k, base_hash):
    import numpy as np

    book = _NumericReader(io.BytesIO(raw)).load()["codebook"]
    linked = book.get("progressive_metadata", {}).get("ntc_checkpoint_sha256")
    if linked and linked != base_hash:
        raise ValueError("Dictionary does not match this NTC.")
    if np.any(np.asarray(book["component_means"]) != 0):
        raise ValueError("Expected a zero-mean dictionary.")
    arrays = {}
    for key, shape in (
        ("component_bases", (k, 128, 128)),
        ("component_priors", (k,)),
        ("component_eigenvalues", (k, 128)),
    ):
        values = np.asarray(book[key], dtype=np.float64)
        if values.shape != shape or not np.isfinite(values).all():
            raise ValueError(f"Invalid array {key}")
        arrays[key] = values
    pi, eigen = arrays["component_priors"], arrays["component_eigenvalues"]
    if not np.isclose(pi.sum(), 1.0) or min(pi.min(), eigen.min()) <= 0:
        raise ValueError("Invalid prior or variances.")
    bases = arrays["component_bases"]
    if not np.allclose(bases.transpose(0, 2, 1) @ bases, np.eye(128), atol=2e-5):
        raise ValueError("Non-orthogonal KLT basis.")
    return arrays


def _inference_tensors(state, template):
    import torch

    result = {}
    for name, example in template.state_dict().items():
        if name == "entropy_bottleneck.target":
            # Retain the public entropy model constant for strict state loading.
            result[name] = example.clone()
            continue
        tensor = state.get(name)
        if not isinstance(tensor, torch.Tensor) or not torch.isfinite(tensor).all():
            raise ValueError(f"Missing or invalid parameter {name}")
        if tensor.shape != example.shape:
            if name.endswith(".bound") and tensor.numel() == example.numel() == 1:
                tensor = tensor.reshape_as(example)
            else:
                raise ValueError(f"Unexpected shape for {name}")
        # Clone even contiguous views to discard unrelated backing storage.
        result[name] = tensor.detach().cpu().contiguous().clone()
    return result


def _convert(inputs, destination, k, profile):
    import numpy as np
    import torch

    from ra_ntc.base_model import Transforms
    from ra_ntc.refiner import WaterRefiner, load
    from training.ntc import BaseNTC

    hashes = profile["sha256"]
    arrays = _dictionary(inputs["dictionary"], k, hashes["base"])
    base = torch.load(io.BytesIO(inputs["base"]), map_location="cpu", weights_only=True)
    if int(base["epoch"]) != profile["joint_epoch"]:
        raise ValueError("Unexpected NTC epoch.")
    ntc = _inference_tensors(base["model"], BaseNTC())
    torch.save({"model": ntc}, destination / "base.pt")
    np.savez_compressed(destination / "dictionary.npz", **arrays)
    Transforms(destination / "base.pt")
    if "refiner" not in inputs:
        return {name: hashlib.sha256((destination / name).read_bytes()).hexdigest()
                for name in ("base.pt", "dictionary.npz")}
    ref = torch.load(io.BytesIO(inputs["refiner"]), map_location="cpu", weights_only=True)
    if (
        ref["format"] != "water_film_v1"
        or ref["stage"] != "nu"
        or ref["method"] != "hard4"
        or ref["epoch"] != profile["finetune_epoch"]
        or ref["theta"] != profile["training_mu"]
        or ref["pair"] != {"ntc": hashes["base"], "dic": hashes["dictionary"]}
    ):
        raise ValueError("Incompatible refiner provenance or training levels.")

    refiner = WaterRefiner(arrays["component_priors"], arrays["component_eigenvalues"])
    weights = _inference_tensors(ref["model"], refiner)
    for name in ("lp0", "lv0"):
        if not torch.allclose(weights[name], getattr(refiner, name), atol=2e-5):
            raise ValueError("Refiner and dictionary disagree on prior or spectrum.")
    torch.save(
        {"format": "water_film_v1", "stage": "nu", "model": weights},
        destination / "refiner.pt",
    )

    # Require the release loaders to consume both newly serialized models.
    load(destination / "refiner.pt")
    with np.load(destination / "dictionary.npz", allow_pickle=False) as saved:
        if any(not np.array_equal(saved[name], value) for name, value in arrays.items()):
            raise ValueError("Dictionary values changed during export.")
    names = ("base.pt", "dictionary.npz", "refiner.pt")
    return {name: hashlib.sha256((destination / name).read_bytes()).hexdigest() for name in names}


def export(k, base, dictionary, refiner, out):
    """Fail closed on unknown source files and leave existing bundles intact."""
    out = Path(out)
    if out.exists():
        raise FileExistsError(f"Choose a new destination. Already exists: {out}")
    profile = json.loads(RECEIPTS.read_text(encoding="utf-8"))[f"k{k}"]
    sources = {"base": base, "dictionary": dictionary}
    if refiner is not None:
        sources["refiner"] = refiner
    inputs = {
        name: _authenticated_bytes(path, profile["sha256"][name])
        for name, path in sources.items()
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as staging:
        bundle = Path(staging) / "bundle"
        bundle.mkdir()
        hashes = _convert(inputs, bundle, k, profile)
        metadata = {"k": k, "source_sha256": {name: profile["sha256"][name] for name in sources},
                    "sha256": hashes}
        (bundle / "manifest.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )
        bundle.rename(out)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", required=True, type=int, choices=(64, 128))
    parser.add_argument("--base", required=True, type=Path, help="Original NTC checkpoint (.pt)")
    parser.add_argument(
        "--dictionary", required=True, type=Path, help="Original paired GMM (.pkl)"
    )
    parser.add_argument("--refiner", type=Path, help="Jointly fine-tuned hard4.pt. Omit for an unrefined pair.")
    parser.add_argument("--out", type=Path, help="New folder, default weights/k{K}")
    args = parser.parse_args()
    destination = args.out or Path("weights") / f"k{args.k}"
    result = export(args.k, args.base, args.dictionary, args.refiner, destination)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
