"""Verify and install an offline RA-NTC release file without loading PyTorch."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

REFERENCE = Path(__file__).resolve().parent / "reference"
FILES = ("base.pt", "dictionary.npz", "refiner.pt")


def install(archive, root=Path("weights")):
    """Use the checksums shipped with this source revision, never a remote manifest."""
    archive = Path(archive)
    entries = json.loads((REFERENCE / "bundles.json").read_text(encoding="utf-8"))
    if archive.name not in entries:
        raise ValueError(f"Expected one of {sorted(entries)}")
    spec = entries[archive.name]
    k = spec.get("k")
    dest = Path(root) / (archive.name if k is None else f"k{k}")
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(f"Choose a fresh --root. Already exists: {dest}")
    if archive.stat().st_size != spec["bytes"]:
        raise ValueError(f"Unexpected file size for {archive.name}. Check your download.")
    data = archive.read_bytes()
    if sha256(data).hexdigest() != spec["sha256"]:
        raise ValueError(f"SHA-256 mismatch for {archive.name}. Check your download.")
    if k is None:
        dest.parent.mkdir(exist_ok=True, parents=True)
        with dest.open("xb") as fp:
            fp.write(data)
        return dest

    sources = json.loads((REFERENCE / "checkpoints.json").read_text(encoding="utf-8"))
    prefix = f"weights/k{k}/"
    with ZipFile(BytesIO(data)) as z:
        expected = [prefix + n for n in (*FILES, "manifest.json")]
        if sorted(z.namelist()) != sorted(expected):
            raise ValueError("Unexpected files in archive.")
        metadata = z.read(prefix + "manifest.json")
        record = json.loads(metadata)
        if record["k"] != k or record["source_sha256"] != sources[f"k{k}"]["sha256"]:
            raise ValueError("Original checkpoint digests do not match this model.")
        dest.parent.mkdir(exist_ok=True, parents=True)
        with TemporaryDirectory(dir=dest.parent) as tmp:
            folder = Path(tmp) / "bundle"
            folder.mkdir()
            for name in FILES:
                content = z.read(prefix + name)
                if sha256(content).hexdigest() != record["sha256"][name]:
                    raise ValueError(f"SHA-256 mismatch for {name}")
                (folder / name).write_bytes(content)
            (folder / "manifest.json").write_bytes(metadata)
            folder.rename(dest)
    return dest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path, help="ntc_lambda2.pt, RA-NTC-K64.zip or RA-NTC-K128.zip")
    p.add_argument("--root", type=Path, default=Path("weights"), help="Destination for the NTC file or model folders")
    args = p.parse_args()
    print(f"Verified and installed {install(args.archive, args.root)}")
