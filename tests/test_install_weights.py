"""Use a tiny fixture to exercise the installer without downloading weights."""
from hashlib import sha256
import json
from zipfile import ZipFile

import pytest

import install_weights as iw


@pytest.mark.parametrize("k", [64, 128])
def test_install(tmp_path, monkeypatch, k):
    reference = iw.REFERENCE
    src = json.loads((reference / "checkpoints.json").read_text(encoding="utf-8"))
    key = f"k{k}"
    name = f"RA-NTC-K{k}.zip"
    public = json.loads((reference / "bundles.json").read_text(encoding="utf-8"))[name]
    assert public["k"] == k and public["bytes"] > 0
    assert len(bytes.fromhex(public["sha256"])) == 32
    monkeypatch.setattr(iw, "REFERENCE", tmp_path)
    (tmp_path / "checkpoints.json").write_text(json.dumps(src))
    root = tmp_path / "models"
    archive = tmp_path / name
    raw = {f: f.encode() for f in iw.FILES}

    def create(changed):
        record = dict(k=k, source_sha256=src[key]["sha256"],
                      sha256={f: sha256(b).hexdigest() for f, b in raw.items()})
        with ZipFile(archive, "w") as z:
            for f, b in raw.items():
                z.writestr(f"weights/{key}/{f}", b + changed)
            z.writestr(f"weights/{key}/manifest.json", json.dumps(record))
        spec = dict(sha256=sha256(archive.read_bytes()).hexdigest(), bytes=archive.stat().st_size, k=k)
        (tmp_path / "bundles.json").write_text(json.dumps({name: spec}))

    create(b"changed")
    with pytest.raises(ValueError, match="mismatch for base.pt"):
        iw.install(archive, root)
    assert not (root / key).exists()
    create(b"")
    clean = archive.read_bytes()
    archive.write_bytes(clean[:-1] + bytes([clean[-1] ^ 1]))
    with pytest.raises(ValueError, match="mismatch for RA-NTC"):
        iw.install(archive, root)
    assert not (root / key).exists()
    archive.write_bytes(clean)
    out = iw.install(archive, root)
    assert out == root / key
    assert {f: (out / f).read_bytes() for f in raw} == raw
    with pytest.raises(FileExistsError):
        iw.install(archive, root)


def test_pretrained(tmp_path, monkeypatch):
    name = "ntc_lambda2.pt"
    spec = json.loads((iw.REFERENCE / "bundles.json").read_text(encoding="utf-8"))[name]
    assert "k" not in spec and spec["bytes"] > 0
    assert len(bytes.fromhex(spec["sha256"])) == 32
    monkeypatch.setattr(iw, "REFERENCE", tmp_path)
    src, root = tmp_path / name, tmp_path / "weights"
    raw = b"example"
    record = {name: {"sha256": sha256(raw).hexdigest(), "bytes": len(raw)}}
    (tmp_path / "bundles.json").write_text(json.dumps(record))
    src.write_bytes(b"changed")
    with pytest.raises(ValueError, match="mismatch"):
        iw.install(src, root)
    assert not root.exists()
    src.write_bytes(raw)
    assert iw.install(src, root).read_bytes() == raw
    with pytest.raises(FileExistsError):
        iw.install(src, root)
