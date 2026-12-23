"""Check the owner export path on generated, disposable inputs only."""
import hashlib
import json
import pickle

import pytest

import export_weights


def test_unknown_files_are_rejected_before_parsing(tmp_path):
    raw = tmp_path / "unverified"
    raw.write_bytes(b"invalid file")
    out = tmp_path / "weights"
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        export_weights.export(128, raw, raw, raw, out)
    assert not out.exists()


@pytest.mark.parametrize("k", (64, 128))
def test_weights_round_trip(tmp_path, monkeypatch, k):
    import numpy as np
    import torch
    from ra_ntc.base import BaseCodec
    from ra_ntc.refiner import WaterRefiner, load
    from training.ntc import BaseNTC

    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    profile = json.loads(export_weights.RECEIPTS.read_text(encoding="utf-8"))[f"k{k}"]
    base, book, tuned = [tmp_path / name for name in ("source.pt", "source.pkl", "tuned.pt")]
    private = "not_for_export"
    net = BaseNTC().eval()
    state = net.state_dict()
    state[private] = torch.ones(4)
    torch.save({"epoch": profile["joint_epoch"], "model": state, "args": private}, base)
    pi = np.full(k, 1 / k)
    eigen = np.full((k, 128), 1e-5)
    basis = np.repeat(np.eye(128)[None], k, axis=0)
    codebook = {
        "component_bases": basis,
        "component_priors": pi,
        "component_eigenvalues": eigen,
        "component_means": np.zeros_like(eigen),
        "unrelated": private,
    }
    book.write_bytes(pickle.dumps({"codebook": codebook}, protocol=5))
    ref = WaterRefiner(pi, eigen)
    ref_state = ref.state_dict()
    ref_state[private] = torch.ones(1)
    torch.save(
        {
            "model": ref_state,
            "format": "water_film_v1",
            "stage": "nu",
            "method": "hard4",
            "epoch": profile["finetune_epoch"],
            "theta": profile["training_mu"],
            "notes": private,
            "pair": {"ntc": digest(base), "dic": digest(book)},
        },
        tuned,
    )
    profile["sha256"] = {
        "base": digest(base),
        "dictionary": digest(book),
        "refiner": digest(tuned),
    }
    manifest = tmp_path / "fixture.json"
    manifest.write_text(json.dumps({f"k{k}": profile}), encoding="utf-8")
    monkeypatch.setattr(export_weights, "RECEIPTS", manifest)
    out = tmp_path / "inference"
    exported = export_weights.export(k, base, book, tuned, out)
    for name, expected in exported["sha256"].items():
        assert digest(out / name) == expected
        assert private.encode() not in (out / name).read_bytes()
    codec = BaseCodec(out / "base.pt")
    restored = load(out / "refiner.pt")
    assert set(codec.model.state) == set(net.state_dict())
    for name, tensor in ref.state_dict().items():
        assert torch.equal(tensor, restored.state_dict()[name])
    with np.load(out / "dictionary.npz", allow_pickle=False) as z:
        assert set(z) == {"component_bases", "component_priors", "component_eigenvalues"}
        assert np.array_equal(z["component_bases"], basis)
    with pytest.raises(FileExistsError):
        export_weights.export(k, base, book, tuned, out)
    pair = tmp_path / "unrefined"
    exported_pair = export_weights.export(k, base, book, None, pair)
    assert set(exported_pair["sha256"]) == {"base.pt", "dictionary.npz"}
    assert set(exported_pair["source_sha256"]) == {"base", "dictionary"}
    assert not (pair / "refiner.pt").exists()
