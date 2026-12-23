"""Small CPU fixtures. These tests never load training data or published weights."""
import json

import numpy as np
import pytest
import torch

from ra_ntc.refiner import WaterRefiner, decoder_log_prior, decoder_statistics, load, select_rd
from prepare_refiner import TARGETS, calibrate, main as prepare
from train_refiner import main


@pytest.fixture(autouse=True)
def cpu():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(15)
        yield
    torch.set_num_threads(previous)


def fixture(k=4):
    basis = torch.stack([torch.eye(128).roll(i, dims=1) for i in range(k)])
    eigen = torch.rand(k, 128, dtype=torch.float64) * 1e-5 + 1e-7
    pi = torch.arange(1, k + 1, dtype=torch.float32)
    pi /= pi.sum()
    return torch.randn(2, 16, 128) * 0.02, torch.randn(2, 16, 128) * 0.001, basis, eigen, pi


@pytest.mark.parametrize("k,parameters", [(64, 170050), (128, 274050)])
def test_model_and_decoder(k, parameters):
    h, r, basis, eigen, pi = fixture(k)
    model = WaterRefiner(pi, eigen)
    assert sum(p.numel() for p in model.parameters()) == parameters
    # Exercise nonzero refinements even in the absence of external weights.
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.01 * torch.randn_like(p))
    mu = 3e-6
    ids, v, z, lp = select_rd(h, r, basis, eigen, pi, mu, model)
    prior = decoder_log_prior(h, pi, mu, model)
    decoded, prior_after = decoder_statistics(h, ids, eigen, pi, mu, model)
    assert ids.shape == (2, 16) and z.shape == v.shape == h.shape
    assert torch.equal(v, decoded) and torch.equal(lp, prior) and torch.equal(lp, prior_after)
    torch.testing.assert_close(lp.exp().sum(-1), torch.ones_like(ids).float())
    assert torch.isfinite(v).all() and (v > 0).all()


def test_water_floor_and_map_limit():
    h, r, basis, eigen, pi = fixture()
    for mu in (1e-9, 5e-6):
        ids, v, z, lp = select_rd(h, r, basis, eigen, pi, mu)
        all_z = torch.einsum("bsm,kmi->bski", r.double(), basis.double())
        u = eigen.clamp_min(mu)
        costs = 0.5 * ((u / mu).log() + all_z.square() / u).sum(-1) - lp.double()
        assert torch.equal(ids, costs.argmin(-1))
        assert torch.equal(v, eigen[ids])
        torch.testing.assert_close(z, torch.einsum("bsm,bsmi->bsi", r, basis[ids]))
    low_mu = select_rd(h, r, basis, eigen, pi, 1e-9)[0]
    assert torch.equal(low_mu, select_rd(h, r, basis, eigen, pi, 5e-6, map_mode=True)[0])
    with pytest.raises(ValueError):
        select_rd(h, r, basis, eigen, pi, 0.0)


def test_training(tmp_path):
    h, r, basis, eigen, pi = fixture()
    out = tmp_path / "trained"
    np.savez(tmp_path / "book.npz", component_bases=basis.numpy(),
             component_eigenvalues=eigen.numpy(), component_priors=pi.numpy())
    np.savez(tmp_path / "t.npz", h=h.numpy(), r=r.numpy())
    np.savez(tmp_path / "v.npz", h=-h[:1].numpy(), r=r[:1].numpy())
    main(["--train", str(tmp_path / "t.npz"), "--val", str(tmp_path / "v.npz"),
          "--dictionary", str(tmp_path / "book.npz"), "--out", str(out),
          "--mu", "1e-5", "5e-6", "1e-6", "5e-7", "1e-7", "--device", "cpu",
          "--epochs", "1", "1", "1", "--batch", "2", "--joint-batch", "2"])
    rows = [json.loads(s) for s in (out / "training.jsonl").read_text().splitlines()]
    for stage, filename in (("pi", "prior.pt"), ("nu", "variance.pt"), ("joint", "refiner.pt")):
        model = load(out / filename)
        state = torch.load(out / filename, map_location="cpu", weights_only=True)
        assert state["val"] == min(item["validation"] for item in rows if item["stage"] == stage)
        ids, v, _, lp = select_rd(h, r, basis, eigen, pi, 1e-6, model)
        decoded, shared = decoder_statistics(h, ids, eigen, pi, 1e-6, model)
        assert torch.equal(v, decoded) and torch.equal(lp, shared)


def test_training_calibration():
    from ra_ntc.quantization import table

    rng = torch.Generator().manual_seed(81)
    eig = torch.rand(4, 128, dtype=torch.float64, generator=rng) * 1e-5 + 1e-7
    book = (torch.eye(128).repeat(4, 1, 1), eig, torch.full((4,), 0.25, dtype=torch.float64))
    residual = torch.randn(16, 16, 128, generator=rng) * 0.002
    rows = calibrate(residual, 0.19, book, table())
    np.testing.assert_allclose([row["bpc"] for row in rows], TARGETS, atol=0.005)
    assert np.all(np.diff([row["mu"] for row in rows]) < 0)


def test_preparation_to_training(tmp_path):
    from training.ntc import BaseNTC

    _, _, basis, eigen, pi = fixture()
    book, base = tmp_path / "book.npz", tmp_path / "base.pt"
    torch.save(BaseNTC().state_dict(), base)
    np.savez(book, component_bases=basis.numpy(), component_eigenvalues=eigen.numpy(),
             component_priors=pi.numpy())
    for name in ("train", "val"):
        np.save(tmp_path / (name + ".npy"), torch.randn(2, 2, 32, 32).numpy())
    cache = tmp_path / "cache"
    prepare(["--base", str(base), "--dictionary", str(book),
             "--train", str(tmp_path / "train.npy"), "--val", str(tmp_path / "val.npy"),
             "--mu", "1e-5", "5e-6", "1e-6", "5e-7", "1e-7", "--out", str(cache)])
    out = tmp_path / "model"
    main(["--train", str(cache / "train.npz"), "--val", str(cache / "val.npz"),
          "--dictionary", str(book), "--levels", str(cache / "levels.json"),
          "--out", str(out), "--epochs", "1", "1", "1", "--device", "cpu"])
    assert load(out / "refiner.pt").stage == "nu"
