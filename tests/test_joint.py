"""CPU checks on synthetic data. No paper weights are needed."""
import math

import numpy as np
import pytest
import torch

from ra_ntc.base_model import Transforms
from ra_ntc.data import dictionary, segments
from training.gmm import fit_em, ResidualGMM
from training.ntc import BaseNTC
from train_joint import main, save_ntc


@pytest.fixture(autouse=True)
def single_thread():
    before = torch.get_num_threads()
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        torch.set_num_threads(1)
        try:
            yield
        finally:
            torch.set_num_threads(before)


def test_ntc_state_and_straight_through(tmp_path):
    model = BaseNTC().eval()
    x = torch.randn(2, 2, 32, 32) / 45
    estimate, rate = model(x)
    save_ntc(tmp_path / "base.pt", model, 0)
    codec = Transforms(tmp_path / "base.pt")
    y, z = codec.analyze(x)
    _, means = codec.hyper_synthesis(z + codec.median)
    decoded = codec.synthesize(torch.round(y - means) + means)
    torch.testing.assert_close(estimate, decoded)
    assert rate.item() > 0
    model.train()
    output, _ = model(x)
    torch.testing.assert_close(output, estimate)
    output.square().mean().backward()
    assert model.ga.patch_embed.proj.weight.grad.norm() > 0
    model.auxiliary_loss().backward()
    assert model.entropy_bottleneck.quantiles.grad.norm() > 0


def test_mixture_likelihood_and_anchor():
    sample = torch.randn(16, 2, 4, requires_grad=True)
    gmm = ResidualGMM(*fit_em(sample.detach().flatten(0, 1), 2, "cpu", iterations=2, chunk=5))
    with torch.no_grad():
        gmm.raw.normal_(0, 0.02)
    cov = gmm.covariance().detach()
    normal = torch.distributions.MultivariateNormal(
        torch.zeros(2, 4), covariance_matrix=cov + torch.eye(4) * 5e-7
    )
    lp = torch.logsumexp(normal.log_prob(sample.unsqueeze(-2)) + gmm.prior().log(), dim=-1)
    expected = -lp.sum() / (sample.numel() / 2 * math.log(2))
    value = gmm(sample)
    torch.testing.assert_close(value, expected)
    value.backward()
    for x in (sample, gmm.raw, gmm.logits):
        assert x.grad.isfinite().all() and x.grad.norm() > 0
    gmm.refresh()
    torch.testing.assert_close(cov, gmm.covariance())
    assert torch.count_nonzero(gmm.raw) == 0


def test_joint_cli(tmp_path):
    rng = np.random.default_rng(88)
    for name, n in (("train", 8), ("validation", 2)):
        np.save(tmp_path / f"{name}.npy", rng.normal(size=(n, 2, 32, 32)).astype("float32"))
    out = tmp_path / "run"
    main(["--train", str(tmp_path / "train.npy"), "--validation", str(tmp_path / "validation.npy"),
          "--validation-count", "2", "--components", "64", "--joint-epochs", "1",
          "--refit-every", "1", "--em-iters", "1", "--batch-size", "4", "--anchor-every", "1",
          "--bootstrap-epochs", "1", "--pretrain-epochs", "1", "--device", "cpu",
          "--out", str(out)])
    assert (out / "history.jsonl").read_text().count('"stage": "selection"') == 2
    assert sorted(p.name for p in out.rglob("*.pt")) == ["base.pt", "pretrained.pt"]
    assert Transforms(out / "base.pt").width == 48
    basis, v, p = dictionary(out / "dictionary.npz")
    assert basis.shape == (64, 128, 128)
    assert (v > 0).all() and (p > 0).all()

