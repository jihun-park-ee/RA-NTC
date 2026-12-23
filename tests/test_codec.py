"""Exercise the full CPU path with synthetic CSI, including an isolated receiver."""

import hashlib
import json
import numpy as np
import pytest
from scipy.io import savemat
import torch

from decode_report import main as decode
from evaluate import main as evaluate, validation_levels
from ra_ntc.codec import Codec
from ra_ntc.data import image, load_csi, segments
from ra_ntc.quantization import table
from ra_ntc.refiner import WaterRefiner
from training.ntc import BaseNTC


def test_permutation(tmp_path):
    # Real and imaginary parts are in different physical segments.
    flat = np.arange(2048, dtype="float64")[None, :]
    stored = flat.reshape(-1, 32, 32, 2).transpose(0, 3, 2, 1)
    savemat(tmp_path / "a.mat", {"HT": flat})
    savemat(tmp_path / "b.mat", {"HT": stored})
    np.testing.assert_array_equal(load_csi(tmp_path / "a.mat"), load_csi(tmp_path / "b.mat"))
    x = torch.from_numpy(stored)
    h = segments(x)
    assert torch.equal(x, image(h))
    assert torch.equal(h.sort(-1).values, torch.from_numpy(flat).reshape(1, 16, 128))


def test_quantizer():
    q = table()
    assert len(q.rates) == 2001
    np.testing.assert_array_equal(q.select([0.5, 1., 2.], 1.)[:2], [0, 0])
    idx = np.array([0, 200, 500, 1600, 2000], dtype=int)
    unit = np.ones(len(idx), np.float32)
    values = np.array([100., -50., 50., 1., 0.], np.float32)
    codes = q.symbols(values, unit, idx)
    rec = q.reconstruct(codes, unit, idx)
    assert rec[0] == 0 and rec[1] < -40 and rec[2] > 40 and abs(rec[3] - 1.) < .02
    assert np.all((0 <= codes) & (codes <= 2 * q.maximum[idx]))
    assert np.all(q.cdfs.data[q.cdfs.offsets[:-1]] == 0)
    assert np.all(q.cdfs.data[q.cdfs.offsets[1:] - 1] == 65536)


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    root = tmp_path_factory.mktemp("inference")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(6)
        torch.save({"model": BaseNTC().state_dict()}, root / "base.pt")
        k = 64
        pi = torch.ones(k) / k
        eig = 1e-5 + 0.001 * torch.rand(k, 128)
        bases = torch.linalg.qr(torch.randn(k, 128, 128)).Q
        net = WaterRefiner(pi, eig)
        with torch.no_grad():
            for p in net.parameters():
                p.add_(torch.randn_like(p) * 0.02)
        np.savez(root / "dictionary.npz", component_bases=bases.numpy(),
                 component_priors=pi.numpy(), component_eigenvalues=eig.numpy())
        torch.save({"format": "water_film_v1", "stage": "nu", "model": net.state_dict()},
                   root / "refiner.pt")
        np.save(root / "test.npy", torch.randn(3, 2, 32, 32).numpy())
    return root


@pytest.mark.parametrize("mode", ["map", "rd", "refined"])
def test_roundtrip(mode, bundle):
    model = Codec(bundle, mode)
    x = load_csi(bundle / "test.npy")
    prefix = model.prefix(x)
    for mu in (None, 2e-4, 2e-6):
        blobs, pred = model.send(prefix, mu)
        np.testing.assert_array_equal(model.decode(blobs, mu), pred)
        np.testing.assert_array_equal(model.decode([blobs[-1]], mu)[0], pred[-1])


def test_endpoints(bundle, tmp_path):
    out = tmp_path / "eval"
    evaluate(["--weights", str(bundle), "--mu", "0.00012",
              "--test", str(bundle / "test.npy"), "--out", str(out)])
    rec = out / "point_01.json"
    inputs = ["--weights", str(bundle), "--record", str(rec), "--out", str(out / "decoded.npy")]
    decode(inputs)
    digest = hashlib.sha256(np.load(out / "decoded.npy").tobytes()).hexdigest()
    assert digest == json.loads(rec.read_text())["reconstruction_sha256"]
    rec.with_suffix(".bin").write_bytes(b"invalid")
    with pytest.raises(ValueError, match="integrity"):
        decode(inputs)


def test_map_extends_low_rate_bracket():
    class Dummy:
        mode = "map"

        def prefix(self, samples):
            return len(samples)

        def send(self, n, mu):
            extra = 0 if mu is None else min(400, int(0.008 / mu))
            return [bytes(25 + extra)] * n, None

    levels, cal = validation_levels(Dummy(), np.zeros(3), [0.3203125])
    assert levels[0] > 3e-4
    assert abs(cal["selection"][0]["achieved"] - .3203125) <= 1 / 128
    with pytest.raises(ValueError, match="outside measured range"):
        validation_levels(Dummy(), np.zeros(3), [8.0])
