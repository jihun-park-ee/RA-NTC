"""CPU reference encoder and self-contained receiver for one CSI report per packet."""

from dataclasses import dataclass
from pathlib import Path
import copy
import hashlib
import numpy as np
import torch

from . import arithmetic as ac
from . import refiner as rd
from .base import BaseCodec, BLOCK
from .data import dictionary, image, segments
from .quantization import table


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class Prefix:
    states: list
    h: torch.Tensor
    residual: torch.Tensor


def _pad(x):
    """Match the context batch shape even for a packet decoded in isolation."""
    if not 1 <= len(x) <= BLOCK:
        raise ValueError(f"Expected between 1 and {BLOCK} reports.")
    out = x.new_zeros((BLOCK, *x.shape[1:]))
    out[:len(x)] = x
    return out


class Codec:
    """Share weights, mode and mu between endpoints. Set mu=None for base only."""

    def __init__(self, weights, mode="refined"):
        if mode not in {"rd", "refined", "map"}:
            raise ValueError("Expected refined, rd or map.")
        root = Path(weights)
        self.mode = mode
        files = ["base.pt", "dictionary.npz"]
        if mode == "refined":
            files.append("refiner.pt")
        self.hashes = {name: digest(root / name) for name in files}
        self.base = BaseCodec(root / "base.pt")
        self.basis, self.eigen, self.pi = dictionary(root / "dictionary.npz")
        self.k = len(self.pi)
        self.net = None
        if mode == "refined":
            self.net = rd.load(root / "refiner.pt")
            if self.k < 4 or self.net.stage != "nu":
                raise ValueError("Expected both refiner branches and K >= 4.")
            p = self.pi.float().clamp_min(1e-30)
            if (self.net.lv0.shape != self.eigen.shape or
                    not torch.allclose(self.net.lv0, self.eigen.float().log(), atol=1e-5) or
                    not torch.allclose(self.net.lp0, (p / p.sum()).log(), atol=1e-5)):
                raise ValueError("Refiner and residual dictionary do not match.")
        self.q = table()

    @torch.inference_mode()
    def prefix(self, samples):
        """Keep the arithmetic interval open for all subsequent residual symbols."""
        if not 0 < len(samples) <= BLOCK:
            raise ValueError(f"Use at most {BLOCK} reports per block.")
        streams = [ac.Encoder() for _ in samples]
        y = self.base.encode(samples, streams)
        x0 = torch.from_numpy(y.x_hat)
        x = torch.as_tensor(samples, dtype=torch.float32)
        return Prefix(streams, _pad(segments(x0)), _pad(segments(x - x0)))

    def _synthesize(self, h, labels, std, ids, symbols):
        rec = torch.from_numpy(self.q.reconstruct(symbols, std, ids)).reshape(-1, 128, 1)
        y = torch.bmm(self.basis[labels.reshape(-1)], rec)
        return image(h + y.reshape_as(h)).numpy()

    @torch.inference_mode()
    def send(self, prefix, mu):
        """Encode from a reusable prefix, returning payloads and the UE reconstruction."""
        streams = [copy.deepcopy(s) for s in prefix.states]
        n = len(streams)
        if mu is None:
            return [s.finish() for s in streams], image(prefix.h[:n]).numpy()
        labels, var, coeff, lp = rd.select_rd(
            prefix.h, prefix.residual, self.basis, self.eigen, self.pi, mu,
            refiner=self.net, map_mode=self.mode == "map",
        )
        labels, var = labels[:n], var[:n]
        cdf = ac.quantize_cdf(lp[:n].exp().numpy())
        ids = self.q.select(var.numpy(), mu)
        std = var.float().sqrt().numpy()
        symbols = self.q.symbols(coeff[:n].numpy(), std, ids)
        for i, encoder in enumerate(streams):
            encoder.write(labels[i].numpy(), cdf[i])
            active = ids[i] > 0
            encoder.write(symbols[i][active], self.q.cdfs, ids[i][active])
        est = self._synthesize(prefix.h[:n], labels, std, ids, symbols)
        return [s.finish() for s in streams], est

    @torch.inference_mode()
    def decode(self, packets, mu):
        """Decode without source CSI, encoder decisions or ground-truth residuals."""
        if not 0 < len(packets) <= BLOCK:
            raise ValueError(f"Use at most {BLOCK} reports per block.")
        readers = [ac.Decoder(p) for p in packets]
        base = self.base.decode(readers).x_hat
        if mu is None:
            return base
        n = len(readers)
        h = _pad(segments(torch.from_numpy(base)))
        lp = rd.decoder_log_prior(h, self.pi, mu, self.net)
        cdf = ac.quantize_cdf(lp[:n].exp().numpy())
        labels = torch.from_numpy(np.stack([r.read(cdf[i]) for i, r in enumerate(readers)])).long()
        var, _ = rd.decoder_statistics(h, _pad(labels), self.eigen, self.pi, mu, self.net)
        var = var[:n]
        ids = self.q.select(var.numpy(), mu)
        std = var.float().sqrt().numpy()
        symbols = np.zeros_like(ids)
        for i, reader in enumerate(readers):
            active = ids[i] > 0
            symbols[i][active] = reader.read(self.q.cdfs, ids[i][active])
        return self._synthesize(h[:n], labels, std, ids, symbols)

    def encode(self, samples, mu):
        """Write a list of independent packets for up to BLOCK samples."""
        return self.send(self.prefix(samples), mu)[0]
