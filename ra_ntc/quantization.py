"""Reverse water-filling, nearest-entropy matching and finite Gaussian tables."""

from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.special import log_ndtr, ndtr
from .arithmetic import CDFBank, TOTAL, quantize_cdf


def _cdf(p):
    """Project the Gaussian masses onto counts >= 1 and round cumulative counts."""
    if len(p) > TOTAL:
        raise ValueError("Alphabet exceeds 16-bit precision.")
    if len(p) == TOTAL:
        return np.arange(TOTAL + 1, dtype=np.uint32)
    scale = TOTAL / p.sum()
    for _ in range(32):
        keep = p * scale > 1
        update = (TOTAL - np.count_nonzero(~keep)) / p[keep].sum()
        if scale == update:
            return quantize_cdf(np.maximum(scale * p, 1.0))
        scale = update
    raise ArithmeticError("Could not discretize probabilities.")


def _centroids(step, m):
    # Positive uniform cells, excluding the outermost cell. Use log differences
    # to avoid subtracting nearly equal CDFs close to 1.
    a = (np.arange(1, m, dtype=np.float64) - 0.5) * step
    b = (np.arange(1, m, dtype=np.float64) + 0.5) * step

    def diff(x, y):
        return np.exp(x + np.log1p(-np.exp(y - x)))

    norm = np.log(np.sqrt(2 * np.pi))
    integral = diff(-0.5 * a**2 - norm, -0.5 * b**2 - norm)
    return integral / diff(log_ndtr(-a), log_ndtr(-b))


class GaussianTable:
    """Table 0 reconstructs zero. Other rows use a uniform core and log tails."""

    def __init__(self):
        file = Path(__file__).resolve().parents[1] / "reference" / "gaussian.csv"
        rates, steps, radii = np.loadtxt(file, skiprows=1, delimiter=",", unpack=True)
        self.rates = np.r_[0., rates]
        self.step = np.r_[1., steps].astype(np.float32)
        self.inner = np.r_[0, radii].astype(np.int64)
        self.maximum = self.inner.copy()
        self.left = np.ones_like(self.rates)
        self.invlog = np.zeros_like(self.rates)
        if len(rates) != 2000 or not np.all(np.diff(self.rates) > 0):
            raise ValueError("Unexpected Gaussian grid.")
        rows, levels = [quantize_cdf([1.0])], [np.zeros(1, np.float32)]
        for i, step in enumerate(steps, 1):
            m, d = self.inner[i], float(self.step[i])
            core = _centroids(step, m)
            left = self.left[i] = (m - 0.5) * d
            bins = min(64, max(12, int(np.ceil(12.0 / d))))
            spacing = np.log(128. / left) / bins
            self.invlog[i] = 1. / spacing
            self.maximum[i] = m + bins - 1
            edges = left * np.exp(spacing * np.arange(bins))
            positive = np.r_[core, edges * np.exp(spacing / 2)]
            levels.append(np.r_[-positive[::-1], 0., positive].astype(np.float32))
            sf = ndtr(-d * (np.arange(m, dtype=np.float64) + 0.5))
            tail = ndtr(-edges)
            p = np.r_[sf[:-1] - sf[1:], tail[:-1] - tail[1:], tail[-1]]
            rows.append(_cdf(np.r_[p[::-1], 1 - 2 * sf[0], p]))
        self.cdfs = CDFBank(rows)
        self.levels = np.concatenate(levels)
        self.start = np.r_[0, np.cumsum(2 * self.maximum + 1)[:-1]]

    def select(self, variance, mu):
        v = np.asarray(variance, np.float64)
        if not np.isfinite(mu) or mu <= 0 or not np.all(np.isfinite(v) & (v > 0)):
            raise ValueError("Expected positive variances and water level.")
        rates = self.rates
        t = 0.5 * np.maximum(0., np.log2(v / float(mu)))
        hi = np.minimum(np.searchsorted(rates, t), len(rates) - 1)
        lo = np.maximum(0, hi - 1)
        return np.where(abs(t - rates[lo]) <= abs(rates[hi] - t), lo, hi).astype(np.int32)

    def symbols(self, values, std, ids):
        z = np.asarray(values, np.float32) / np.asarray(std, np.float32)
        if not np.all(np.isfinite(z)):
            raise ValueError("Invalid normalized coefficient.")
        raw = np.rint(z / self.step[ids])
        m = self.inner[ids]
        outside = (np.abs(raw) >= m) & (ids > 0)
        code = np.clip(raw, -m, m).astype(np.int64)
        if outside.any():
            k = ids[outside]
            a = np.abs(z[outside]).astype(np.float64)
            extra = np.floor(np.log(np.maximum(a / self.left[k], 1.)) * self.invlog[k])
            code[outside] = np.sign(z[outside]) * np.minimum(m[outside] + extra, self.maximum[k])
        return code + self.maximum[ids]

    def reconstruct(self, symbols, std, ids):
        return self.levels[self.start[ids] + symbols] * std


@lru_cache(maxsize=1)
def table():
    return GaussianTable()
