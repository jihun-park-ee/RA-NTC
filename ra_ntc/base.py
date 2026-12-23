"""Independent, decodable NTC reports for RA-NTC and NTC Multi-Rate.

The caller supplies one arithmetic state per CSI. States remain open after the
base so the residual can follow without a byte boundary or extra length field.
The model, operating point and implementation are shared by sender and receiver.
Only the coding CDF uses a log-scale table. The original quantization rules,
synthesis transform and continuous probability estimates use full precision.
"""

from dataclasses import dataclass
from functools import lru_cache
import operator
from pathlib import Path

import numpy as np
from scipy.special import ndtr
import torch

from .arithmetic import quantize_cdf
from .base_model import Transforms


# Fixed tensor shapes make the CPU kernels independent of external batch size.
BLOCK = 16
_LOG_STEPS = 1024
_Z_INDEX = np.repeat(np.arange(32, dtype=np.int32), 4)
_Z_RADIUS = 63


@dataclass
class BaseBatch:
    """Per-report reconstructions, integer symbols and ideal model bit counts."""

    x_hat: np.ndarray
    z: np.ndarray
    y: np.ndarray
    bits_z: np.ndarray
    bits_y: np.ndarray

    @property
    def bits(self) -> np.ndarray:
        return self.bits_z + self.bits_y


def _pack(stream, data, table, rows, radius):
    """Code in-range indices followed by signed Elias gamma escapes, in order."""
    flat = np.asarray(data, dtype=np.int64).ravel()
    escaped = np.abs(flat) > radius
    codes = np.where(escaped, 2 * radius + 1, flat + radius)
    stream.write(codes.astype(np.int32), table, rows)
    for value in flat[escaped]:
        stream.write_bit(int(value < 0))
        n = abs(int(value)) - radius
        # Elias gamma: floor(log2(n)) zeroes, then the full binary number.
        width = n.bit_length()
        for _ in range(width - 1):
            stream.write_bit(0)
        for shift in reversed(range(width)):
            stream.write_bit((n >> shift) & 1)


def _unpack(stream, table, rows, radius):
    values = np.asarray(stream.read(table, rows), dtype=np.int64) - radius
    for i in np.flatnonzero(values == radius + 1):
        sign = -1 if stream.read_bit() else 1
        zeros = 0
        while stream.read_bit() == 0:
            zeros += 1
            if zeros > 30:
                raise ValueError("Invalid base escape length")
        n = 1
        for _ in range(zeros):
            n = (n << 1) | stream.read_bit()
        if radius + n > np.iinfo(np.int32).max:
            raise ValueError("Invalid base escape magnitude")
        values[i] = sign * (radius + n)
    return values.astype(np.int32)


def _cdf(edges):
    """CDF row from bin-edge probabilities plus a single two-sided escape."""
    outside = edges[:, :1] + (1.0 - edges[:, -1:])
    pmf = np.concatenate((np.diff(edges, axis=1), outside), axis=1)
    return quantize_cdf(np.maximum(pmf, 0.0))


@lru_cache(maxsize=4)
def _y_table(first, last, radius, shift):
    """Gaussian tables indexed by log2(scale/step), inclusive endpoints."""
    scales = np.exp2(np.arange(first, last + 1, dtype=np.float64) / _LOG_STEPS)
    edges = np.arange(-radius, radius + 2, dtype=np.float64) - shift
    return _cdf(ndtr(edges[None, :] / scales[:, None]))


def _y_io(writers, readers, data, scales, step):
    # The order is a function of the decoded z and the shared operating point.
    # Use a small alphabet for near-deterministic symbols to save CDF precision.
    n = len(writers) if writers is not None else len(readers)
    scale = scales[:n].reshape(n, -1).numpy().astype(np.float64) / step
    if not np.all(np.isfinite(scale) & (scale > 0)):
        raise ValueError("Invalid NTC conditional scale")
    keys = np.rint(np.log2(scale) * _LOG_STEPS).astype(np.int32)
    shift = 0.5 / max(step, 1.0)
    output = np.empty_like(keys) if readers is not None else data[:n].reshape(n, -1)
    for small, radius in ((True, 3), (False, 127)):
        mask = (keys <= -_LOG_STEPS) == small
        if not mask.any():
            continue
        # Cache the common range. Extend for extreme scales without clipping.
        first, last = (-7 * _LOG_STEPS, -_LOG_STEPS) if small else (-_LOG_STEPS + 1, 8 * _LOG_STEPS)
        selected = keys[mask]
        first = min(first, int(selected.min()))
        last = max(last, int(selected.max()))
        table = _y_table(first, last, radius, shift)
        for i, valid in enumerate(mask):
            if not valid.any():
                continue
            rows = keys[i, valid] - first
            if readers is None:
                _pack(writers[i], output[i, valid], table, rows, radius)
            else:
                output[i, valid] = _unpack(readers[i], table, rows, radius)
    return output


def _indices(x):
    values = x.numpy()
    if not np.isfinite(values).all() or np.any(np.abs(values) >= 2**31):
        raise ValueError("NTC index outside signed 32-bit domain")
    return values.astype(np.int32)


def _phi(x):
    return 0.5 * torch.erfc(-(2.0**-0.5) * x)


class BaseCodec:
    """Load the 48/32 base (level=None) or 96/32 multi-rate model (level -13..24).

    Use normalized float32 [B,2,32,32] arrays. Parameter tensors are loaded on
    CPU using the weights-only unpickler. For deterministic replay use the same
    PyTorch build, thread settings and hardware for encoding and decoding.
    """

    def __init__(self, checkpoint: str | Path, level=None):
        if level is not None and not -13 <= operator.index(level) <= 24:
            raise ValueError("Expected a shared NTC Multi-Rate level between -13 and 24")
        self.model = Transforms(checkpoint, multi_rate=level is not None)
        self.level = level
        self.step = 1.0 if level is None else 2.0 ** (int(level) / 8.0)
        edges = torch.arange(-_Z_RADIUS, _Z_RADIUS + 2) - 0.5 + self.model.median
        self._z_table = _cdf(self.model.z_cdf(edges).squeeze(1).numpy())

    def _reconstruct_y(self, codes, scales, means):
        values = codes * self.step
        if self.step == 1.0:
            # Native NTC: the reference likelihood uses the rounded
            # reconstruction minus the predicted mean, in float32.
            y_hat = values + means
            magnitude = torch.abs(y_hat - means)
            probability = _phi((0.5 - magnitude) / scales) - _phi((-0.5 - magnitude) / scales)
        else:
            # Original paper_nested_from_native level sweep. The coarse
            # lattice retains the native lower boundary at -1/2.
            if self.step < 1.0:
                low, high = values - 0.5 * self.step, values + 0.5 * self.step
            else:
                low = values - 0.5
                high = low + self.step
                values = 0.5 * (low + high)
            y_hat = values + means
            probability = _phi(high / scales) - _phi(low / scales)
        return y_hat, -probability.clamp(min=self.model.y_min, max=1.0).log2().flatten(1).sum(1)

    def _block(self, n, x=None, writers=None, readers=None):
        model = self.model
        if readers is None:
            samples = torch.zeros((BLOCK, 2, 32, 32), dtype=torch.float32)
            samples[:n] = torch.from_numpy(np.ascontiguousarray(x))
            y, z = model.analyze(samples)
            z_symbols = _indices(z[:n])
            if writers is not None:
                for writer, symbols in zip(writers, z_symbols):
                    _pack(writer, symbols, self._z_table, _Z_INDEX, _Z_RADIUS)
        else:
            z_symbols = np.stack(
                [_unpack(r, self._z_table, _Z_INDEX, _Z_RADIUS) for r in readers]
            ).reshape(n, 32, 2, 2)
            z = torch.zeros((BLOCK, 32, 2, 2), dtype=torch.float32)
            z[:n] = torch.from_numpy(z_symbols)
        z_hat = z + model.median
        scales, means = model.hyper_synthesis(z_hat)
        if readers is None:
            centered = y - means
            codes = (
                torch.round(centered / self.step)
                if self.step <= 1.0
                else torch.floor((centered + 0.5) / self.step)
            )
            y_symbols = _indices(codes[:n])
            if writers is not None:
                _y_io(writers, None, y_symbols, scales, self.step)
        else:
            flat = _y_io(None, readers, None, scales, self.step)
            y_symbols = flat.reshape(n, model.width, 8, 8)
            codes = torch.zeros_like(means)
            codes[:n] = torch.from_numpy(y_symbols)
        y_hat, bits_y = self._reconstruct_y(codes, scales, means)
        x_hat = model.synthesize(y_hat)[:n].numpy().copy()
        values = z_hat.permute(1, 0, 2, 3).contiguous().reshape(32, 1, -1)
        prob_z = model.z_cdf(values + 0.5) - model.z_cdf(values - 0.5)
        bits_z = -prob_z.clamp_min(model.z_min).log2().reshape(32, BLOCK, 4).sum((0, 2))
        return BaseBatch(x_hat, z_symbols, y_symbols, bits_z[:n].numpy(), bits_y[:n].numpy())

    @torch.inference_mode()
    def _process(self, x=None, writers=None, readers=None):
        if readers is None:
            x = np.asarray(x, dtype=np.float32)
            if x.ndim != 4 or x.shape[1:] != (2, 32, 32) or not np.isfinite(x).all():
                raise ValueError("Expected finite normalized [B,2,32,32] CSI")
            n = len(x)
            if writers is not None and len(writers) != n:
                raise ValueError("Supply one arithmetic encoder per CSI")
        else:
            n = len(readers)
        if n == 0:
            raise ValueError("Empty CSI batch")
        result = []
        for start in range(0, n, BLOCK):
            sl = slice(start, start + BLOCK)
            result.append(
                self._block(
                    min(n - start, BLOCK),
                    None if x is None else x[sl],
                    None if writers is None else writers[sl],
                    None if readers is None else readers[sl],
                )
            )
        if len(result) == 1:
            return result[0]
        return BaseBatch(
            **{
                field: np.concatenate([getattr(batch, field) for batch in result])
                for field in BaseBatch.__dataclass_fields__
            }
        )

    def analyze(self, x) -> BaseBatch:
        """Reconstruct and estimate ideal bits without creating any bitstream."""
        return self._process(x=x)

    def encode(self, x, encoders) -> BaseBatch:
        """Write z then y. Do not finalize the arithmetic states."""
        return self._process(x=x, writers=encoders)

    def decode(self, decoders) -> BaseBatch:
        """Decode z, predict its Gaussian parameters and read y using only the states."""
        return self._process(readers=decoders)
