"""32-bit integer arithmetic coding with 16-bit CDFs, one stream per report.

Each call to write/read continues the same interval. No interim flushes.
finish() emits a terminating prefix and zero-aligns to the next byte.
The surrounding transport supplies the byte boundary, model and rate.
"""

import os
from bisect import bisect_right

try:
    if os.environ.get("RA_NTC_PURE") == "1":
        raise ImportError
    from . import _speed
except ImportError:
    _speed = None
import numpy as np

TOTAL = 1 << 16
TOP = (1 << 32) - 1
HALF, QUARTER = 1 << 31, 1 << 30


def quantize_cdf(probs):
    """Normalize along the last axis and reserve at least one count per symbol."""
    p = np.asarray(probs, dtype=np.float64)
    if not p.ndim or not 0 < p.shape[-1] <= TOTAL:
        raise ValueError("alphabet size must be between 1 and 65536")
    if not np.all(np.isfinite(p)) or np.any(p < 0):
        raise ValueError("invalid probabilities")
    cs = p.cumsum(axis=-1)
    if not np.all(np.isfinite(cs[..., -1])) or np.any(cs[..., -1] <= 0):
        raise ValueError("each row must have positive finite mass")
    n = p.shape[-1]
    # Round the cumulative mass first. Add only the counts needed to make
    # the CDF strictly increasing. Borrow from high-mass cells as necessary.
    rounded = np.rint(cs / cs[..., -1:] * TOTAL).astype(np.int64)
    ramp = np.arange(1, n + 1, dtype=np.int64)
    fixed = np.maximum.accumulate(np.maximum(rounded - ramp, 0), axis=-1)
    result = np.empty(p.shape[:-1] + (n + 1,), dtype=np.uint32)
    result[..., 0] = 0
    result[..., 1:] = np.minimum(fixed, TOTAL - n) + ramp
    return result


class CDFBank:
    """One immutable flat array for variable-sized scalar quantizers."""

    def __init__(self, rows):
        sizes = [len(row) for row in rows]
        if not sizes or min(sizes) < 2:
            raise ValueError("CDF needs at least two endpoints")
        self.offsets = np.cumsum([0] + sizes, dtype=np.int64)
        self.data = np.concatenate(rows).astype(np.uint32, copy=False)
        if self.data.ndim != 1:
            raise ValueError("one-dimensional CDFs required")
        self.data.flags.writeable = self.offsets.flags.writeable = False

    def __len__(self):
        return len(self.offsets) - 1

    def __getitem__(self, i):
        return self.data[self.offsets[i] : self.offsets[i + 1]]


def _flat(cdfs):
    if isinstance(cdfs, CDFBank):
        return cdfs.data, cdfs.offsets, 0
    if cdfs.shape[1] < 2:
        raise ValueError("a CDF needs endpoints")
    return np.ravel(cdfs), np.empty(0, np.int64), cdfs.shape[1]


def _indexes(cdfs, indexes):
    if isinstance(cdfs, np.ndarray) and cdfs.ndim != 2:
        raise ValueError("provide one CDF row per distribution")
    if indexes is None:
        return range(len(cdfs))
    idx = np.asarray(indexes)
    if idx.ndim != 1 or (
        idx.size and (idx.dtype.kind not in "iu" or idx.min() < 0 or idx.max() >= len(cdfs))
    ):
        raise ValueError("invalid CDF indexes")
    return idx.astype(np.int64, copy=False)


class Encoder:
    def __init__(self):
        self.lo, self.hi = 0, TOP
        self.pending = self.value = self.width = 0
        self.data = bytearray()
        self.closed = False
        self.nbits = 0

    def _flush(self, bit):
        self.value = ((self.value << 1) | bit) << self.pending
        if not bit:
            self.value |= (1 << self.pending) - 1
        self.width += 1 + self.pending
        self.pending = 0
        while self.width >= 8:
            self.width -= 8
            self.data.append(self.value >> self.width)
            self.value &= (1 << self.width) - 1

    def _put(self, left, right):
        if not 0 <= left < right <= TOTAL:
            raise ValueError("invalid arithmetic interval")
        w = self.hi - self.lo + 1
        self.hi = self.lo + ((w * right) >> 16) - 1
        self.lo += (w * left) >> 16
        while True:
            if self.hi < HALF:
                self._flush(0)
            elif self.lo >= HALF:
                self._flush(1)
                self.lo -= HALF
                self.hi -= HALF
            elif self.lo >= QUARTER and self.hi < HALF + QUARTER:
                self.pending += 1
                self.lo -= QUARTER
                self.hi -= QUARTER
            else:
                return
            self.lo <<= 1
            self.hi = (self.hi << 1) | 1

    def write_bit(self, bit):
        if self.closed or bit not in (0, 1):
            raise ValueError("invalid bit or finished stream")
        self._put(int(bit) * 32768, (int(bit) + 1) * 32768)

    def write(self, symbols, cdfs, indexes=None):
        if self.closed:
            raise ValueError("stream already finished")
        idx = _indexes(cdfs, indexes)
        x = np.asarray(symbols)
        if x.ndim != 1 or len(x) != len(idx) or (x.size and x.dtype.kind not in "iu"):
            raise ValueError("expected one integer per CDF index")
        if _speed and isinstance(cdfs, (CDFBank, np.ndarray)) and len(idx):
            state = _speed.encode_many(
                self.lo,
                self.hi,
                self.pending,
                self.value,
                self.width,
                x.astype(np.int64, copy=False),
                np.asarray(idx, np.int64),
                *_flat(cdfs),
            )
            self.lo, self.hi, self.pending, self.value, self.width, blob = state
            self.data.extend(blob.tobytes())
            return
        x = x.astype(np.int64, copy=False)
        if isinstance(cdfs, np.ndarray) and x.size:
            if x.min() < 0 or x.max() >= cdfs.shape[1] - 1:
                raise ValueError("symbol outside CDF")
            left = cdfs[idx, x].tolist()
            right = cdfs[idx, x + 1].tolist()
            for a, b in zip(left, right):
                self._put(int(a), int(b))
        else:
            for i, v in zip(idx, x.tolist()):
                row = cdfs[i]
                if not 0 <= v < len(row) - 1:
                    raise ValueError("symbol outside CDF")
                self._put(int(row[v]), int(row[v + 1]))

    def finish(self):
        if not self.closed:
            self.pending += 1
            self._flush(int(self.lo >= QUARTER))
            self.nbits = len(self.data) * 8 + self.width
            if self.width:
                self.data.append(self.value << (8 - self.width))
            self.closed = True
        return bytes(self.data)


class Decoder:
    def __init__(self, payload):
        if not payload:
            raise ValueError("missing arithmetic payload")
        self.data = bytes(payload)
        self.lo, self.hi = 0, TOP
        self.code = int.from_bytes(self.data[:4].ljust(4, b"\0"), "big")
        self.cursor = 32

    def _lookup(self):
        return (((self.code - self.lo + 1) << 16) - 1) // (self.hi - self.lo + 1)

    def _take(self, a, b):
        if not 0 <= a < b <= TOTAL:
            raise ValueError("invalid arithmetic interval")
        w = self.hi - self.lo + 1
        self.hi = self.lo + ((w * b) >> 16) - 1
        self.lo += (w * a) >> 16
        while True:
            if self.hi < HALF:
                off = 0
            elif self.lo >= HALF:
                off = HALF
            elif self.lo >= QUARTER and self.hi < HALF + QUARTER:
                off = QUARTER
            else:
                return
            self.lo = (self.lo - off) << 1
            self.hi = ((self.hi - off) << 1) | 1
            i = self.cursor
            if i >= len(self.data) * 8 + 32:
                raise ValueError("truncated arithmetic stream")
            bit = (self.data[i >> 3] >> (7 - i % 8)) & 1 if i < len(self.data) * 8 else 0
            self.code = ((self.code - off) << 1) | bit
            self.cursor += 1

    def read_bit(self):
        v = self._lookup() >> 15
        self._take(v * 32768, (v + 1) * 32768)
        return v

    def read(self, cdfs, indexes=None):
        idx = _indexes(cdfs, indexes)
        if _speed and isinstance(cdfs, (CDFBank, np.ndarray)) and len(idx):
            state = _speed.decode_many(
                self.lo,
                self.hi,
                self.code,
                self.cursor,
                np.frombuffer(self.data, np.uint8),
                np.asarray(idx, np.int64),
                *_flat(cdfs),
            )
            self.lo, self.hi, self.code, self.cursor, symbols = state
            return symbols
        symbols = np.empty(len(idx), np.int32)
        last, row = -1, None
        for i, j in enumerate(idx):
            if last != j:
                last, row = j, cdfs[j]
            k = bisect_right(row, self._lookup()) - 1
            if k < 0 or k + 1 >= len(row):
                raise ValueError("invalid CDF or corrupt stream")
            self._take(int(row[k]), int(row[k + 1]))
            symbols[i] = k
        return symbols
