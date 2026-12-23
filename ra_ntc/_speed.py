"""Optional compiled bulk interval updates. Reference implementation in arithmetic."""

import numpy as np
from numba import njit

H, Q = 1 << 31, 1 << 30


@njit(cache=True)
def encode_many(lo, hi, deferred, value, width, symbols, ids, data, starts, stride):
    out = np.empty((len(ids) * 18 + deferred + 16) // 8, np.uint8)
    ptr = 0
    for k in range(len(ids)):
        row = ids[k]
        start = row * stride if stride else starts[row]
        n = stride if stride else starts[row + 1] - start
        v = symbols[k]
        if v < 0 or v >= n - 1:
            raise ValueError("symbol outside CDF")
        a, b = np.int64(data[start + v]), np.int64(data[start + v + 1])
        if a < 0 or b > 65536 or a >= b:
            raise ValueError("invalid arithmetic interval")
        w = hi - lo + 1
        hi = lo + ((w * b) >> 16) - 1
        lo += (w * a) >> 16
        while True:
            if hi < H or lo >= H:
                bit = 1 if lo >= H else 0
                off = bit * H
                for t in range(deferred + 1):
                    value = (value << 1) | (bit if not t else 1 - bit)
                    width += 1
                    if width == 8:
                        out[ptr] = value
                        ptr += 1
                        width, value = 0, 0
                deferred = 0
            elif lo >= Q and hi < H + Q:
                deferred += 1
                off = Q
            else:
                break
            lo, hi = (lo - off) * 2, (hi - off) * 2 + 1
    return lo, hi, deferred, value, width, out[:ptr]


@njit(cache=True)
def decode_many(lo, hi, code, cursor, payload, ids, data, starts, stride):
    result = np.empty(len(ids), np.int32)
    for k in range(len(ids)):
        row = ids[k]
        start = row * stride if stride else starts[row]
        n = stride if stride else starts[row + 1] - start
        w = hi - lo + 1
        count = (((code - lo + 1) << 16) - 1) // w
        left, right = 0, n - 1
        while left + 1 < right:
            mid = (left + right) // 2
            if data[start + mid] > count:
                right = mid
            else:
                left = mid
        a, b = np.int64(data[start + left]), np.int64(data[start + right])
        if not 0 <= a <= count < b <= 65536:
            raise ValueError("invalid CDF or corrupt stream")
        result[k] = left
        hi = lo + ((w * b) >> 16) - 1
        lo += (w * a) >> 16
        while True:
            if hi < H:
                off = 0
            elif lo >= H:
                off = H
            elif lo >= Q and hi < H + Q:
                off = Q
            else:
                break
            if cursor >= len(payload) * 8 + 32:
                raise ValueError("truncated arithmetic stream")
            bit = (payload[cursor >> 3] >> (7 - cursor % 8)) & 1 if cursor < len(payload) * 8 else 0
            code = ((code - off) << 1) | bit
            cursor += 1
            lo, hi = (lo - off) * 2, (hi - off) * 2 + 1
    return lo, hi, code, cursor, result
