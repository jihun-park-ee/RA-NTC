"""Cross-check bulk kernels against the reference arithmetic loop."""

import numpy as np
import pytest
from ra_ntc import arithmetic as ac


def test_uniform_known_stream():
    writer = ac.Encoder()
    for v in [1, 0, 1, 1, 0, 0, 1, 0]:
        writer.write_bit(v)
    assert writer.finish() == b"\xb2\x40"
    assert writer.nbits == 10 and writer.finish() == b"\xb2\x40"
    with pytest.raises(ValueError):
        writer.write_bit(0)
    reader = ac.Decoder(b"\xb2\x40")
    assert [reader.read_bit() for _ in range(8)] == [1, 0, 1, 1, 0, 0, 1, 0]


@pytest.mark.parametrize("n", [1, 3, 128, 2001, 65536])
def test_positive_counts_even_for_tails(n):
    p = np.zeros(n)
    p[n // 2] = 1
    c = ac.quantize_cdf(p)
    assert c.dtype == np.uint32 and c[0] == 0 and c[-1] == 65536
    assert (c[1:] > c[:-1]).all()


def test_cdf_sanity():
    for bad in ([0, 0], [np.inf, 1], [np.nan], [-1, 1], np.ones(65537)):
        with pytest.raises(ValueError):
            ac.quantize_cdf(bad)
    with pytest.raises(ValueError):
        ac.Decoder(b"")
    c = ac.quantize_cdf([[0.5, 0.5]])
    for bad in (-1, 2):
        with pytest.raises(ValueError):
            ac.Encoder().write([bad], c)
        with pytest.raises(ValueError):
            ac.Decoder(b"\x00").read(c, [bad])


def test_mixed_distributions_and_byte_equivalence(monkeypatch):
    rng = np.random.default_rng(49)
    tables = ac.CDFBank([ac.quantize_cdf(rng.random(n) ** 3) for n in (2, 1, 127, 4095)])
    ids = rng.integers(0, len(tables), size=3000)
    values = np.array([rng.integers(0, len(tables[i]) - 1) for i in ids])
    dense = ac.quantize_cdf(rng.random((31, 51)))
    dense_symbols = rng.integers(0, 51, 31)
    payloads = []
    for engine in (ac._speed, None):
        monkeypatch.setattr(ac, "_speed", engine)
        stream = ac.Encoder()
        stream.write(dense_symbols, dense)
        stream.write_bit(1)
        stream.write(values, tables, ids)
        stream.write_bit(0)
        encoded = stream.finish()
        assert 0 <= 8 * len(encoded) - stream.nbits <= 7
        payloads.append(encoded)
        dec = ac.Decoder(encoded)
        np.testing.assert_array_equal(dec.read(dense), dense_symbols)
        assert dec.read_bit() == 1
        np.testing.assert_array_equal(dec.read(tables, ids), values)
        assert dec.read_bit() == 0
    assert payloads[0] == payloads[1]


def test_length_tracks_integer_frequencies():
    table = ac.quantize_cdf([[0.025, 0.2, 0.5, 0.21, 0.065]])
    v = np.random.default_rng(12).integers(0, 5, 10000)
    writer = ac.Encoder()
    writer.write(v, table, np.zeros_like(v))
    writer.finish()
    length = -np.log2((table[0, v + 1] - table[0, v]).astype(np.float64) / 65536).sum()
    assert abs(writer.nbits - length) < 2.01
