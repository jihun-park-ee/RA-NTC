"""Independent checks on the paired-coordinate view of the indoor codec."""

import numpy as np
import pytest

from reproduce_covariance import REF, PooledCovariance, load_matrices, metrics, paired_rows


def test_paired_coordinates_and_global_centering():
    # Public HT order: plane, angle, delay. Include a shift between batches.
    flat = np.random.default_rng(17).normal(size=(5, 2048)).astype(np.float32)
    flat[2:] += 1.0
    stored = flat.reshape(-1, 32, 32, 2).transpose(0, 3, 2, 1)
    values = flat.reshape(-1, 128).astype(np.float64)
    expected = values[:, ::2] + 1j * values[:, 1::2]
    np.testing.assert_array_equal(paired_rows(stored), expected)

    pool = PooledCovariance()
    pool.add(stored[:2])
    pool.add(stored[2:])
    assert pool.n == 5 * 16
    np.testing.assert_allclose(pool.matrix(), np.cov(expected.T), atol=1e-12, rtol=1e-12)


def test_indoor_covariance_readouts():
    matrices = load_matrices(REF / "covariance.npz")
    # Unit energy per input report is spread over 16 segments, up to centering.
    assert matrices["source"].trace().real == pytest.approx(1 / 16, abs=1e-6)
    ratios = metrics(matrices)
    for key, base, residual in (("pre", 11.61, 11.06), ("joint", 10.30, 4.11)):
        assert round(100 * ratios[key]["relative_base_covariance_error"], 2) == base
        assert round(100 * ratios[key]["residual_off_block_norm_ratio"], 2) == residual
    scaled = dict(matrices, residual_pre=matrices["residual_pre"] * 5)
    assert metrics(scaled)["pre"]["residual_off_block_norm_ratio"] == pytest.approx(
        ratios["pre"]["residual_off_block_norm_ratio"]
    )
