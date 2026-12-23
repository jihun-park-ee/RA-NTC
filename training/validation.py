"""MAP and hard-quantizer checkpoint scoring, separate from bitstream tests."""
import numpy as np
import torch

from ra_ntc.data import segments
from ra_ntc.refiner import select_rd


@torch.no_grad()
def validation_rd(ntc, batches, dictionary, targets=None):
    """Interpolate measured distortion vs estimated rate without extrapolation."""
    from ra_ntc.quantization import table

    pi, basis, eigen = dictionary
    labels, coeff = [], []
    bits = 0.0
    for x in batches:
        h, rate = ntc(x)
        ids, _, z, _ = select_rd(segments(h), segments(x - h), basis, eigen,
                                 pi, mu=1.0, map_mode=True)
        labels.append(ids.cpu().numpy())
        coeff.append(z.cpu().numpy())
        bits += len(x) * rate.item()
    ids, z = np.concatenate(labels), np.concatenate(coeff)
    pi, eig = pi.cpu().numpy(), eigen.cpu().numpy()
    hist = np.bincount(ids.ravel(), minlength=len(pi)) / len(ids)
    base_rate = bits / len(ids)
    label_rate = -np.log2(pi[ids]).sum() / (1024 * len(ids))
    std = np.sqrt(eig[ids])
    quantizer = table()
    curve = [(base_rate, float(10 * np.log10(max(1e-30, (z ** 2).sum() / len(z)))))]
    for extra in (0.125, 0.25, 0.5, 0.75, 1., 1.25, 1.5, 2., 3., 4.):
        # Solve for a single variance threshold using the validation label histogram.
        lo, hi = np.log2(eig.min()) - 32, np.log2(eig.max())
        for _ in range(40):
            mid = (lo + hi) * 0.5
            r = np.maximum(np.log2(eig) - mid, 0.0).sum(1) * 0.5
            if (hist @ r) / 1024 + label_rate > extra:
                lo = mid
            else:
                hi = mid
        code = quantizer.select(eig, 2.0 ** hi)[ids]
        symbols = quantizer.symbols(z, std, code)
        reconstruction = quantizer.reconstruct(symbols, std, code)
        pos = quantizer.cdfs.offsets[code] + symbols
        counts = quantizer.cdfs.data[pos + 1] - quantizer.cdfs.data[pos]
        coeff_rate = -np.log2(counts.astype(np.float64) / 65536).sum() / (1024 * len(z))
        nmse = np.square(z - reconstruction, dtype=np.float64).sum() / len(z)
        curve.append((float(base_rate + label_rate + coeff_rate),
                      float(10 * np.log10(max(nmse, 1e-30)))))
    ordered = np.array(sorted(curve))
    rates, first = np.unique(ordered[:, 0], return_index=True)
    if targets is None:
        targets = rates[1:] if len(rates) < 4 else rates[2:-1]
    if len(targets) == 0:
        raise ValueError("Insufficient distinct validation rates")
    if targets[0] < rates[0] or targets[-1] > rates[-1]:
        return None, curve, targets
    score = float(np.interp(targets, rates, ordered[first, 1]).mean())
    return score, curve, targets

