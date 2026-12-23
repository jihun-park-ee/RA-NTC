"""COST2100 indoor samples and the exact segment permutation used for training."""

from pathlib import Path
import numpy as np
from scipy.io import loadmat
import torch


def load_csi(path, limit=None):
    """Load HT in stored order or a signed [N,2,32,32] float array, then normalize."""
    path = Path(path)
    if path.suffix.lower() == ".mat":
        raw = loadmat(path, variable_names=["HT"])["HT"]
        # The public flat HT packs [real/imag, angle, delay] in C order.
        # The historical NTC has its own permutation of these same values.
        if raw.ndim == 2 and raw.shape[1] == 2048:
            raw = raw.reshape(-1, 32, 32, 2).transpose(0, 3, 2, 1)
        center = 0.5
    elif path.suffix.lower() == ".npy":
        raw = np.load(path, allow_pickle=False, mmap_mode="r")
        center = 0.0
    else:
        raise ValueError("Expected a COST2100 HT .mat file or a signed .npy array.")
    if raw.ndim != 4 or raw.shape[1:] != (2, 32, 32) or not len(raw) or np.iscomplexobj(raw):
        raise ValueError("Expected real, nonempty [N,2,32,32] samples.")
    if limit is not None and not 0 < limit <= len(raw):
        raise ValueError("Invalid sample limit.")
    x = torch.from_numpy(np.array(raw[:limit], order="C", dtype=np.float32, copy=True))
    x.sub_(center)
    norm = x.square().flatten(1).sum(1).sqrt()
    if not torch.isfinite(norm).all() or (norm <= 0).any():
        raise ValueError("Invalid sample energy.")
    return x.div_(norm[:, None, None, None]).numpy()


def segments(x):
    """Map stored axes to 16 ordered real vectors. Never reorder dictionary rows."""
    if x.ndim != 4 or x.shape[1:] != (2, 32, 32):
        raise ValueError("Expected [B,2,32,32] stored CSI.")
    return x.transpose(2, 3).reshape(-1, 2, 16, 64).transpose(1, 2).reshape(-1, 16, 128)


def image(h):
    """Inverse of segments, including the within-segment permutation."""
    if h.ndim != 3 or h.shape[1:] != (16, 128):
        raise ValueError("Expected [B,16,128] segments.")
    return h.reshape(-1, 16, 2, 64).transpose(1, 2).reshape(-1, 2, 32, 32).transpose(2, 3).contiguous()


def dictionary(path):
    """KLT basis vectors are columns. The paper uses zero-mean components."""
    with np.load(path, allow_pickle=False) as f:
        if "component_means" in f and np.any(f["component_means"]):
            raise ValueError("Only a zero-mean dictionary is supported.")
        b, v, p = [torch.from_numpy(f["component_" + name]) for name in
                   ("bases", "eigenvalues", "priors")]
    k = p.numel()
    if p.shape != (k,) or v.shape != (k, 128) or b.shape != (k, 128, 128) or not 1 <= k <= 65536:
        raise ValueError("Incompatible dictionary shapes.")
    if any(t.is_complex() or not torch.isfinite(t).all() for t in (b, p, v)):
        raise ValueError("Expected finite real KLT parameters.")
    if (p < 0).any() or abs(float(p.sum()) - 1) > 1e-5 or (v <= 0).any():
        raise ValueError("Invalid mixture distribution or spectrum.")
    b = b.float()
    if (b.transpose(1, 2) @ b - torch.eye(128)).abs().max() > 5e-5:
        raise ValueError("KLT basis is not orthonormal.")
    return b, v.double(), p.double()
