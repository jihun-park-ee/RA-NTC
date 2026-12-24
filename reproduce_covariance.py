"""Reproduce the additional K=128 indoor covariance analysis."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
REF = ROOT / "reference"
NAMES = ("source", "base_pre", "base_joint", "residual_pre", "residual_joint")
JOINT_SHA256 = "d29b120377632633320cd815fdf354a2427daad8913195daccc8d46f2b240562"


def check_digest(path, *valid):
    h = hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(1024 * 1024), b""):
            h.update(block)
    if h.hexdigest() not in valid:
        raise ValueError(f"Unexpected input for the K=128 comparison: {path}")


def paired_rows(x):
    """Pair the halves of each real codec segment for display only."""
    from ra_ntc.data import segments
    import torch

    seg = segments(torch.from_numpy(x)).numpy().reshape(-1, 128).astype(np.float64)
    return seg[:, :64] + 1j * seg[:, 64:]


class PooledCovariance:
    """Accumulate uncentered moments in double precision, then center globally."""

    def __init__(self):
        self.n = 0
        self.total = np.zeros(64, dtype=np.complex128)
        self.cross = np.zeros((64, 64), dtype=np.complex128)

    def add(self, x):
        z = paired_rows(x)
        self.n += len(z)
        self.total += z.sum(axis=0)
        self.cross += z.T @ z.conj()

    def matrix(self):
        if self.n < 2:
            raise ValueError("At least two segments are required.")
        cov = (self.cross - np.outer(self.total, self.total.conj()) / self.n) / (self.n - 1)
        return (cov + cov.conj().T) / 2


def measure(test, pretrained, joint):
    import torch
    from ra_ntc.base import BaseCodec
    from ra_ntc.data import load_csi

    split = json.loads((REF / "indoor_files.json").read_text())["DATA_Htestin.mat"]
    bundles = json.loads((REF / "bundles.json").read_text())
    check_digest(test, split["project_file_sha256"], split["official_file_sha256"])
    check_digest(pretrained, bundles["ntc_lambda2.pt"]["sha256"])
    check_digest(joint, JOINT_SHA256)
    torch.set_num_threads(2)
    source = load_csi(test)
    if len(source) != split["n"]:
        raise ValueError("Expected the full indoor test split.")
    pre, post = BaseCodec(pretrained), BaseCodec(joint)
    stats = {key: PooledCovariance() for key in NAMES}
    for start in range(0, len(source), 400):
        x = source[start:start + 400]
        a = pre.analyze(x).x_hat
        b = post.analyze(x).x_hat
        for stat, signal in zip(stats.values(), (x, a, b, x - a, x - b)):
            stat.add(signal)
        if (start + len(x)) % 4000 == 0:
            print(f"{start + len(x):,} / {len(source):,} reports", flush=True)
    if any(s.n != 16 * len(source) for s in stats.values()):
        raise RuntimeError("Unexpected segment count.")
    return {key: stat.matrix() for key, stat in stats.items()}


def load_matrices(path):
    with np.load(path, allow_pickle=False) as data:
        if set(data.files) != set(NAMES):
            raise ValueError("Expected the five indoor covariance matrices.")
        matrices = {key: data[key] for key in NAMES}
    for name, c in matrices.items():
        if (c.shape != (64, 64) or not np.isfinite(c).all()
                or not np.allclose(c, c.conj().T, rtol=0, atol=1e-13)
                or np.linalg.eigvalsh(c).min() < -1e-13 or c.trace().real <= 0):
            raise ValueError(f"Invalid covariance matrix: {name}")
    return matrices


def metrics(matrices):
    """Compute both ratios from linear complex matrices, before display scaling."""
    source = matrices["source"]
    groups = np.arange(64) // 16
    outside = groups[:, None] != groups[None, :]
    norm = np.linalg.norm
    values = {}
    for stage in ("pre", "joint"):
        base = matrices["base_" + stage]
        residual = matrices["residual_" + stage]
        values[stage] = {
            "relative_base_covariance_error": float(norm(base - source) / norm(source)),
            "residual_off_block_norm_ratio": float(norm(residual[outside]) / norm(residual)),
        }
    return values


def plot(matrices, out):
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.figure import Figure

    palette = LinearSegmentedColormap.from_list(
        "covariance", ["#392079", "#4148c4", "#2b79e0", "#139fca", "#00b4aa",
                       "#64c683", "#bdcf53", "#ffca3c", "#fff27a"], N=256)
    fig = Figure(figsize=(11.6, 8.05), facecolor="white")
    ink, muted = "#122740", "#435771"
    width, height = fig.get_size_inches()
    side = 3.14
    ref = abs(matrices["source"]).max()
    panels = [
        ("source", "Original CSI", 0.59, 2.77),
        ("base_pre", "Pretrained base", 4.36, 4.38),
        ("base_joint", "Jointly trained base", 8.18, 4.38),
        ("residual_pre", "Residual before joint learning", 4.36, 0.54),
        ("residual_joint", "Residual after joint learning", 8.18, 0.54),
    ]
    for signal, title, x, y in panels:
        ax = fig.add_axes([x / width, y / height, side / width, side / height])
        db = 10 * np.log10(np.maximum(abs(matrices[signal]) / ref, 1e-12))
        heatmap = ax.imshow(db, origin="lower", extent=(0.5, 64.5, 0.5, 64.5),
                            cmap=palette, vmin=-72, vmax=0, interpolation="nearest")
        ax.set_title(title, color=ink, fontsize=12.6, weight="bold", pad=9)
        ticks = [1, 16, 32, 48, 64]
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.tick_params(colors=muted, labelsize=11.2, length=2.5, pad=3)
        if signal == "source":
            ax.set_xlabel("Paired coordinate index", fontsize=11.5, color=muted, labelpad=5)
            ax.set_ylabel("Paired coordinate index", fontsize=11.5, color=muted, labelpad=3)
        for spine in ax.spines.values():
            spine.set_linewidth(0.6)
            spine.set_color(muted)

    bar = fig.add_axes([0.59 / width, 1.46 / height, side / width, 0.15 / height])
    colorbar = fig.colorbar(heatmap, cax=bar, orientation="horizontal",
                            ticks=[-72, -60, -48, -36, -24, -12, 0])
    bar.tick_params(labelsize=11.2, length=2.5, colors=muted)
    bar.set_title("Covariance magnitude (dB)", fontsize=12, color=ink, pad=6)
    colorbar.outline.set_linewidth(0.5)
    colorbar.outline.set_edgecolor(muted)
    fig.savefig(out / "covariance.png", dpi=200)
    fig.savefig(out / "covariance.pdf", metadata={"CreationDate": None})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recompute", action="store_true",
                        help="Rebuild all five matrices from the two release checkpoints.")
    parser.add_argument("--test", type=Path, default=Path("data/DATA_Htestin.mat"))
    parser.add_argument("--pretrained", type=Path, default=Path("weights/ntc_lambda2.pt"))
    parser.add_argument("--joint", type=Path, default=Path("weights/k128/base.pt"))
    parser.add_argument("--out", type=Path, default=Path("results/covariance"))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    archive = REF / "covariance.npz"
    if args.recompute:
        archive = args.out / "covariance.npz"
        np.savez_compressed(archive, **measure(args.test, args.pretrained, args.joint))
    matrices = load_matrices(archive)
    plot(matrices, args.out)
    report = json.dumps(metrics(matrices), indent=2)
    (args.out / "metrics.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
