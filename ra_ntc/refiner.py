"""Water-conditioned RA-NTC residual selection (Sections III-C and III-D).

The model inputs are available at both ends. Only the encoder sees r, the
observed residual. Basis matrices have eigenvectors in their columns.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F


def _mlp(width, hidden, output):
    seq = nn.Sequential(nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, output))
    nn.init.zeros_(seq[-1].weight)
    nn.init.zeros_(seq[-1].bias)
    return seq


class WaterRefiner(nn.Module):
    """Context and variance branches, compatible with water_film_v1 checkpoints."""

    def __init__(self, pi, eigen):
        super().__init__()
        pi = torch.as_tensor(pi, dtype=torch.float32, device="cpu")
        eigen = torch.as_tensor(eigen, dtype=torch.float32, device="cpu")
        k = pi.numel()
        if not k or pi.shape != (k,) or eigen.shape != (k, 128):
            raise ValueError("Expected priors [K] and eigenvalues [K,128].")
        if not all(torch.isfinite(x).all() and (x > 0).all() for x in (pi, eigen)):
            raise ValueError("Priors and eigenvalues must be positive and finite.")
        self.register_buffer("lp0", (pi / pi.sum()).log())
        self.register_buffer("lv0", eigen.log())
        self.ctx = nn.Sequential(nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU())
        self.position = nn.Parameter(torch.zeros(16, 64))
        self.pool = nn.Sequential(nn.Linear(64, 16), nn.Tanh(), nn.Linear(16, 1))
        self.fuse = _mlp(128, 128, 64)
        self.film = _mlp(1, 16, 128)
        self.pi_head = nn.Linear(64, k)
        self.nu_emb = nn.Embedding(k, 16)
        self.nu_query = nn.Linear(80, 32)
        self.nu_key = nn.Linear(64, 32)
        self.nu_val = nn.Linear(64, 32)
        self.nu_fuse = nn.Linear(112, 64)
        self.nu_adapt = _mlp(64, 64, 64)
        self.nu_film = _mlp(1, 16, 128)
        self.nu_gain = nn.Parameter(torch.zeros(k, 8, 64))
        self.nu_bias = nn.Parameter(torch.zeros(k, 8))
        self.nu_basis = nn.Parameter(0.01 * torch.randn(k, 8, 128))
        self.nu_scale = nn.Linear(64, 1)
        for layer in (self.pool[-1], self.pi_head, self.nu_fuse, self.nu_scale):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    @staticmethod
    def modulate(features, log_mu, film):
        scale, offset = film((log_mu + 14.0) / 3.5).chunk(2, -1)
        return features * (1 + scale[:, None, :]) + offset[:, None, :]

    def context(self, h, log_mu):
        """Return features and log probabilities [B,16,K] before label decoding."""
        f = self.modulate(self.ctx(h) + self.position, log_mu, self.film)
        pooled = (self.pool(f).softmax(1) * f).sum(1, keepdim=True).expand_as(f)
        f = f + self.fuse(torch.cat((f, pooled), -1))
        return f, F.log_softmax(self.lp0 + self.pi_head(f), dim=-1)

    def logvar(self, f, labels, log_mu):
        """Refine variances for one candidate per segment, labels shape [B,16]."""
        f = self.modulate(f, log_mu, self.nu_film)
        emb = self.nu_emb(labels)
        query = self.nu_query(torch.cat((f, emb), -1))
        scores = (query @ self.nu_key(f).transpose(1, 2)) * (32 ** -0.5)
        ctx = F.softmax(scores, dim=-1) @ self.nu_val(f)
        f = f + self.nu_fuse(torch.cat((f, ctx, emb), -1))
        f = f + self.nu_adapt(f)
        k = labels.reshape(-1)
        w = self.nu_gain.index_select(0, k)
        gains = torch.bmm(w, f.reshape(-1, 64, 1)).squeeze(-1) + self.nu_bias.index_select(0, k)
        shape = torch.bmm(gains.unsqueeze(1), self.nu_basis.index_select(0, k)).squeeze(1)
        delta = shape - shape.mean(1, keepdim=True) + self.nu_scale(f).reshape(-1, 1)
        return (self.lv0.index_select(0, k) + 6 * torch.tanh(delta / 6)).view(*labels.shape, 128)

    def train_stage(self, stage):
        if stage not in ("pi", "nu", "joint"):
            raise ValueError("Unknown refiner stage.")
        for name, p in self.named_parameters():
            p.requires_grad_(stage == "joint" or name.startswith("nu_") == (stage == "nu"))
            p.grad = None
        return self


def load(path, device="cpu"):
    """Read a full refiner or a compact probability-only checkpoint."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("format") != "water_film_v1" or state.get("stage") not in ("pi", "nu"):
        raise ValueError("Expected a water_film_v1 checkpoint.")
    weights = state["model"]
    model = WaterRefiner(weights["lp0"].exp(), weights["lv0"].exp())
    model.stage = state["stage"]
    diff = model.load_state_dict(weights, strict=model.stage != "pi")
    if diff.unexpected_keys or any(not name.startswith("nu_") for name in diff.missing_keys):
        raise ValueError(f"Invalid refiner checkpoint: {diff}")
    return model.to(device).eval().requires_grad_(False)


def _context(h, pi, mu, refiner):
    if not math.isfinite(mu) or mu <= 0:
        raise ValueError("The water level must be positive and finite.")
    if h.ndim != 3 or h.shape[1:] != (16, 128):
        raise ValueError("Expected decoded base segments [B,16,128].")
    log_mu = torch.full((len(h), 1), math.log(mu), dtype=torch.float32, device=h.device)
    if refiner is None:
        weights = pi.float().clamp_min(1e-30)
        return None, (weights / weights.sum()).log().expand(len(h), 16, -1), log_mu
    features, lp = refiner.context(h.float(), log_mu)
    return features, lp, log_mu


def _has_variance(refiner):
    return refiner is not None and getattr(refiner, "stage", "nu") == "nu"


@torch.no_grad()
def decoder_log_prior(h, pi, mu, refiner=None):
    """First BS step. The probabilities do not depend on the labels."""
    return _context(h, pi, mu, refiner)[1]


@torch.no_grad()
def decoder_statistics(h, labels, eigen, pi, mu, refiner=None):
    """Second BS step. No original residual or encoder shortlist is needed."""
    features, lp, log_mu = _context(h, pi, mu, refiner)
    labels = labels.long()
    if _has_variance(refiner):
        return refiner.logvar(features, labels, log_mu).exp(), lp
    return eigen[labels], lp


def project(residual, basis):
    """Return all candidate KLT coefficients [B*16,K,128]."""
    matrix = basis.float().transpose(0, 1).contiguous().view(128, -1)
    return (residual.float().reshape(-1, 128) @ matrix).view(-1, len(basis), 128)


def gaussian_scores(power, eigen, levels):
    """Return -G [L,B*16,K], omitting the component-independent log(mu) term."""
    u = torch.maximum(eigen.double()[:, :, None], levels.double().reshape(-1))
    product = torch.bmm(power.transpose(0, 1).contiguous().double(), u.reciprocal())
    return (-0.5 * u.log().sum(1) - 0.5 * product.transpose(0, 1)).permute(2, 0, 1)


@torch.no_grad()
def select_rd(h, r, basis, eigen, pi, mu, refiner=None, kc=4, map_mode=False):
    """Select one basis per segment and return labels, variances, coefficients, log priors.

    h and r have shape [B,16,128]. All inputs except the scalar arguments
    are tensors on the same device. No candidate is quantized here.
    """
    if h.shape != r.shape or basis.shape != (len(pi), 128, 128) or eigen.shape != (len(pi), 128):
        raise ValueError("Inconsistent base, residual or dictionary dimensions.")
    if map_mode and refiner is not None:
        raise ValueError("The MAP ablation uses the unrefined dictionary.")
    if _has_variance(refiner) and not 1 <= kc <= len(pi):
        raise ValueError("Expected 1 <= kc <= K.")
    f, lp, log_mu = _context(h, pi, mu, refiner)
    z = project(r, basis)
    # Removing the water floor gives the MAP rule. Allocation still uses mu.
    levels = torch.tensor([0.0 if map_mode else mu], dtype=torch.float64, device=h.device)
    log_weights = lp.reshape(-1, len(pi)).double()
    scores = gaussian_scores(z.square(), eigen, levels)[0] + log_weights
    rows = torch.arange(len(z), device=h.device)
    if not _has_variance(refiner):
        labels = scores.topk(1, dim=-1).indices[:, 0]
        variance = eigen[labels]
    else:
        ids = scores.topk(kc, dim=-1).indices.T.contiguous()
        # Use the same batch shape as decoding for each candidate.
        variances = torch.stack([
            refiner.logvar(f, candidate.view(-1, 16), log_mu).exp().reshape(-1, 128)
            for candidate in ids
        ])
        u = variances.double().clamp_min(mu)
        cost = 0.5 * (u.log() + z[rows, ids].double().square() / u).sum(-1) - log_weights[rows, ids]
        rank = cost.argmin(0)
        labels = ids[rank, rows]
        variance = variances[rank, rows]
    coeff = z[rows, labels]
    return labels.view(-1, 16), variance.view_as(h), coeff.view_as(h), lp
