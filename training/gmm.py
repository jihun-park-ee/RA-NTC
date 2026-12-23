"""Full-covariance zero-mean residual mixture, Eqs. (11)-(14)."""
import math

import numpy as np
import torch
from torch import nn
from ra_ntc.data import dictionary


def _factor(cov, jitter):
    return torch.linalg.cholesky(
        0.5 * (cov + cov.mT) + jitter * torch.eye(cov.size(-1), device=cov.device, dtype=cov.dtype)
    )


def _log_probs(x, prior, lower):
    z = torch.linalg.solve_triangular(lower, x.T.expand(len(prior), -1, -1), upper=False)
    normalizer = (lower.diagonal(dim1=1, dim2=2).log().sum(1)
                  + 0.5 * x.size(1) * math.log(2 * math.pi))
    return prior.log() - normalizer - 0.5 * z.square().sum(1).T


def spectrum(cov):
    values, basis = torch.linalg.eigh((cov + cov.mT).double() / 2)
    return basis.flip(2).contiguous(), values.flip(1).clamp_min(1e-12).contiguous()


def _profile(x, basis):
    e = (x @ basis).square()
    return (e / e.sum(1, keepdim=True).clamp_min(1e-30)).clamp_min(1e-12).log()


def _nearest(x, centers):
    # The norm of each observation is constant across the candidate centers.
    return (centers.square().sum(1) - 2 * (x @ centers.T)).argmin(1)


def _kmeans(x, k, rng, chunk):
    picks = [x[torch.randint(len(x), (), generator=rng, device=x.device)]]
    distance = x.new_full((len(x),), torch.inf)
    for _ in range(1, k):
        distance = torch.minimum(distance, (x - picks[-1]).square().sum(1))
        ix = torch.multinomial(distance + 1e-30, 1, generator=rng)
        picks.append(x[ix[0]])
    centers = torch.stack(picks)
    for _ in range(20):
        labels = torch.cat([_nearest(block, centers) for block in x.split(chunk)])
        count = torch.bincount(labels, minlength=k)
        updated = torch.zeros_like(centers).index_add_(0, labels, x) / count[:, None].clamp_min(1)
        empty = (count == 0).nonzero().flatten()
        if empty.numel():
            worst = (x - updated[labels]).square().sum(1).topk(len(empty)).indices
            updated[empty] = x[worst]
        delta = (centers - updated).norm()
        centers = updated
        if delta < 1e-4:
            break
    return centers


@torch.no_grad()
def fit_em(x, components, device, iterations=15, chunk=2048, seed=1024):
    """Fit on all training residuals, with sampled K-means initialization.

    Keep the full [samples * segments, M] matrix on CPU and stream chunks to
    the target device. Accumulate the zero-mean second moments in float64.
    """
    if x.ndim != 2 or len(x) < components or min(components, chunk, iterations) < 1:
        raise ValueError("Expected a segment matrix with at least K rows and positive counts")
    k, m = components, x.size(1)
    rng = torch.Generator(device=device).manual_seed(seed)

    def batches():
        for part in x.split(chunk):
            yield part.to(device=device, dtype=torch.float64)

    global_cov = torch.zeros((m, m), device=device, dtype=torch.float64)
    for part in batches():
        global_cov.addmm_(part.T, part)
    global_cov.div_(len(x))
    basis = torch.linalg.eigh(global_cov).eigenvectors
    take = torch.randperm(len(x), generator=torch.Generator().manual_seed(seed+17))[:400000]
    sample = x[take].to(device=device, dtype=torch.float64)
    centers = _kmeans(_profile(sample, basis), k, rng, chunk)
    del sample
    prior, lower = None, None
    previous, stale = -math.inf, 0
    # Pass 0 uses hard labels from the global KLT energy profiles.
    for step in range(iterations + 1):
        count = global_cov.new_zeros(k)
        scatter = global_cov.new_zeros(k, m, m)
        total = global_cov.new_zeros(())
        for part in batches():
            if step == 0:
                labels = _nearest(_profile(part, basis), centers)
                weights = nn.functional.one_hot(labels, k).to(part.dtype)
            else:
                scores = _log_probs(part, prior, lower)
                total += scores.logsumexp(1).sum()
                weights = scores.softmax(1)
                del scores
            count += weights.sum(0)
            weighted = part.unsqueeze(0) * weights.T[:, :, None]
            scatter += part.T @ weighted
            del weighted
        prior = (count / len(x)).clamp_min(1e-7)
        prior /= prior.sum()
        cov = scatter / count[:, None, None].clamp_min(1e-30)
        cov[count < 1e-7] = global_cov
        if step:
            avg = total.item() / len(x)
            if not math.isfinite(avg):
                raise FloatingPointError("Nonfinite EM likelihood")
            stale = stale + 1 if avg - previous < 1e-7 + 1e-9 * abs(previous) else 0
            previous = avg
            if step >= 5 and stale >= 3:
                break
        if step != iterations:
            lower = _factor(cov, 1e-12)
    return (prior, *spectrum(cov))


class ResidualGMM(nn.Module):
    """Train the mixture logits and a triangular factor relative to a KLT anchor."""

    def __init__(self, prior, basis, variances):
        super().__init__()
        k = prior.numel()
        if (prior.shape != (k,) or basis.ndim != 3 or basis.shape[0] != k
                or basis.shape[1] != basis.shape[2] or variances.shape != basis.shape[:2]
                or (prior <= 0).any() or (variances <= 0).any()
                or not all(t.isfinite().all() for t in (prior, basis, variances))):
            raise ValueError("Invalid residual dictionary")
        self.logits = nn.Parameter(prior.float().log())
        self.register_buffer("anchor", basis.float() * variances.float().sqrt().unsqueeze(1))
        self.raw = nn.Parameter(torch.zeros_like(self.anchor))

    def covariance(self):
        diagonal = self.raw.diagonal(dim1=1, dim2=2).exp()
        factor = self.anchor @ (self.raw.tril(-1) + diagonal.diag_embed())
        return factor @ factor.mT

    def prior(self):
        pi = self.logits.softmax(0).clamp_min(1e-8)
        return pi / pi.sum()

    def forward(self, e):
        # [B,S,M] real entries represent S*M/2 complex coefficients per CSI.
        pi = self.prior()
        # The numerical floor used for the likelihood is never exported.
        lower = _factor(self.covariance(), 5e-7)
        lp = _log_probs(e.flatten(0, 1), pi, lower)
        return -lp.logsumexp(1).sum() / (e.numel() / 2 * math.log(2))

    @torch.no_grad()
    def refresh(self):
        basis, var = spectrum(self.covariance())
        self.anchor.copy_(basis * var.sqrt().unsqueeze(1))
        self.raw.zero_()

    @torch.no_grad()
    def dictionary(self):
        return (self.prior().double(), *spectrum(self.covariance()))


_KEYS = ("component_priors", "component_bases", "component_eigenvalues")


def save_dictionary(path, tensors):
    np.savez(path, **{key: value.detach().cpu().numpy() for key, value in zip(_KEYS, tensors)})


def load_dictionary(path, device):
    basis, variances, pi = dictionary(path)
    return tuple(t.to(device) for t in (pi, basis, variances))

