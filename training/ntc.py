"""Trainable 48/32 base using the same transforms as the arithmetic codec."""
import math

import torch
from torch import nn

from ra_ntc.base_model import Transforms


class _LowerBound(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, floor):
        ctx.save_for_backward(x, floor)
        return torch.maximum(x, floor)

    @staticmethod
    def backward(ctx, grad):
        x, floor = ctx.saved_tensors
        # A step can move a parameter back above its floor.
        return grad * ((x >= floor) | (grad < 0)), None


def _bound(value):
    node = nn.Module()
    node.register_buffer("bound", torch.tensor(value))
    return node


def _block():
    """Parameters of one width-48, six-head Swin block on 8 x 8 windows."""
    block = nn.Module()
    block.norm1 = nn.LayerNorm(48)
    block.norm2 = nn.LayerNorm(48)
    block.mlp = nn.Module()
    block.mlp.fc1 = nn.Linear(48, 192)
    block.mlp.fc2 = nn.Linear(192, 48)
    block.attn = attn = nn.Module()
    attn.qkv = nn.Linear(48, 144)
    attn.proj = nn.Linear(48, 48)
    attn.relative_position_bias_table = nn.Parameter(torch.empty(225, 6))
    nn.init.trunc_normal_(attn.relative_position_bias_table, std=0.02)
    ids = torch.arange(64)
    offsets = (ids // 8) * 15 + ids % 8
    attn.register_buffer("relative_position_index", offsets[:, None] - offsets[None] + 112)
    return nn.ModuleList([block])


def _transform(encoder):
    transform = nn.Module()
    if encoder:
        transform.patch_embed = nn.Module()
        transform.patch_embed.proj = nn.Conv2d(2, 48, 2, stride=2)
        transform.patch_embed.norm = nn.LayerNorm(48)
        transform.norm = nn.LayerNorm(48)
    else:
        transform.outconv = nn.Conv2d(48, 2, 3, padding=1)
    transform.layers = nn.ModuleList()
    for stage in range(2):
        layer = nn.Module()
        layer.blocks = _block()
        if encoder and stage == 1:
            layer.downsample = nn.Module()
            layer.downsample.norm = nn.LayerNorm(192)
            layer.downsample.reduction = nn.Linear(192, 48, bias=False)
        elif not encoder:
            layer.upsample = nn.Module()
            layer.upsample.norm = nn.LayerNorm(12)
            layer.upsample.increment = nn.Linear(12, 48, bias=False)
        transform.layers.append(layer)
    for module in transform.modules():
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
    return transform


def _hyperprior():
    prior = nn.Module()
    prior.matrices, prior.biases, prior.factors = (nn.ParameterList() for _ in range(3))
    widths = (1, 3, 3, 3, 3, 1)
    for i, (a, b) in enumerate(zip(widths, widths[1:])):
        initial = math.log(math.expm1(10 ** -0.2 / b))
        prior.matrices.append(nn.Parameter(torch.full((32, b, a), initial)))
        prior.biases.append(nn.Parameter(torch.empty(32, b, 1).uniform_(-0.5, 0.5)))
        if i < 4:
            prior.factors.append(nn.Parameter(torch.zeros(32, b, 1)))
    prior.quantiles = nn.Parameter(torch.tensor([-10., 0., 10.]).repeat(32, 1, 1))
    tail = math.log(2e9 - 1)
    prior.register_buffer("target", torch.tensor([-tail, 0., tail]))
    prior.likelihood_lower_bound = _bound(1e-9)
    return prior


def _round(x):
    return x + (x.round() - x).detach()


class BaseNTC(nn.Module):
    """The exported model state can be opened directly by Transforms."""

    def __init__(self):
        super().__init__()
        self.ga = _transform(True)
        self.gs = _transform(False)
        self.ha = nn.Sequential(
            nn.Conv2d(48, 32, 3, padding=1), nn.LeakyReLU(),
            nn.Conv2d(32, 32, 5, stride=2, padding=2), nn.LeakyReLU(),
            nn.Conv2d(32, 32, 5, stride=2, padding=2),
        )
        self.hs = nn.Sequential(
            nn.ConvTranspose2d(32, 48, 5, stride=2, padding=2, output_padding=1), nn.ReLU(),
            nn.ConvTranspose2d(48, 96, 5, stride=2, padding=2, output_padding=1), nn.ReLU(),
            nn.Conv2d(96, 96, 3, padding=1),
        )
        self.entropy_bottleneck = _hyperprior()
        self.gaussian_conditional = nn.Module()
        self.gaussian_conditional.scale_lower_bound = _bound(0.11)
        self.gaussian_conditional.likelihood_lower_bound = _bound(1e-9)

    def forward(self, x):
        f = Transforms.from_state(self.state_dict(keep_vars=True))
        y, z = f.analysis_latents(x)
        z_hat = _round(z - f.median) + f.median
        scales, means = f.hyper_parameters(z_hat)
        scales = _LowerBound.apply(scales, f.floor)
        y_hat = _round(y - means) + means
        estimate = f.synthesize(y_hat)

        # Uniform noise is used only in the rate path during training.
        if self.training:
            z_rate = z + torch.empty_like(z).uniform_(-0.5, 0.5)
            y_rate = y + torch.empty_like(y).uniform_(-0.5, 0.5)
        else:
            z_rate, y_rate = z_hat, y_hat
        hyper = z_rate.transpose(0, 1).reshape(32, 1, -1)
        pz = f.z_cdf(hyper + 0.5) - f.z_cdf(hyper - 0.5)
        u = (y_rate - means).abs()
        divisor = math.sqrt(2) * scales
        py = (torch.erfc((u - 0.5) / divisor) - torch.erfc((u + 0.5) / divisor)) * 0.5
        bits = -(_LowerBound.apply(pz, f.z_min).log2().sum()
                 + _LowerBound.apply(py, f.y_min).log2().sum())
        return estimate, bits / (1024 * len(x))

    def auxiliary_loss(self):
        f = Transforms.from_state(self.state_dict(keep_vars=True))
        prior = self.entropy_bottleneck
        logits = f.z_logits(prior.quantiles, detach_parameters=True)
        return (logits - prior.target).abs().sum()

