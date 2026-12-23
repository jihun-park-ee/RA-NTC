"""Fixed-resolution transforms for the Swin NTC state dictionaries.

Both stored models use two stages and 8×8 attention windows. Reading the
trained tensors directly avoids external vision libraries, device-dependent
mask creation and training-time initialization. Input and output are signed
unit-norm CSI tensors (the reconstruction is not renormalized).
"""

from pathlib import Path

import torch
import torch.nn.functional as F


class Transforms:
    def __init__(self, checkpoint: str | Path, multi_rate: bool = False):
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self._bind(saved.get("model", saved), multi_rate)

    @classmethod
    def from_state(cls, state):
        """A differentiable view of the live 48-channel model for one batch."""
        instance = cls.__new__(cls)
        instance._bind(state, False)
        return instance

    def _bind(self, state, multi_rate):
        self.state = state
        self.width, self.depth, self.heads = (96, 2, 8) if multi_rate else (48, 1, 6)
        if self.state["ga.patch_embed.proj.weight"].shape != (self.width, 2, 2, 2):
            raise ValueError(
                "Expected 48-channel RA-NTC or 96-channel multi-rate NTC. Check level."
            )
        self.median = self.state["entropy_bottleneck.quantiles"][:, :, 1:2]
        self.floor = self.state["gaussian_conditional.scale_lower_bound.bound"]
        self.z_min = self.state["entropy_bottleneck.likelihood_lower_bound.bound"]
        self.y_min = self.state["gaussian_conditional.likelihood_lower_bound.bound"]
        # Position biases and the optional shifted-window masks are constant.
        self.bias = {}
        for key, table in self.state.items():
            if key.endswith(".attn.relative_position_bias_table"):
                prefix = key.removesuffix(".attn.relative_position_bias_table")
                index = self.state[prefix + ".attn.relative_position_index"]
                self.bias[prefix] = table[index].permute(2, 0, 1).contiguous()

    def _affine(self, x, name, fn=F.linear, **kwargs):
        return fn(x, self.state[name + ".weight"], self.state.get(name + ".bias"), **kwargs)

    def _norm(self, x, name):
        return F.layer_norm(
            x, (x.shape[-1],), self.state[name + ".weight"], self.state[name + ".bias"]
        )

    def _stage(self, x, stage, side):
        batch, channels, n_windows = x.size(0), self.width, side // 8
        for i in range(self.depth):
            block = f"{stage}.blocks.{i}"
            residual = x
            image = self._norm(x, block + ".norm1").view(batch, side, side, channels)
            shifted = i == 1 and side > 8
            if shifted:
                image = torch.roll(image, (-4, -4), dims=(1, 2))
            tiles = image.view(batch, n_windows, 8, n_windows, 8, channels)
            windows = tiles.permute(0, 1, 3, 2, 4, 5).reshape(-1, 64, channels)
            qkv = self._affine(windows, block + ".attn.qkv")
            q, k, v = qkv.view(-1, 64, 3, self.heads, channels // self.heads).permute(2, 0, 3, 1, 4)
            logits = (q * (channels // self.heads) ** -0.5) @ k.transpose(-2, -1)
            logits = logits + self.bias[block]
            if shifted:
                mask = self.state[block + ".attn_mask"]
                logits = (
                    logits.view(batch, n_windows**2, self.heads, 64, 64) + mask[:, None]
                ).view_as(logits)
            out = (logits.softmax(-1) @ v).transpose(1, 2).reshape(-1, 64, channels)
            windows = self._affine(out, block + ".attn.proj")
            tiles = windows.view(batch, n_windows, n_windows, 8, 8, channels)
            image = tiles.permute(0, 1, 3, 2, 4, 5).reshape(batch, side, side, channels)
            if shifted:
                image = torch.roll(image, (4, 4), dims=(1, 2))
            x = residual + image.view_as(residual)
            hidden = self._affine(self._norm(x, block + ".norm2"), block + ".mlp.fc1")
            x = x + self._affine(F.gelu(hidden), block + ".mlp.fc2")
        return x

    def analysis_latents(self, source):
        patches = self._affine(source, "ga.patch_embed.proj", F.conv2d, stride=2)
        x = self._norm(patches.flatten(2).transpose(1, 2), "ga.patch_embed.norm")
        image = self._stage(x, "ga.layers.0", 16).view(-1, 16, 16, self.width)
        # The archived patch merger enumerates rows first, then columns.
        merged = torch.cat([image[:, i::2, j::2] for j in (0, 1) for i in (0, 1)], dim=-1)
        x = self._norm(merged.view(-1, 64, 4 * self.width), "ga.layers.1.downsample.norm")
        x = self._affine(x, "ga.layers.1.downsample.reduction")
        x = self._norm(self._stage(x, "ga.layers.1", 8), "ga.norm")
        y = x.transpose(1, 2).reshape(-1, self.width, 8, 8).contiguous()
        z = F.leaky_relu(self._affine(y, "ha.0", F.conv2d, padding=1))
        z = F.leaky_relu(self._affine(z, "ha.2", F.conv2d, stride=2, padding=2))
        z = self._affine(z, "ha.4", F.conv2d, stride=2, padding=2)
        return y, z

    def analyze(self, source):
        y, z = self.analysis_latents(source)
        return y, torch.round(z - self.median)

    def hyper_parameters(self, z_hat):
        x = z_hat
        for name in ("hs.0", "hs.2"):
            x = F.relu(
                self._affine(x, name, F.conv_transpose2d, stride=2, padding=2, output_padding=1)
            )
        raw, means = self._affine(x, "hs.4", F.conv2d, padding=1).chunk(2, dim=1)
        return F.softplus(raw), means

    def hyper_synthesis(self, z_hat):
        scales, means = self.hyper_parameters(z_hat)
        return torch.maximum(scales, self.floor), means

    def synthesize(self, y_hat):
        x = y_hat.flatten(2).transpose(1, 2).contiguous()
        for i, side in enumerate((8, 16)):
            stage = f"gs.layers.{i}"
            x = self._stage(x, stage, side).view(-1, side, side, self.width)
            x = F.pixel_shuffle(x.permute(0, 3, 1, 2), 2).flatten(2).transpose(1, 2)
            x = self._norm(x, stage + ".upsample.norm")
            x = self._affine(x, stage + ".upsample.increment")
        x = x.transpose(1, 2).reshape(-1, self.width, 32, 32).contiguous()
        return self._affine(x, "gs.outconv", F.conv2d, padding=1)

    def z_logits(self, values, detach_parameters=False):
        """Learned hyperprior CDF evaluated at [32, 1, n] bin edges."""
        for i in range(5):
            w = self.state[f"entropy_bottleneck.matrices.{i}"]
            b = self.state[f"entropy_bottleneck.biases.{i}"]
            if detach_parameters:
                w, b = w.detach(), b.detach()
            values = F.softplus(w) @ values + b
            if i < 4:
                factor = self.state[f"entropy_bottleneck.factors.{i}"]
                if detach_parameters:
                    factor = factor.detach()
                values = values + factor.tanh() * values.tanh()
        return values

    def z_cdf(self, values):
        return self.z_logits(values).sigmoid()
