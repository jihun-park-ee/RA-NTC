"""Optional CPU audit of the official encoder. See README.md for the pinned revision.

Use synthetic tensors for the shape-dependent operation trace only. The paper's
NMSE values come exclusively from the separately archived test measurements.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import csi


def audit(calls):
    import numpy as np
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode

    from main import build_cfg
    import modules.csicogen_codec as codec
    from modules.diffusion import build_beta_schedule, build_unet_from_cfg

    cfg = build_cfg(SimpleNamespace(
        mode="CsiCoGen", scene="indoor", command="infer", timesteps=200,
        denoiser_calls=calls, config=None, infer_batch=1, output_root=".",
        checkpoint_root=".", run_tag="audit", no_amp=True,
    ))
    assert not cfg.CODEBOOK_CLIP and cfg.DIFF_PRED_MODE == "x0"
    assert codec.get_infer_sampler(cfg) == ("ddim", 1.0)
    torch.set_num_threads(1)
    torch.manual_seed(0)
    device = torch.device("cpu")
    net = build_unet_from_cfg(cfg, device).eval()
    params = sum(p.numel() for p in net.parameters())
    references = csi.count(calls)
    plan = csi.profile(calls)
    assert params == sum(csi.csicogen()[0].values())
    shape = (cfg.IN_CHANNELS, cfg.MAT_SIZE, cfg.MAT_SIZE)
    source = np.zeros((1, *shape), dtype=np.float32)
    anchors, searches, transitions, observed = [], [], [], Counter()

    def record_layer(layer, args, result):
        if isinstance(layer, (torch.nn.Conv2d, torch.nn.Linear)):
            observed["affine_MACs"] += result.numel() * layer.weight[0].numel()
        elif layer is net:
            anchors.append(args[1].item())

    for module in net.modules():
        module.register_forward_hook(record_layer)

    class SamplerOps(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            kind = str(func).split(".")[1]
            if kind in ("mul", "sub", "rsub", "add", "div", "clamp", "pow", "sqrt"):
                observed["ddim_" + kind] += out.numel()
            elif kind in ("mm", "matmul"):
                observed["search_MACs"] += args[0].shape[1] * out.numel()
            return out

    # Substitute the offline codebook and initial state. The online search and
    # all DDIM equations still run on full-size tensors in the released code.
    def init_sampler(self, cfg, device):
        betas = build_beta_schedule(cfg.DIFF_NOISE_SCHED_INFER, cfg.DIFF_TIMESTEPS,
                                    float(cfg.DIFF_BETA_START), float(cfg.DIFF_BETA_END))
        self.acp = torch.tensor(np.cumprod(1.0 - betas), dtype=torch.float32)
        self.sqrt_acp = self.acp.sqrt()
        self.sqrt_1m_acp = (1 - self.acp).sqrt()
        self.init_noise = torch.randn(shape)
        self.codebook = torch.randn(cfg.CODEBOOK_SIZE, *shape).expand(cfg.DIFF_TIMESTEPS, -1, -1, -1, -1)

    orig_search = codec.select_codebook_index
    sampler = codec.CodebookGaussianDiffusion
    orig_update = sampler.ddim_sample_with_index

    def search(gdf, t, resid):
        searches.append(t)
        assert resid.numel() == csi.N
        with SamplerOps():
            return orig_search(gdf, t, resid)

    def update(self, pred, x, t, prev_t, *args, **kwargs):
        transitions.append((t.item(), prev_t))
        with SamplerOps():
            return orig_update(self, pred, x, t, prev_t, *args, **kwargs)

    ue = codec.CsiCoGenCodec(cfg, device)
    ue._build_net = lambda _: net
    ue._load_norm_stats = lambda: (0.0, 1.0)
    with patch.object(codec, "load_ht_mat", return_value=source), \
            patch.object(codec.sio, "savemat") as save, \
            patch.object(sampler, "__init__", init_sampler), \
            patch.object(codec, "select_codebook_index", search), \
            patch.object(sampler, "ddim_sample_with_index", update):
        ue.encode_indices(None, "./audit.mat", None)
    encoded = save.call_args.args[1]["best_idx_seq"]
    assert encoded.shape == (csi.FEEDBACK, 1)
    assert anchors == plan["schedule"]
    assert searches == list(reversed(range(csi.FEEDBACK)))
    assert transitions == [(t, t - 1) for t in searches]
    assert observed["affine_MACs"] * 2 == sum(
        v for k, v in references["network"].items()
        if k.endswith("_mac") and k not in ("attention.qk_mac", "attention.av_mac")
    )
    assert observed["search_MACs"] * 2 == references["sampler"]["search.score_mac"]
    scalar_ops = sum(v for k, v in observed.items() if k.startswith("ddim_"))
    assert scalar_ops == sum(v for k, v in references["sampler"].items() if k.startswith("ddim."))
    return dict(denoiser_calls=len(anchors), learned_parameters=params, indices=encoded.shape[0],
                searches=len(searches), nonterminal_updates=sum(p >= 0 for _, p in transitions),
                ddim_FLOPs=scalar_ops, observed=observed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("official_dir", type=Path, help="Local path to the official CsiCoGen checkout")
    args = parser.parse_args()
    sys.path.insert(0, str(args.official_dir.resolve(strict=True)))
    print(json.dumps({key: audit(d) for key, d in csi.CALLS.items()}, indent=2))
