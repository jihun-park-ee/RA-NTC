"""CsiCoGen D/F encoder for Table I. See README.md for source and cost conventions."""

K, SIDE, CHANNELS = 256, 32, 2
WIDTH, BLOCKS, EVERY, HEADS, GROUPS = 96, 4, 4, 4, 8
PITCH = 4
N = CHANNELS * SIDE**2
FEEDBACK = 200
CALLS = {"full10": 10, "full20": 20}


def csicogen():
    """Both schedules use the same full-size denoiser with attention at 8 x 8."""
    c, blocks, points = 96, 4, 8 * 8
    params = {
        "time_embedding": 2 * (c + 1) * c,
        "input_output": 18 * c + c + 2 * c + 18 * c + 2,
        "residual_blocks": blocks * (4 * c + 2 * (9 * c * c + c) + 2 * c * (c + 1)),
        "attention": 2 * c + 4 * (c + 1) * c,
    }
    denoiser = {
        "convolutions": (N // 2) * (36 * c + 18 * blocks * c * c),
        "time_projection": (2 + 2 * blocks) * c * c,
        "attention": points * 4 * c * c + 2 * points**2 * c,
    }
    return params, denoiser


def profile(calls):
    """Mirror make_infer_schedules and iter_feedback_blocks in csicogen_codec.py."""
    if not isinstance(calls, int) or calls not in CALLS.values():
        raise ValueError("Expected 10 or 20 denoiser calls for F=200")
    # Same grid as rint(linspace(0, F-1, D))[::-1]. Neither D has half-ties.
    anchors = [round(i * (FEEDBACK - 1) / (calls - 1)) for i in reversed(range(calls))]
    blocks = [range(a, b, -1) for a, b in zip(anchors, anchors[1:] + [-1])]
    feedback = [t for block in blocks for t in block]
    assert feedback == list(reversed(range(FEEDBACK)))
    return {
        "schedule": anchors,
        "denoiser_calls": len(blocks),
        "searches_per_call": [len(block) for block in blocks],
        "searches": len(feedback),
        "ddim_eta": 1.0,
        "ddim_updates": sum(t > 0 for t in feedback),
        "prefix_lengths": [FEEDBACK - 1 - t for t in anchors[1:]],
    }


def _network(denoises):
    """Count one report, including standardization once before the outer loop."""
    batch = 1
    pixel = SIDE**2
    c = WIDTH
    hidden = pixel * c
    gsize = hidden // GROUPS
    assert hidden == gsize * GROUPS and c % HEADS == 0 and SIDE % PITCH == 0
    tokens = (SIDE // PITCH) ** 2
    layers = BLOCKS // EVERY
    norms = 2 * BLOCKS + layers + 1
    # Per forward pass, summed over the whole batch, then repeated D times.
    f = {}
    parameters = 0

    def affine(label, repeat, sites, cin, cout, kernel=1):
        nonlocal parameters
        weights = cin * cout * kernel**2
        parameters += repeat * (weights + cout)
        f[label + "_mac"] = 2 * batch * repeat * sites * weights
        f[label + "_bias"] = batch * repeat * sites * cout

    affine("stem", 1, pixel, CHANNELS, c, 3)
    affine("blocks.conv", 2 * BLOCKS, pixel, c, c, 3)
    affine("tail", 1, pixel, c, CHANNELS, 3)
    affine("time.mlp", 2, 1, c, c)
    affine("time.modulation", BLOCKS, 1, c, 2 * c)
    affine("attention.qkv", layers, tokens, c, 3 * c)
    affine("attention.proj", layers, tokens, c, c)
    parameters += norms * 2 * c
    par, mac = csicogen()
    assert parameters == sum(par.values()) == 800162
    assert sum(mac.values()) == 686254080

    # Activation and normalization accounting in models/net.py.
    f["group_norm"] = batch * norms * GROUPS * (7 * gsize + 2)
    f["spatial_silu"] = batch * 3 * hidden * (2 * BLOCKS + 1)
    f["time.silu"] = batch * 3 * c * (1 + BLOCKS)
    # log(10000)/(c/2-1), then mul+exp on c/2 shared frequencies.
    f["time.frequencies"] = 2 + 2 * (c // 2)
    f["time.phase_sin_cos"] = batch * 3 * (c // 2)
    # Each (1+scale) is computed at C scalars before spatial broadcast.
    f["blocks.affine_conditioning"] = batch * BLOCKS * (c + 2 * hidden)
    f["blocks.skip"] = batch * BLOCKS * hidden

    # Each 4x4 average costs 15 additions plus 1 division.
    f["attention.avg_pool"] = batch * layers * tokens * c * PITCH**2
    f["attention.qk_mac"] = batch * layers * 2 * tokens**2 * c
    f["attention.logit_scale"] = batch * layers * HEADS * tokens**2
    f["attention.softmax"] = batch * layers * HEADS * tokens * (5 * tokens - 2)
    f["attention.av_mac"] = batch * layers * 2 * tokens**2 * c
    f["attention.skip"] = batch * layers * hidden
    assert sum(v for k, v in f.items() if k.endswith("_mac")) == batch * 1372508160
    network = {k: v * denoises for k, v in f.items()}
    # (x-mean)/(std+1e-7) with one scalar addition shared by the batch.
    network["input.standardize"] = 2 * batch * N + 1

    return network


def _sampler(path):
    # One residual and a dense codebook search per feedback step. At t=0
    # the search still runs, but ddim_sample_with_index returns x0 immediately.
    searches, updates = path["searches"], path["ddim_updates"]
    terms = {
        "search.residual": searches * N,
        "search.score_mac": searches * 2 * K * N,
        # predict_noise_from_start uses a scalar clamp and three vector ops.
        "ddim.predict_noise": updates * (1 + 3 * N),
        "ddim.ratio": updates * 3,
        "ddim.sigma": updates * 7,
        "ddim.direction": updates * 5,
        # sqrt(alpha_prev) and three products plus two sums per coordinate.
        "ddim.update": updates * (1 + 5 * N),
    }
    assert sum(terms.values()) == FEEDBACK * (N + 2 * K * N) + (FEEDBACK - 1) * (8 * N + 17)
    return terms


def count(calls):
    """Online cost of the full UE encode, independent of the transmitted prefix."""
    path = profile(calls)
    return {"network": _network(path["denoiser_calls"]), "sampler": _sampler(path)}
