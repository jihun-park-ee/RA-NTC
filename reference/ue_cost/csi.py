"""Full CsiCoGen T100 and T200 encoders. Each MAC counts as two FLOPs."""

K, SIDE, CHANNELS = 256, 32, 2
WIDTH, BLOCKS, EVERY, HEADS, GROUPS = 96, 4, 4, 4, 8
PITCH = 4
N = CHANNELS * SIDE**2


def csicogen():
    """Both full CsiCoGen denoisers use one attention layer at 8 x 8."""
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


def _batch(batch, steps):
    """Count the encoder's explicit operations for a complete batch."""
    if not isinstance(batch, int) or batch < 1:
        raise ValueError("Expected a positive integer batch size")
    if not isinstance(steps, int) or steps not in (100, 200):
        raise ValueError("The two released DDPM profiles have 100 or 200 steps")
    # make_infer_schedules returns the same full list for both schedules.
    # encode_indices runs to t=0 regardless of the prefix length at the receiver.
    schedule = tuple(range(steps - 1, -1, -1))
    denoises = searches = updates = len(schedule)
    pixel = SIDE**2
    c = WIDTH
    hidden = pixel * c
    gsize = hidden // GROUPS
    assert hidden == gsize * GROUPS and c % HEADS == 0 and SIDE % PITCH == 0
    tokens = (SIDE // PITCH) ** 2
    layers = BLOCKS // EVERY
    norms = 2 * BLOCKS + layers + 1
    # Per forward pass, summed over the whole batch, then repeated T times.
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

    # encode_indices computes the subtraction INSIDE the feedback loop.
    # Both profiles use the DDPM path even at t=0. The final noise is masked,
    # but q_posterior and p_sample_with_index still evaluate all terms.
    # At 800 bits per sample, the UE transmits the first 99 indices.
    search = {
        "search.residual": batch * searches * N,
        "search.score_mac": batch * searches * 2 * K * N,
        "ddpm.posterior_mean": batch * updates * 3 * N,
        "ddpm.noise_scale": batch * updates * 3,
        "ddpm.update": batch * updates * 2 * N,
    }
    assert search["search.score_mac"] == batch * steps * 1048576
    assert sum(search.values()) == batch * steps * 1060867
    return {"network": network, "sampler": search}


def count(steps):
    """Disjoint scalar operation counts for one report and one complete UE encode."""
    return _batch(1, steps)
