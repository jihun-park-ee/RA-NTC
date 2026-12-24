"""UE FLOPs for multirate NTC or the RA-NTC base including local synthesis."""
from collections import Counter


def _norm(vectors, width):
    # mean n, centering n, variance 2n, eps+rsqrt 2, scaling n, affine 2n.
    return vectors * (7 * width + 2)


def count(multi=False) -> dict[str, int]:
    """Return disjoint substage FLOP counts per unit-norm complex 32x32 CSI."""
    c, depth, heads = (96, 2, 8) if multi else (48, 1, 6)
    h = 32
    win = 8 * 8
    f = Counter()

    def affine(name, sites, cin, cout, kernel=1, *, bias=True, out_sites=None):
        # Transposed convolution MACs use the input grid, bias uses output grid.
        f[name + "_mac"] += 2 * sites * cin * cout * kernel**2
        if bias:
            f[name + "_bias"] += (sites if out_sites is None else out_sites) * cout

    def stage(transform, side):
        name = f"{transform}.swin{side}."
        tokens = side**2
        for i in range(depth):
            f[name + "layer_norm"] += 2 * _norm(tokens, c)
            affine(name + "qkv", tokens, c, 3 * c)
            f[name + "q_scale"] += tokens * c
            # Each head sees c / heads features. Two dense attention products.
            f[name + "qk_mac"] += 2 * tokens * win * c
            f[name + "relative_bias"] += tokens * heads * win
            if i == 1 and side > 8:
                f[name + "shift_mask"] += tokens * heads * win
            f[name + "softmax"] += tokens * heads * (5 * win - 2)
            f[name + "av_mac"] += 2 * tokens * win * c
            affine(name + "proj", tokens, c, c)
            affine(name + "fc1", tokens, c, 4 * c)
            f[name + "gelu"] += 5 * tokens * 4 * c
            affine(name + "fc2", tokens, 4 * c, c)
            f[name + "residual_add"] += 2 * tokens * c

    # Analysis. Four 16x16 feature locations concatenate to one 4c vector.
    affine("ga.patch", 16**2, 2, c, 2)
    f["ga.patch_norm"] = _norm(16**2, c)
    stage("ga", 16)
    f["ga.merge_norm"] = _norm(8**2, 4 * c)
    affine("ga.merge", 8**2, 4 * c, c, bias=False)
    stage("ga", 8)
    f["ga.final_norm"] = _norm(8**2, c)

    # Hyper-analysis. LeakyReLU uses the static max(x, alpha*x) convention.
    affine("ha.conv0", 8**2, c, h, 3)
    affine("ha.conv2", 4**2, h, h, 5)
    affine("ha.conv4", 2**2, h, h, 5)
    f["ha.leaky_relu"] = 2 * (8**2 + 4**2) * h
    nz = 2**2 * h
    f["z.center"] = nz
    f["z.round"] = nz
    f["z.add_median"] = nz

    # Hyper-synthesis. Softplus(raw) then maximum(scale, floor).
    affine("hs.transpose0", 2**2, h, c, 5, out_sites=4**2)
    affine("hs.transpose2", 4**2, c, 2 * c, 5, out_sites=8**2)
    affine("hs.conv4", 8**2, 2 * c, 2 * c, 3)
    f["hs.relu"] = 4**2 * c + 8**2 * 2 * c
    ny = 8**2 * c
    f["hs.softplus"] = 3 * ny
    f["hs.floor_bound"] = ny

    # Fine and native levels use round. The extra offset and floor for a coarse
    # level are handled by the caller before interpolation at the target rate.
    f["y.center"] = ny
    f["y.divide_step"] = ny
    f["y.round"] = ny
    if not multi:
        f["y.add_means"] = ny
        for side in (8, 16):
            stage("gs", side)
            sites = (side * 2) ** 2
            # PixelShuffle maps c features to c/4 before normalization.
            f[f"gs.up{side}.norm"] = _norm(sites, c // 4)
            affine(f"gs.up{side}.increment", sites, c // 4, c, bias=False)
        affine("gs.output", 32**2, c, 2, 3)
    return dict(f)


def ntc(c, depth, heads, local_decode):
    """Compute UE parameter and multiply-accumulate counts at 32 x 32.

    The hyper-synthesis network runs at both endpoints. Only the two-layer
    codec requires the UE to synthesize a local CSI reconstruction.
    """
    # Two stages. Each window has 64 tokens and a 15 x 15 bias table.
    nblocks = 2 * depth
    # QKV, projection, MLP, their biases, two LayerNorms and relative bias.
    block = 12 * c * c + 13 * c + 15 * 15 * heads
    hyper = 32
    params = {
        "analysis": nblocks * block + 2 * 2 * 2 * c + 3 * c + 4 * c * c + 8 * c + 2 * c,
        "hyper_analysis": 9 * c * hyper + 2 * 25 * hyper**2 + 3 * hyper,
        "hyper_synthesis": 25 * c * hyper + 25 * c * (2 * c) + 9 * (2 * c) ** 2 + 5 * c,
        # z prior: five matrices, biases, four factors and three quantiles.
        "hyperprior": hyper * ((3 + 3 * 9 + 3) + 13 + 12 + 3),
    }
    attention = (16**2 + 8**2) * depth * (12 * c * c + 2 * 64 * c)
    macs = {
        "analysis": attention + 256 * 4 * 2 * c + 64 * 4 * c * c,
        "hyper_analysis": 64 * 9 * c * hyper + (16 + 4) * 25 * hyper**2,
        # Count transposed convolutions using input sites, including borders.
        "hyper_synthesis_transposed": 4 * 25 * hyper * c + 16 * 25 * c * (2 * c),
        "hyper_synthesis_final": 64 * 9 * (2 * c) ** 2,
    }
    if local_decode:
        params["synthesis"] = nblocks * block + 2 * ((c // 4) * c + 2 * (c // 4)) + 18 * c + 2
        macs["synthesis"] = attention + (256 + 1024) * (c // 4) * c + 1024 * 18 * c
    return params, macs
