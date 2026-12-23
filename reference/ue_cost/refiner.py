"""Per-CSI inference FLOPs of the water-conditioned rank-8 refiner."""

S, M, H, R, E, D = 16, 128, 64, 8, 16, 32


def _layers(k):
    if type(k) is not int or k < 1:
        raise ValueError("K must be a positive integer")
    # Each affine layer is applied to each segment. The indexed nu_head
    # is counted separately because only its selected rows are computed.
    return {
        "context_feature": [(M, H), (H, H)],
        "context_pool_score": [(H, 16), (16, 1)],
        "context_global_fusion": [(2 * H, 128), (128, H)],
        "context_pi_head": [(H, k)],
        "variance_qkv": [(H + E, D), (H, D), (H, D)],
        "variance_fusion": [(H + E + D, H)],
        "variance_adapter": [(H, H), (H, H)],
        "variance_scale": [(H, 1)],
    }


def parameter_counts(k):
    """Learned storage. Registered buffers, including the GMTC basis, are excluded."""
    return {
        "refiner_affine": sum((m + 1) * n for group in _layers(k).values() for m, n in group),
        "refiner_positional_and_component": S * H + k * E,
        "refiner_FiLM": 2 * ((1 + 1) * 16 + (16 + 1) * 128),
        "refiner_variance_head": (H + 1) * k * R,
        "refiner_rank_basis": k * R * M,
    }


def params(k):
    return sum(parameter_counts(k).values())


def count(k, ranks=4):
    """Return nonoverlapping per-operation FLOPs, keyed by context/variance stage."""
    operations = {}
    for stage, layers in _layers(k).items():
        operations[stage + "_matrix"] = 2 * S * sum(m * n for m, n in layers)
        operations[stage + "_bias"] = S * sum(n for _, n in layers)

    operations.update(
        {
            "context_feature_gelu": 5 * S * 2 * H,
            "context_position_add": S * H,
            "context_pool_score_tanh": S * 16,
            "context_pool_softmax": 5 * S - 2,
            "context_pool_multiply": S * H,
            "context_pool_reduce": (S - 1) * H,
            "context_global_fusion_gelu": 5 * S * 128,
            "context_global_residual_add": S * H,
            "context_logit_add": S * k,
            "context_log_softmax": S * (5 * k - 1),
            "variance_qk_matrix": 2 * S * S * D,
            "variance_attention_div": S * S,
            "variance_attention_softmax": S * (5 * S - 2),
            "variance_av_matrix": 2 * S * S * D,
            "variance_fusion_residual_add": S * H,
            "variance_adapter_gelu": 5 * S * H,
            "variance_adapter_residual_add": S * H,
            "variance_selected_gain_matrix": 2 * S * H * R,
            "variance_selected_gain_bias": S * R,
            "variance_selected_basis_matrix": 2 * S * R * M,
            "variance_shape_mean": S * ((M - 1) + 1),
            "variance_center_subtract": S * M,
            "variance_scale_add": S * M,
            "variance_delta_div": S * M,
            "variance_delta_tanh": S * M,
            "variance_delta_mul": S * M,
            "variance_selected_anchor_add": S * M,
            "variance_exp": S * M,
        }
    )
    # Normalize log water, apply the 1-16-128 MLP, then modulate 16 x 64.
    film = 2 + 2 * 16 + 16 + 5 * 16 + 2 * 16 * 128 + 128 + H + 2 * S * H
    operations.update(context_film=film, variance_film=film)
    # Shared context once. Each candidate rank invokes the complete variance
    # head (including key and value projections) as in the packet encoder.
    return {
        name: value * (ranks if name.startswith("variance_") else 1)
        for name, value in operations.items()
    }
