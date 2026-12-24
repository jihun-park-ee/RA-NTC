# CsiCoGen UE cost at 0.8 bpc

[Cheng et al.](https://doi.org/10.1109/LWC.2026.3733036) provide the [official code](https://github.com/CsiCoGen/CsiCoGen/tree/448713ebbab54c42f182bec719be03be2a7137ae). The two configurations use the same full-size indoor denoiser. In [main.py](https://github.com/CsiCoGen/CsiCoGen/blob/448713ebbab54c42f182bec719be03be2a7137ae/main.py#L17-L50), passing `--mode CsiCoGen --timesteps 200 --denoiser-calls D` with D equal to 10 or 20 sets the denoising schedule, keeps all 200 feedback steps and selects DDIM with η = 1. The model predicts the clean sample directly, with clipping disabled.

## Full encoding and prefix measurements

The [encoder](https://github.com/CsiCoGen/CsiCoGen/blob/448713ebbab54c42f182bec719be03be2a7137ae/modules/csicogen_codec.py#L198-L265) calls the network once per denoising anchor. The anchors are the rounded, equally spaced points from 199 to 0 inclusive. Each anchor prediction is reused until the next anchor. The inner loop computes all 200 indices, including a search at t = 0. At this last step the [DDIM update](https://github.com/CsiCoGen/CsiCoGen/blob/448713ebbab54c42f182bec719be03be2a7137ae/modules/csicogen_codec.py#L163-L185) returns the clean prediction immediately. Only the first 199 indices affect reconstruction.

The receiver's clean prediction at anchor t requires the first L = 199 − t indices, giving 9 measured nonempty prefixes for D10/F200 and 19 for D20/F200. Each uniformly arithmetic-coded packet uses 8L + 8 bits including termination and byte padding. Both ends know L at the selected operating point. There is no extra header.

At 1,024 complex coefficients per CSI report, 0.8 bpc corresponds to 819.2 coded bits per report on average. We interpolate NMSE in dB linearly between the two [measured rates](../indoor.csv) bracketing 0.8 bpc for each method. The UE cost includes all 200 searches regardless of the transmitted prefix.

| Configuration | Bracketing L | Bracketing bits | NMSE at 0.8 bpc | RA-NTC K=128 gain |
|---|---:|---:|---:|---:|
| CsiCoGen (D10/F200) | 88, 111 | 712, 896 | −17.81 dB | 14.09 dB |
| CsiCoGen (D20/F200) | 94, 105 | 760, 848 | −20.45 dB | 11.44 dB |

For RA-NTC with K = 128, interpolation between 714.9412 and 970.8740 coded bits per report gives −31.90 dB at 0.8 bpc. Differences use the unrounded interpolated values.

## Operation counts

Table I counts online UE work for one CSI sample using prepared tables. One multiply–accumulate costs two FLOPs. Each scalar arithmetic operation, clamp bound, or special function costs one. Comparisons for ranking, data movement, integer arithmetic coding and byte packing contribute no floating-point operations. Receiver work is excluded.

The [denoiser](https://github.com/CsiCoGen/CsiCoGen/blob/448713ebbab54c42f182bec719be03be2a7137ae/models/net.py) uses 96 channels, four residual blocks and one attention layer at 8 × 8. Both schedules share 800,162 learned parameters. The fixed codebooks are excluded from learned model size. Their 200 × 256 × 2,048 FP32 entries occupy 400 MiB when materialized. A forward pass costs 686,254,080 MACs plus 11,924,082 scalar FLOPs, or 1,384,432,242 FLOPs. Input standardization adds 4,097 FLOPs once. The operation-level terms are in [csi.py](csi.py).

For N = 2 × 32 × 32 = 2,048 real entries, [each codebook search](https://github.com/CsiCoGen/CsiCoGen/blob/448713ebbab54c42f182bec719be03be2a7137ae/modules/codebook.py#L236-L240) costs N subtractions and 2 × 256 × N FLOPs for the score matrix. Each nonterminal DDIM step costs 3N + 1 for noise prediction, 3 for the ratio, 7 for σ, 5 for the direction coefficient and 5N + 1 for the state update. Thus both schedules incur 200 × (N + 2 × 256 × N) + 199 × (8N + 17) = 213,388,599 sampler FLOPs.

| UE FLOPs per CSI | CsiCoGen (D10/F200) | CsiCoGen (D20/F200) |
|---|---:|---:|
| Input standardization | 4,097 | 4,097 |
| Denoising | 13,844,322,420 | 27,688,644,840 |
| Residuals and codebook searches | 210,124,800 | 210,124,800 |
| DDIM state transitions | 3,263,799 | 3,263,799 |
| Total | 14,057,715,116 | 27,902,037,536 |

## Optional runtime check

In an environment with the official dependencies and PyTorch (checked with 2.6.0), run the following from this directory against the pinned checkout.

```sh
python -B audit_csicogen.py /path/to/CsiCoGen
```

The CPU audit runs the official encoder loops on a synthetic CSI tensor with randomly initialized weights and a shape-matched synthetic codebook. Forward hooks check parameters, calls and convolutional and linear MACs. PyTorch dispatch checks the codebook matrix products and DDIM operations. The audit verifies execution counts only. The performance values above come from archived test measurements. Rebuilding Table I from the archive needs only Python's standard library.
