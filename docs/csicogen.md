# CsiCoGen measurements on COST2100 Indoor

The [indoor measurements](../reference/indoor.csv) contain nine points
for CsiCoGen (D10/F200), keyed as
`full10`, and 19 for CsiCoGen (D20/F200), keyed as `full20`. Each point
covers 20,000 CSI reports. The [figure and table scripts](results.md) use
these measurements directly. The procedure below describes how they were
obtained using the authors' implementation of
[Cheng et al., IEEE Wireless Communications Letters, 2026](https://doi.org/10.1109/LWC.2026.3733036).

## Official resources

Use [CsiCoGen commit `448713e`](https://github.com/CsiCoGen/CsiCoGen/tree/448713ebbab54c42f182bec719be03be2a7137ae)
and the [pinned artifact manifest](https://github.com/CsiCoGen/CsiCoGen/blob/448713ebbab54c42f182bec719be03be2a7137ae/configs/artifacts.json).
Both configurations use the same 800,162-parameter indoor model.
Use `csicogen.ckpt`, `normalization.npz` and `config.yaml` from the
indoor directory, preserving the authors' directory structure.

| Official download | SHA-256 of checkpoint or codebook |
|---|---|
| [Indoor checkpoint](https://huggingface.co/CsiCoGen/CsiCoGen/tree/4cd2bd450afaf8a8598d500ffdaa50f59cad27b4/CsiCoGen/indoor/T200) | `a8e220bb260ad9e5bc9e9103d8481052088c60e208fb2e850b3320d31e2e183a` |
| [Shared codebook](https://huggingface.co/CsiCoGen/CsiCoGen/blob/4cd2bd450afaf8a8598d500ffdaa50f59cad27b4/codebooks/T200_K256_seed42.pt) | `8142230a2bbd741c9727418cba041150672e9a3ff0d42f605a7089d4512d7f00` |

The [COST2100 indoor test file](https://huggingface.co/datasets/CsiCoGen/COST2100/tree/c2607f80f36f61fec1e8495e2fb11e4ccc4da7de)
is `DATA_Htestin.mat`. Use its `HT` array in
the authors' order. Only when starting from RA-NTC's local ordering, convert
with `HT.reshape(-1, 2, 32, 32).transpose(0, 3, 2, 1).reshape(-1, 2048)`.
The SHA-256 digest of the converted contiguous little-endian float32
array is `6c33422ba8a5d429a0a3e9038d87fc1a77efb2f94a0ead2f2926b68f4e10a5e6`.

## Inference and prefix selection

The [official command-line option](https://github.com/CsiCoGen/CsiCoGen/blob/448713ebbab54c42f182bec719be03be2a7137ae/main.py#L42-L51)
`--denoiser-calls` selects DDIM with η = 1 for these two settings.
The feedback grid comprises every integer from 199 down to 0. The denoiser
runs at the following timesteps and its prediction is reused between calls.

| Configuration | Denoising timesteps in execution order |
|---|---|
| CsiCoGen (D10/F200) | 199, 177, 155, 133, 111, 88, 66, 44, 22, 0 |
| CsiCoGen (D20/F200) | 199, 189, 178, 168, 157, 147, 136, 126, 115, 105, 94, 84, 73, 63, 52, 42, 31, 21, 10, 0 |

For example, run the following from the official checkout with its
dependencies installed. Set `TEST` to the absolute path of a MAT file
containing the indoor float32 `HT` in the order above, `CKPT` to the
root of the downloaded model files and `OUT` to a fresh absolute directory.
For the second configuration set `D=20` and `BATCH=100`. Choose a separate output directory for each run.

~~~sh
D=10
BATCH=500
mkdir -p "$OUT/steps"
STEPS=$(python -c "import numpy as np; print(','.join(map(str,np.rint(np.linspace(0,199,$D)).astype(int)[::-1][1:])))")
cat > "$OUT/eval.yaml" <<EOF
DIFF_FAST_BENCHMARK: false
TEST_FILE: '$TEST'
GT_RAW_FILE: ''
DIFF_STEP_SAVE_DIR: '$OUT/steps'
DIFF_STEP_SAVE_TIMESTEPS: '$STEPS'
EOF
python main.py infer --mode CsiCoGen --scene indoor --timesteps 200 \
  --denoiser-calls "$D" --infer-batch "$BATCH" --checkpoint-root "$CKPT" \
  --local-files-only --config "$OUT/eval.yaml" --output-root "$OUT" --run-tag measure
~~~

The [UE loop](https://github.com/CsiCoGen/CsiCoGen/blob/448713ebbab54c42f182bec719be03be2a7137ae/modules/csicogen_codec.py#L235-L266)
computes **all 200 indices** per report, even for a short transmitted prefix.
There are 200 [searches](https://github.com/CsiCoGen/CsiCoGen/blob/448713ebbab54c42f182bec719be03be2a7137ae/modules/codebook.py#L236-L240)
over 256 vectors of length 2,048 and 199 state transitions. At timestep
zero, the [sampler](https://github.com/CsiCoGen/CsiCoGen/blob/448713ebbab54c42f182bec719be03be2a7137ae/modules/csicogen_codec.py#L168-L185)
returns the prediction directly, so the last index is never transmitted.
The [Table I calculation](../reference/ue_cost/README.md) counts this full
UE run at every rate, including 0.8 bpc.

The [decoder snapshot](https://github.com/CsiCoGen/CsiCoGen/blob/448713ebbab54c42f182bec719be03be2a7137ae/modules/csicogen_codec.py#L389-L415)
at timestep `t` records the clean-channel prediction **before** the index
at `t` affects the next state. This prediction therefore uses exactly the
first `L = 199 - t` indices. Skip the initial prediction at 199 and pair each
remaining denoising timestep with `indices.mat` → `best_idx_seq[:L, :]`,
in feedback order. The final prefix contains 199 indices.

## Scoring and packet checks

For CsiCoGen, use the indoor checkpoint's mean and standard
deviation. Skip the per-report unit-norm preprocessing used for RA-NTC.
To compute NMSE, compare `HT.reshape(-1, 2, 32, 32)` with
`ldm_ddpm_rec.transpose(0, 3, 1, 2)`
from `steps/step_rec_t{t}.mat` after subtracting 0.5 from both in float64.
For each sample, divide the squared reconstruction error by the squared
norm of the centered source. Apply `10 log10` to the mean of these 20,000
ratios. The last snapshot matches the final reconstruction.

Our evaluation applied the [RA-NTC arithmetic coder](../ra_ntc/arithmetic.py)
after official inference. We encoded each actual prefix separately and
verified exact recovery of every index.
The 16-bit CDF has boundaries `256*i` for `i = 0,...,256`. Each report
occupies `8*L + 8` bits, including two termination bits and six padding
bits. The receiver knows the operating point. The total over the test set
is `20000*(8*L + 8)` bits. Divide by `20000*1024` to obtain bpc. At the
last point, 1,592 raw index bits become 1,600 transmitted bits per CSI.

With 1,024 complex coefficients per CSI report, 0.8 bpc corresponds to
819.2 coded bits per report on average. This comparison rate falls between
the measurements for prefixes of 88 and 111 indices for D10/F200 and
94 and 105 indices for D20/F200. We interpolate NMSE in dB linearly between
the two measured rates bracketing 0.8 bpc for each method and compute gains
before rounding.

| Indoor method | Bracketing rates (bits/CSI) | NMSE at 0.8 bpc (dB) | Gain of RA-NTC, K = 128 (dB) |
|---|---:|---:|---:|
| CsiCoGen (D10/F200) | 712 and 896 | −17.81 | 14.09 |
| CsiCoGen (D20/F200) | 760 and 848 | −20.45 | 11.44 |
| RA-NTC, K = 128 | 714.9412 and 970.8740 | −31.90 | — |
