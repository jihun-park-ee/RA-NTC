# Base pretraining and joint learning

Run the commands from the repository root. The trainer uses PyTorch directly,
including the attention blocks, hyperprior, and full-covariance mixture. A CUDA
device is recommended for full training. Use a separate output directory for
each run. No training command opens the test split.

## Start from the shared λ = 2 NTC

Save the [release checkpoint](weights.md) as `weights/ntc_lambda2.pt`.
Both commands skip pretraining and fit the initial GMM on training residuals.
The NTC remains trainable during joint optimization.

~~~sh
python train_joint.py --train data/DATA_Htrainin.mat --validation data/DATA_Hvalin.mat --pretrained weights/ntc_lambda2.pt --components 64 --out runs/k64
python train_joint.py --train data/DATA_Htrainin.mat --validation data/DATA_Hvalin.mat --pretrained weights/ntc_lambda2.pt --components 128 --out runs/k128
~~~

## Train from scratch

~~~sh
python train_joint.py --train data/DATA_Htrainin.mat --validation data/DATA_Hvalin.mat --components 128 --out runs/scratch128
~~~

The default generates the high-rate initialization first (500 epochs at
λ = 0.001), then trains 500 epochs at λ = 2. Both stages select the best
validation RD objective checked every five epochs. The high-rate checkpoint
is temporary. After loading it, the trainer keeps only the λ = 2 pretraining
state as `pretrained.pt`. To reuse this state for K = 64, run

~~~sh
python train_joint.py --train data/DATA_Htrainin.mat --validation data/DATA_Hvalin.mat --pretrained runs/scratch128/pretrained.pt --components 64 --out runs/scratch64
~~~

Use an existing λ = 2 state with `--pretrained FILE` to skip both stages.
An optional `--dictionary FILE` starts from the matching zero-mean GMM.
Without it, the model fits a new dictionary to training residuals. For
base-only pretraining followed by the initial EM fit, use
`--joint-epochs 0`.

The loader accepts Mat files with HT in stored order and signed NumPy inputs
of shape [samples, 2, 32, 32]. Keep at least 1,000 validation samples or
reduce `--validation-count`. Training and validation both use unit Frobenius
norm, with the same segment permutation as inference.

## Algorithm 1

1. The 48-channel, six-head base uses two Swin stages of depth one and a
   32-channel hyperprior. The reconstruction path uses hard rounding with
   a straight-through gradient. Uniform noise is used for the rate estimate.
   The auxiliary optimizer updates the learned hyperprior quantiles.
2. The zero-mean EM fit uses the log energy profile of a global KLT for
   K-means initialization. K-means uses at most 400,000 segments. All training
   segments contribute to the subsequent streamed full-covariance EM fit.
   The default maximum is 15 iterations. Reduce `--em-chunk` from 2048
   to lower accelerator memory usage during EM.
3. The joint stage minimizes the base rate plus continuous mixture NLL in
   bits per complex coefficient. The base and GMM learning rates start at
   1e-5 and 1e-6. The batch size is 50 and the default budget is 600 epochs.
   The lower triangular correction has a positive exponential diagonal.
   Every 50 minibatches the current covariance becomes the next anchor,
   and the correction returns to the identity. A 5e-7 diagonal is used only
   for numerical Cholesky factorization in the training likelihood.
4. Every ten epochs, fit the mixture again to the current training residuals
   and restart the mixture optimizer. Check the initial pair and each refit
   on the first 1,000 validation examples. An off-cycle final epoch is also
   checked with its current covariance. Reduce the learning rates on a
   validation plateau. The selected checkpoint contains the base and
   dictionary from the same validation event.

## Artifacts

| File | Contents |
| --- | --- |
| pretrained.pt | Selected λ = 2 state, created only when pretraining locally |
| base.pt | Selected joint state under model and integer selection epoch |
| dictionary.npz | component_priors [K], component_bases [K,128,128] with column eigenvectors, component_eigenvalues [K,128] in descending order |
| history.jsonl | Training losses, selection curves, target rates, and checkpoint decisions |

The training objective can be negative because the residual term is a
continuous density. Checkpoints are ranked by a separate validation sweep.
MAP labels are fixed in this sweep. Reverse water-filling determines the
allocation and the scalar table gives hard reconstructions. Observation
rates combine base likelihoods, index self-information, and discrete
coefficient probabilities from the integer CDFs. These are estimates.
Only the evaluation codec counts bytes, including packet overhead.

For comparability across epochs, the sweep fixes an interior grid of total
rates from the initial validation curve. At each event it linearly
interpolates the NMSE in dB over that grid and minimizes its mean.
A candidate without full coverage receives a null score and is ineligible.

This is a portable training implementation. The training jobs behind the
archived curves used their own optimizer initialization, quantizer tables
and physical-domain validation sweep. The public trainer uses the released
table and unit-normalized validation error, with no extrapolation. Exact
checkpoint selection and numerical results can differ. The archived
K = 64 and K = 128 selections were at epochs 400 and 600 respectively.
A new training run must be evaluated with its own selected pair and its own
water-level calibration.

## Smoke test

~~~sh
python -m pytest -q tests/test_joint.py
~~~

The synthetic run checks pretraining, EM, anchor refresh, a joint epoch,
checkpoint selection, and import by the evaluation model. Its tiny training
set serves only to check the interfaces.
