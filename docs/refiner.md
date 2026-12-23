# Water-conditioned residual refinement

Run these commands from the repository root with the NTC and dictionary
selected together by validation RD. The examples use a pair in
`weights/ra128/`. Use a separate pair and cache for each dictionary size.

## Prepare the training inputs

```sh
python prepare_refiner.py --base weights/ra128/base.pt --dictionary weights/ra128/dictionary.npz --train data/DATA_Htrainin.mat --val data/DATA_Hvalin.mat --out cache/ra128
```

The frozen NTC reconstructs each normalized input on CPU. For each split,
the cache stores float32 arrays `h` and `r` with shape `[N,16,128]`.
They contain the decoded base and residual respectively, both in the
segment order defined by `ra_ntc.data.segments`. The dictionary contains
`component_bases` with shape `[K,128,128]` (basis vectors in columns),
`component_eigenvalues` with shape `[K,128]` and `component_priors`
with shape `[K]`. The paper uses K = 64 or 128.

For the training levels, the first 1,000 **training** samples are used with
the unrefined residual model. A search in log water level matches total
rates of 0.40, 0.85, 1.30, 1.75 and 2.20 bpc. For each candidate level the
encoder chooses one component by Gaussian RD cost per segment. It then
quantizes its KLT coefficients. The calibration rate includes the base
likelihood, index and coefficient CDF lengths and an estimated 4.5 bits per
CSI for termination and padding. Actual payload bytes are measured separately
at evaluation. No validation or test sample affects these five training levels.
The metadata in `levels.json` records the input model digests and calibration
results. Recompute them for each newly trained pair.

Use `--limit N` to restrict each split and `--calibration-size N` to change
the training subset. For a tiny smoke test or a known pair, passing five
positive numbers after `--mu` skips the rate search. An untrained base may
already exceed the lowest target rate. Supplying arbitrary levels is useful
for testing the pipeline but cannot establish the paper's operating points.
For reference, the original training levels in order of increasing target
rate were

| K | 0.40 | 0.85 | 1.30 | 1.75 | 2.20 |
|---|---:|---:|---:|---:|---:|
| 64 | 2.1709892694596516e-5 | 1.3747376395060639e-6 | 2.7978181101928306e-7 | 8.180038505973987e-8 | 2.9555878269329502e-8 |
| 128 | 2.0558075441944516e-5 | 1.2082876246394003e-6 | 2.374578397056356e-7 | 6.813102010488752e-8 | 2.4667849092705474e-8 |

## Train and select checkpoints

```sh
python train_refiner.py --train cache/ra128/train.npz --val cache/ra128/val.npz --levels cache/ra128/levels.json --dictionary weights/ra128/dictionary.npz --out weights/ra128 --device cuda
```

The training set contains 100,000 samples and the validation set contains
30,000. The default seed is 20260911. Adam uses a gradient norm limit of 1.
A fixed permutation distributes levels equally across examples at stages
1 and 2 and across batches at stage 3. The permutations change every epoch.
The encoder and the residual dictionary stay frozen throughout.

| Stage | Loss | Epochs | Batch | Learning rate | Selected output |
|---|---|---:|---:|---:|---|
| Prior | Eq. (25) | 100 | 50 | 1e-4 | `prior.pt` |
| Variance | Eq. (26) | 100 | 50 | 1e-4 | `variance.pt` |
| Both branches | Eq. (27) | 16 | 100 | 3e-5 | `refiner.pt` |

For each stage the best checkpoint initializes the next stage. Validation
includes the initial parameters. The first two stages use all validation
samples every epoch. Joint fine-tuning uses the first 3,000 validation
samples at epoch 1, every even epoch and the last epoch. Costs are averaged
over all five levels. Check `training.jsonl` for the selected epochs.
The selected epochs can vary with platform and floating-point execution.
Use `--device cpu --epochs 1 1 1 --batch 2 --joint-batch 2` on a small
cache to test all three stages. To supply precomputed levels directly,
replace `--levels ...` with `--mu` followed by five positive values.

Storage for the two full input caches totals about 2 GiB. The first two
stages precompute one target table at a time in host memory. At K = 128
a table requires about 5 GiB in addition to the inputs. GPU memory for
the projections depends on the batch size. Never include these caches in
a source release.

## Inference

`ra_ntc.refiner.select_rd` evaluates the unrefined coefficient cost with
refined priors for every basis. It refines variances for the four lowest
costs and selects the minimum updated cost. Only that component's coefficients
are quantized. The decoder first calls `decoder_log_prior` on the decoded
base and shared level, then calls `decoder_statistics` with the decoded
indices. Both operations are independent of the original CSI.

At evaluation, select a shared water level separately for each requested
rate using validation data and freeze that value on the test set. The five
training levels condition the refiner during fitting and do not constrain
the operating points that can be used at evaluation.
