# RA-NTC · High-fidelity CSI feedback

**Residual-Aware Nonlinear Transform Coding for High-Fidelity CSI Feedback**  
Jihun Park, Bumsu Park, Namyoon Lee, and Yo-Seb Jeon

This repository accompanies the TVT Correspondence manuscript. It contains a
trainable PyTorch implementation, an arithmetic encoder and decoder, and the
COST2100 indoor measurements used in Fig. 1 and Table I.

RA-NTC sends a compact neural reconstruction of the channel, then encodes
the residual in a Gaussian mixture of KLT bases. The encoder compares the
index and coefficient costs under reverse water-filling. A refiner uses the
decoded base CSI and the water level to predict index probabilities and
adjust the variances of four candidate components. **Only the selected
component is quantized.** The receiver computes the same statistics from
the decoded base, shared water level and transmitted index.

<p align="center"><img src="docs/indoor.png" width="610" alt="COST2100 indoor NMSE versus measured bits per complex dimension for RA-NTC and the comparison methods"></p>

## How joint learning changes the residual

**Additional analysis · COST2100 indoor, K = 128.** The left panel shows
the input CSI. The other columns compare the same NTC before and after
joint training with the residual GMM. All five maps use the same color scale.

<p align="center"><img src="docs/covariance.png" width="880" alt="Covariance magnitude for the input CSI, the pretrained and jointly trained bases, and their residuals. After joint learning, the residual has weaker covariance outside the four diagonal blocks."></p>

Across 20,000 test reports, the relative error in the base covariance
decreases from **11.61% to 10.30%**. In the bottom row, the residual
retains four distinct diagonal blocks while the surrounding entries
weaken. The ratio of the off-block to total residual covariance norm
falls from **11.06% to 4.11%**.

[Coordinate pairing, metric definitions and reproduction instructions](docs/covariance.md)

## What you can run

| Goal | Entry point | Inputs |
| --- | --- | --- |
| Regenerate Fig. 1 and Table I | [Results](docs/results.md) | Included measurement CSV and FLOP calculations |
| Reproduce the covariance maps | [Covariance analysis](docs/covariance.md) | Included matrices or the two NTC checkpoints and indoor test data |
| Train and decode a small example | `python demo.py` | Synthetic CSI generated on CPU |
| Train the base and residual GMM | [Joint training](docs/joint.md) | COST2100 indoor training and validation sets |
| Train the conditional refiner | [Refiner training](docs/refiner.md) | Selected base and dictionary, training and validation sets |
| Evaluate the final models | [Codec](docs/codec.md) | A K = 64 or K = 128 bundle and the indoor test set |
| Initialize either dictionary size | [Pretrained NTC](docs/weights.md) | `ntc_lambda2.pt` from Releases |

**Model availability.** Download the files you need from **Releases**.
Each final model includes its jointly learned NTC, paired GMM dictionary
and both branches of the fine-tuned refiner. Either ZIP works on its own.

| File | Purpose |
| --- | --- |
| `RA-NTC-K64.zip` | Evaluate the final K = 64 model |
| `RA-NTC-K128.zip` | Evaluate the final K = 128 model and its MAP and RD controls |
| `ntc_lambda2.pt` | Start joint training for either K from the shared λ = 2 NTC |
| `SHA256SUMS.txt` | Verify all three downloads manually |

Fig. 1 and Table I can also be regenerated from the included measurements
without downloading weights or CSI data.

## Quick start

Run from the repository root. With Python 3.10, install the PyTorch 2.6.0
build appropriate for your device, then install the remaining dependencies.

~~~sh
python -m pip install -r requirements.txt
python -m pytest -q
python demo.py
~~~

The demo runs both pretraining stages, one joint epoch, an EM refit,
three short refiner stages and a real packet round trip. It verifies an
example packet in a separate process. The demo discards generated files
by default. To keep them, run `python demo.py --components 128 --out runs/demo128`.
Demo rates and distortions have no benchmark meaning.

### Evaluate a final model

Place `RA-NTC-K128.zip` at the repository root. Save the
[COST2100 indoor test file](https://huggingface.co/datasets/CsiCoGen/COST2100/tree/c2607f80f36f61fec1e8495e2fb11e4ccc4da7de)
as `data/DATA_Htestin.mat`. Run the following commands to verify and install
the model, encode 16 reports at the paper's operating points and decode one
packet in a separate process.

~~~sh
python install_weights.py RA-NTC-K128.zip
python evaluate.py --weights weights/k128 --test data/DATA_Htestin.mat --mode refined --paper-grid --limit 16 --out results/check128
python decode_report.py --weights weights/k128 --record results/check128/point_01.json --out results/check128/sample.npy
~~~

For K = 64, replace `128` with `64` in these commands. To evaluate all
20,000 test reports, omit `--limit 16` and choose a fresh output directory.
The small run checks the codec. See [model bundles](docs/weights.md) for
the selection epochs and ablation commands.

### Regenerate the reported results

Only Matplotlib and its dependencies are needed for this path.

~~~sh
python -m pip install "matplotlib>=3.7"
python reproduce_fig1.py
python reproduce_table1.py
~~~

The scripts read the [indoor measurements](reference/indoor.csv) and generate
`results/fig1/RDplot.pdf`, a PNG preview, a [numerical summary](reference/fig1_summary.json),
`results/table1.csv`, a LaTeX table and a calculation trace.
Fig. 1 and Table I share a comparison point of **0.8 bpc** (819.2 coded bits
per CSI report on average). The [seven-method comparison](reference/table1_rates.csv)
includes the two measured rates used for each interpolation.
See the [CsiCoGen evaluation protocol](docs/csicogen.md) for the official
code, indoor checkpoint and arithmetic-coded prefix lengths.

| Check from the manuscript | Computed from archived measurements |
| --- | ---: |
| Joint learning gain over the naïve cascade at 1.2 bpc, MAP for both | 4.07 dB |
| RD selection gain over MAP at 0.4 bpc, same K=128 model without refinement | 2.97 dB |
| Rate at −42.2 dB, K=128 before and after refinement | 1.718 → 1.628 bpc |
| NMSE at 2.2 bpc, K=128 with refinement | −47.35 dB |
| RA-NTC K=64 over GMTC K=256 at 0.8 bpc | 2.81 dB |
| RA-NTC K=128 over GMTC K=256 at 0.8 bpc | 3.43 dB |
| RA-NTC K=128 over CsiCoGen (D10/F200) at 0.8 bpc | 14.09 dB |
| RA-NTC K=128 over CsiCoGen (D20/F200) at 0.8 bpc | 11.44 dB |

Gains use unrounded NMSE values interpolated in dB between adjacent
measurements within the common rate range. See [results and baseline sources](docs/results.md).

## Train on COST2100 indoor

Place the three files from the [indoor data source](https://huggingface.co/datasets/CsiCoGen/COST2100/tree/c2607f80f36f61fec1e8495e2fb11e4ccc4da7de)
in `data/`, subject to the provider's access and use terms. The loader
supports both recorded HT layouts. It preserves the training permutation
and normalizes each sample to unit Frobenius norm.

| File | Reports | Purpose |
| --- | ---: | --- |
| DATA_Htrainin.mat | 100,000 | Base and refiner training, training levels |
| DATA_Hvalin.mat | 30,000 | Model selection and evaluation levels |
| DATA_Htestin.mat | 20,000 | Final RD evaluation and covariance analysis |

Download `ntc_lambda2.pt` from **Releases** to the repository root.
See [checkpoint verification](docs/weights.md). The following example runs
joint learning and refiner training for K = 128 on a CUDA device. Use fresh
output directories. CPU execution is supported for small tests.

~~~sh
python install_weights.py ntc_lambda2.pt
python check_data.py data
python train_joint.py --train data/DATA_Htrainin.mat --validation data/DATA_Hvalin.mat --pretrained weights/ntc_lambda2.pt --components 128 --out runs/k128 --device cuda
python prepare_refiner.py --train data/DATA_Htrainin.mat --val data/DATA_Hvalin.mat --base runs/k128/base.pt --dictionary runs/k128/dictionary.npz --out cache/k128
python train_refiner.py --train cache/k128/train.npz --val cache/k128/val.npz --dictionary runs/k128/dictionary.npz --levels cache/k128/levels.json --out runs/k128 --device cuda
~~~

For K = 64, use the same file with `--components 64` and substitute
`runs/k64` and `cache/k64` throughout. To train from scratch, omit
`--pretrained weights/ntc_lambda2.pt`. Only the λ = 2 initialization is kept
after pretraining. See [training from scratch](docs/joint.md).

| Stage | Default setting |
| --- | --- |
| Base initialization | High-rate λ=0.001 followed by λ=2 |
| Joint NTC–GMM training | 600 epochs, batch 50, EM refit every 10 epochs |
| Training levels | Five total-rate targets from 0.4 to 2.2 bpc, estimated on training CSI |
| Prior, variance, fine-tuning | 100, 100, 16 epochs |
| Component selection | 16 segments of dimension 128, K=64 or 128, four variance candidates |

The portable trainer implements the paper's objectives. Its initialization
and validation sweep can select a different checkpoint from the archived
experiment. See [training differences](docs/joint.md) and
[original checkpoint metadata](reference/checkpoints.json). Do not reuse
the paper's water levels with a newly trained model.

## Measure feedback with a newly trained model

For a quick interface check with model weights, use one explicit water
level and 16 reports. For an RD curve, calibrate on validation data.

~~~sh
python evaluate.py --weights runs/k128 --test data/DATA_Htestin.mat --mode refined --mu 1e-6 --limit 16 --out results/small
python decode_report.py --weights runs/k128 --record results/small/point_01.json --out results/sample.npy
python evaluate.py --weights runs/k128 --validation data/DATA_Hvalin.mat --test data/DATA_Htestin.mat --mode refined --out results/k128
~~~

For each ablation, change `--mode` to `map` or `rd`, use the same base and
dictionary, and give the run a fresh output directory. Calibrate each mode
separately. Each `measured.csv` reports decoded NMSE and actual bits per
report including arithmetic termination and byte alignment. Full CPU
sweeps can be slow. See [packet structure and calibration](docs/codec.md).

## Citation

Please cite the manuscript if you use this work.

~~~bibtex
@unpublished{park_ra_ntc,
  author = {Park, Jihun and Park, Bumsu and Lee, Namyoon and Jeon, Yo-Seb},
  title  = {Residual-Aware Nonlinear Transform Coding for High-Fidelity {CSI} Feedback},
  note   = {Manuscript}
}
~~~
