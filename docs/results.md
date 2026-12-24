# Reproduce the TVT figure and table

Run the following commands from the repository root. They generate the manuscript
figure and table from the authors' archived COST2100 indoor measurements. They
require no model weights, CSI data, GPU or network access once Matplotlib is
installed. The numbers in this workflow stay fixed when you train a new model.

~~~sh
python -m pip install "matplotlib>=3.7"
python reproduce_fig1.py --out results/fig1
python reproduce_table1.py --output results/table1.csv
~~~

The figure script writes `RDplot.pdf`, `RDplot.png` and
[`summary.json`](../reference/fig1_summary.json). It plots
all measured points as connected lines, with a subset marked to reduce overlap.
The main axes cover 0.4–2.25 bpc and −48.8 to −8.7 dB. The inset covers
1.905–2.235 bpc and −47.9 to −43.1 dB. Each line ends at the last measurement.
The manuscript uses a vector PDF rendered with Matplotlib 3.10.9 and STIX
fonts. Both plots and numerical comparisons use straight lines between
adjacent points.

The table script uses only the Python standard library. It computes FLOPs and
parameters from the network dimensions, the measured rates and the quantizer
counts. It writes the [rounded table](../reference/table1.csv) as CSV, the equivalent
LaTeX table in `table1.tex` and `table1_trace.json`, which includes
unrounded costs by operation, parameter counts, bracketing measurements, weights
for interpolation, and NMSE at 0.8 bpc. Zero denotes an absent FLOP term.
[`table1_rates.csv`](../reference/table1_rates.csv) gives the lower and upper
measured rates, the weight on the upper point, and the unrounded NMSE, total
UE GFLOPs and gains for both RA-NTC models. A positive gain means that
RA-NTC has lower NMSE than the method in that row.
The measured curves do not depend on the operation count model.

## Reading the measurements

[The CSV](../reference/indoor.csv) has 141 operating points over ten curves.
Each nonzero-rate point summarizes 20,000 indoor samples. The GMTC zero-rate
anchor represents the all-zero reconstruction with no message. The two
refined curves and the unrefined RD curve include base-only anchors.

| Keys | Experiment | Meaning of `setting` |
| --- | --- | --- |
| `ntc` | NTC Multi-Rate [3] | Quantization level |
| `full10`, `full20` | CsiCoGen (D10/F200) and CsiCoGen (D20/F200) [4] | Number of transmitted indices |
| `gm128`, `gm256` | Standalone GMTC [7] | Target total rate in bpc |
| `naive` | Pretrained NTC and independently fitted GMTC with MAP selection | Residual budget in bpc |
| `map_wo`, `rd_wo` | Same jointly learned K=128 model with MAP or RD selection, refinement disabled | Residual budget in bpc |
| `ra64`, `ra128` | Joint NTC and GMTC with RD selection and both refinement branches | Residual budget in bpc |

- `bits` is the mean total coded length per CSI including termination and byte
  padding. `bpc` divides it by 1,024 complex coefficients. Rates on the horizontal
  axis are the measured values. `setting` indexes the experiment.
- `nmse_db` is ten times the base-10 logarithm of the mean sample-wise squared
  error ratio. Comparisons interpolate linearly in (bpc, NMSE in dB) between
  adjacent measured points. Out-of-range comparisons and ambiguous inverse
  interpolations raise errors.
- `samples` and `verified` describe the original evaluation. Regenerating a plot
  checks these recorded counts and rates. It does not run the decoder.
- `mu` records the operating water level when available. `active` and `tail` are
  totals over the full test set for active quantized coefficients and the subset
  in outer bins. Blank cells mean unavailable or inapplicable. For standalone
  GMTC only the two measurements bracketing 0.8 bpc contain these counts.

## What to check

| Comparison | Expected value |
| --- | ---: |
| Joint over naïve, MAP selection at 1.2 bpc | 4.07 dB |
| RD over MAP at 0.4 bpc, K=128 without refinement | 2.97 dB |
| Rate at −42.2 dB, K=128 without and with refinement | 1.718 and 1.628 bpc |
| NMSE at 2.2 bpc, K=128 without and with refinement | −46.24 and −47.35 dB |
| K=64 RA-NTC over K=256 GMTC at 0.8 bpc | 2.81 dB |
| K=128 RA-NTC over K=256 GMTC at 0.8 bpc | 3.43 dB |

## UE operation model

One multiply–accumulate costs two FLOPs. Scalar floating-point operations and
special functions cost one each. Indexing, sorting comparisons, integer range
coding and bit packing have no floating-point charge. Computation is per
report with preloaded entropy and quantizer tables. Actual latency depends on
the hardware and implementation. Parameter counts include dictionary entries
for KLT bases, eigenvalues and priors, and exclude fixed coding tables.

The RA-NTC UE includes local base reconstruction. It evaluates dense projections
in 16 segments of 128 real coordinates and refines the four leading candidates
per segment. Only the selected component incurs quantization. The UE cost files
in [reference/ue_cost](../reference/ue_cost) implement the operation counts.
Rate-dependent FLOPs use the same interpolation weights as NMSE at
0.8 bpc. The [UE accounting notes](../reference/ue_cost/README.md)
give the execution path and FLOP terms, including an optional check
against the official CsiCoGen encoder.

### Indoor comparison at 0.8 bpc

For 1,024 complex coefficients, 0.8 bpc corresponds to 819.2 coded bits
per report on average. Each curve brackets that rate. We interpolate NMSE
in dB before computing and rounding the differences.

| Scheme | Bracket in bits | NMSE (dB) | UE GFLOPs | Gain of RA-NTC K=128 (dB) |
| --- | ---: | ---: | ---: | ---: |
| GMTC, K=128 | 773.5976–1028.8908 | −27.72 | 0.0679 | 4.17 |
| GMTC, K=256 | 775.8592–1032.1276 | −28.46 | 0.1358 | 3.43 |
| NTC Multi-Rate | 791.5048–826.5344 | −27.72 | 0.2302 | 4.18 |
| CsiCoGen (D10/F200) | 712–896 | −17.81 | 14.0577 | 14.09 |
| CsiCoGen (D20/F200) | 760–848 | −20.45 | 27.9020 | 11.44 |
| RA-NTC, K=64 | 713.8940–970.5768 | −31.27 | 0.1073 | 0.63 |
| RA-NTC, K=128 | 714.9412–970.8740 | −31.90 | 0.1414 | — |

Both CsiCoGen configurations compute all 200 indices before transmitting
a prefix. The packet length
is `8L + 8` bits for `L` indices, including arithmetic termination and byte
padding. The measured prefixes around 0.8 bpc are 88 and 111 for D10/F200
and 94 and 105 for D20/F200. The two schedules use the same indoor model.
Increasing the denoiser calls from 10 to 20 improves NMSE by 2.65 dB
at an additional 13.8443 GFLOPs per CSI.

See the [official code, indoor checkpoint and prefix evaluation](csicogen.md)
for details. Shared codebooks are excluded from the learned parameters.

## Baseline references in the manuscript

- [3] B. Park, H. Do and N. Lee, “Transformer-based nonlinear transform coding for multi-rate CSI compression in MIMO-OFDM systems,” IEEE ICC, 2025.
- [4] Y. Cheng et al., [“Variable-length finite-rate CSI feedback with generative priors,”](https://doi.org/10.1109/LWC.2026.3733036) IEEE Wireless Communications Letters, 2026. The [official implementation](https://github.com/CsiCoGen/CsiCoGen/tree/448713ebbab54c42f182bec719be03be2a7137ae) provides the full-size denoiser and the DDIM schedules used here. Evaluation used the authors' preprocessing and the shared NMSE metric.
- [7] B. Park, Y. Park, C. Park and N. Lee, “Fundamental limits of Gaussian-mixture CSI compression for massive MIMO,” IEEE Transactions on Wireless Communications, 2026.
