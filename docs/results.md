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

The figure script writes `RDplot.pdf`, `RDplot.png` and `summary.json`. It plots
all measured points as connected lines, with a subset marked to reduce overlap.
The PDF in the manuscript was rendered with Matplotlib 3.10.9. Other versions
and fonts may produce slight changes in text spacing.

The table script uses only the Python standard library. It computes FLOPs and
parameters from the network dimensions, the measured rates and the quantizer
counts. It writes the rounded table and `table1_trace.json`, which includes
unrounded costs by operation, parameter counts, bracketing measurements, weights
for interpolation, and NMSE at 800 bits per report. Zero denotes an absent term.
The measured curves do not depend on the operation count model.

## Reading the measurements

[The CSV](../reference/indoor.csv) has 136 operating points over ten curves.
Each nonzero-rate point summarizes 20,000 indoor samples. The GMTC zero-rate
anchor represents the all-zero reconstruction with no message. The two
refined curves and the unrefined RD curve include base-only anchors.

| Keys | Experiment | Meaning of `setting` |
| --- | --- | --- |
| `ntc` | NTC Multi-Rate [3] | Quantization level |
| `full100`, `full200` | CsiCoGen [4], full T100 and T200 | Number of transmitted indices |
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
  GMTC only the two measurements bracketing 800 bits contain these counts.

## What to check

| Comparison | Expected value |
| --- | ---: |
| Joint over naïve, MAP selection at 1.2 bpc | 4.07 dB |
| RD over MAP at 0.4 bpc, K=128 without refinement | 2.97 dB |
| Rate at −42.2 dB, K=128 without and with refinement | 1.718 and 1.628 bpc |
| NMSE at 2.2 bpc, K=128 without and with refinement | −46.24 and −47.35 dB |
| K=64 RA-NTC over K=256 GMTC at 800 bits | 2.82 dB |
| K=128 RA-NTC over K=256 GMTC at 800 bits | 3.45 dB |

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
Variable costs use interpolation against measured bits at 800 bits, or
0.78125 bpc. CsiCoGen executes its complete 100 or 200 encoder steps with
a 256-entry codebook. At this rate, both runs send 99 indices. The comparison
adds uniform arithmetic coding, termination and alignment for eight bits
beyond the 792 index bits. The operating point is shared. An encoder stopping
at the transmitted prefix could use fewer FLOPs. Codebooks generated from
the shared seed are excluded from learned parameters.

## Baseline references in the manuscript

- [3] B. Park, H. Do and N. Lee, “Transformer-based nonlinear transform coding for multi-rate CSI compression in MIMO-OFDM systems,” IEEE ICC, 2025.
- [4] Y. Cheng et al., [“Variable-length finite-rate CSI feedback with generative priors,”](https://doi.org/10.1109/LWC.2026.3733036) IEEE Wireless Communications Letters, 2026. The [official implementation](https://github.com/CsiCoGen/CsiCoGen/tree/448713ebbab54c42f182bec719be03be2a7137ae) supplied the full DDPM models. Evaluation used the authors' preprocessing and the shared NMSE metric.
- [7] B. Park, Y. Park, C. Park and N. Lee, “Fundamental limits of Gaussian-mixture CSI compression for massive MIMO,” IEEE Transactions on Wireless Communications, 2026.
