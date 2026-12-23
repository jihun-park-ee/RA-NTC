# Coding and measurement protocol

## Coordinates and normalization

The stored model input is a float32 tensor P of shape [N,2,32,32].
For a public HT row flattened in [I/Q, angle, delay] order, apply
`HT.reshape(N,32,32,2).transpose(0,3,2,1)` to recover P. The original
four-dimensional HT files already have this layout. Subtract 0.5 and
divide by the Frobenius norm of each report. A signed `.npy` file in the
stored layout is also accepted, with no 0.5 subtraction.

The two channels of P are stored coordinates. Under the public layout,
each segment spans four adjacent angular bins and all 32 delay bins from
one real or imaginary plane. Segments 0–7 and 8–15 correspond to the
two different planes. The [permutation test](../tests/test_codec.py)
checks membership and the inverse transform.

## One message per CSI sample

The transmitter and receiver share the model, quantizer table, operating
mode, water level and packet boundary. The channel is assumed error-free.
The byte count excludes a transport length, external signaling, model
delivery, source scale and channel coding. The JSON files produced by
the examples are test records and are never appended to the messages.

1. The base encoder sends hyperlatent symbols about learned medians.
   Their CDFs follow the learned channel distributions. The receiver
   reconstructs the hyperlatents to predict Gaussian means and scales.
2. The main latents use the predicted mean as an offset. The coding
   CDF selects log-scale rows with 1,024 entries per octave. Escapes
   include a sign and an Elias gamma magnitude. Both ends synthesize
   the same base reconstruction.
3. The encoder compares the KLT bases of each residual segment.
   In `map` mode the likelihood determines the label. In `rd` mode the
   score uses eigenvalues floored at the water level. In `refined` mode
   the decoded base and level also determine the prior, followed by
   variance refinement and rescoring of the four best candidates.
4. The encoder sends all 16 indices before the coefficient symbols.
   The decoder predicts the index probabilities from the decoded base
   and level. It computes variances for each decoded index. It has no
   access to the original CSI or candidate rankings.
5. Reverse water-filling assigns each coefficient
   `max(0, log2(variance / mu)) / 2` bits. Both ends choose the nearest
   tabulated entropy, with ties going to the lower rate. A zero allocation
   takes no symbol. The inverse KLT reconstruction is added to the base.
6. Each report uses a single 32-bit arithmetic interval and 16-bit CDFs.
   The encoder terminates once and pads to a byte. A base-only report
   stops after step 2 and uses the same termination rule.

## Scalar tables

[gaussian.csv](../reference/gaussian.csv) stores 2,000 nonzero entropy
levels and the original uniform step and radius for each level. The
design used an equally spaced entropy grid from 0.02 to 12 bits and
an eight-standard-deviation core. The codec reconstructs the conditional
centroids of inner Gaussian cells. Each tail begins at
`(radius - 0.5) * step` with logarithmic cells up to 128 standard
deviations. The final cell absorbs the remaining probability.
The number of tail cells per side is
`min(64, max(12, ceil(12 / step)))`. Every arithmetic symbol receives
at least one CDF count. The nominal entropy controls matching and
the transmitted bytes determine the measured rate.

## Select a level without test leakage

- Training uses five levels obtained once from unrefined statistics on
  1,000 training reports. See [the refiner guide](refiner.md).
- For evaluation, `--validation` uses 1,000 validation reports by default.
  For each operating point the encoder measures mean total packet length
  at trial levels. An initial log grid and three interpolation rounds
  give a set of measured candidates. The closest measured rate is retained.
  The MAP control extends the search at the low-rate end when required.
- By default the target rate equals the measured validation base rate
  plus one of 0.125, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2 and 2.125 bpc.
  Pass `--targets 0.4 1.2 2.2` to specify total rates. Inspect
  `validation.json` for both target and achieved rates.
- `--paper-grid` reads the validation levels of the corresponding
  archived model from [indoor.csv](../reference/indoor.csv). It checks
  the converted bundle against its original model hashes. For K=64
  only the refined curve has a published grid.
- `--mu` supplies one or more explicit levels. This is useful for a
  diagnostic run. A single shared level targets a population mean,
  so individual packet lengths vary.

## Outputs

Every test packet is decoded. The decoder reconstruction must equal
the encoder's reconstruction. The reported NMSE in dB is ten times
the base-ten logarithm of the average squared error for unit-norm CSI.
The bpc denominator is 1,024 complex coefficients per CSI. Use
`measured.csv` for new runs. Each row includes a digest over the
packets framed by four-byte big-endian lengths for verification only.

For each point the program saves the first payload and an audit record.
Point 00 is base-only. Decode point 01 in a separate process with
`decode_report.py`. Only the receiver's weights, level, configuration
and binary message are needed. The audit record also includes integrity
checks for the packet, reconstructed array and weights.

Use the same PyTorch build, device, thread settings and tables at both
ends. Small changes in floating-point values can change a CDF boundary
or a quantizer index. The public encoder and decoder run on CPU in
padded blocks of 16. The original runs also used GPU residual inference.
Reproducing every original byte across devices is not guaranteed.
