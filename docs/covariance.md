# Covariance before and after joint learning

This additional analysis uses the two public checkpoints from the K = 128
experiment on COST2100 indoor channels. It examines the signals at the
interface between the NTC and the residual coder. The manuscript's
[rate–distortion measurements](results.md) are reported separately.

![Five covariance maps for the original CSI, two base reconstructions and their residuals](covariance.png)

## What changes

The first column gives the reference covariance of the input CSI. The
middle and right columns show the decoded base CSI (top) and the residual
passed to GMTC (bottom). Joint learning leaves a more distinct pattern
of four diagonal blocks in the residual. The covariance outside these
blocks weakens relative to the covariance of the whole residual.

| Quantity | Pretrained NTC | Jointly trained NTC |
| --- | ---: | ---: |
| Relative error in the base covariance | 11.61% | 10.30% |
| Off-block to total residual covariance norm | 11.06% | 4.11% |

Both ratios use the **linear** covariance matrices before conversion to dB.
With $C_X$, $C_B$ and $C_E$ denoting the covariances of the input, base
and residual, respectively, the ratios are

$$
\frac{\lVert C_B-C_X\rVert_F}{\lVert C_X\rVert_F}
\qquad\text{and}\qquad
\frac{\lVert C_E-\mathcal{B}(C_E)\rVert_F}{\lVert C_E\rVert_F}.
$$

The operator $\mathcal{B}$ retains the four consecutive $16\times16$
diagonal blocks, one per angular bin in a segment, and sets all other
entries to zero. The second ratio uses the residual's own norm so that
scaling the entire residual by a constant leaves the ratio unchanged.
These are Frobenius norms, without squaring. The blocks describe groups
**within** a segment. The comparison does not establish independence
between segments or isolate a gain at a fixed base rate.

## Measurement

1. Use the same 20,000 normalized test reports for both checkpoints.
   The shared NTC was pretrained at $\lambda_{\rm NTC}=2$ (epoch 485).
   Joint learning with the 128-component residual GMM gives the second
   NTC (epoch 600). Both models use the same architecture and quantizer.
2. Obtain the base reconstruction $\hat X_0$ from the rounded latents
   with the [base codec](../ra_ntc/base.py). Form $E=X-\hat X_0$ before
   component selection, refinement or residual quantization. Only the input
   is normalized. The base rates can differ between checkpoints.
3. Apply the [codec's segment permutation](../ra_ntc/data.py) to each
   signal. Each of the 16 segments contains 128 real coordinates.
   For display, pair the two halves of a segment $v$ as
   $z_j=v_j+\mathrm{i}v_{j+64}$, $j=1,\ldots,64$. In the public
   [CSI layout](codec.md#coordinates-and-normalization), the two entries
   in a pair represent adjacent delay bins in the same real or imaginary
   plane. The pairing is a visualization convention. Physical I/Q samples
   occupy separate segments. The model uses real $128\times128$ component
   covariances throughout.
4. Pool all $L=320{,}000$ segment vectors for each signal, subtract their
   common sample mean, and compute the sample covariance in double precision.

$$
C=\frac{1}{L-1}\sum_{\ell=1}^{L}(z_\ell-\bar z)(z_\ell-\bar z)^{\mathrm H}.
$$

Both axes give the paired coordinate index. A pixel represents
$10\log_{10}(|C_{ij}|/\max_{p,q}|(C_X)_{pq}|)$, with the same display
range of $-72$ to $0$ dB across all panels. Each matrix pools all 16
segment positions without conditioning on a GMM component.

## Reproduce from the included matrices

Run from the repository root with NumPy and Matplotlib installed.

~~~sh
python reproduce_covariance.py
~~~

The [archive](../reference/covariance.npz) contains five aggregate matrices.
The script writes `covariance.png`, `covariance.pdf` and `metrics.json` in
`results/covariance/`. No model weights or CSI samples are needed for this step.

## Recompute from the released checkpoints

Install the [project dependencies](../requirements.txt), download
`ntc_lambda2.pt` and `RA-NTC-K128.zip` from
[Releases](https://github.com/jihun-park-ee/RA-NTC/releases), and place
the [indoor test split](https://huggingface.co/datasets/CsiCoGen/COST2100/tree/c2607f80f36f61fec1e8495e2fb11e4ccc4da7de)
at `data/DATA_Htestin.mat`. Skip the corresponding install command for
any weights already installed.

~~~sh
python install_weights.py ntc_lambda2.pt
python install_weights.py RA-NTC-K128.zip
python reproduce_covariance.py --recompute --out results/covariance_recomputed
~~~

The script checks the input file hashes and uses CPU inference. It also
saves the newly computed `covariance.npz` in the output directory. Small
differences are possible across CPU kernels and PyTorch versions.
