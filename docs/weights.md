# Pretrained NTC and model bundles

## Install the final models

From **Releases**, download either or both ZIPs to the repository root.
Run the corresponding command for each download.

~~~sh
python install_weights.py RA-NTC-K64.zip
python install_weights.py RA-NTC-K128.zip
~~~

The installer checks the size and SHA-256 against [the model list](../reference/bundles.json),
then verifies the original and exported file digests. It creates
`weights/k64/` or `weights/k128/` and refuses to overwrite an existing model.
Use `--root other_folder` to choose a different parent directory.

With `data/DATA_Htestin.mat` available, use the following commands for
full evaluation. Each line writes to a separate directory. The K = 128
controls use the same joint NTC and dictionary with refinement disabled.

~~~sh
python evaluate.py --weights weights/k64 --test data/DATA_Htestin.mat --mode refined --paper-grid --out results/ra64
python evaluate.py --weights weights/k128 --test data/DATA_Htestin.mat --mode refined --paper-grid --out results/ra128
python evaluate.py --weights weights/k128 --test data/DATA_Htestin.mat --mode map --paper-grid --out results/map128
python evaluate.py --weights weights/k128 --test data/DATA_Htestin.mat --mode rd --paper-grid --out results/rd128
~~~

The `--paper-grid` option reads the stored validation levels for the chosen
model and mode. The codec measures the feedback bits and reconstruction
error from new packets. For your own models, calibrate with `--validation`
as described in [the codec guide](codec.md).

## Shared λ = 2 initialization

Only training from the shared initialization requires `ntc_lambda2.pt`.
Download it to the repository root and install it as `weights/ntc_lambda2.pt`.

~~~sh
python install_weights.py ntc_lambda2.pt
~~~

The checkpoint contains the 104 tensors of the pretrained NTC, the selected
epoch (485 of 500) and λ = 2. The K = 64 and K = 128 experiments started
from identical NTC tensors. The GMM is fitted after loading this state.
Follow [joint training](joint.md) and then [refiner training](refiner.md).
Use the resulting model directory for [packet evaluation](codec.md).

The release omits the intermediate λ = 0.001 checkpoint, optimizer states
and CSI samples. [Archived measurements](results.md) are included in the source tree.

## Contents of each final model

Keep the four files together. Use the identical bundle for both endpoints.

| File | Contents |
| --- | --- |
| `base.pt` | A PyTorch dictionary with a single `model` entry holding the NTC tensor state |
| `dictionary.npz` | Numeric arrays `component_bases` [K,128,128], `component_priors` [K] and `component_eigenvalues` [K,128]. KLT eigenvectors occupy columns |
| `refiner.pt` | Full two-branch state in `water_film_v1` format with stage `nu` |
| `manifest.json` | Raw source digests under `source_sha256` and exported file digests under `sha256` |

The checkpoint hashes in [reference/checkpoints.json](../reference/checkpoints.json)
identify the original training files. Conversion changes the file format. Use
the exported manifest to verify converted bundles. Obtain the expected
checksums from a trusted copy of the release before loading a model.

## Convert the original author checkpoints

This step applies only to owners of the three original training artifacts.
Run from the repository root, replacing the example input paths below with
the corresponding local files. Choose a fresh destination. The default is
`weights/k128` or `weights/k64` according to `--k`.

~~~sh
python export_weights.py --k 128 --base source/k128/joint_ntc.pt --dictionary source/k128/dictionary.pkl --refiner source/k128/hard4.pt --out weights/k128
python export_weights.py --k 64 --base source/k64/joint_ntc.pt --dictionary source/k64/dictionary.pkl --refiner source/k64/hard4.pt --out weights/k64
~~~

Omit `--refiner` to export only the base and paired dictionary. This
supports `--mode map` and `--mode rd` and provides a starting point for
training a new refiner. Recalibrate on validation CSI for a new refiner.

The original refiner file is the jointly fine-tuned checkpoint selected
using the Gaussian RD cost over four candidates. Both supported bundles
quantize only the final selected component. The converter validates each
supplied file against its archived hash before deserialization. PyTorch loads tensors with
`weights_only=True`. A restricted NumPy reader handles the original dictionary.
The tool verifies the base and dictionary pairing, array shapes, basis
orthogonality, and refiner statistics. It writes fresh inference tensors
without optimizer states, paths, configuration objects or training logs.
A mismatch stops the export. The converter never downloads or uploads files.

For a new training run, use its own model outputs directly. Changing the
recorded hashes would invalidate the link to the manuscript experiment.

## Original selection record

| K | Joint epoch | Prior epoch | Variance epoch | Fine-tuning epoch |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 400 | 100 | 97 | 14 |
| 128 | 600 | 100 | 98 | 16 |

The K=64 run paired its selected NTC with a final dictionary refit. The
K=128 run used the dictionary at epoch 600. The two complete models describe
different deployment choices. Their comparison also reflects this selection
difference.

Each `k64` or `k128` entry in `reference/checkpoints.json` provides five
`training_targets_bpc` values and the corresponding `training_mu` levels.
The targets include base feedback. The original unrefined model calibrated
these levels on 1,000 training examples for refiner training. Evaluation
uses separate validation-calibrated levels, recorded in the `mu` column of
[reference/indoor.csv](../reference/indoor.csv) for the matching curve.
Recalibrate both sets of levels for a newly trained NTC and dictionary.
