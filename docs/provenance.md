# Source and reproduction notes

`experiments/mnist/` preserves the 56 files supplied in `MNIST_reproduction.zip`,
including exploratory scripts, failed inverse-correction attempts, CSV results,
figures, the evaluation protocol, and the methods note. The initial implementation
bundle was produced with Astra and supplied for this project. No MNIST image data
or private grant documents are included.

[`source_manifest.json`](source_manifest.json) records the archive SHA-256 and the
SHA-256 of each extracted file. The project README, explanatory notebook, and
execution helpers were added when preparing this repository. The original
experimental files are retained unchanged so that supplied results can be
distinguished from newly executed checks.

## Reproduction levels

1. **Read:** the committed notebook, PDF note, and figures need no local setup.
2. **Execute offline:** the notebook runs small synthetic checks and reads supplied
   CSVs. `python tools/reproduce_figures.py` reruns the archive's report and plotting
   scripts in a separate `runs/figures/` directory. This verifies analysis of supplied
   outputs; it does not regenerate the original MNIST fits.
3. **Refit MNIST:** follow the [experiment README](../experiments/mnist/README.md)
   in a new working directory containing the Python scripts but no CSV files.
   Downloaded MNIST files remain local and are checked by the original loader.
   Full reproduction requires many independent fits and considerably more time
   and memory than the notebook.

All archive programs use paths relative to their working directory. The helpers
run them as scripts with an explicit directory; this also avoids importing the
plotting module's script-only state. Set `REALDIR` before starting a fresh process
if MNIST is stored elsewhere.

The archive's resume logic treats any existing row for a repetition as completed.
Do not resume a partially written or failed experiment without checking its full
expected grid. Starting in an empty output directory is the reproducible default.
The archive's completeness and residual checks should pass before interpreting
new outputs.

## Interpretation

The main figures use the forward approximation in `forward.py`, not the inverse
variance correction in `match.py`. Forecasts measure shifted logistic loss, with
misclassification rates reported separately. The target training size, calibration
sample size, loss normalization, ridge penalty, and signal-rank choice all matter.
Numerical convergence is not a statistical guarantee. The notebook details these
distinctions and the questions left for the proposed research programme.
