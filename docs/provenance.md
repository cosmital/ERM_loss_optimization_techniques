# Source and reproduction notes

## Current calibration study

The [implementation](../calibration/) estimates scalar corrections from held-out margins. The [MNIST study](../experiments/calibration/README.md) reuses the earlier binary task, data partition seeds and image loader. The current forecasts, target fits, CV scores and figures were recomputed. The archived estimates of the signal and historical result tables are never inputs to the current procedure. No image data are stored here.

The notebook, code and accompanying analysis were prepared with AI assistance. All reported comparisons come from the [split-level results](../experiments/calibration/results/). See the [validation record](validation.md) for numerical checks and limitations. These experiments revisit previously explored data and settings.

## Historical 64-direction experiment

`experiments/mnist/` preserves the 56 files supplied in `MNIST_reproduction.zip`,
including exploratory scripts, failed inverse-correction attempts, CSV results,
figures, the evaluation protocol, and the methods note. The initial implementation
bundle was produced with Astra and supplied for this project. No MNIST image data
or private grant documents are included.

[`source_manifest.json`](source_manifest.json) records the archive SHA-256 and the
SHA-256 of each extracted file. The original
experimental files are retained unchanged so that supplied results can be
distinguished from newly executed checks.

The [historical repository revision](https://github.com/cosmital/ERM_loss_optimization_techniques/tree/e424d7c2f84286443033996a1059f695b56235d8) contains the earlier notebook and presentation. To reproduce those figures from the original tables in this revision, run

```sh
python tools/reproduce_figures.py --legacy --output runs/legacy
```

To repeat the archived model fits, follow the [archived experiment README](../experiments/mnist/README.md) in a new working directory containing the Python scripts and no CSV files. The archive's resume logic treats any existing row for a repetition as completed. Check the entire grid before resuming after an interruption. Its signal restriction, inverse-correction diagnostics and controlled examples are specific to that earlier study.
