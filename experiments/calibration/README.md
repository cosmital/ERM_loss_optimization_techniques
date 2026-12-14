# MNIST risk extrapolation from 640 calibration images

The [notebook](../../notebooks/calibration_risk_prediction.ipynb) shows the procedure on synthetic data and the results below. The [mathematical note](../../docs/matching.md) derives the two approaches.

## Reproduction

Run commands from the repository root in the Python environment described in the [README](../../README.md). To regenerate all three figures and both summary tables without downloading data, run

```sh
python tools/reproduce_figures.py --output runs/figures
```

To repeat the fits and ordinary five-fold CV from the original MNIST training files, run

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m experiments.calibration.refit --jobs 2
python -m experiments.calibration.full_cv --jobs 2
python tools/reproduce_figures.py --input runs --output runs/refitted-figures
```

Choose `--jobs 1` to reduce memory use. Each fit command writes a new CSV under `runs/` and refuses to overwrite it. A shorter check is `python -m experiments.calibration.refit --one --output runs/first.csv`. The report requires the complete grid. Use a fresh output directory for each figure build.

The [original MNIST loader](../mnist/mnist.py) downloads the training images and labels from the Google-hosted MNIST mirror, checks their MD5 digests and caches them under `data/`. For existing downloads set `REALDIR` to the directory containing `mnist-train-images-idx3-ubyte.gz` and `mnist-train-labels-idx1-ubyte.gz`. No MNIST images are committed.

## Design

[design.py](design.py) uses a permutation of the 60,000 training indices with NumPy seed 753132. We exclude 14,336 pilot images. For repetitions 1 to 24, the seed sequence `[728043, rep]` permutes the remaining pool. The first 640 form the calibration set, the next 12,288 form nested target training samples, and the last 32,736 are held out for assessment. Groups are disjoint within each repetition. The original task and settings were explored previously and repetitions overlap, so this is a within-dataset feasibility study.

Each image is flattened and scaled to Euclidean norm 28. Labels are −1 for digits 0–4 and +1 for 5–9. No class means are subtracted. The 784 features enter every fit. The training objective averages the loss, adds ridge with coefficient $\lambda/2$ and has no intercept. The common criterion is shifted logistic test risk.

1. [Calibration](refit.py) uses five equal folds of 512 fitting and 128 validation images. `calibration_only` calls [forecast](../../calibration/__init__.py) with only the 640 features, labels and prespecified settings. `matched` uses width 1.6 and obtains a target loss for each split and size. `fixed` keeps the target logistic and modifies the calibration loss. Its scalar roots use warm starts along the grid.
2. [Assessment](refit.py) fits the corresponding target losses separately at 11 training sizes. The prediction is already computed when the assessment function receives the training and test indices. The common test criterion is evaluated for every fitted model.
3. **Ordinary CV** fits the unmodified logistic loss for each of the two primary penalties. The small benchmark uses the calibration folds. [Full-data CV](full_cv.py) uses only the 12,288 target training images, split into five folds, with 9,830 or 9,831 fitting images. Each observation contributes once to its CV score. Neither benchmark enters the forecasts.
4. [Reporting](report.py) pairs candidates by repetition before computing differences. Correctness requires that the estimated and measured gaps have the same strict sign. The two primary penalties are 0.10 and 0.05. Additional fixed logistic attempts at 0.005 and 0.00001 at the largest size are recorded even when the calibration solver abstains.

## Data and figures

- [splits.csv](results/splits.csv) contains one row per repetition, size, penalty and method. `forecast` and `raw` are corrected and uncorrected validation scores. `risk` is independently assessed test risk. `cv` is ordinary small-sample CV for the two primary fixed targets. Blank fields are unused or unavailable, with solver failures explained in `status`.
- The scalar columns correspond to the [derivation](../../docs/matching.md). `d` is the variance gap, `alpha_m2` the calibration variance, `km`, `kn` the Moreau scales and `nu` the effective curvature. `r`, `q` are auxiliary ridge quantities. `b` and `shift` parameterize the fixed method's calibration loss. For the constructed family `b` is the calibration width and `bn` the target width. `residual` measures the final moment equations for the fixed target or the variance equation for the constructed target.
- [full_cv.csv](results/full_cv.csv) contains 48 separately calculated endpoint scores. [summary.csv](results/summary.csv) gives means, percentile bands and errors for successful forecasts. `measured_all` retains all available assessment risks, including those without forecasts. [comparisons.csv](results/comparisons.csv) gives paired differences and selection counts.
- Download the figures as PDF for [both training losses](results/MNIST_training_losses.pdf), [the penalty reversal starting at 640](results/MNIST_calibration_640.pdf) or [the CV agreement at 512](results/MNIST_calibration_512.pdf). The 10th–90th percentiles describe variation across repetitions. They are not confidence intervals.

The model assumptions have not been verified for MNIST. Scalar feasibility, statistical accuracy and computational savings are separate questions. Comparing two candidates in this experiment cannot establish optimal loss or penalty selection.
