# Predicting MNIST logistic risk from a small calibration sample

The two-page MNIST_methods.pdf gives the equations, experimental design, limitations and numbers. The three figures are included as vector PDF, editable SVG and 300 dpi PNG. Proposed LaTeX captions are in captions.tex. The plots use the shifted test loss log(1+exp(-margin)) minus log(2). Training minimizes its average plus lambda times the squared Euclidean norm divided by two. Every chosen penalty is applied to the mean-loss convention. There is no intercept.

## Rebuild the figures from the supplied CSV files

Use Python 3.12 and run these commands in the directory containing this file. No images or external data are needed to redraw the figures.

```sh
python -m pip install -r requirements.txt
python report.py
python scaled.py
python verify_extra.py
python plot.py
```

To compile the optional note with a standard LaTeX distribution, run pdflatex MNIST_methods.tex twice. The charts do not require LaTeX.

## Refit the models

For a fresh numerical replication, copy the Python files and requirements.txt into an empty directory without the CSV files. Several programs resume completed repetitions when a CSV is already present. Use the same Python environment. MNIST training images and labels are fetched from https://storage.googleapis.com/cvdf-datasets/mnist/ and checked against their MD5 digests. For offline replication, put the original gzipped files named mnist-train-images-idx3-ubyte.gz and mnist-train-labels-idx1-ubyte.gz in data/ or set REALDIR to a directory with those files. No MNIST data are redistributed.

```sh
python -c "from mnist import images; images('train')"
python forecast.py 3
python cv.py 2
python evaluate.py 5
python original.py 3
python controlled.py 2
python check_nodes.py
python report.py
python scaled.py
python verify_extra.py
python plot.py
```

The integer arguments set the number of worker processes. Use 1 for lower memory consumption. Small floating-point differences across machines can affect individual solver diagnostics. The main study uses fixed pseudorandom seeds and checks all split partitions, target gradients and forecast equation residuals. The earlier inverse correction is an independent diagnostic and can fail. Its output is never used in the three figures.

## What enters each forecast

- study.py fixes 24 repeated random partitions of the training pool after removing the pilot. Within each partition the 640 calibration, 12,288 training and 32,736 assessment images are mutually disjoint. The first n training images give the target at size n. Images recur across partitions. Percentiles describe split variability and are not confidence intervals.
- basics.py absorbs labels into the feature rows. In the main study each 28 by 28 image has length 28. The positive label is a digit at least 5. No label-conditional centering is used. The target models fit all 784 pixels. The pilot motivated the rank, sizes and settings, so the figures illustrate feasibility on selected problems.
- forecast.py calls forward.py on the calibration data alone. The leading 64 uncentered directions estimate the signal and all calibration eigenvalues enter the two corrected traces. Gaussian averages are integrated numerically with 192 nodes. check_nodes.py uses 384 nodes on 75 selected points. The maximum absolute change was below 1.1e-7. This checks numerical integration only.
- cv.py performs five-fold CV entirely on the calibration set. report.py compares its penalty with the minimizer of forecast risk at each target size. The grid in descending order is 0.3, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.0005, 0.0001 and 0.00001. scaled.py gives an additional, post-hoc baseline that scales the CV choice by 512/n and rounds in log distance. The best observed test-grid value per split is an optimistic comparison point, never an input to selection. Full-data CV is outside this comparison.
- controlled.py uses odd versus even labels, 16 normalized block averages and 512 added Gaussian coordinates of known standard deviation 0.03. Only 192 images enter the forecast. The forecast uses a four-group jackknife and the known noise spectrum. The line at 192 separates small-size checks from extrapolation. The signal dimension, representation, task and noise law differ from the primary study.
- match.py and original.py check the earlier first-order inverse correction on five 512/128 calibration folds. The weak-penalty attempts mostly hit a gradient tolerance or a scalar root bracket failure. An unsuccessful attempt is evidence about this implementation only.
- pilot.py, refine.py, check_direct.py, fly.py, rawtest.py and adjtest.py document preliminary exploration of different problems. Their CSVs are historical exploratory outputs, including failed or incomplete trials. The code evolved during that stage. No pilot CSV enters the evaluation or figures. The original plan for the 784-pixel study is in protocol.md. The scaled CV baseline and the controlled study are additional exploratory checks.

## Reading the results

- curves.csv and controlled_curves.csv summarize the plotted risks, forecasts and percentiles. The main values at n below 640 have only observed data and are omitted from the primary plot.
- forecasts.csv, observed.csv, cv.csv, comparison.csv and controlled.csv contain split-level values. The column rep identifies a split. Absolute discrepancies of the mean curves are computed by averaging the absolute values of mean_bias over the 15 extrapolation sizes. The mean of mean_abs_error measures individual-split error instead.
- choices.csv, scaled.csv and decision.csv give penalty choices, excess test risk and selection comparisons. The left panel of the penalty figure uses geometric means. The median columns of decision.csv describe different summaries.
- original.csv, original_status.csv and direct_valid.csv give the inverse correction diagnostics and complete five-fold results. quadrature.csv records the numerical integration check.
