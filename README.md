# ERM Loss Optimization Techniques

Can a small calibration sample predict how a learning method will perform when trained on a much larger sample? This repository provides a reproducible first experiment toward **data-adapted loss design for high-dimensional empirical risk minimization (ERM)**, a research direction connecting Cosme Louart's work on ERM risk prediction with Ben Dai's work on calibrated loss ensembles and scalable optimization.

The current implementation predicts **shifted logistic test risk and compares ridge penalties for a fixed logistic loss**. It does not yet optimize the loss function itself. The broader programme is to use risk predictions to guide loss construction, stochastic loss ensembling, and efficient fitting.

Start with the [executed explanatory notebook](notebooks/calibration_risk_prediction.ipynb). It combines a small offline synthetic demonstration with the supplied MNIST results. The [two-page methods note](experiments/mnist/MNIST_methods.pdf) gives the equations, experimental design, and limitations; the [original evaluation protocol](experiments/mnist/protocol.md) records the plan following the pilot study.

## What is implemented

The main experiment separates MNIST digits 0–4 from 5–9 using all 784 pixels. From 640 calibration images, it forecasts the risk of ridge logistic models fitted to larger, independent training samples, up to 12,288 images.

The implemented **forward approximation with a restricted signal representation** fits the mean score in 64 leading calibration directions, adds Gaussian score fluctuations at the target training size, and solves the resulting population-inspired equations. All calibration eigenvalues enter the corrected spectral trace estimates. Gaussian expectations use numerical quadrature. The final target classifiers still fit all 784 pixels.

This differs from the earlier **inverse variance correction**, which attempts to undo excess calibration-score noise. That earlier method is retained as a separate diagnostic; its outputs do not enter the three figures. Its weak-penalty numerical failures do not establish mathematical nonexistence. The forward method's signal restriction and spectral corrections are empirical approximations, without a general guarantee for arbitrary data populations.

The measured quantity is `log(1 + exp(-margin)) - log(2)`, not classification error. Negative values indicate improvement over the zero score. Training uses the mean loss plus `lambda * ||theta||² / 2`, without an intercept.

## Results and their scope

![Observed and forecast MNIST logistic risk from 640 calibration images](experiments/mnist/MNIST_profiles.png)

At target size **n = 12,288**, penalty selection gives the following mean excess test risk relative to the best observed test-grid value within each split:

| Selection procedure | Mean excess shifted logistic risk |
| --- | ---: |
| Calibration-based forward forecast | 0.00805 |
| Five-fold CV on the same 640 calibration images | 0.04577 |
| Exploratory scaled CV, rounding `(512/n) * lambda_CV` to the grid | **0.00134** |

The forecast improves on unscaled calibration-only CV in all 24 splits, but the post-hoc scaled CV rule does better still. Full-sample CV was not evaluated. The best test-grid value is an optimistic assessment reference, never an input to selection.

For ridge penalty 0.005, the mean absolute discrepancy between the observed and predicted **mean curves** is 0.0011 across 15 extrapolation sizes; the mean individual-split absolute error is 0.0223. At penalty 0.00001, those errors increase to 0.100 and 0.216. Agreement between mean curves therefore should not be read as equally accurate forecasts on every split.

The figures show complementary parts of the study:

- [Risk profiles across training sizes](experiments/mnist/MNIST_profiles.png): measured and forecast logistic risk under moderate and weak ridge penalties.
- [Penalty selection comparison](experiments/mnist/MNIST_penalty_choice.png): selected penalties and excess test risk, including the scaled CV baseline.
- [Controlled added-noise experiment](experiments/mnist/MNIST_noise_features.png): an odd-versus-even task with 16 block-average features and 512 added Gaussian coordinates of known variance. Its representation, task, and noise assumptions differ from the main pixel experiment.

PDF and SVG versions accompany each PNG. The 24 partitions reuse images across repetitions; plotted percentile bands describe **split variability, not confidence intervals**. Within each partition, calibration, fitting, and assessment images are disjoint. A separate pilot informed the task and settings and was excluded from evaluation. These are feasibility results on selected problems.

## Run the notebook offline

Use Python 3.12. Once this repository and the Python dependencies are installed, the notebook requires no MNIST download or network connection: it generates synthetic data locally and reads the supplied CSV results.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, activate the environment with `.venv\Scripts\activate` instead. To open and rerun the notebook interactively, install the optional interface:

```sh
python -m pip install jupyterlab
jupyter lab notebooks/calibration_risk_prediction.ipynb
```

For reproducible execution without an interactive interface:

```sh
python tools/run_notebook.py
python tools/reproduce_figures.py
```

These commands save fresh outputs under `runs/` and preserve the supplied experiment files. Figure reproduction needs a new empty output directory; use `--output runs/another-check` to repeat it.

The committed notebook already contains its outputs and can also be read directly on GitHub. For the more expensive experiment that refits the MNIST models, follow the [experiment README](experiments/mnist/README.md). It also explains how to rebuild all three figures from the supplied CSV files, without refitting models. No MNIST image data are redistributed.

## Research roadmap

| Component | Status in this repository |
| --- | --- |
| Forward calibration-based logistic risk prediction and ridge comparison | Implemented; synthetic notebook and supplied MNIST study |
| Earlier inverse variance correction | Diagnostic implementation; limitations documented |
| Data-adapted deterministic loss construction | Planned; not demonstrated by the current fixed-loss experiment |
| EnsLoss-based optimization of stochastic derivative distributions | Planned collaboration with Ben Dai; study mean derivative, dispersion, and finite-time risk under matched training budgets |
| ReHLine-based piecewise linear-quadratic loss recovery and scalable ERM | Planned integration with Ben Dai; connect loss construction to efficient fitting and regularization paths |
| Statistical guarantees for sample-based loss selection | Research objective; not established by these experiments |

The planned stochastic work builds on [EnsLoss: Stochastic Calibrated Loss Ensembles for Preventing Overfitting in Classification](https://proceedings.mlr.press/v267/dai25d.html). The planned computational work builds on [ReHLine: Regularized Composite ReLU-ReHU Loss Minimization with Linear Computation and Linear Convergence](https://proceedings.neurips.cc/paper_files/paper/2023/hash/2e37e56599e3f49cc899f40ae4f5d1fa-Abstract-Conference.html). The broader population-prediction background includes [Characterization of Gaussian Universality Breakdown in High-Dimensional Empirical Risk Minimization](https://proceedings.mlr.press/v306/yaakoubi26a.html) and [An Asymptotic One-Sample Surrogate for Non-Gaussian ERM with General Convex Regularization](https://arxiv.org/abs/2611.27754). These papers provide the research foundations; their results should not be interpreted as guarantees for every empirical approximation used here.

## Provenance and validation

The supplied implementation and results are preserved unchanged. See [provenance and reproduction notes](docs/provenance.md), the [source-file checksums](docs/source_manifest.json), and the [validation record](docs/validation.md).
