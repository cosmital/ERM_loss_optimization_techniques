# Validation

## Current calibration study

We executed [the MNIST experiment](../experiments/calibration/README.md) with Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, pandas 2.2.3 and Matplotlib 3.10.8. The forecast code takes calibration observations, candidate settings and sizes. The measured risks come from a separate fitting and assessment step.

- Refit all 24 partitions. The 1,056 primary forecasts cover two training methods, two penalties and eleven sizes. The additional 48 weak-ridge attempts failed and remain in the table alongside their measured fixed-target risks. A second run of split 1 reproduced its 46 rows byte for byte.
- Compute 48 ordinary full-data CV scores in a separate run. Verify that fixed logistic extrapolation at 512 equals an independently fitted ordinary five-fold calibration CV score within $2\times10^{-11}$ for all 48 comparisons.
- Compare the refits to the earlier working results for the same procedure. The maximum absolute forecast differences were below $3\times 10^{-9}$ over 528 fixed logistic cases and $10^{-12}$ over 432 constructed-loss cases at shared sizes. These are numerical regression checks on the same partitions.
- Rebuild the figures and tables from the published CSVs. The report checks the complete grid, paired repetitions, valid primary forecasts, Moreau scales, target widths, variance gaps and CV agreement at the fitting-fold size.
- Execute the [notebook](../notebooks/calibration_risk_prediction.ipynb) offline using `python tools/run_notebook.py --in-process`. The in-process option uses IPython without starting a kernel server. All seven code cells completed and the notebook passed schema validation.
- Run `python -m unittest discover -s tests` for independent Gaussian quadrature, convex loss recovery, primal and dual ridge computations, sign invariance, reporting of failures, partition checks and the no-extrapolation limit.
- Verify all 56 files in the [historical archive](../experiments/mnist/) against the [SHA-256 manifest](source_manifest.json) and rebuild its graphics using `--legacy`.

These checks establish computational reproducibility. The quality of extrapolation on new populations, loss ranking near ties, weak regularization and computation time remain open questions.

## Historical validation of the restricted-direction study

The following record and [environment](validated-environment.txt) refer to the [previous revision](https://github.com/cosmital/ERM_loss_optimization_techniques/tree/e424d7c2f84286443033996a1059f695b56235d8) and its original notebook. The reproduction command below uses today's `--legacy` option.

The supplied MNIST results were reanalyzed offline, with generated files written to a separate directory. The 56 supplied files in `experiments/mnist/` were checked byte for byte against the extracted source archive and against every SHA-256 value in `docs/source_manifest.json`; all matched.

### Environment and command

The completed run used Linux, Python 3.12.3, NumPy 2.3.5, SciPy 1.17.0, pandas 2.2.3 and Matplotlib 3.10.8, matching the pinned numerical requirements.

From the repository root, with the requirements installed:

```sh
python tools/reproduce_figures.py --legacy --output /tmp/erm_figures_validation
```

The wrapper ran `report.py`, `scaled.py`, `verify_extra.py` and `plot.py`, in that order. All four exited successfully. There were no Python exceptions or numerical warnings in the rebuild log. Matplotlib created its font cache in the output directory. No MNIST download or model refitting was performed, and no `data/` directory was created.

### Rebuilt summaries and figures

All eight regenerated summary tables matched the supplied tables numerically, with maximum absolute difference zero after parsing as pandas data frames. The comparison used relative and absolute tolerances of `1e-12`, with matching missing values.

| Table | Rows |
|---|---:|
| `curves.csv` | 174 |
| `choices.csv` | 360 |
| `decision.csv` | 15 |
| `comparison.csv` | 3,600 |
| `scaled.csv` | 360 |
| `original_status.csv` | 27 |
| `direct_valid.csv` | 216 |
| `controlled_curves.csv` | 40 |

The three figure sets—`MNIST_profiles`, `MNIST_penalty_choice` and `MNIST_noise_features`—were regenerated in PNG, PDF and SVG formats. Each PNG passed image decoding checks at 4,080 × 1,734 pixels; each PDF was parsed successfully by `pdfinfo` as a one-page document; each SVG parsed as XML. Graphic files need not match the supplied files byte for byte because metadata can vary between builds.

The report's consistency assertions passed, including expected input row counts, calibration/training/assessment split sizes and disjointness, forecast residuals, target gradient norms, and complete merging of forecast and observed grids. Independent checks found no duplicate primary keys in the supplied forecast, observed, cross-validation, controlled, inverse-diagnostic or quadrature tables.

### Scope of the checks

These checks establish reproducibility of the supplied analysis and graphics. They do not rerun the original model fits or independently establish the statistical accuracy of the forecasting method. In particular, the inverse-correction diagnostic contains 1,080 successful attempts and 2,160 recorded failures. These are supplied historical results, not failures of the offline rebuild. The plotted results use the separate forward Gaussian approximation.

### Executed notebook

`python tools/run_notebook.py --output notebooks/calibration_risk_prediction.ipynb`
completed all eight code cells with no cell errors. The historical notebook contains
those outputs, including its risk-profile figure. It ran without MNIST downloads.
The notebook was validated against the nbformat schema before and after execution.

The independent Gauss–Hermite checks agree with the implemented quadrature within
`1.5e-14` for the envelope moments and `5.8e-10` for the logistic risk at the tested
points. The deterministic synthetic example uses the archived `Predictor` and
ridge-training solver: its population-equation residual is below `1e-8` and target
training gradient norm below `1e-9`. The synthetic risk comparison illustrates one
independent fit, rather than asserting statistical accuracy from one draw.
The remaining cells reproduce the CSV risk summaries, penalty-selection comparison,
inverse-correction status counts, and controlled-experiment peak locations.

This checks the executable notebook and supplied analysis, not a fresh replication
of all original MNIST fits.
