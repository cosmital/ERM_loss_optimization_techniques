# Validation

The supplied MNIST results were reanalyzed offline, with generated files written to a separate directory. The 56 supplied files in `experiments/mnist/` were checked byte for byte against the extracted source archive and against every SHA-256 value in `docs/source_manifest.json`; all matched.

## Environment and command

The completed run used Linux, Python 3.12.3, NumPy 2.3.5, SciPy 1.17.0, pandas 2.2.3 and Matplotlib 3.10.8, matching the pinned numerical requirements.

From the repository root, with the requirements installed:

```sh
python tools/reproduce_figures.py --output /tmp/erm_figures_validation
```

The wrapper ran `report.py`, `scaled.py`, `verify_extra.py` and `plot.py`, in that order. All four exited successfully. There were no Python exceptions or numerical warnings in the rebuild log. Matplotlib created its font cache in the output directory. No MNIST download or model refitting was performed, and no `data/` directory was created.

## Rebuilt summaries and figures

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

## Scope of the checks

These checks establish reproducibility of the supplied analysis and graphics. They do not rerun the original model fits or independently establish the statistical accuracy of the forecasting method. In particular, the inverse-correction diagnostic contains 1,080 successful attempts and 2,160 recorded failures. These are supplied historical results, not failures of the offline rebuild. The plotted results use the separate forward Gaussian approximation.

## Executed notebook

`python tools/run_notebook.py --output notebooks/calibration_risk_prediction.ipynb`
completed all eight code cells with no cell errors. The committed notebook contains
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
