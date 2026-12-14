# ERM Loss Optimization Techniques

**Can a small calibration sample tell us which loss and ridge penalty to use on a much larger training set?** The preferred penalty can change as the dataset grows. Our approach uses a modified training loss on small folds and corrects their held-out risks for the target sample size. The population mean coefficients $\mu_m$ and $\mu_n$ stay latent throughout.

[Executed notebook](notebooks/calibration_risk_prediction.ipynb) · [Mathematical derivation](docs/matching.md) · [MNIST experiment](experiments/calibration/README.md) · [Python implementation](calibration/)

## The idea

For a binary label $Y$ and features $X$, the population theory approximates the test margin of a ridge fit on $s$ examples by $YX^\top\mu_s+\alpha_s Z$, with independent standard normal $Z$. The unknown data law determines both the signal $\mu_s$ and the variance $\alpha_s^2$. We allow nonzero class means.

The key is to **match the equation that determines the signal**. Let $g_s$ denote the derivative of the smoothed training loss (its Moreau envelope) and let $P_v$ denote Gaussian averaging with variance $v$. If the calibration fit has excess variance $d=\alpha_m^2-\alpha_n^2\ge 0$, choose the losses so that

$$
g_n=P_dg_m
\quad\Longrightarrow\quad
P_{\alpha_n^2}g_n=P_{\alpha_m^2}g_m.
$$

The equality holds at every possible signal value. Under the population equations, the two fits can therefore share the same mean vector and effective curvature. We estimate scalar corrections from calibration folds and their validation margins. **Predicting a risk still leaves the final classifier to be trained** on the large dataset.

| Python method | What is trained on the large sample | How the forecast is obtained |
| --- | --- | --- |
| `matched` | A convex loss constructed for the target size | Gaussian smoothing gives an exact population match. The empirical forecast uses estimated scalars and a truncated risk correction. |
| `fixed` (default) | Ordinary logistic regression | A change of scale and shift in the calibration loss matches two moments approximately. |
| `square` | Squared loss with ridge | A scalar rescaling gives a benchmark for mean squared error. |

The two classification methods use the same test loss $H(u)=\log(1+e^{-u})-\log 2$. A negative risk means an improvement over a zero score. We do not estimate class means, select a signal subspace or use full-data fits in the forecast.

## MNIST results

We distinguish digits 0–4 from 5–9 using all 784 pixels. Each of 24 splits uses **640 calibration images**, an independent training sequence up to **12,288 images**, and **32,736 assessment images**. The shaded bands show the 10th–90th percentiles of forecasts across splits. Images can recur across splits, so these bands describe variability.

![Predicted and measured shifted logistic risk for constructed and fixed losses at ridge strength 0.05](experiments/calibration/results/MNIST_training_losses.png)

At $n=12{,}288$ and $\lambda=0.05$, the averages agree closely for ordinary logistic regression. Individual calibration sets still give appreciably different forecasts.

| Training loss | Mean forecast | Mean measured risk | Mean absolute error |
| --- | ---: | ---: | ---: |
| Constructed | −0.32405 | −0.32723 | 0.01805 |
| Fixed logistic | −0.32497 | −0.32531 | 0.01695 |

### Which penalty should we use?

![Fixed logistic learning curve and risk at lambda 0.10 minus risk at lambda 0.05](experiments/calibration/results/MNIST_calibration_640.png)

A positive gap favors $\lambda=0.05$. Ordinary five-fold CV on 640 images trains on 512 per fold. The extrapolation agrees with it [at 512](experiments/calibration/results/MNIST_calibration_512.png) and anticipates a reversal of the penalty ranking as $n$ grows.

| Fixed logistic comparison at 12,288 | Mean estimated gap | Chose the better of 0.05 and 0.10 |
| --- | ---: | ---: |
| Ordinary five-fold CV on 640 | −0.01671 | 0/24 |
| Calibration forecast from 640 | +0.01085 | 23/24 |
| Ordinary five-fold CV on 12,288 | +0.01237 | 24/24 |

The measured mean gap between the two full fits was **+0.01265**. The full-data CV benchmark was run separately. These results concern two candidates in one exploratory study. We have not established a runtime advantage.

**Where it fails.** At $n=1{,}024$ the penalties were nearly tied and the forecast picked the better one in 12/24 splits. At $n=12{,}288$ and $\lambda=0.05$, it ranked the two training losses correctly in 9/24 splits. The fixed solver produced no valid forecasts at $\lambda=0.005$ or $10^{-5}$ from 640 images, even though 0.005 had the lowest measured mean risk of the four fixed penalties. We retain these failures in the [split-level results](experiments/calibration/results/splits.csv).

## Run it

From the repository root with Python 3.12, install the dependencies. All checks below run offline after installation.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python tools/run_notebook.py --in-process
python tools/reproduce_figures.py
```

The commands write to `runs/`. See the [experiment instructions](experiments/calibration/README.md) to refit MNIST or rebuild the figures from fresh runs.

For your own shuffled calibration rows, use signed labels $-1,+1$ and a sample size divisible by five. Target sizes must be at least the size of a fitting fold.

```python
from calibration import forecast, fit_target

# No target examples enter either forecast.
sizes = [640, 1536, 3072, 6144, 12288]
fixed = forecast(X_cal, y_cal, sizes, lam=0.05)
designed = forecast(X_cal, y_cal, sizes, lam=0.05, method="matched")
print(fixed[["n", "forecast", "status"]])

# If the constructed loss is selected, use its two scalar parameters.
row = designed.iloc[-1]
if row.status == "ok":
    theta = fit_target(X_train, y_train, row.lam, width=row.bn, k=row.kn)
```

Here `X_cal` has 640 rows and `X_train` has 12,288. For an ordinary logistic target, call `fit_target(X_train, y_train, row.lam)`. The training criterion averages the loss and adds $\lambda\|\theta\|^2/2$ with no intercept. The notebook contains a self-contained example.

## Research context

This project connects Cosme Louart's work on ERM risk prediction with Ben Dai's work on loss ensembles and scalable optimization. The [population score theory](https://proceedings.mlr.press/v306/yaakoubi26a.html) and [one-sample surrogate](https://arxiv.org/abs/2611.27754) motivate the research. Future work includes controlling statistical error in loss selection and exploring [EnsLoss](https://proceedings.mlr.press/v267/dai25d.html) and [ReHLine](https://proceedings.neurips.cc/paper_files/paper/2023/hash/2e37e56599e3f49cc899f40ae4f5d1fa-Abstract-Conference.html).

The [earlier 64-direction study](experiments/mnist/README.md) is preserved for reproducibility. Its estimates do not enter the current predictions. See [provenance](docs/provenance.md) and [validation](docs/validation.md).
