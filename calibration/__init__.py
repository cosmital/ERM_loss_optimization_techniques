"""Learning-curve extrapolation from held-out margins, without estimating mean coefficients."""

from numbers import Integral

import numpy as np
import pandas as pd

from .fit import fit_target, signed_rows
from .folds import Sample
from .losses import logistic, matched_loss
from .transfer import fixed_target, matched_calibration, matched_target

__all__ = ["fit_target", "forecast", "logistic", "matched_loss"]


def forecast(X, y, sizes, lam=0.05, *, method="fixed", width=1.6):
    """Estimate expected test risks from five folds of calibration data alone.

    Use signed labels and shuffle rows before calling. Provide one or more target
    sizes at least 4/5 of the calibration size. 'fixed' targets logistic training.
    'matched' constructs the target loss with parameters bn and kn. Both report
    shifted logistic risk. 'square' reports ordinary MSE for squared training loss.
    Failed scalar solves produce explicit status messages and NaN forecasts.
    """
    if method not in ("fixed", "matched", "square"):
        raise ValueError("choose fixed, matched or square")
    if not np.isfinite(width) or width <= 0:
        raise ValueError("width must be positive")
    signed = signed_rows(X, y, lam)
    sizes = list(sizes)
    if not sizes or any(
        not isinstance(n, Integral) or n < 4 * len(signed) / 5 for n in sizes
    ):
        raise ValueError(
            "target sizes must be integers at least as large as a fitting fold"
        )
    sample = Sample(signed)
    rows = []
    initial = params = None
    for n in sizes:
        row = {"n": int(n), "lam": lam, "method": method, "forecast": np.nan}
        try:
            if method == "fixed":
                info, initial = fixed_target(sample, n, lam, initial)
            elif method == "matched":
                if params is None:
                    params = matched_calibration(sample, lam, width)
                info = matched_target(params, width, sample.m / n)
            else:
                info = {
                    "forecast": np.mean(
                        [fold.square(sample.m / n, lam) for fold in sample.folds]
                    )
                }
            if not np.isfinite(list(info.values())).all():
                raise ArithmeticError("nonfinite solution")
            row.update(status="ok", **info)
        except (
            ValueError,
            ArithmeticError,
            RuntimeError,
            np.linalg.LinAlgError,
        ) as exc:
            row.update(status=str(exc))
            initial = None
        rows.append(row)
    return pd.DataFrame(rows)
