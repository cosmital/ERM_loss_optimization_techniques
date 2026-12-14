"""Fit a selected target ERM or evaluate a forecast on a separate training set."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.linalg.blas import dsyrk

from .losses import inverse, logistic, logistic_derivatives, matched_cost, smooth_hinge


def signed_rows(X, y, lam):
    X, y = np.asarray(X, dtype=float), np.asarray(y)
    if (
        X.ndim != 2
        or min(X.shape) < 1
        or y.shape != (len(X),)
        or not np.isin(y, [-1, 1]).all()
    ):
        raise ValueError(
            "expected a feature matrix and one signed label (-1/+1) per row"
        )
    if not np.isfinite(X).all() or not np.isfinite(lam) or lam <= 0:
        raise ValueError("use finite features and a positive ridge strength")
    return np.ascontiguousarray(X * y[:, None])


def fit_target(X, y, lam, *, width=None, k=None, start=None):
    """Ridge logistic by default. Pass both matched target parameters for a designed loss.

    The returned empirical coefficient is used only for final fitting or assessment.
    The forecast routine never calls this solver.
    """
    X = signed_rows(X, y, lam)
    if (width is None) != (k is None):
        raise ValueError("provide both width and k")
    n, p = X.shape
    w = np.zeros(p) if start is None else np.array(start, dtype=float, copy=True)
    for _ in range(60):
        s = X @ w
        if width is None:
            prob, h = logistic_derivatives(s)
            old = logistic(s).mean()
        else:
            u, prob, h = inverse(s, width, k)
            old = (smooth_hinge(u, width) - k * prob * prob / 2).mean()
        gradient = lam * w - X.T @ prob / n
        if np.linalg.norm(gradient) < 1e-9:
            return w
        a = X * np.sqrt(h / n)[:, None]
        H = dsyrk(1.0, a, trans=1)
        H[np.diag_indices(p)] += lam
        step = cho_solve(
            cho_factor(H, overwrite_a=True, check_finite=False),
            gradient,
            check_finite=False,
        )
        old += lam * (w @ w) / 2
        z = 1.0
        c = X @ step
        for _ in range(40):
            new = w - z * step
            costs = (
                logistic(s - z * c)
                if width is None
                else matched_cost(s - z * c, width, k)
            )
            if (
                costs.mean() + lam * (new @ new) / 2
                <= old - 1e-4 * z * (step @ gradient) + 2e-15
            ):
                w = new
                break
            z *= 0.5
        else:
            raise ArithmeticError("target line search failed")
    raise ArithmeticError("target fit did not converge")
